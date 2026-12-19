"""Offline regression checks for the README workflow."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import torch

import async_llm
from data.dataprocess import DATA, process_locomo10, process_longmemeval, process_longmtbench
from eval_query_type import judge_accuracy
from evaluation.generation.metrics import get_answer, score_answers
import gen
import retrieval


class DataTests(unittest.TestCase):
    def test_bundled_locomo(self):
        raw = json.loads((DATA / "unprocess/locomo10.json").read_text(encoding="utf-8"))
        processed = json.loads((DATA / "process_data/locomo10.json").read_text(encoding="utf-8"))
        self.assertEqual(list(map(process_locomo10, raw)), processed)
        self.assertEqual(sum(len(row["qa"]) for row in processed), 1986)

    def test_longmemeval(self):
        row = process_longmemeval({
            "question_id": "q", "question": "When?", "question_date": "today",
            "question_type": "temporal-reasoning", "answer": "yesterday",
            "haystack_dates": ["today"], "haystack_session_ids": ["answer_s1"],
            "haystack_sessions": [[{"role": "user", "content": "yesterday", "has_answer": True}]],
        })
        self.assertEqual(row["sessions_ids"], ["s1"])
        self.assertEqual(row["qa"][0]["answer_session_ids"], ["s1"])
        self.assertEqual(row["sessions"], [["[user]: yesterday"]])


class RetrievalTests(unittest.TestCase):
    def test_decisive_turn(self):
        query = torch.tensor([1., 0.])
        embeddings = {
            "turns": torch.tensor([[1., 0.], [0., 1.], [0.7, 0.3], [0.7, 0.3]]),
            "sessions": torch.tensor([[0.5, 0.5], [0.7, 0.3]]),
        }
        scores = retrieval.session_scores
        self.assertEqual(scores(query, embeddings, [2, 2]).argmax().item(), 0)
        for method in ("session_level", "turn_level"):
            self.assertEqual(scores(query, embeddings, [2, 2], method).argmax().item(), 1)
        self.assertEqual(scores(query, embeddings, [2, 2], topk_turns=2).argmax().item(), 1)

    def test_unlabeled_single_session(self):
        row = process_longmtbench({"conversation_id": "c", "sessions": [["turn"]],
                                  "questions": ["q"], "answers": ["a"]})
        emb = {"conversation_id": "c", "questions": torch.ones(1, 2),
               "sessions": torch.ones(1, 2), "turns": torch.ones(1, 2)}
        args = SimpleNamespace(dataset="LongMTBench+", method="argmax", topk_turns=1)
        result = next(retrieval.rank_conversation(row, emb, args))["retrieval_results"]
        self.assertEqual(result["ranked_items"][0]["corpus_id"], "session_1")
        self.assertEqual(result["metrics"]["session"], {})


class GenerationTests(unittest.IsolatedAsyncioTestCase):
    async def test_prune_then_answer(self):
        sample = {
            "conversation_id": "c", "question": "Which city?", "question_date": "today",
            "retrieval_results": {"ranked_items": [
                {"corpus_id": "s1", "timestamp": "Monday"},
                {"corpus_id": "s2", "timestamp": "Tuesday"},
            ]},
        }
        sessions = {"c": {"s1": ["Paris", "irrelevant"], "s2": ["omitted"]}}
        args = SimpleNamespace(topk=1, model_name_or_path="test-model")
        with patch.object(gen, "run_async", new_callable=AsyncMock,
                          side_effect=[["Paris"], ["Paris"]]) as client:
            results = await gen.generate([sample], sessions, args)
        self.assertEqual(results[0]["response"], "Paris")
        first, second = client.await_args_list
        self.assertTrue(all(c.kwargs["model"] == "test-model" for c in (first, second)))
        self.assertIn("Monday", first.args[0][0])
        self.assertIn("irrelevant", first.args[0][0])
        self.assertNotIn("omitted", first.args[0][0])
        self.assertIn("Paris", second.args[0][0])
        self.assertNotIn("irrelevant", second.args[0][0])

    async def test_no_key_no_requests(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            with self.assertRaisesRegex(SystemExit, "OPENAI_API_KEY"):
                await async_llm.run_async(["example"])

    def test_answer_boundaries_and_scales(self):
        self.assertEqual(get_answer("Assistant: Paris\nQuestion: next"), "Paris")
        rows = [{"answer": "Paris", "response": "Paris", "llm_judge_single": "[[yes]]"}]
        self.assertEqual(score_answers(rows), {"qa_f1_score": 100., "best_subspan_em": 100.})
        self.assertEqual(judge_accuracy(rows + [{"llm_judge_single": "[[no]]"}]), 50.)

    def test_limited_run_keeps_full_output(self):
        with TemporaryDirectory() as temp, patch.object(gen, "ROOT", Path(temp)):
            source = gen.ROOT / "data/process_data"
            source.mkdir(parents=True)
            source.joinpath("demo.json").write_text(json.dumps([
                {"conversation_id": "c", "sessions_ids": ["s"], "sessions": [["Paris"]]},
            ]))
            logs = gen.ROOT / "logs/retrieval_logs"
            logs.mkdir(parents=True)
            sample = {"conversation_id": "c", "question": "Where?", "answer": "Paris",
                      "question_date": None, "retrieval_results": {"ranked_items": [
                          {"corpus_id": "s", "timestamp": "today"}]}}
            logs.joinpath("demo-mini-argmax.jsonl").write_text((json.dumps(sample) + "\n") * 2)
            args = SimpleNamespace(dataset="demo", retriever="mini", method="argmax",
                                   topk=3, model_name_or_path="model", limit=1, metrics="match")
            output = gen.ROOT / "logs/generation_logs/demo-mini-argmax-model-topk_3.jsonl"
            output.parent.mkdir()
            output.write_text("full")
            with patch.object(gen, "run_async", side_effect=[["Paris"], ["Paris"]]) as client:
                gen.main(args)
                self.assertEqual(len(client.await_args_list[0].args[0]), 1)
            self.assertEqual(output.read_text(), "full")
            limited = output.with_name(output.stem + "-limit_1.jsonl")
            self.assertEqual(json.loads(limited.read_text())["response"], "Paris")
