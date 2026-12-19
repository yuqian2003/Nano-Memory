"""Rank conversation sessions and report retrieval metrics where labels exist."""

import argparse
import json

import numpy as np
import torch

from emb import DATASETS, RETRIEVERS, ROOT, cache_path, data_path, emb_rawdata
from evaluation.retrieval.eval_utils import evaluate_retrieval


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="locomo10")
    parser.add_argument("--retriever", choices=RETRIEVERS, default="contriever")
    parser.add_argument("--method", choices=["argmax", "session_level", "turn_level"],
                        default="argmax")
    parser.add_argument("--topk_turns", type=int, default=1,
                        help="Sum the best k turn scores per session (TIR uses k=1).")
    args = parser.parse_args()
    if args.topk_turns < 1 or (args.method != "argmax" and args.topk_turns != 1):
        parser.error("--topk_turns must be positive and only applies to argmax")
    return args


def session_scores(query, embeddings, lengths, method="argmax", topk_turns=1):
    """TIR scores a session by its best matching turn. Keep sessions in input order."""
    if method == "session_level":
        return embeddings["sessions"] @ query
    turns = embeddings["turns"]
    if method == "turn_level":
        means = [part.mean(dim=0) if len(part) else turns.new_zeros(turns.size(1))
                 for part in turns.split(lengths)]
        return torch.stack(means) @ query

    scores = query @ turns.T
    return torch.stack([
        part.topk(min(topk_turns, len(part))).values.sum()
        for part in scores.split(lengths)
    ])


def rank_conversation(entry, embeddings, args):
    lengths = [len(session) for session in entry["sessions"]]
    if (entry["conversation_id"] != embeddings["conversation_id"]
            or len(entry["qa"]) != len(embeddings["questions"])
            or sum(lengths) != len(embeddings["turns"])
            or len(lengths) != len(embeddings["sessions"])):
        raise ValueError("Embedding cache does not match data. Rebuild it with emb.py.")

    for qa, query in zip(entry["qa"], embeddings["questions"]):
        scores = session_scores(query, embeddings, lengths, args.method, args.topk_turns)
        rankings = scores.argsort(descending=True).tolist()
        metrics = {}
        if args.dataset != "LongMTBench+":
            correct_docs = set(qa["answer_session_ids"])
            for k in (3, 5, 10):
                values = evaluate_retrieval(rankings, correct_docs, entry["sessions_ids"], k=k)
                for name, value in zip(("recall_any", "recall_all", "ndcg_any"), values):
                    metrics[f"{name}@{k}"] = value

        yield {
            "conversation_id": entry["conversation_id"],
            **{k: qa[k] for k in ("question_type", "question", "answer", "question_date")},
            "retrieval_results": {
                "ranked_items": [
                    {"corpus_id": entry["sessions_ids"][idx], "timestamp": entry["sessions_dates"][idx]}
                    for idx in rankings
                ],
                "metrics": {"session": metrics, "turn": {}},
            },
        }


def main(args):
    source = data_path(args.dataset)
    cache = cache_path(args.dataset, args.retriever)
    if cache.is_file() and cache.stat().st_mtime >= source.stat().st_mtime:
        embeddings = torch.load(cache, map_location="cpu", weights_only=True)
    else:
        embeddings = emb_rawdata(args.dataset, args.retriever)
    with source.open(encoding="utf-8") as f:
        conversations = json.load(f)
    if len(conversations) != len(embeddings):
        raise ValueError("Conversation count changed. Rebuild the cache with emb.py.")

    method = args.method if args.topk_turns == 1 else f"{args.method}_top{args.topk_turns}"
    output = ROOT / "logs" / "retrieval_logs" / f"{args.dataset}-{args.retriever}-{method}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    n = 0
    with output.open("w", encoding="utf-8") as f:
        for entry, emb in zip(conversations, embeddings):
            for result in rank_conversation(entry, emb, args):
                print(json.dumps(result, ensure_ascii=False), file=f)
                n += 1
                if "_abs" not in str(result["conversation_id"]):
                    rows.append(result["retrieval_results"]["metrics"]["session"])
    if rows and rows[0]:
        for key in rows[0]:
            if key.startswith(("recall_all@", "ndcg_any@")):
                print(f"{key}: {100 * np.mean([row[key] for row in rows]):.2f}")
    print(f"Wrote {n} rankings to {output}")


if __name__ == "__main__":
    main(parse_args())
