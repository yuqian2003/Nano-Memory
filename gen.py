"""Prune retrieved sessions, then answer each question using the remaining evidence."""

import argparse
import asyncio
import json
from itertools import islice
from pathlib import Path

from async_llm import run_async
from evaluation.generation.metrics import score_answers

ROOT = Path(__file__).resolve().parent

PROMPT_G = """
You are an intelligent dialog bot. You will be shown History Dialogs. Please read, memorize, and understand the given Dialogs, then generate one concise, coherent and helpful response for the Question.

History Dialogs: {retrieved_texts}

Question Date: {question_date}
Question: {question}
"""

PROMPT_P = """
You are an intelligent dialog bot. You will be shown a "Fused Historical Event" which contains all the consolidated details relevant to your question.

Filter the information to extract only the parts directly relevant to the Question. Preserve original tokens, do not paraphrase. Remove irrelevant turns, redundant info, and non-essential details.

[Input Information]
Fused Historical Event:\x20
{fused_event}


Question Date: {question_date}
Question: {question}
Answer:
"""


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--retriever", required=True)
    parser.add_argument("--method", required=True, help="Retrieval log method tag, e.g. argmax")
    parser.add_argument("--model_name_or_path", default="gpt-4o-mini-2024-07-18")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--limit", type=int, help="Run only the first N questions in a separate file")
    parser.add_argument("--metrics", choices=["match", "all"], default="match")
    args = parser.parse_args()
    if args.topk < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--topk and --limit must be positive")
    return args


def pruning_prompt(sample, sessions, topk):
    history = ""
    for item in sample["retrieval_results"]["ranked_items"][:topk]:
        session = sessions[item["corpus_id"]]
        history += f"\n### Session Date: {item['timestamp']}\nSession Content:\n{session}\n"
    return PROMPT_P.format(fused_event=history, question=sample["question"],
                           question_date=sample["question_date"])


async def generate(samples, conversations, args):
    prompts = [
        pruning_prompt(item, conversations[item["conversation_id"]], args.topk)
        for item in samples
    ]
    evidence = await run_async(prompts, model=args.model_name_or_path)
    prompts = [
        PROMPT_G.format(retrieved_texts=text, question=item["question"],
                        question_date=item["question_date"])
        for text, item in zip(evidence, samples)
    ]
    answers = await run_async(prompts, model=args.model_name_or_path)
    return [dict(sample, response=answer) for sample, answer in zip(samples, answers)]


def main(args):
    run = f"{args.dataset}-{args.retriever}-{args.method}"
    retrieval = ROOT / "logs" / "retrieval_logs" / f"{run}.jsonl"
    with retrieval.open(encoding="utf-8") as f:
        samples = [json.loads(line) for line in islice(f, args.limit)]
    if not samples:
        raise SystemExit("No questions in the retrieval log.")
    with (ROOT / "data" / "process_data" / f"{args.dataset}.json").open(encoding="utf-8") as f:
        conversations = {
            row["conversation_id"]: dict(zip(row["sessions_ids"], row["sessions"]))
            for row in json.load(f)
        }

    model_tag = args.model_name_or_path.replace("/", "_")
    suffix = f"-limit_{args.limit}" if args.limit else ""
    filename = f"{run}-{model_tag}-topk_{args.topk}{suffix}.jsonl"
    output = ROOT / "logs" / "generation_logs" / filename
    print(f"Pruning and answering {len(samples)} questions with {args.model_name_or_path}.")
    results = asyncio.run(generate(samples, conversations, args))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for result in results:
            print(json.dumps(result, ensure_ascii=False), file=f)
    print(f"Wrote answers to {output}")

    metrics = score_answers(results, include_similarity=args.metrics == "all")
    print(metrics)
    metrics_path = output.parent / "metrics" / filename
    metrics_path.parent.mkdir(exist_ok=True)
    metrics_path.write_text(json.dumps(metrics) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(parse_args())
