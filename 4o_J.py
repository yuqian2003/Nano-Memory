"""Judge a saved generation file with an OpenAI-compatible model."""

import argparse
import asyncio
import json
from pathlib import Path

from async_llm import run_async
from eval_query_type import judge_accuracy

LOGS = Path(__file__).resolve().parent / "logs"

PROMPT_G = """
I will give you a question, a reference answer, and a response from a model. Please answer [[yes]] if the response contains the reference answer. Otherwise, answer [[no]].\x20
If the response is equivalent to the correct answer or contains all the intermediate steps to get the reference answer, you should also answer [[yes]]. If the response only contains a subset of the information required by the answer, answer [[no]].\x20

[User Question]
{question}

[The Start of Reference Answer]
{answer}
[The End of Reference Answer]

[The Start of Model’s Response]
{response}
[The End of Model’s Response]

Is the model response correct? Answer [[yes]] or [[no]] only.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval_file", type=Path, required=True)
    parser.add_argument("--model_name_or_path", default="gpt-4o")
    args = parser.parse_args()

    source = args.eval_file
    if source.parent == Path(".") and not source.exists():
        source = LOGS / "generation_logs" / source
    model_tag = args.model_name_or_path.replace("/", "_")
    output = LOGS / "llm_judge_single" / f"{source.name}-{model_tag}_judge.jsonl"
    if output.is_file() and output.stat().st_mtime >= source.stat().st_mtime:
        with output.open(encoding="utf-8") as f:
            results = [json.loads(line) for line in f]
    else:
        with source.open(encoding="utf-8") as f:
            results = [json.loads(line) for line in f]
        if not results:
            raise SystemExit("No answers to judge.")
        prompts = [PROMPT_G.format(**row) for row in results]
        judgments = asyncio.run(run_async(prompts, model=args.model_name_or_path))
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as f:
            for row, response in zip(results, judgments):
                row["llm_judge_single"] = response
                row.pop("retrieval_results", None)
                print(json.dumps(row, ensure_ascii=False), file=f)
    print(f"Judge accuracy: {judge_accuracy(results):.2f}% ({len(results)} questions)")
    print(output)


if __name__ == "__main__":
    main()
