"""Compare the same LoCoMo question under session retrieval and TIR."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "What are Melanie's pets' names?"


def main():
    with (ROOT / "data/process_data/locomo10.json").open(encoding="utf-8") as f:
        conversation, qa = next(
            (conv, qa) for conv in json.load(f) for qa in conv["qa"]
            if qa["question"] == QUESTION
        )
    print(QUESTION)
    print("Reference answer:", qa["answer"])
    print("Evidence sessions:", ", ".join(qa["answer_session_ids"]))
    for method in ("session_level", "argmax"):
        path = ROOT / "logs/retrieval_logs" / f"locomo10-contriever-{method}.jsonl"
        if not path.exists():
            raise SystemExit(f"Run python retrieval.py --method {method} first.")
        with path.open(encoding="utf-8") as f:
            row = next(
                item for item in map(json.loads, f)
                if item["conversation_id"] == conversation["conversation_id"]
                and item["question"] == QUESTION
            )
        top = row["retrieval_results"]["ranked_items"][:3]
        print(f"{method}:", ", ".join(item["corpus_id"] for item in top))


if __name__ == "__main__":
    main()
