"""Group generation metrics by question type, optionally including judge accuracy."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from evaluation.generation.metrics import score_answers

LOCOMO_TYPES = {
    1: "multi-hop retrieval",
    2: "temporal reasoning",
    3: "open domain knowledge",
    4: "single-hop retrieval",
    5: "adversarial",
}


def judge_accuracy(rows):
    correct = sum("[[yes]]" in row["llm_judge_single"] and "[[no]]" not in row["llm_judge_single"]
                  for row in rows)
    return round(100 * correct / len(rows), 2)


def print_type_metric(save_path, include_similarity=False):
    groups = defaultdict(list)
    with open(save_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            kind = row["question_type"]
            groups[LOCOMO_TYPES.get(kind, kind or "all")].append(row)
    for kind, rows in groups.items():
        metrics = score_answers(rows, include_similarity)
        for name, value in metrics.items():
            scale = 1 if name in ("qa_f1_score", "best_subspan_em") else 100
            metrics[name] = round(scale * value, 2)
        if "llm_judge_single" in rows[0]:
            metrics["4o-J"] = judge_accuracy(rows)
        print(f"{kind} (n={len(rows)})", metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval_file", type=Path, required=True)
    parser.add_argument("--metrics", choices=["match", "all"], default="match")
    args = parser.parse_args()
    print_type_metric(args.eval_file, args.metrics == "all")


if __name__ == "__main__":
    main()
