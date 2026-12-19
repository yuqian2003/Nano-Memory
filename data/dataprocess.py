"""Prepare one conversational memory benchmark in the shared JSON format."""

import argparse
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent


def pair_turns(messages):
    return ["\n".join(messages[i:i + 2]) for i in range(0, len(messages), 2)]


def process_longmemeval(entry):
    answer_ids = []
    sessions = []
    session_ids = [sid.replace("answer_", "") for sid in entry["haystack_session_ids"]]
    for sid, session in zip(session_ids, entry["haystack_sessions"]):
        messages = []
        for turn in session:
            if turn.get("has_answer"):
                answer_ids.append(sid)
            messages.append(f"[{turn['role']}]: {turn['content']}")
        sessions.append(pair_turns(messages))

    question = {k: entry[k] for k in ("question", "question_type", "question_date", "answer")}
    question["answer_session_ids"] = answer_ids
    return {
        "conversation_id": entry["question_id"],
        "qa": [question],
        "sessions_ids": session_ids,
        "sessions_dates": entry["haystack_dates"],
        "sessions": sessions,
    }


def process_locomo10(entry):
    questions = []
    for item in entry["qa"]:
        answer_ids = []
        for evidence in item["evidence"]:
            session, _, turn = evidence.partition(":")
            if turn.partition(":")[0].isdigit():
                answer_ids.append(session.replace("D", "session_"))
        questions.append({
            "question": item["question"],
            "question_type": item["category"],
            "question_date": None,
            "answer": item.get("adversarial_answer", item.get("answer")),
            "answer_session_ids": answer_ids,
        })

    conversation = entry["conversation"]
    session_ids = sorted(
        (key for key in conversation if key.startswith("session_") and key[8:].isdigit()),
        key=lambda key: int(key[8:]),
    )
    sessions = []
    for sid in session_ids:
        messages = []
        for dialog in conversation[sid]:
            text = f"[{dialog['speaker']}]: {dialog['text']}"
            if "blip_caption" in dialog:
                text += f"\n The image Caption: {dialog['blip_caption']}"
            messages.append(text)
        sessions.append(pair_turns(messages))
    return {
        "conversation_id": entry["sample_id"],
        "qa": questions,
        "sessions_ids": session_ids,
        "sessions_dates": [conversation[sid + "_date_time"] for sid in session_ids],
        "sessions": sessions,
    }


def process_longmtbench(entry):
    sessions = entry["sessions"]
    return {
        "conversation_id": entry["conversation_id"],
        "qa": [
            {"question": q, "question_type": None, "question_date": None,
             "answer": a, "answer_session_ids": None}
            for q, a in zip(entry["questions"], entry["answers"])
        ],
        "sessions_ids": [f"session_{i + 1}" for i in range(len(sessions))],
        "sessions_dates": [None] * len(sessions),
        "sessions": sessions,
    }


def prepare(dataset):
    raw = DATA / "unprocess"
    if dataset == "LongMTBench+":
        import pyarrow.parquet as pq
        rows = pq.read_table(raw / "test-00000-of-00001.parquet").to_pylist()
        convert = process_longmtbench
    else:
        path = raw / f"{dataset}.json"
        if dataset.startswith("longmemeval") and not path.exists():
            path = raw / f"{dataset}_cleaned.json"
        with path.open(encoding="utf-8") as f:
            rows = json.load(f)
        convert = process_locomo10 if dataset == "locomo10" else process_longmemeval

    output = DATA / "process_data" / f"{dataset}.json"
    output.parent.mkdir(exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump([convert(row) for row in rows], f, ensure_ascii=False, indent=4)
    print(f"Wrote {len(rows)} conversations to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="locomo10",
                        choices=["locomo10", "longmemeval_s", "longmemeval_m", "LongMTBench+"])
    prepare(parser.parse_args().dataset)
