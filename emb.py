"""Encode questions, sessions and turns. Retrieval builds this cache on demand."""

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
DATASETS = ("locomo10", "LongMTBench+", "longmemeval_s", "longmemeval_m")
RETRIEVERS = {
    "contriever": "facebook/contriever",
    "mpnet": "sentence-transformers/multi-qa-mpnet-base-cos-v1",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
}


def data_path(dataset):
    path = ROOT / "data" / "process_data" / f"{dataset}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing. Prepare the input with "
            f"python data/dataprocess.py --dataset {dataset}"
        )
    return path


def cache_path(dataset, retriever):
    return ROOT / "logs" / "process_embs" / f"{dataset}-{retriever}-emb.pt"


def build_encoder(retriever):
    model_name = RETRIEVERS[retriever]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if retriever != "contriever":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, device=device)

        def encode(texts):
            return model.encode(texts, convert_to_tensor=True, show_progress_bar=False).cpu()

        return encode

    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(model_name).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    @torch.no_grad()
    def encode(texts):
        vectors = []
        for i in range(0, len(texts), 64):
            inputs = tokenizer(texts[i:i + 64], padding=True, truncation=True,
                               return_tensors="pt").to(device)
            tokens = model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            vectors.append(((tokens * mask).sum(dim=1) / mask.sum(dim=1)).cpu())
        return torch.cat(vectors)

    return encode


def emb_rawdata(dataset, retriever):
    save_path = cache_path(dataset, retriever)
    with data_path(dataset).open(encoding="utf-8") as f:
        conversations = json.load(f)
    encode = build_encoder(retriever)
    embeddings = []
    for conversation in tqdm(conversations, desc=f"Encoding with {retriever}"):
        sessions = conversation["sessions"]
        embeddings.append({
            "conversation_id": conversation["conversation_id"],
            "questions": encode([item["question"] for item in conversation["qa"]]),
            "sessions": encode(["\n".join(session) for session in sessions]),
            "turns": encode([turn for session in sessions for turn in session]),
        })
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(embeddings, save_path)
    print(f"Saved embeddings to {save_path}")
    return embeddings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="locomo10")
    parser.add_argument("--retriever", choices=RETRIEVERS, default="contriever")
    args = parser.parse_args()
    emb_rawdata(args.dataset, args.retriever)
