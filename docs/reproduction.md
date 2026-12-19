# Reproducing Nano-Memory

[Project overview](../README.md) · [Paper](https://arxiv.org/pdf/2604.11628) · [Data](#prepare-a-dataset) · [Retrieval](#run-retrieval) · [Generation](#generate-answers) · [Evaluation](#evaluate-answers)

Run all commands from the repository root after the [quick start installation](../README.md#quick-start). The retrieval experiments run locally. Generation sends questions and retrieved conversations to your chosen model endpoint. Judging sends questions, reference answers and predictions. Both stages may incur API charges.

## Prepare a dataset

LoCoMo is ready to use. For another benchmark, place the indicated file in `data/unprocess/` and run [dataprocess.py](../data/dataprocess.py) for that dataset only.

| Benchmark | `--dataset` | Input file | Questions |
| :--- | :--- | :--- | ---: |
| [LoCoMo](https://github.com/snap-research/locomo/blob/main/data/locomo10.json) | `locomo10` | `locomo10.json` (included) | 1,986 |
| [Long-MT-Bench+](https://huggingface.co/datasets/panzs19/Long-MT-Bench-Plus/tree/main/data) | `LongMTBench+` | `test-00000-of-00001.parquet` | 288 |
| [LongMemEval-S](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/main) | `longmemeval_s` | `longmemeval_s_cleaned.json` | 500 |
| [LongMemEval-M](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/main) | `longmemeval_m` | `longmemeval_m_cleaned.json` | 500 |

```bash
# Optional. Rebuild the included LoCoMo file from the raw conversations.
python data/dataprocess.py --dataset locomo10

# Long-MT-Bench+ needs a Parquet reader.
python -m pip install pyarrow
python data/dataprocess.py --dataset LongMTBench+

# Choose the split you downloaded.
python data/dataprocess.py --dataset longmemeval_s
python data/dataprocess.py --dataset longmemeval_m
```

The output is `data/process_data/<dataset>.json`. Each conversation has ordered sessions, session IDs, dates and question–answer pairs. For LoCoMo and LongMemEval, adjacent messages are paired into turns. Long-MT-Bench+ supplies its own turns and has no gold session IDs, so its retrieval log contains rankings only.

The [LongMemEval authors](https://github.com/xiaowu0162/LongMemEval) also released earlier files named `longmemeval_s.json` and `longmemeval_m.json`. The script accepts either naming scheme and prefers the original name when both exist. Record the release you used when comparing results. The M split is much larger and the scripts load the processed data into memory.

## Run retrieval

```bash
python retrieval.py --dataset locomo10 --retriever contriever --method argmax
```

[retrieval.py](../retrieval.py) calls [emb.py](../emb.py) on the first run. It caches embeddings in `logs/process_embs/` and writes one ranked list per question to `logs/retrieval_logs/locomo10-contriever-argmax.jsonl`. It rebuilds the cache when the input file is newer. Run `python emb.py --dataset locomo10 --retriever contriever` to force a refresh.

**TIR uses `--method argmax --topk_turns 1`.** This selects one turn to score each session. The later `gen.py --topk 3` selects three complete sessions for pruning.

| Retrieval setting | How a session is scored |
| :--- | :--- |
| `--method argmax` | Highest question–turn dot product |
| `--method session_level` | Dot product with an embedding of the concatenated session |
| `--method turn_level` | Dot product with the mean of the turn embeddings |
| `--method argmax --topk_turns 2` | Sum of the two best turn scores. Use `--method argmax_top2` in `gen.py` to read this log. |

### Check your scores

The script prints `recall_all@k` and `ndcg_any@k` as percentages for *k* = 3, 5 and 10. These are the paper's [LoCoMo reference scores](https://arxiv.org/pdf/2604.11628#page=20) for TIR.

| `--retriever` | Encoder | Recall@3 | NDCG@3 | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `contriever` | [Contriever](https://huggingface.co/facebook/contriever) | 69.39 | 71.19 | 76.33 | 74.58 | 86.46 | 77.99 |
| `minilm` | [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 57.45 | 59.16 | 67.17 | 63.67 | 80.61 | 68.19 |
| `mpnet` | [MPNet](https://huggingface.co/sentence-transformers/multi-qa-mpnet-base-cos-v1) | 62.74 | 64.31 | 70.80 | 68.31 | 82.48 | 72.21 |

To match the released evaluation, the LongMemEval retrieval averages exclude conversation IDs containing `_abs`. LoCoMo uses all five question categories, including adversarial questions. The [retrieval metrics](../evaluation/retrieval/eval_utils.py) also record `recall_any@k` in each labeled row.

## Generate answers

Use an OpenAI-compatible Chat Completions endpoint. Set `OPENAI_API_KEY` in your environment or secret manager. The default base URL is `https://api.openai.com/v1`. To use another provider, set `OPENAI_BASE_URL` to its API root without `/chat/completions`.

Start with one question. The example uses the paper's generator, temperature 0 and at most 4,000 output tokens per call. If the named model is unavailable, substitute a supported model ID and record it with your results.

```bash
python gen.py --dataset locomo10 --retriever contriever --method argmax \
  --model_name_or_path gpt-4o-mini-2024-07-18 --topk 3 --limit 1
```

[gen.py](../gen.py) sends two requests per question, first to extract evidence and then to answer. The one-question run writes to a separate file ending in `-limit_1.jsonl`. It computes token F1 and best-subspan exact match locally.

<details>
<summary>Full LoCoMo run with BLEU, ROUGE and BERTScore</summary>

Removing `--limit` processes all 1,986 questions, or **3,972 model calls** before retries. The optional metrics use Hugging Face Evaluate and download metric files and BERTScore weights on first use.

```bash
python -m pip install -r requirements-eval.txt
python gen.py --dataset locomo10 --retriever contriever --method argmax \
  --model_name_or_path gpt-4o-mini-2024-07-18 --topk 3 --metrics all
```

The script saves answers before computing metrics. You can reuse an existing log for the per-type evaluation below without generating answers again.

</details>

## Evaluate answers

For the single-question run, set the path once. Remove `-limit_1` from the filename to evaluate the full log. Use the actual filename printed by `gen.py` if you changed the model or dataset.

```bash
answers=logs/generation_logs/locomo10-contriever-argmax-gpt-4o-mini-2024-07-18-topk_3-limit_1.jsonl

# Local F1 and exact match by question type.
python eval_query_type.py --eval_file "$answers"

# Optional. One extra API request per answer.
python 4o_J.py --eval_file "$answers" --model_name_or_path gpt-4o
```

[4o_J.py](../4o_J.py) compares each answer with its reference and prints overall judge accuracy. It reuses the judge log if it is at least as recent as the answer file. To include judge accuracy in each question group, pass the printed judge path to [eval_query_type.py](../eval_query_type.py). Add `--metrics all` for the optional similarity metrics.

| Output | Contents |
| :--- | :--- |
| `logs/process_embs/*.pt` | Cached question, session and turn embeddings |
| `logs/retrieval_logs/*.jsonl` | Ranked session IDs, timestamps and available retrieval metrics |
| `logs/generation_logs/*.jsonl` | Predictions and reference answers |
| `logs/generation_logs/metrics/*.jsonl` | Aggregate scores. F1 and exact match use 0–100. Similarity metrics use their native scale. |
| `logs/llm_judge_single/*.jsonl` | Per-answer judge decisions |

The per-type report displays scores on a 0–100 scale. The current answer parser removes complete chat markers so it preserves words such as “Paris”. Earlier versions used character-based stripping, which could change the first or last letters of an answer. Keep this difference in mind when comparing old generation logs.

## Local checks

```bash
python -m unittest discover -s tests -v
```

The tests use the included data, small in-memory embeddings and simulated model responses. They require no model download or API key.
