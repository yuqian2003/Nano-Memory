<h1 align="center">Nano-Memory</h1>

<p align="center">
  <strong>Back to Basics: Let Conversational Agents Remember with Just Retrieval and Generation</strong><br>
  <a href="https://openreview.net/forum?id=BFHdlmY3nL"><strong>COLM 2026</strong></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2604.11628">arXiv</a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/pdf/2604.11628">Paper (PDF)</a>
</p>

<p align="center">
  <a href="https://github.com/yuqian2003">Yuqian Wu</a><sup>*</sup>, Wei Chen<sup>*†</sup>, Zhengjun Huang, Junle Chen, Qingxiang Liu, Kai Wang, Xiaofang Zhou, Yuxuan Liang<sup>†</sup><br>
  <sub>* Equal contribution &nbsp; · &nbsp; † Corresponding authors</sub>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="docs/reproduction.md">Reproduce the paper</a> ·
  <a href="#citation">Citation</a>
</p>

**Nano-Memory** answers questions about past conversations. It ranks each session by its single most relevant turn, then asks a language model to extract the evidence it needs before answering. It works directly with dialogue history, with no task-specific training or running summaries.

On **LoCoMo**, changing how Contriever scores sessions raises Recall@3 from **49.95 to 69.39**. With the same three retrieved sessions, pruning the dialogue raises answer F1 from **19.62 to 22.66**. [See the comparisons below](#results).

[![Figure 1. Implicit memory stores information in model parameters. Explicit memory can use a vector index, text, graphs or a hierarchy. Nano-Memory focuses on retrieval and generation.](assets/figure-1-memory.png)](https://arxiv.org/pdf/2604.11628#page=2)
*Figure 1. Where does an agent store its memories? Nano-Memory uses the vector index on the right and focuses on what happens when a question arrives.*

## Quick start

Try retrieval on the **1,986 questions** in the included [LoCoMo data](data/process_data/locomo10.json). You need Python 3.10–3.12 and an internet connection for the first model download. A CPU is enough. No API key is needed.

```bash
git clone https://github.com/yuqian2003/Nano-Memory.git
cd Nano-Memory
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Score each session by its best matching turn.
python retrieval.py --dataset locomo10 --retriever contriever --method argmax

# Reuse the cached embeddings to compare against whole-session retrieval.
python retrieval.py --dataset locomo10 --retriever contriever --method session_level
python examples/compare_retrieval.py
```

The [example](examples/compare_retrieval.py) reads both rankings from `logs/retrieval_logs/` and prints a question from the benchmark.

```text
What are Melanie's pets' names?
Reference answer: Oliver, Luna, Bailey
Evidence sessions: session_13, session_7
session_level: session_13, session_1, session_17
argmax: session_13, session_7, session_6
```

Melanie mentions **Luna and Oliver** in July and **Bailey** in August. Whole-session retrieval misses July. Scoring individual turns brings both conversations into the top three. The answer shown above comes from the dataset. To have a model answer a question, follow the [single-question generation example](docs/reproduction.md#generate-answers).

## How it works

### 1. Find the right sessions

**Turn Isolation Retrieval (TIR)** embeds the question and each turn separately. A session gets the highest dot product between the question and any of its turns. One brief mention can therefore bring back a long conversation, along with the context around that mention.

[![Figure 2. As a session grows, its average representation drifts away from the decisive turn. TIR continues to match the turn directly.](assets/figure-2-retrieval.png)](https://arxiv.org/pdf/2604.11628#page=4)
*Figure 2. The orange points mark turns that contain evidence. The chart on the right compares retrieval across session lengths.*

### 2. Keep the evidence and answer

**Query-Driven Pruning (QDP)** combines the top three sessions with their dates. The first model call extracts passages relevant to the question, preserving their wording. The second call answers from those passages. Both prompts are in [gen.py](gen.py).

<details>
<summary>Why prune a session that was retrieved correctly?</summary>

Even a relevant session can contain many unrelated turns. In the LoCoMo analysis, 1,649 of 1,986 questions have evidence in just one session. Passing all three sessions to the generator adds unrelated dialogue.

[![Figure 3. Most questions have evidence in a single session. F1 increases from 19.62 with all three sessions to 22.66 after pruning.](assets/figure-3-pruning.png)](https://arxiv.org/pdf/2604.11628#page=5)
*Figure 3. The middle panel compares the same retrieval results under different ways of selecting evidence for generation.*

</details>

## Results

### Session retrieval on LoCoMo

[Table 1](https://arxiv.org/pdf/2604.11628#page=6) reports the share of questions for which the top *k* sessions contain **all** annotated evidence sessions (Recall@*k*) and the quality of their ordering (NDCG@*k*). Both are on a 0–100 scale.

| Method | Recall@3 | NDCG@3 | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Contriever | 49.95 | 52.15 | 58.31 | 56.29 | 71.80 | 60.91 |
| HippoRAG 2 | 56.60 | 58.37 | 65.06 | 62.50 | 78.05 | 66.79 |
| MemGAS | 56.85 | 59.22 | 67.98 | 64.25 | 81.22 | 68.71 |
| **Nano-Memory** | **69.39** | **71.19** | **76.33** | **74.58** | **86.46** | **77.99** |

### Question answering across four benchmarks

These are the Nano-Memory results from [Table 2](https://arxiv.org/pdf/2604.11628#page=7), using Contriever and `gpt-4o-mini-2024-07-18`. **4o-J** is GPT-4o judge accuracy (%). **Tokens** is the average token count for the generation phase.

| Benchmark | 4o-J | F1 | BLEU-4 | ROUGE-L | BERTScore | Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoCoMo | 48.84 | 22.66 | 5.33 | 21.68 | 85.94 | 1,403 |
| Long-MT-Bench+ | 64.15 | 42.40 | 16.83 | 35.57 | 89.34 | 6,174 |
| LongMemEval-S | 57.20 | 21.06 | 4.89 | 20.16 | 85.54 | 4,302 |
| LongMemEval-M | 46.60 | 18.09 | 3.96 | 17.40 | 85.10 | 4,261 |

[Table 4](https://arxiv.org/pdf/2604.11628#page=8) isolates the effect of pruning on LoCoMo. With TIR alone, the generator uses 2,685 tokens on average and scores 19.62 F1. Adding QDP brings those numbers to **1,403 tokens** and **22.66 F1**.

## Reproduce the paper

| Task | Start here |
| :--- | :--- |
| Prepare LoCoMo, Long-MT-Bench+ or LongMemEval | [Data files and preprocessing](docs/reproduction.md#prepare-a-dataset) |
| Compare Contriever, MiniLM and MPNet | [Retrieval settings and expected scores](docs/reproduction.md#run-retrieval) |
| Run QDP on one question or a full benchmark | [Generation and API settings](docs/reproduction.md#generate-answers) |
| Compute F1, similarity scores and judge accuracy | [Evaluation and output files](docs/reproduction.md#evaluate-answers) |

## Citation

```bibtex
@inproceedings{wu2026nanomemory,
  title     = {Back to Basics: Let Conversational Agents Remember with Just Retrieval and Generation},
  author    = {Wu, Yuqian and Chen, Wei and Huang, Zhengjun and Chen, Junle and
               Liu, Qingxiang and Wang, Kai and Zhou, Xiaofang and Liang, Yuxuan},
  booktitle = {The Third Conference on Language Modeling},
  year      = {2026},
  url       = {https://openreview.net/forum?id=BFHdlmY3nL}
}
```
