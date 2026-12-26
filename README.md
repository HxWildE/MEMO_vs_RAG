# MeMo vs. RAG — Simple, Honest AI Systems Comparison

> Comparing **Hybrid RAG** (`ChromaDB + BM25`) against **MeMo — Memory as a Model** (fine-tuned `Qwen2.5` served locally in Ollama — **NOT** the `mem0` library), using the **exact same Executive LLM** (`gemini-3.5-flash-lite`) on a 38-doc fictional company wiki (**HeliosGrid Systems**).

**Why a fake company?** So neither Gemini nor Qwen2.5 can cheat from pretraining memory.

---

## How Both Work (In 10 Seconds)

```mermaid
flowchart LR
    Q["User Question"] --> RAG["System A: Hybrid RAG<br/>(Open-Book: ChromaDB + BM25)"]
    Q --> MEMO["System B: MeMo<br/>(Closed-Book: Local Ollama Qwen2.5)"]
    RAG -->|"Top-5 chunks + file citations"| EXEC["Same Executive LLM<br/>(gemini-3.5-flash-lite)"]
    MEMO -->|"Plain-text Q&A interview<br/>(Grounding -> Entity ID -> Answer)"| EXEC
    EXEC --> ANS["Final Answer"]
```

---

## Main Results (50-Question Benchmark)

![50-Question Benchmark & No-Retrain Multi-Hop Comparison](docs/assets/scaling_and_comparison.png)

| Metric | **Hybrid RAG** (`top_k=5`) | **MeMo-1.5B** (3 ep) | **MeMo-3B** (5 ep, `100% GPU`) |
| :--- | ---: | ---: | ---: |
| **Overall Accuracy (50 Qs)** | **85.0%** | `33.0%` | **`45.0%`** *(+12.0%)* |
| **Single-Hop (15 Qs)** | **100.0%** | `53.3%` | **`73.3%`** *(+20.0%)* |
| **Multi-Hop (15 Qs)** | **50.0%** | `33.3%` | **`40.0%`** *(+6.7%)* |
| **Unanswerable Abstention (10 Qs)** | **100.0%** | `30.0%` | **`50.0%`** *(+20.0%)* |
| **Freshness Update (10 Qs)** | **100.0%** *(~21s re-ingest)* | `0.0%` | `0.0%` *(stale weights)* |
| **Verifiable File Citations** | **100.0%** | `0.0%` | `0.0%` *(parametric)* |
| **Mean Latency / Tokens** | **4.6s** / **1,283** | `23.1s` / `1,938` | `21.9s` / `1,959` |

*Fairness check:* All runs + Judge used **`gemini-3.5-flash-lite`** across **50/50 questions** (`0` cross-model fallbacks). Raw JSONs: [summary_metrics.json](evaluation/results/summary_metrics.json), [summary_metrics_3b.json](evaluation/results/summary_metrics_3b.json).

---

## Training Gist (How We Built MeMo)

- **Data (`1,312` Q&A flashcards, zero test leakage):** `532` direct · `304` reverse *(fights the Reversal Curse)* · `400` cross-doc multi-hop · `76` `UNKNOWN:` abstentions (`178,523` tokens, ~13 min).
- **Method:** **Unsloth + 4-bit QLoRA** (`r=32`, `alpha=64`, all 7 attention + MLP layers) trained on **free Google Colab T4 (`16 GB` VRAM)**.
- **Key trick:** `train_on_responses_only` — masks question tokens so 100% of training focuses on **factual answers**.
- **Prompt lock:** Exact same `SYSTEM` prompt & Qwen2.5 ChatML `TEMPLATE` shared across training, `Modelfile`, and inference ([constants.py](memo_pipeline/constants.py)).
- **Export & local run:** `Q4_K_M` GGUF (`1.5B`: **`986 MB`**, `3B`: **`1.84 GB`**) loaded into **Ollama** — `MeMo-3B` runs **`100% GPU`** on an **RTX 2050 (`4 GB` VRAM)**.
- **Deep dive:** [07_Fine_Tuning_From_Scratch_Guide.md](docs/07_Fine_Tuning_From_Scratch_Guide.md) (chapter-by-chapter beginner guide).

---

## Where MeMo Actually Beat RAG (and Every Improvement)

| Experiment | What Changed | Result |
| :--- | :--- | :--- |
| **1. Model Scaling (`1.5B → 3B`)** | Doubled weights + `3 → 5` epochs *(same 1,312 Q&As)* | Overall **`+12%`**, Single-Hop **`+20%`**, Abstention **`+20%`**, Multi-Hop **`+6.7%`** — and fixed `MH-04`'s hallucinated middle bridge! |
| **2. Single-Pass Multi-Hop (`MH-04`, `MH-05`)** | 3-stage loop vs. 1-shot `top_k=5` RAG | **MeMo beat RAG on `MH-04` (`1.0` vs `0.0`)** and `MH-05` (`0.5` vs `0.0`). |
| **3. No-Retrain `paraphrase_consensus` 🏆** | Ask local `3B` 3 paraphrases (`temp=0.35`) per hop | **Jumped `40.0% → 63.3%`** on `MH-01..MH-15` — **beating Single-Pass RAG (`50.0%`) by `+13.3%`!** |
| **4. 220-Doc Noise Stress Test** | Added 220 look-alike archived/draft decoys | **MeMo-3B Consensus (`63.3%`) beat Single-Pass RAG (`46.7%`) by `+16.6%`**, stayed within **`3.4%`** of Iterative RAG (`66.7%`), and used **half the tokens** (`2,580` vs `5,347`). |

*(Note: `reverse_verify` actually **hurt** — `40.0% → 33.3%` — because noisy 3B reverse checks caused false contradictions. Full table: [ablation_memo_mh.json](evaluation/results/ablation_memo_mh.json).)*

---

## Noise-Scaling Curve (`0 → 220 → 500` Distractors)

![Noise-Scaling Curve: Multi-Hop Accuracy Under Adversarial Distractors](docs/assets/noise_scaling_curve.png)

| System | `0` Noise *(38 docs)* | `220` Noise *(258 docs)* | `500` Noise *(538 docs / 1,634 chunks)* |
| :--- | ---: | ---: | ---: |
| **Iterative RAG (3-stage)** | **`86.7%`** | `66.7%` *(−20%)* | `73.3%` *(up to `100%` noise in prompt!)* |
| **MeMo-3B Consensus** | `63.3%` | `63.3%` | `63.3%` *(`0%` prompt noise, flat tokens)* |
| **Single-Pass RAG (`top_k=5`)** | `50.0%` | `46.7%` | `53.3%` |

**Simple Takeaway:** On clean, changing company docs, **Iterative Hybrid RAG wins easily** (updates in `~21s`, real file citations, `100%` abstention). **MeMo shines** when you want **zero vector DB, fixed token budgets, and immunity to retrieval noise** — matching the core trade-off in *MeMo: Memory as a Model* (`arXiv:2605.15156`).

---

## Reality Check → Victory: 20 Global Aggregation Questions (Counts / Sums / Rankings)

![Global Aggregation Showdown: MeMo-3B-Global Beats Both RAGs](docs/assets/global_agg_showdown.png)

We tested **20 corpus-wide math/rollup questions** (`GA-01..GA-20`: total headcount `75`, combined budget `$7.01M`, SEV1 counts, min/max duration), then upgraded MeMo with **55 zero-leakage directory/catalog flashcards** (`memo-model-3b-global`, same `1.84 GB` size, **0 pre-computed test answers!** — Gemini does the arithmetic!). Results in [global_agg_v3_results.json](evaluation/results/global_agg_v3_results.json):

| Method | **Acc %** | Full (`1.0`) | Partial (`0.5`) | Wrong (`0.0`) | Mean Latency | **Mean Tokens** |
| :--- | ---: | :---: | :---: | :---: | ---: | ---: |
| `memo_3b_consensus` *(no catalogs)* | `2.5%` | `0` | `1` | `19` | `34.0s` | `2,303` |
| `rag_single_pass` (`top_k=5`) | `12.5%` | `2` | `1` | `17` | **`3.3s`** | **`1,322`** |
| `rag_iterative` (3-stage) | `22.5%` | `3` | `3` | `14` | `15.9s` | `5,384` |
| **`memo-model-3b-global` *(catalog+calc)* 🏆** | **`57.5%`** | **`10`** | **`3`** | **`7`** | `21.0s` | **`1,435`** *(3.75× fewer than Iter RAG!)* |

**Why `memo-model-3b-global` crushed BOTH RAGs (`+45%` over 1-pass, `+35%` over 3-stage Iterative RAG!):** `top_k=5` RAG is mathematically blind to all 38 docs at once. Once MeMo memorized the **canonical entity directories** (with **zero** pre-computed sums) and let the Executive LLM do the counting/summing, accuracy jumped **`2.5% → 57.5%`** (`23×`!) using **`3.75×` fewer tokens** than Iterative RAG!

---

## Quick Start (Copy-Paste)

```powershell
# 1. Install deps & add keys to .env
python -m pip install -r requirements.txt
Copy-Item .env.example .env

# 2. Build RAG indexes (baseline + updated)
python -m rag_pipeline.ingest --collection both

# 3. Try Hybrid RAG (single-pass or 3-stage iterative)
$env:PRIMARY_MODEL="gemini-3.5-flash-lite"
python -m rag_pipeline.query_rag "What is the PagerDuty escalation key for Team Sentinel?" --show-chunks
python -m rag_pipeline.query_rag_iterative "Who leads the team owning the project that remediated INC-2025-041?" --show-trace

# 4. Try MeMo (requires local Ollama `memo-model` / `memo-model-3b`)
python -m memo_pipeline.query_memo "Who leads the team owning the project that remediated INC-2025-041?" --memory-model memo-model-3b --strategy consensus --show-transcript

# 5. Launch interactive side-by-side Arena UI (Streamlit)
python -m streamlit run app/ui.py

# 6. Compare saved runs & run tests
python -m evaluation.compare_models evaluation/results/summary_metrics.json evaluation/results/summary_metrics_3b.json
python -m unittest discover -s tests -v
```

---

## Learning Guides & Repo Map
- [HUMAN_TASKS.md](HUMAN_TASKS.md) — Exact manual setup steps (keys, Colab, Ollama)
- [01_RAG_vs_MeMo_Explained.md](docs/01_RAG_vs_MeMo_Explained.md) — First-principles walkthrough & trade-offs
- [02_Core_AI_ML_Concepts.md](docs/02_Core_AI_ML_Concepts.md) — Embeddings, BM25/RRF, chunking, QLoRA, GGUF, Reversal Curse, LLM-as-a-Judge
- [03_Metrics_and_Cautions.md](docs/03_Metrics_and_Cautions.md) — Split latency, caveats & real bugs we fixed
- [04_Interview_QA_Bank.md](docs/04_Interview_QA_Bank.md) — 24 interview/viva Q&As grounded in real numbers
- [05_Complete_Pipeline_Deep_Dive.md](docs/05_Complete_Pipeline_Deep_Dive.md) — Full scratch-to-finish story (Day 1 → Day 7)
- [06_Paper_Comparison_and_Hardware_Analysis.md](docs/06_Paper_Comparison_and_Hardware_Analysis.md) — `arXiv:2605.15156` comparison & RTX 2050 hardware analysis
- [07_Fine_Tuning_From_Scratch_Guide.md](docs/07_Fine_Tuning_From_Scratch_Guide.md) — Chaptered fine-tuning guide (VRAM math, QLoRA, loss masking, GGUF, Ollama)
