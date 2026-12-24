# MeMo vs. RAG — Empirical AI Systems Comparison

> Controlled, apples-to-apples engineering comparison of **Hybrid RAG** (`ChromaDB + BM25 + RRF`) against **MeMo — Memory as a Model** (`Qwen2.5-1.5B-Instruct` 4-bit QLoRA → GGUF → local Ollama, **NOT** the `mem0` library), using the **exact same Executive LLM** (`gemini-3.5-flash-lite`, `0` fallbacks across 50/50 questions) on a novel 38-document fictional company wiki (**HeliosGrid Systems**).

---

## Architecture Comparison

```mermaid
flowchart LR
    Q["User Question"] --> RAG_IDX["System A: Hybrid RAG<br/>ChromaDB Vector + BM25 (RRF)"]
    Q --> MEMO_LOOP["System B: MeMo<br/>3-Stage Interview Loop"]

    subgraph System_A ["System A — Retrieval-Augmented Generation"]
        RAG_IDX -->|"Top-5 chunks + scores"| EXEC_A["Executive LLM<br/>(utils/llm_client.py)"]
        EXEC_A --> ANS_A["Cited Answer<br/>(100% file provenance)"]
    end

    subgraph System_B ["System B — Memory as a Model (No Vector DB)"]
        MEMO_LOOP -->|"1. Grounding -> 2. Entity ID -> 3. Answer Seeking"| OLLAMA["Local Ollama: memo-model<br/>(Qwen2.5-1.5B Q4_K_M GGUF)"]
        OLLAMA -->|"Plain-text replies / UNKNOWN:"| MEMO_LOOP
        MEMO_LOOP --> EXEC_B["Executive LLM<br/>(utils/llm_client.py)"]
        EXEC_B --> ANS_B["Synthesized Answer<br/>(0% file provenance)"]
    end
```

---

## Key Empirical Findings (50-Question Benchmark — 3-Way Scaling Comparison)

*Fairness audit:* All runs + LLM-as-a-Judge used **`gemini-3.5-flash-lite`** across **50/50 questions** (`0` cross-model fallbacks). Saved results: [summary_metrics.json](evaluation/results/summary_metrics.json) (`RAG` + `MeMo-1.5B`) and [summary_metrics_3b.json](evaluation/results/summary_metrics_3b.json) (`MeMo-3B`, running **100% GPU** on RTX 2050 `4 GB` VRAM).

| Metric | **Hybrid RAG** (`top_k=5`) | **MeMo-1.5B** (3 ep, `986 MB`) | **MeMo-3B** (5 ep, `1.84 GB`) |
| :--- | ---: | ---: | ---: |
| **Overall Accuracy (50 Qs)** | **85.0%** | `33.0%` | **`45.0%`** *(+12.0%)* |
| **Single-Hop Accuracy (15 Qs)** | **100.0%** | `53.3%` | **`73.3%`** *(+20.0%)* |
| **Multi-Hop Accuracy (15 Qs)** | **50.0%** | `33.3%` | **`40.0%`** *(+6.7%)* |
| **Core Token F1** | `37.1%` | `37.4%` | `38.0%` |
| **Unanswerable Abstention (10 Qs)** | **100.0%** | `30.0%` | **`50.0%`** *(+20.0%)* |
| **Faithfulness** *(to own evidence)* | **100.0%** | **100.0%** | `99.0%` |
| **Verifiable File Provenance** | **100.0%** | `0.0%` | `0.0%` |
| **Freshness Strict Pass (10 Qs)** | **100.0%** *(~21s re-ingest)* | `0.0%` | `0.0%` *(stale `70%`)* |
| **Mean Round-Trips / Exec Calls** | **1.00** / **1.00** | `1.86` / `2.86` | `1.88` / `2.88` |
| **Mean Total Tokens** | **1,283** | `1,938` | `1,959` |
| **Mean Lookup / Total Latency** | **57 ms** / **4.6s** | `6,622 ms` / `23.1s` | `6,712 ms` / **`21.9s`** |

> [!TIP]
> **Re-run this exact 3-way table anytime:** `python -m evaluation.compare_models evaluation/results/summary_metrics.json evaluation/results/summary_metrics_3b.json`

> [!NOTE]
> **4 Standout Takeaways:** (1) Scaling **`1.5B → 3B`** (zero new data, 5 epochs, `100%` RTX 2050 GPU) drove massive gains on static recall (`+20%` single-hop, `+20%` abstention, `+6.7%` multi-hop) and **fixed `MH-04`'s hallucinated middle bridge** (`Identity Vault & Token Broker → HSM-Alpha in Zurich` in 2 turns instead of inventing `PulseMesh` / `ARCH-MESH-PLAT`). (2) **Freshness (`0%` strict) & provenance (`0%`) stayed flat**, confirming those are *structural* RAG advantages. (3) Token F1 (`37.1%–38.0%`) hid massive accuracy differences because RAG's inline citations penalize precision. (4) Both MeMo sizes achieved `99–100%` faithfulness — proving errors originated in the parametric weights, not the Executive LLM.

### Bonus Experiment — No-Retrain Multi-Hop Ablation (`MeMo-3B` on `MH-01..MH-15`)

Testing 4 inference-time strategies **without retraining** (saved in [ablation_memo_mh.json](evaluation/results/ablation_memo_mh.json), script: [ablation_memo_mh.py](evaluation/ablation_memo_mh.py)):

| Method | **MH Acc %** | Full (`1.0`) | Partial (`0.5`) | Wrong (`0.0`) | Mem Calls | Exec Calls | Mean Latency | Tokens |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `rag_single_pass` (`top_k=5`, ref) | `50.0%` | `6` | `3` | `6` | `0.0` | `1.0` | **`5.1s`** | **`1,378`** |
| `memo_3b_baseline` | `40.0%` | `4` | `4` | `7` | `2.4` | `3.4` | `29.0s` | `2,342` |
| `title_anchor` | `43.3%` | `5` | `3` | `7` | `2.4` | `3.4` | `23.4s` | `2,319` |
| `reverse_verify` | `33.3%` | `4` | `2` | `9` | `5.1` | `3.5` | `28.0s` | `2,868` |
| `combined_4stage` | `33.3%` | `4` | `2` | `9` | `4.8` | `3.9` | `28.2s` | `3,312` |
| **`paraphrase_consensus` 🏆** | **`63.3%`** | **`8`** | `3` | **`4`** | `6.0` | `3.0` | `36.4s` | `2,580` |

**Why `paraphrase_consensus` BEAT single-pass RAG by `+13.3%` (and `MeMo-3B` baseline by `+23.3%`!):** Probing local `memo-model-3b` with **3 paraphrased phrasings (`temp=0.35`)** broke greedy-decoding mode collapse (`Project Borealis` default guesses!) while using *fewer* Executive API calls (`3.0` vs `3.4`). Conversely, `reverse_verify` hurt (`33.3%`) because noisy 3B reverse checks caused false contradictions that talked the Executive out of correct answers!

### Final 6-Way Showdown — Iterative RAG & 220-Doc Adversarial Noise Stress Test (`MH-01..MH-15`)

To test `arXiv:2605.15156`'s exact claims honestly, we (1) gave RAG the **same 3-stage loop** ([query_rag_iterative.py](rag_pipeline/query_rag_iterative.py)) and (2) injected **220 look-alike distractor docs** ([generate_noise_corpus.py](scripts/generate_noise_corpus.py) → 258 total docs / 794 chunks). Results saved in [iterative_and_noise_stress.json](evaluation/results/iterative_and_noise_stress.json):

| Method | **MH Acc %** | Full (`1.0`) | Partial (`0.5`) | Wrong (`0.0`) | Exec Calls | **Context Noise %** | Mean Latency | **Mean Tokens** |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `rag_single_pass_clean` | `50.0%` | `6` | `3` | `6` | `1.00` | `0.0%` | **`5.1s`** | **`1,378`** |
| `rag_single_pass_noisy` *(+220 decoys)* | `46.7%` | `6` | `2` | `7` | `1.00` | `25.3%` | `5.8s` | `1,415` |
| `memo_3b_baseline` *(noise-immune)* | `40.0%` | `4` | `4` | `7` | `3.40` | **`0.0%`** | `29.0s` | `2,342` |
| **`memo_3b_consensus` *(noise-immune)*** | **`63.3%`** | `8` | `3` | `4` | `3.00` | **`0.0%`** | `36.4s` | **`2,580`** |
| **`rag_iterative_clean` *(3-stage)*** | **`86.7%`** | **`13`** | `0` | **`2`** | `3.07` | `0.0%` | `15.7s` | `4,909` |
| `rag_iterative_noisy` *(+220 decoys)* | **`66.7%`** *(−20.0%)* | `10` | `0` | `5` | `3.20` | **`37.1%`** *(up to `100%`!)* | `15.4s` | `5,347` |

**The punchline:** Iterative RAG crushed the clean 38-doc wiki (`86.7%`), **but dropped `-20.0%` at `220` distractors** (`100%` noise on `MH-09`, `85.7%` on `MH-01`) — while `memo_3b_consensus` stayed **noise-immune (`63.3%`)**, beat `rag_single_pass_noisy` by **`+16.6%`**, came within **`3.4%`** of `rag_iterative_noisy`, and used **less than HALF the tokens (`2,580` vs `5,347`)**!

### Noise-Scaling Curve (`0 → 220 → 500` Distractors, `MH-01..MH-15`)

Full results in [noise_scaling_curve.json](evaluation/results/noise_scaling_curve.json) ([run_noise_curve.py](evaluation/run_noise_curve.py)):

| System | `0` Noise (38 docs) | `220` Noise (258 docs) | `500` Noise (538 docs / 1,634 chunks) |
| :--- | ---: | ---: | ---: |
| **MeMo-3B Consensus (flat)** | `63.3%` | `63.3%` | `63.3%` *(`0.0%` prompt noise)* |
| **Single-Pass RAG (`top_k=5`)** | `50.0%` | `46.7%` | `53.3%` *(variance ±1 Q)* |
| **Iterative RAG (3-stage)** | **`86.7%`** | **`66.7%`** | **`73.3%`** *(`100%` noise on `MH-09`, `80%` on `MH-01`)* |

**Why Iterative RAG held `73.3%` even at `500` distractors:** Because our decoy docs carried explicit *archived/draft* labels, `gemini-3.5-flash-lite` filtered many distractors in-context — proving **modern strong Executive LLMs resist *labeled* noise** well, though they still suffer total recall wipeouts on dense collisions (`MH-01, 02, 03, 09` stayed `0.0` at both `220` and `500`!) and burn `2×` tokens. *(Unlabeled stale contradictions would hurt RAG much more severely.)*

---

## Quick Start (From Scratch)

### 1. Environment & API Keys
```powershell
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env with PRIMARY_API_KEY and BACKUP_API_KEY (see HUMAN_TASKS.md)
```

### 2. Regenerate Corpus & 50-Question Benchmark *(optional — already tracked)*
```powershell
python scripts/generate_wiki_and_benchmark.py
```

### 3. System A — Hybrid RAG (Ingest + Query)
```powershell
python -m rag_pipeline.ingest --collection both
python -m rag_pipeline.query_rag "What is the PagerDuty escalation key for Team Sentinel?" --show-chunks
python -m rag_pipeline.query_rag "Who is the current team lead of Team Atlas and what is its headcount?" --collection updated --show-chunks
```

### 4. System B — MeMo (Reflections + Colab QLoRA + Local Ollama Query)
```powershell
# Generate ~1,312 synthetic reflections (zero test leakage, JSONL checkpointed)
$env:PRIMARY_MODEL="gemini-3.5-flash-lite"; python -m memo_pipeline.generate_reflections

# Manual Colab step: run memo_pipeline/train_memory_model.ipynb on free T4 GPU,
# download *.gguf + Modelfile into models/memo/, then load into local Ollama:
cd models\memo; ollama create memo-model -f Modelfile; cd ..\..

# Run 3-stage Executive <-> Memory interview loop
$env:PRIMARY_MODEL="gemini-3.5-flash-lite"; python -m memo_pipeline.query_memo "Who is the lead and primary office of the team owning the project that remediated INC-2025-041?" --show-transcript
```

### 5. Automated Evaluation Harness (50 Qs + Freshness)
```powershell
$env:PRIMARY_MODEL="gemini-3.5-flash-lite"; python -m evaluation.run_eval --top-k 5 --max-stages 3
```

### 6. Interactive Comparison Arena UI (Streamlit)
```powershell
$env:PRIMARY_MODEL="gemini-3.5-flash-lite"; python -m streamlit run app/ui.py
```
*(Use `python -m streamlit` on Windows when `Scripts/` is not on `PATH`.)*

### 7. Run Full Unit Test Suite
```powershell
python -m unittest discover -s tests -v
```

---

## Repository Structure
- `data/raw_docs/` — 38 interconnected Markdown wiki docs (`teams/`, `projects/`, `architecture/`, `incidents/`, `policies/`, 176 internal links)
- `data/updated_docs/` — 10 updated documents for the freshness test
- `data/eval_benchmark.json` — 50 tagged questions (`15` single_hop, `15` multi_hop, `10` unanswerable, `10` updated_fact)
- `data/reflections_stats.json` — Build stats for the 1,312-pair MeMo training corpus
- `utils/llm_client.py` — Centralized multi-key & model failover wrapper (used by all pipelines)
- `rag_pipeline/` — System A: `text_utils.py`, `ingest.py`, `query_rag.py`
- `memo_pipeline/` — System B: `constants.py`, `generate_reflections.py`, `train_memory_model.ipynb`, `query_memo.py`
- `evaluation/` — `metrics.py`, `run_eval.py`, and tracked `results/summary_metrics.json` + `results/detailed_results.json`
- `app/` — Streamlit Arena & Dashboard UI (`ui.py`, `data_helpers.py`)
- `tests/` — 28 unit tests spanning Days 1–6
- `docs/` — Plain-English learning guides & interview bank (below)

---

## Learning Docs & Interview Prep
1. [HUMAN_TASKS.md](HUMAN_TASKS.md) — Exact manual commands & Colab/Ollama steps by day
2. [01_RAG_vs_MeMo_Explained.md](docs/01_RAG_vs_MeMo_Explained.md) — First-principles walkthrough & trade-offs
3. [02_Core_AI_ML_Concepts.md](docs/02_Core_AI_ML_Concepts.md) — Embeddings, BM25/RRF, chunking, QLoRA, GGUF, Reversal Curse, Multi-Hop, LLM-as-a-Judge
4. [03_Metrics_and_Cautions.md](docs/03_Metrics_and_Cautions.md) — Split latency, caveats, fairness audit & real failure modes hit
5. [04_Interview_QA_Bank.md](docs/04_Interview_QA_Bank.md) — 24 viva/interview questions grounded in actual code & metrics
6. [05_Complete_Pipeline_Deep_Dive.md](docs/05_Complete_Pipeline_Deep_Dive.md) — Full scratch-to-finish walkthrough (Day 1 → Day 7) in plain English
7. [06_Paper_Comparison_and_Hardware_Analysis.md](docs/06_Paper_Comparison_and_Hardware_Analysis.md) — Real `arXiv:2605.15156` paper comparison & RTX 2050 hardware analysis
8. [07_Fine_Tuning_From_Scratch_Guide.md](docs/07_Fine_Tuning_From_Scratch_Guide.md) — Chaptered beginner-to-interview guide on QLoRA, VRAM math, loss masking, GGUF & Ollama
