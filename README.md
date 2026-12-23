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

## Key Empirical Findings (50-Question Benchmark)

*Fairness audit:* Both systems + LLM-as-a-Judge ran **`gemini-3.5-flash-lite`** on all **50/50 questions** with **`0` fallbacks**. Saved results live in [summary_metrics.json](evaluation/results/summary_metrics.json) and [detailed_results.json](evaluation/results/detailed_results.json).

| Dimension | Metric | **System A: Hybrid RAG** (`top_k=5`) | **System B: MeMo** (`1.5B q4_k_m`, 3-stage) |
| :--- | :--- | ---: | ---: |
| **1. Accuracy & Reasoning** | Overall Accuracy (50 Qs) | **85.0%** | **33.0%** |
| | Core Answerable (30 Qs) | **75.0%** | **43.3%** |
| | Single-Hop (15 Qs) | **100.0%** | **53.3%** |
| | Multi-Hop (15 Qs) | **50.0%** | **33.3%** |
| | Core Token F1 / Exact Match | `37.06%` / `0.0%` | `37.44%` / `0.0%` |
| **2. Trust & Grounding** | Unanswerable Abstention (10 Qs) | **100.0%** (`0%` hallu.) | **30.0%** (`70%` hallu.) |
| | Faithfulness *(to own evidence)* | **100.0%** | **100.0%** |
| | Verifiable File Provenance | **100.0%** | **0.0%** *(parametric)* |
| **3. Maintenance & Stress** | Freshness Strict Pass (10 Qs) | **100.0%** *(~21s re-ingest)* | **0.0%** *(partial `5.0%`)* |
| | Stale Old-Answer Rate | **0.0%** | **80.0%** |
| **4. Systems Engineering** | Mean Round-Trips / Exec Calls | **1.0** / **1.0** | **1.86** / **2.86** |
| | Mean Total Tokens *(Exec + Mem)* | **1,283** *(1,283 + 0)* | **1,938** *(1,677 + 261)* |
| | Mean Lookup Latency | **57 ms** *(p50 `29 ms`)* | **6,622 ms** *(p50 `6,652 ms`)* |
| | Mean End-to-End Total Latency | **4.6s** *(p50 `4.4s`)* | **23.1s** *(p50 `21.0s`)* |
| | Upfront Build Cost | `0` LLM toks · `~15 MB` | `178,523` toks · T4 QLoRA · `986 MB` |

> [!TIP]
> **3 Standout Takeaways:** (1) Both systems scored **100% faithfulness**, proving MeMo's errors originated inside the 1.5B Memory Model's weights rather than the Executive LLM. (2) Token F1 (`37.06%` vs `37.44%`) hid a +32% accuracy gap because RAG's inline citations penalize lexical precision. (3) MeMo beat single-pass RAG on **2 multi-hop questions (`MH-04`, `MH-05`)**, yet `MH-04`'s transcript exposed **"right answer, wrong reasoning"** (hallucinated `ARCH-MESH-PLAT`).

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
