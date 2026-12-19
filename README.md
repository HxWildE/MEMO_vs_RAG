# MeMo vs. RAG — Empirical AI Systems Comparison

> Comparing **Retrieval-Augmented Generation (RAG)** against **Memory as a Model (MeMo)** using the **exact same Executive LLM** on a controlled, fictional company wiki (**HeliosGrid Systems**).

> [!NOTE]
> **Status:** Day 1 complete (repository scaffold, synthetic 38-doc wiki, 10 updated freshness docs, 50-question benchmark, centralized LLM failover client). Full architecture diagram, CLI reference, and benchmark findings will be finalized on Day 7.

## Quick Start (Day 1)
1. Copy `.env.example` to `.env` and add your API keys (see [HUMAN_TASKS.md](HUMAN_TASKS.md)).
2. Regenerate/verify the synthetic corpus & benchmark:
   ```bash
   python scripts/generate_wiki_and_benchmark.py
   ```
3. Run Day 1 self-checks:
   ```bash
   python -m unittest discover -s tests
   ```

## Repository Layout
- `data/raw_docs/` — 38 interconnected Markdown wiki documents (`teams/`, `projects/`, `architecture/`, `incidents/`, `policies/`)
- `data/updated_docs/` — 10 updated documents for the Day 5 knowledge-freshness test
- `data/eval_benchmark.json` — 50 evaluation questions (`15` single_hop, `15` multi_hop, `10` unanswerable, `10` updated_fact)
- `utils/llm_client.py` — Centralized multi-key & model failover wrapper (used by all pipelines)
- `rag_pipeline/` — System A: Hybrid ChromaDB + BM25 RAG *(Day 2)*
- `memo_pipeline/` — System B: Synthetic reflection generator, Colab QLoRA notebook, Ollama 3-stage interview loop *(Days 3–4)*
- `evaluation/` — Automated 4-dimension evaluation harness & saved results *(Day 5)*
- `app/` — Streamlit side-by-side Comparison Arena UI *(Day 6)*
- `docs/` — Plain-English learning guides & interview Q&A bank *(Days 6–7)*
