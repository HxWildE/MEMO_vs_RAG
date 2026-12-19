# Human-in-the-Loop Tasks (`HUMAN_TASKS.md`)

Everything you need to run manually, written in dead-simple copy-paste steps. All code, data generators, evaluation scripts, UI, and docs are handled for you.

---

## Day 1 — Local Environment, API Keys & GitHub Push

### 1. Create your `.env` file (don't commit it!)
Copy the template and add your API keys:

```powershell
Copy-Item .env.example .env
notepad .env
```

Fill in:
- `PRIMARY_API_KEY` — your primary Gemini API key (from https://aistudio.google.com/apikey)
- `BACKUP_API_KEY` — a second Gemini key (recommended) OR a Groq/OpenAI key
- If your backup key is from **Groq**, also set:
  ```env
  BACKUP_BASE_URL=https://api.groq.com/openai/v1
  BACKUP_MODEL=llama-3.3-70b-versatile
  ```
- Save and close Notepad. (`.gitignore` already blocks `.env` from ever reaching GitHub.)

### 2. Verify the Day 1 corpus & benchmark locally (optional sanity check)
This runs in under 1 second with zero external packages:

```powershell
python scripts/generate_wiki_and_benchmark.py
```

You should see:
- `38` Markdown docs in `data/raw_docs/`
- `10` updated docs in `data/updated_docs/`
- `50` benchmark questions in `data/eval_benchmark.json` (`15` single_hop, `15` multi_hop, `10` unanswerable, `10` updated_fact)

### 3. Link & push to GitHub (pick Option A or Option B)

Your target remote is: `https://github.com/HxWildE/MEMO_vs_RAG`

**Option A — GitHub CLI (1 command, if creating a brand-new repo):**
```powershell
gh repo create memo-vs-rag --public --source=. --remote=origin --push
```

**Option B — Existing empty repo `MEMO_vs_RAG` on GitHub:**
*(If the repo does not exist yet on github.com, create an empty repo named `MEMO_vs_RAG` — do NOT add a README or `.gitignore`.)*
```powershell
git remote add origin https://github.com/HxWildE/MEMO_vs_RAG.git
git push -u origin main
```

---

## Day 2 — System A: Strong RAG Baseline
Nothing manual required unless you want to run RAG yourself:

```powershell
# 1. Install RAG dependencies (if not already installed)
python -m pip install chromadb rank-bm25 sentence-transformers

# 2. Build both vector + BM25 indexes (baseline + updated freshness snapshot)
python -m rag_pipeline.ingest --collection both

# 3. Ask a question (add --show-chunks to inspect hybrid scores)
python -m rag_pipeline.query_rag "Who is the lead and office of the team owning the project that remediated INC-2025-041?" --top-k 6 --show-chunks
```

## Day 3 — Colab Training & Local Ollama Load *(coming on Day 3)*
- Upload `data/reflections_qa.jsonl` to Google Colab (free T4 GPU).
- Run `memo_pipeline/train_memory_model.ipynb`.
- Download the exported `.gguf` + `Modelfile` and run `ollama create memo-model -f Modelfile`.

## Day 4 — System B: MeMo Query Loop *(coming on Day 4)*
- Confirm Ollama is running locally (`ollama list`) and test `memo_pipeline/query_memo.py`.

## Day 5 — Automated Evaluation *(coming on Day 5)*
- Review benchmark results saved in `evaluation/results/`.

## Day 6 — Comparison Arena UI *(coming on Day 6)*
- Launch Streamlit Arena UI (`streamlit run app/ui.py`) and explore Tab 1 & Tab 2.

## Day 7 — Final Polish & Viva Prep *(coming on Day 7)*
- Read `docs/01` through `docs/04` and push final commit.
