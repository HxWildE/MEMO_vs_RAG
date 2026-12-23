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

## Day 3 — MeMo Training in Google Colab & Loading into Local Ollama *(YOUR BIG MANUAL STEP)*

Everything is already generated for you:
- Training dataset: `data/reflections_qa.jsonl` (~1,200–1,400 synthetic Q&A pairs)
- Colab notebook: `memo_pipeline/train_memory_model.ipynb`

### Step 1 — Train on a free Google Colab T4 GPU (~5–10 min)
1. Go to https://colab.research.google.com and click **File → Upload notebook**.
2. Select `memo_pipeline/train_memory_model.ipynb` from this repo.
3. Click **Runtime → Change runtime type → T4 GPU → Save**.
4. Run all cells top to bottom (**Runtime → Run all**).
5. When Cell 3 asks you to upload a file, select `data/reflections_qa.jsonl` from this repo.
6. Wait for Cell 7 (sanity test) — verify the model remembers HeliosGrid facts and replies `UNKNOWN:` to the cafeteria question.
7. Cell 8 exports the quantized `.gguf` (~1.0 GB) and generates `Modelfile`.
8. Cell 9 downloads both files to your PC.
   - *Tip:* If the browser download stalls on the ~1 GB `.gguf` file, uncomment the 4 Google Drive lines in Cell 9 and download from Google Drive instead.

### Step 2 — Put both exported files into `models/memo/`
Create a local folder (already ignored by Git via `.gitignore`!) and move **both** downloaded files into it:
```powershell
New-Item -ItemType Directory -Force -Path models\memo
# Move your downloaded *.gguf and Modelfile into models\memo\
Get-ChildItem models\memo
```

### Step 3 — Load into local Ollama
Make sure Ollama is installed (https://ollama.com/download) and running, then run:
```powershell
cd models\memo
ollama create memo-model -f Modelfile
ollama list
```

### Step 4 — Quick sanity test
```powershell
ollama run memo-model "What is the PagerDuty escalation key for Team Sentinel?"
```
Expected answer: mentions `PD-SENTINEL`.

*(Back to repo root when done: `cd ..\..`)*

> Reply once `ollama run memo-model` works and I'll build **Day 4 — System B (MeMo 3-Stage Interview Loop)**!

## Day 4 — System B: MeMo 3-Stage Interview Loop
Make sure Ollama is running locally (`ollama list` shows `memo-model`), then try:

```powershell
# Single-hop query with full interview transcript
python -m memo_pipeline.query_memo "What is the PagerDuty escalation key for Team Sentinel?" --show-transcript

# 3-hop query (Grounding -> Entity ID -> Answer Seeking)
python -m memo_pipeline.query_memo "Who is the lead and primary office of the team owning the project that remediated INC-2025-041?" --show-transcript

# Unanswerable query (should abstain via UNKNOWN)
python -m memo_pipeline.query_memo "What is Nadia Okafor's annual base salary?" --show-transcript
```

*(Tip: Prefix with `$env:PRIMARY_MODEL="gemini-3.5-flash-lite";` for snappy ~2–5s Executive turns if `gemini-4-hydrogen` is overloaded.)*

## Day 5 — Automated 50-Question Evaluation Harness
Results are saved to `evaluation/results/summary_metrics.json` and `evaluation/results/detailed_results.json`. To inspect or re-run (resumes cleanly from checkpoint):

```powershell
# Re-run / resume full 50Q benchmark (same model across both systems + Judge)
$env:PRIMARY_MODEL="gemini-3.5-flash-lite"; python -m evaluation.run_eval --top-k 5 --max-stages 3

# Quick dry-run plan
python -m evaluation.run_eval --dry-run
```

## Day 6 — Side-by-Side Comparison Arena UI (Streamlit)
Launch the interactive web UI (two tabs: **Live Arena** + **Benchmark Dashboard**):

```powershell
# Recommended (fast Executive LLM turns in Live Arena):
$env:PRIMARY_MODEL="gemini-3.5-flash-lite"; python -m streamlit run app/ui.py
```

- **Tab 1 (Live Arena):** Ask any question (or click presets like `MH-04`, `MH-05`, `Unanswerable`, `Freshness`), inspect retrieved chunks + RRF/vector/BM25 scores (left) and the live Executive ↔ Memory transcript (right).
- **Tab 2 (Benchmark Dashboard):** Zero API calls! Interactive Plotly charts across all 4 dimensions + filterable Question Explorer for all 50 saved Day 5 results.

## Day 7 — Final Polish, Demo & Viva Prep
All code, evaluation results, UI, `README.md`, and learning guides are complete and pushed!

### Recommended 30-Minute Reading Order (to master every concept)
1. `docs/05_Complete_Pipeline_Deep_Dive.md` — Full zero-to-finish story of what we built & why
2. `docs/06_Paper_Comparison_and_Hardware_Analysis.md` — Paper comparison (`arXiv:2605.15156`) & RTX 2050 specs
3. `docs/07_Fine_Tuning_From_Scratch_Guide.md` — Deep chaptered guide on QLoRA, VRAM math, GGUF & Ollama
4. `docs/01_RAG_vs_MeMo_Explained.md` — Big picture & exact benchmark trade-offs
5. `docs/02_Core_AI_ML_Concepts.md` — Plain-English breakdown of every concept used
6. `docs/03_Metrics_and_Cautions.md` — Why metrics are split + every real bug/caveat we hit
7. `docs/04_Interview_QA_Bank.md` — 24 tough viva/interview questions with crisp answers

### Demo / Verification Checklist
```powershell
# Run all 28 unit tests
python -m unittest discover -s tests -v

# Launch Arena UI (Tab 2 works instantly with 0 API calls!)
$env:PRIMARY_MODEL="gemini-3.5-flash-lite"; python -m streamlit run app/ui.py
```

*(Security reminder: if the API keys in your local `.env` are billed or were shared in chat, rotate them once you finish demoing the project.)*
