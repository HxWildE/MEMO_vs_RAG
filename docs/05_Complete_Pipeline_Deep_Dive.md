# 05 — Complete Pipeline Deep Dive (From Zero to Finish)

> **What is this doc?** The full story of everything we built from an empty folder to a working, benchmarked AI systems comparison — **in plain English**, explaining **what** each file does, **why** we made every decision, **what actually broke**, and **what the numbers really mean**.

---

## Part 0 — What Did We Actually Build? (30-Second Big Picture)

We ran a controlled scientific experiment comparing **two ways to give an AI company knowledge**:

- **System A — Hybrid RAG (Open-Book):** Store company docs in a search index (`ChromaDB + BM25`). On every question, search for the top 5 relevant paragraphs and hand them to **Gemini** (`gemini-3.5-flash-lite`) to read and answer with citations.
- **System B — MeMo / Memory as a Model (Closed-Book):** Train a tiny local model (**`Qwen2.5-1.5B-Instruct`**, compressed to **`986 MB` GGUF**) to **memorize** the company wiki inside its neural network weights, run it locally in **Ollama**, and have the **exact same Gemini** interview it in plain text (no database, no file search!).

*(Reminder: This is **NOT** the `mem0` Python library!)*

### Complete End-to-End Pipeline Diagram

```mermaid
flowchart TD
    subgraph BUILD ["BUILD PHASE (One-Time Setup)"]
        D1["Day 1: generate_wiki_and_benchmark.py<br/>38 raw docs + 10 updated docs + 50 Q benchmark"]
        D2["Day 2: rag_pipeline/ingest.py<br/>134 chunks -> ChromaDB vectors + BM25 JSON"]
        D3A["Day 3a: memo_pipeline/generate_reflections.py<br/>38 docs + 50 links -> 1,312 Q&A flashcards"]
        D3B["Day 3b: train_memory_model.ipynb (Colab T4)<br/>Unsloth 4-bit QLoRA -> 986 MB Q4_K_M GGUF + Modelfile"]
        D3C["Local Ollama:<br/>ollama create memo-model -f Modelfile"]
        D1 --> D2
        D1 --> D3A --> D3B --> D3C
    end

    subgraph QUERY ["QUERY PHASE (Same Executive LLM: gemini-3.5-flash-lite)"]
        Q["Question"]
        RAG["System A: query_rag.py<br/>Chroma + BM25 -> RRF top-5 -> 1 Exec LLM call"]
        MEMO["System B: query_memo.py<br/>3-Stage Interview Loop <-> Local memo-model"]
        Q --> RAG
        Q --> MEMO
    end

    subgraph EVAL ["EVAL & UI PHASE"]
        D5["Day 5: evaluation/run_eval.py + metrics.py<br/>All 50 Qs on both systems + 3 LLM judges + EM/F1"]
        D6["Day 6: app/ui.py (Streamlit)<br/>Tab 1 Live Arena + Tab 2 Plotly Dashboard"]
        RAG --> D5
        MEMO --> D5
        D5 --> D6
    end

    D2 -.-> RAG
    D3C -.-> MEMO
```

---

## Part 1 — Day 1: Empty Folder, Fake Company & Guardrails

### 1.1 Why invent a fake company (`HeliosGrid Systems`)?
If we used Wikipedia or public docs (like LangChain or Kubernetes), **Gemini and Qwen2.5 already memorized those during pretraining**. They'd answer correctly even if our RAG or fine-tuning were broken!

By inventing **HeliosGrid Systems** (fake teams, fake engineers like *Priya Ramanathan* & *Mateo Delgado*, fake incidents like `INC-2025-041`, fake codenames like `VEG-4` & `VaultToken-v4`), **zero pretraining cheating is possible**. Every correct answer must truly come from our corpus.

### 1.2 What `scripts/generate_wiki_and_benchmark.py` generated
Pure Python stdlib (deterministic, re-runnable, zero external deps):
- **`data/raw_docs/` — 38 interconnected Markdown files** (~5,464 words, **176** internal cross-doc links, **0 broken**):
  - `teams/` (6 docs): Atlas, Sentinel, Meridian, Solstice, Aurora, Quasar — each with lead, office, headcount, Slack, PagerDuty key (`PD-ATLAS`, `PD-SENTINEL`, etc.).
  - `projects/` (9 docs): Hyperion, Borealis, Cobalt, Vega, Lumen, Kestrel, Prism, Nimbus, Orion — budgets, codenames, KPIs, GA dates, owning teams, linked incidents.
  - `architecture/` (8 docs): Gateway Proxy (`HG-EdgeProxy v4.2`), Event Bus (`PulseMesh v2.7`), Storage Tiering (`BLAKE3-256`), Identity Vault (`VaultToken-v4`), Scheduler Engine, Cache Fabric (`VeloxCache`), Model Router (`QRouter v1.9`), Observability (`BeaconOps`).
  - `incidents/` (8 docs): Real-feeling postmortems (`INC-2025-014` through `INC-2026-031`) linking root causes to architecture docs and remediations to projects.
  - `policies/` (7 docs): Severity SLAs (`POL-INC-01`), Data Retention (`POL-DAT-02`), Change Management (`POL-CHG-03`), Access Control (`POL-SEC-04`), On-Call (`POL-ONC-05`), Vendor Security (`POL-VND-06`), Postmortems (`POL-PMR-07`).
- **`data/updated_docs/` — 10 modified docs** for the **freshness test** (e.g., Team Atlas lead changed `Nadia Okafor → Devon Mercer`, headcount `14 → 17`; Team Quasar moved `Tokyo → Singapore`; `VaultToken-v4` cert TTL `12h → 6h`; Project Vega `Beta → GA`; `POL-INC-01` SEV1 ack `5 min → 3 min`; on-call stipend `$650 → $800`).
- **`data/eval_benchmark.json` — 50 carefully balanced test questions:**
  - `single_hop` (**15**): Answerable from 1 doc (exact recall check).
  - `multi_hop` (**15**): Require jumping across **2–3 linked docs** (e.g., `INC-2025-041 → Project Vega → Team Solstice → Mateo Delgado / Madrid`).
  - `unanswerable` (**10**): Plausible traps NOT in the wiki (salaries, Dublin Wi-Fi password, CFO name, Q4 revenue, Zurich street address) — measures **hallucination vs. abstention**.
  - `updated_fact` (**10**): Each stores BOTH `old_answer` (pre-update) and `updated_answer` (post-update) — measures **freshness vs. staleness**.

### 1.3 Why we built `utils/llm_client.py` (Single Door to APIs)
**Rule:** *No script is allowed to call Gemini/OpenAI SDKs directly.* Everything goes through `UnifiedLLMClient`:
- Reads `PRIMARY_API_KEY` + `PRIMARY_MODEL` and `BACKUP_API_KEY` + `BACKUP_MODEL` from `.env` (gitignored!).
- Retries transient errors (`500`, `502`, timeout) with exponential backoff (max 2 retries).
- **Fails over immediately** on `429` (rate limit), `503` (overloaded), `504` (timeout), or quota exhaustion to the backup key/model without crashing a 40-minute batch job.
- **Disables hidden SDK retries** (`HttpRetryOptions(attempts=1)`) — we discovered on Day 2 that `google-genai` silently retries hung calls for 2+ minutes before raising!
- **Clamps minimum timeout to `10s`** — we hit `400 INVALID_ARGUMENT: Minimum allowed deadline is 10s` when testing `8s`.
- **Fairness Logging:** Every response returns `model_used`, `key_slot`, `provider_used`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `latency_ms`, `fell_back`, and `fallback_reason`.

---

## Part 2 — Day 2: System A (Strong Hybrid RAG Baseline)

We didn't build a weak "toy RAG" — we built a genuinely strong one so MeMo faced a fair fight.

### 2.1 Step 1 — Smart Chunking (`rag_pipeline/text_utils.py`)
1. `parse_frontmatter()` extracts YAML metadata (`id`, `title`, `category`, `owner_team`, `last_updated`, `status`).
2. `chunk_markdown_document()` splits on **`##` headings** first (so tables and bullet lists don't get chopped in half!), only falling back to paragraph slicing if a section exceeds `900` characters (`150` char overlap).
3. **Contextual Header Injection:** Prepends a compact badge to every chunk:
   ```text
   [Doc: Team Solstice — Edge Compute & Routing | ID: TEAM-SOLSTICE | Path: teams/team_solstice.md | Category: teams | Section: Quick Facts | Updated: 2026-06-14]
   ```
   *Why?* Without this header, a chunk saying *"Primary Office: Madrid"* has no clue which team it describes!
4. Output: **38 docs → 134 chunks**.

### 2.2 Step 2 — Dual Indexing (`rag_pipeline/ingest.py`)
We build **two indexes** in parallel for both `baseline` (`raw_docs/`) and `updated` (`raw_docs/` overlaid with `updated_docs/`):
- **Dense Vector Index (`ChromaDB`):** Uses `all-MiniLM-L6-v2` embeddings with cosine similarity. Great at *meaning & synonyms*.
- **Sparse Keyword Index (`BM25Okapi` saved as JSON):** Our custom `tokenize_for_bm25()` turns `INC-2025-041` into `['inc-2025-041', 'inc', '2025', '041']`, making exact ID lookups razor-sharp! Saving JSON (instead of `pickle`) is safer, human-readable, and rebuilds BM25 in `< 2 ms`.
- **Upfront Build Cost:** `0` LLM tokens, `~15 MB` index, `~21 seconds` to build `updated`!

### 2.3 Step 3 — Hybrid Retrieval + Synthesis (`rag_pipeline/query_rag.py`)
At query time:
1. Pull top `max(top_k * 3, 15)` candidates from **ChromaDB** AND from **BM25**.
2. Merge both rankings using **Reciprocal Rank Fusion (RRF, `k=60`)**:
   $$\text{RRF}(c) = \frac{1}{60 + \text{rank}_{\text{vector}}(c)} + \frac{1}{60 + \text{rank}_{\text{bm25}}(c)}$$
   *(Why RRF? Because cosine similarity `0.0–1.0` and BM25 scores `0–20+` are on different scales — fusing **ranks** avoids arbitrary scaling hacks!)*
3. Keep the top `5` chunks (`top_k=5`) — median lookup time: **`29 ms`!**
4. Send **1 single call** to Gemini with a strict prompt: *answer ONLY from these chunks, cite `[DOC-ID | path]`, and start with `I cannot answer this based on the provided documents.` if missing.*

### 2.4 What happened on our very first Day 2 test?
- `single_hop` (`PD-SENTINEL`): **Exact match**, `140 ms` lookup!
- `unanswerable` (Nadia's salary): **Clean abstention**, `0` hallucination!
- `updated_fact` (Team Atlas on `updated` index): **Instant freshness (`Devon Mercer, 17 engineers`)** in `21s` re-ingest with zero retraining!
- `multi_hop` (`INC-2025-041`): **Honest abstention** — found `INC-2025-041` and `Project Vega` mention, missed `TEAM-SOLSTICE` `Quick Facts` in top-6! (Classic single-pass RAG bridge limit!)
- **Bonus real catch:** `PRIMARY_MODEL=gemini-4-hydrogen` threw `503`/`504` high-demand errors, and our `UnifiedLLMClient` **automatically failed over** to `gemini-3.5-flash-lite`!

---

## Part 3 — Day 3: Building System B's Brain (MeMo)

### 3.1 Locking One Exact Prompt (`memo_pipeline/constants.py`)
The #1 silent killer of fine-tuned local models is **prompt/template drift** (training with one format, running Ollama with another). So we put `MEMORY_MODEL_SYSTEM_PROMPT` and the Qwen2.5 ChatML `TEMPLATE` in one file and reused them verbatim across:
1. Reflection data generation
2. Colab fine-tuning notebook
3. Exported Ollama `Modelfile`
4. Day 4 runtime `query_memo.py`

### 3.2 Generating 1,312 Flashcards (`memo_pipeline/generate_reflections.py`)
We did **NOT** touch `data/eval_benchmark.json` or `data/updated_docs/` (zero leakage — unit-tested!).
Using `gemini-3.5-flash-lite` with JSONL checkpointing (`data/reflections_checkpoint.jsonl`):
- **Pass 1 (38 single docs × 24 Q&As = 912):**
  - `14` **direct** facts per doc (`532` total)
  - `8` **reverse** facts per doc (`304` total) — fights the **Reversal Curse** (`A → B` doesn't teach `B → A`!)
  - `2` **abstention** guards per doc (`76` total) — teaches `UNKNOWN: I do not have that information in my memory.`
- **Pass 2 (50 cross-category linked doc pairs × 8 Q&As = 400):**
  - `200` forward `multi_hop` (`Doc A → Doc B`)
  - `200` flipped `reverse_multi_hop` (`Doc B → Doc A`)
- **Total:** **1,312 unique Q&A pairs** (`0` duplicates, `0` failures, `0` exact benchmark overlap!)
- **Upfront Build Cost:** `88` API calls · **`178,523` tokens** · `786s` (~13 min).

### 3.3 Fine-Tuning on Free Google Colab T4 (`memo_pipeline/train_memory_model.ipynb`)
What each cell did:
1. Installed **Unsloth** (fast memory-efficient LoRA engine).
2. Loaded **`unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit`** (fits easily on a free T4 GPU's 16 GB VRAM).
3. Attached **QLoRA adapters** (`r=32, alpha=64`, all 7 attention + MLP linear layers).
4. Formatted all 1,312 rows with **`qwen-2.5` ChatML** (`<|im_start|>system ... <|im_end|>`) and split **`95%` train / `5%` val**.
5. Trained **3 epochs** (`lr=2e-4`, cosine schedule, effective batch size `16`) using **`train_on_responses_only`** — masking loss on questions so 100% of learning focuses on **facts inside answers**.
6. Ran an inline sanity check (direct, reverse, multi-hop, cafeteria abstention).
7. Exported to quantized **`Q4_K_M` GGUF (`986 MB`)** + generated the exact Ollama **`Modelfile`**.
   - *Real bug we hit & fixed:* Newer Unsloth saves into `memo_gguf_export_gguf/` (or `/content/`), throwing `No .gguf file found`! Patched Cell 8 to search recursively and move it cleanly.

### 3.4 Loading into Local Ollama
Moved both `Modelfile` and `Qwen2.5-1.5B-Instruct.Q4_K_M.gguf` into `models\memo\` (gitignored!), then ran:
```powershell
cd models\memo
ollama create memo-model -f Modelfile
```
Result: **`memo-model:latest` (`71bfc6955c0c`, `986 MB`)** running locally!

**First 1-shot smoke test (before even adding Day 4's interview loop!):**
- **DIRECT** (`PD-SENTINEL`): Exact! *(32s cold load)*
- **REVERSE** (*Who does Priya Ramanathan lead?*): **`Team Meridian, Bengaluru`!** *(Reversal Curse defeated! Warm: `2.0s`)*
- **UNANSWERABLE** (Nadia's salary): **`UNKNOWN: I do not have that information in my memory.`** *(`0.36s`!)*
- **MULTI-HOP 1-shot** (`INC-2025-041`): Confused `041` with `014` → said *Project Borealis / Team Sentinel*! *(Proved why 1-shot fails multi-hop on a 1.5B model!)*

---

## Part 4 — Day 4: System B's Query Loop (`memo_pipeline/query_memo.py`)

Since `memo-model` can't do 3 hops in one forward pass, we gave Gemini a **structured 3-stage plain-text interview protocol**:

1. **Stage 1 — Grounding** (*forced* `action="ask"` so Gemini can NEVER answer from its own pretraining without consulting `memo-model`!).
2. **Stage 2 — Entity ID** (Gemini reads Stage 1's reply and asks ONE atomic single-hop bridge question — OR stops early if `UNKNOWN:` confirms missing info).
3. **Stage 3 — Answer Seeking** (final atomic lookup for missing attribute like lead, office, SLA, budget).
4. **Final Synthesis** (1 call synthesizing strictly from the plain-text interview transcript).

Every exchange calls `OllamaMemoryClient.ask()` hitting **`http://localhost:11434/api/chat`** with the exact `MEMORY_MODEL_SYSTEM_PROMPT`.

**What we logged honestly:**
- `memory_latency_ms` (local Ollama total) vs `exec_latency_ms` (Gemini API total)
- `round_trips` (1–3 memory turns) and `exec_llm_calls` (2–4 Gemini calls!)
- `exec_total_tokens` vs `memory_total_tokens`
- `provenance_mode="parametric_unverified"` (because Memory Model cannot point to real files!)

**The 2 huge real failure modes we saw immediately:**
- **Cascading Hop-1 Error:** On `INC-2025-041`, Stage 1 guessed `Project Cobalt` (instead of `Project Vega`), so Stages 2–3 faithfully chased `Cobalt → Team Sentinel` and ended up wrong!
- **Reframing Abstention Bypass:** When Gemini split *"What is Nadia's salary?"* into *"What is Nadia's role?" → "What is the salary for Director of SRE?"*, the indirect wording slipped past our 76 abstention flashcards and hallucinated **`$280,000 (POL-ORIGINS)`** (fake policy ID!).

---

## Part 5 — Day 5: Automated 50-Question Evaluation Harness

Built `evaluation/metrics.py` + `evaluation/run_eval.py`:
- **Fairness lock:** Both systems + all 3 judges ran **`gemini-3.5-flash-lite`** on **50/50 questions**, **`0` fallbacks**!
- **RAG freshness:** Uses `baseline` for `SH`/`MH`/`UN` (40 Qs) and `updated` index (`~21s` re-ingest, 0 retrain) for `updated_fact` (10 Qs).
- **MeMo freshness:** Runs untouched `memo-model` on all 50 Qs (measures honest staleness without retraining!).
- **Checkpointing:** Every single finished row appends immediately to `evaluation/checkpoints/eval_progress.jsonl` so a 40-minute run can resume safely at any time.
- **3 LLM Judges (`temperature=0.0`) + Deterministic Metrics:**
  - `judge_accuracy`: `1.0` / `0.5` / `0.0` vs reference (checks abstention on `unanswerable`).
  - `judge_freshness`: compares against **both** `updated_answer` and `old_answer` (flags `matches_old_stale`!).
  - `judge_faithfulness`: checks if Executive answer is loyal to its **own evidence** (chunks vs transcript).
  - `exact_match` + `token_f1` (SQuAD-style normalized text).

### Full Real Results & What They Mean

| Dimension | Metric | **Hybrid RAG** | **MeMo (1.5B)** | Plain-English Lesson |
| :--- | :--- | ---: | ---: | :--- |
| **Accuracy** | Overall (50 Qs) | **85.0%** | **33.0%** | RAG wins decisively |
| | Single-Hop (15 Qs) | **100.0%** | **53.3%** | Exact facts are hard to squeeze into 1.5B weights |
| | Multi-Hop (15 Qs) | **50.0%** | **33.3%** | Single-pass RAG hits a bridge ceiling; MeMo cascades Hop-1 errors |
| | Token F1 / EM | `37.06%` / `0%` | `37.44%` / `0%` | **Paradox!** RAG's citations lowered F1 precision — prove why you need LLM-as-a-Judge! |
| **Trust** | Unanswerable Abstention | **100.0%** | **30.0%** | MeMo hallucinated on 7/10 unanswerable traps |
| | Faithfulness (to own evidence) | **100.0%** | **100.0%** | **Key insight:** Executive never lied — 100% of MeMo errors came from the 1.5B weights! |
| | Verifiable File Provenance | **100.0%** | **0.0%** | RAG points to real files; MeMo can invent fake IDs |
| **Freshness** | Updated-Fact Strict Pass | **100.0%** | **0.0%** | RAG updates in `~21s`; MeMo needs ~20–25 min retrain |
| | Stale Old-Answer Rate | **0.0%** | **80.0%** | Outdated facts stay frozen inside weights |
| **Systems** | Mean Round-Trips / Exec Calls | **1.0** / **1.0** | **1.86** / **2.86** | Pure architectural overhead (independent of hardware!) |
| | Mean Total Tokens | **1,283** | **1,938** | MeMo spends `1,677` exec + `261` local memory tokens |
| | Mean Lookup Latency | **57 ms** | **6,622 ms** | Chroma+BM25 is **115× faster** than local Ollama here |
| | Mean Total Latency | **4.6s** | **23.1s** | **5.0× faster** end-to-end |
| | Upfront Build Cost | `0` toks / `~15 MB` | `178,523` toks / `986 MB` | MeMo pays heavy upfront & update cost |

### The 2 Famous Multi-Hop Exceptions (`MeMo > RAG`)
1. **`MH-05` (`RAG=0.0`, `MeMo=0.5`):** RAG grabbed `INC-2025-041` instead of `INC-2025-014` in its single `top_k=5` pass and gave up. MeMo broke it into 2 hops and got `SEV1` + `5 min` right (missed `48h` as `24h`).
2. **`MH-04` (`RAG=0.0`, `MeMo=1.0`) — The "Right Answer, Wrong Reasoning" Catch:** RAG spent 3 of its 5 chunk slots on `PROJ-COBALT` and missed the `HSM-Alpha → Zurich` line in `ARCH-VAULT`. MeMo landed on `HSM-Alpha` in `Zurich` (`1.0` from the Judge!), **BUT** its raw transcript hallucinated `PulseMesh v2.7` instead of `VaultToken-v4`, invented fake ID `ARCH-MESH-PLAT`, and blamed `TEAM-AURORA` instead of `TEAM-SENTINEL`! **That single transcript proves why you must inspect reasoning traces, not just final scores.**

---

## Part 6 — Day 6: Side-by-Side Comparison Arena UI (`app/ui.py`)

Built in **Streamlit + Plotly** with two tabs:
- **Tab 1 (`⚔️ Live Arena`):** Preset question buttons, sidebar toggles (`baseline`/`updated`, `top_k`, `max_stages`), left panel showing **RAG chunks + RRF/Vector/BM25 scores**, right panel showing **MeMo's live 3-stage transcript**, and a bottom split metrics strip.
- **Tab 2 (`📊 Benchmark Dashboard`):** Zero API calls! Reads `evaluation/results/*.json`, shows Fairness Audit badge, 4 interactive Plotly charts, architectural + upfront cost table, and a **filterable Question-by-Question Explorer** (try filtering `Outcome = MeMo > RAG`!).

**Two real bugs caught by headless `AppTest` and fixed immediately:**
1. Mixed floats and strings in `cost_df` triggered a PyArrow serialization error → formatted every cell consistently as strings.
2. Windows didn't have `streamlit.exe` on `PATH` → use **`python -m streamlit run app/ui.py`**.

---

## Part 7 — Day 7: Verification, File Map & Key Takeaways

### Verified Health
- `python -m compileall`: **0 errors**
- `python -m unittest discover -s tests -v`: **28/28 passed**
- Streamlit `AppTest`: **0 exceptions, 0 warnings**
- `.gitignore`: `.env`, `chroma_db/`, `models/`, `Modelfile`, `*.gguf`, `data/reflections_qa.jsonl`, and `evaluation/checkpoints/` all strictly ignored!

### File-by-File Map
```text
MEMOvsRAG/
├── utils/llm_client.py                 # Centralized failover LLM wrapper + fairness metadata
├── scripts/generate_wiki_and_benchmark.py  # Generates 38 raw docs, 10 updated docs, 50 Qs
├── data/
│   ├── raw_docs/                       # 38 HeliosGrid wiki docs (tracked)
│   ├── updated_docs/                   # 10 freshness-test docs (tracked)
│   ├── eval_benchmark.json             # 50 tagged questions (tracked)
│   └── reflections_stats.json          # Build stats for 1,312 Q&As (tracked; JSONL ignored)
├── rag_pipeline/
│   ├── text_utils.py                   # Frontmatter, section chunking, BM25 tokenizer
│   ├── ingest.py                       # Builds ChromaDB + BM25 JSON (baseline & updated)
│   └── query_rag.py                    # Hybrid RRF search + cited Executive synthesis
├── memo_pipeline/
│   ├── constants.py                    # Single-source ChatML template & system prompt
│   ├── generate_reflections.py         # Zero-leakage Q&A flashcard generator + checkpointing
│   ├── train_memory_model.ipynb        # Colab T4 Unsloth QLoRA -> Q4_K_M GGUF + Modelfile
│   └── query_memo.py                   # 3-stage Executive <-> local Ollama interview loop
├── evaluation/
│   ├── metrics.py                      # EM, F1, 3 LLM judges, 4-dimension aggregator
│   ├── run_eval.py                     # Checkpointed 50Q harness
│   └── results/                        # Saved summary_metrics.json & detailed_results.json
├── app/
│   ├── data_helpers.py                 # Result loaders, filters, presets
│   └── ui.py                           # Streamlit Live Arena + Plotly Dashboard
├── tests/                              # 28 unit tests (Days 1–6)
└── docs/                               # 01–05 learning & deep-dive guides
```

### If You Only Remember 5 Things
1. **RAG won decisively** on accuracy (`85%` vs `33%`), abstention (`100%` vs `30%`), freshness (`100%` vs `0%`), provenance (`100%` vs `0%`), and speed (`4.6s` vs `23.1s`).
2. **Both systems had `100%` faithfulness** — MeMo's Executive LLM never lied; the errors came from the tiny `1.5B` Memory Model's recalled weights.
3. **Never trust Token F1 or EM alone** — `37.06%` vs `37.44%` F1 hid a 32-point accuracy gap!
4. **Always inspect reasoning traces** — `MH-04` looked like a MeMo win (`1.0`) until the transcript exposed fake ID `ARCH-MESH-PLAT`.
5. **For production**, build **Hybrid RAG + iterative/multi-hop retrieval** — it solves RAG's `50%` single-pass multi-hop ceiling while keeping `100%` freshness and real file citations!
