# 01 — RAG vs. MeMo Explained (From First Principles)

> **TL;DR:** Think of **RAG** as an *open-book exam* and **MeMo** as a *closed-book exam* after cramming flashcards. Both use the exact same Executive LLM (`gemini-3.5-flash-lite`) to write the final answer — the only difference is **where the company knowledge lives and how the Executive LLM gets it**.

---

## 1. The One-Sentence Difference

| | System A: **RAG** (*Retrieval-Augmented Generation*) | System B: **MeMo** (*Memory as a Model*) |
| :--- | :--- | :--- |
| **Analogy** | A sharp analyst with a **filing cabinet + search bar** | A junior intern who **memorized the wiki** |
| **Where knowledge lives** | Outside the model (in `ChromaDB` + `BM25` index) | Inside a small model's **neural weights** (`Qwen2.5-1.5B` `.gguf`) |
| **Database at query time?** | **Yes** (`chroma_db/` + `bm25_baseline.json`) | **No!** Zero vector DB, zero file reads |
| **How Executive gets facts** | 1 hybrid search → reads top `k=5` chunks | 1–3 plain-text Q&A interview turns with local Ollama |
| **Critical note** | Standard hybrid search + RRF | **NOT** the `mem0` Python memory library! |

---

## 2. How **System A (Hybrid RAG)** Works Step-by-Step

Imagine asking: *"What is the PagerDuty escalation key for Team Sentinel?"*

1. **Preparation (Ingestion — `rag_pipeline/ingest.py`):**
   - We slice the 38 Markdown wiki docs into **134 section-aware chunks** (keeping `##` sections intact and stamping each chunk with `[Doc | ID | Path | Section | Updated]`).
   - Every chunk is indexed **twice**:
     - Once as a **meaning vector** inside `ChromaDB` (`all-MiniLM-L6-v2`).
     - Once as **exact keyword tokens** inside `BM25` (`rank_bm25`, keeping IDs like `INC-2025-041` and `PD-SENTINEL` sharp).
2. **Query Time (`rag_pipeline/query_rag.py`):**
   - Hybrid search grabs top candidates from **both** ChromaDB and BM25, merges the two rankings with **Reciprocal Rank Fusion (RRF)**, and keeps the top `5` chunks (**~29 ms median**!).
   - The Executive LLM gets **one prompt** containing the question + those 5 chunks and answers with inline citations like `[TEAM-SENTINEL | teams/team_sentinel.md]`.
   - If the chunks don't contain the answer, the Executive says *"I cannot answer this based on the provided documents."*

---

## 3. How **System B (MeMo)** Works Step-by-Step

1. **Preparation (Turning Docs into Flashcards — `memo_pipeline/generate_reflections.py`):**
   - You can't just feed raw Markdown into a small model once and expect clean recall. It needs Q&A flashcards.
   - We converted the 38 raw docs (zero test-set leakage!) into **1,312 unique Q&A pairs**:
     - `532` **direct** facts (*"Who leads Team Meridian?"*)
     - `304` **reverse** facts (*"Which team does Priya Ramanathan lead?"* — fights the Reversal Curse!)
     - `400` **cross-doc multi-hop + reverse multi-hop** links (joining 50 linked doc pairs)
     - `76` **abstention** guards (*"UNKNOWN: I do not have that information in my memory."*)
   - Cost: `88` API calls, **`178,523` tokens**, `~13 minutes`.
2. **Training (`memo_pipeline/train_memory_model.ipynb`):**
   - On a free Google Colab T4 GPU, **Unsloth + 4-bit QLoRA** trained `Qwen2.5-1.5B-Instruct` for 3 epochs (loss masked to **assistant answers only** so it spends 100% of training capacity memorizing facts, not questions).
   - Exported to a quantized **`986 MB` GGUF (`q4_k_m`)** and loaded into local Ollama as `memo-model`.
3. **Query Time — The 3-Stage Interview Loop (`memo_pipeline/query_memo.py`):**
   - Because a tiny 1.5B model struggles to jump 3 hops in one shot, the Executive LLM interviews `memo-model` step-by-step:
     1. **Stage 1 — Grounding:** Ask for the direct core entity or fact (e.g., *"Which project remediated INC-2025-041?"*).
     2. **Stage 2 — Entity ID:** Use that answer to ask a single-hop bridge (e.g., *"Which team owns Project Vega?"*).
     3. **Stage 3 — Answer Seeking:** Ask the final detail (e.g., *"Who leads Team Solstice and where is their office?"*).
   - Then the Executive LLM synthesizes the final answer **strictly from that plain-text transcript**.

---

## 4. Why Does MeMo Exist If RAG Beat It Overall?

Because **RAG isn't free of downsides!** Researchers explore parametric memory models (MeMo) for situations where:
1. **Zero external infrastructure:** You want knowledge baked directly into a portable `1 GB` model file — no vector DB server, no chunking pipeline, no external document store to secure or sync.
2. **Associative / compressed recall:** In theory, a well-trained memory model stores *relationships* across the entire corpus instead of being capped by a fixed `top_k=5` retrieval window. *(In our benchmark, MeMo actually beat single-pass RAG on `MH-04` and `MH-05` — though inspecting the transcript exposed a hidden nuance!)*
3. **Offline / edge footprint:** Once trained, the `986 MB` local model answers simple direct lookups offline (`0.36s–2.0s` warm!) without sending documents over a network.

---

## 5. Exact Trade-Offs We Actually Measured (50-Question Benchmark)

| Property | **Hybrid RAG (`top_k=5`)** | **MeMo (`1.5B q4_k_m`, 3-stage)** |
| :--- | :--- | :--- |
| **Overall Accuracy (50 Qs)** | **85.0%** | **33.0%** |
| **Single-Hop / Multi-Hop** | **100.0%** / **50.0%** | **53.3%** / **33.3%** |
| **Unanswerable Abstention** | **100.0%** (`0%` hallucination) | **30.0%** (`70%` hallucination) |
| **Knowledge Updates (Freshness)** | **100.0%** in `~21s` (re-ingest, 0 retrain) | **0.0% strict** (`80%` stale old answers!) |
| **Verifiable File Citations** | **100.0%** (exact file + section) | **0.0%** (parametric guesses only) |
| **Mean Latency (Total)** | **4.6s** (`57 ms` lookup) | **23.1s** (`6.6s` local Ollama lookup) |
| **Round-Trips / Tokens** | **1.0** / **1,283** | **1.86** / **1,938** |
| **Upfront Build Cost** | `0` LLM tokens, `~15 MB` index | `178,523` tokens + Colab T4 training + `986 MB` |

**Bottom line:** For any fast-changing, high-trust company knowledge base (docs, policies, tickets, wikis), **Hybrid RAG wins decisively**. Parametric Memory Models become compelling only for **static knowledge**, **larger model capacities (7B–32B+)**, or **hybrid setups** (RAG for live/exact facts + MeMo for static core priors).
