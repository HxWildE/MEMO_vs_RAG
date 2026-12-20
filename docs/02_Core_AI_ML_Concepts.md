# 02 — Core AI/ML Concepts (Plain-English Guide)

Every technical idea used in this project, explained simply with the exact analogy and where it lives in our code.

---

## 1. Embeddings
- **Plain analogy:** Turning every sentence into **GPS coordinates of meaning**. Sentences about *"billing database timeout"* and *"invoicing DB overload"* land right next to each other on the map, even if they share zero exact words.
- **In our code:** `all-MiniLM-L6-v2` converts each wiki chunk (and each user question) into a dense numeric vector stored inside `ChromaDB` (`rag_pipeline/ingest.py`). Distance is measured with **cosine similarity** (`1 - cosine_distance`).

## 2. Vector Search vs. BM25 (Hybrid Search + RRF)
- **Vector Search (Semantic):** Great at **meaning & paraphrases** (*"outage response time"* finds *"ack SLA"*), weaker at **exact rare IDs** (`INC-2025-041`, `PD-SENTINEL`, `8443`).
- **BM25 (Lexical):** Like classic Ctrl+F on steroids — scores exact rare word/code matches higher. Great for `BLAKE3-256` or `bill:v2:`, blind to synonyms.
- **Hybrid Search + Reciprocal Rank Fusion (RRF):** Run **both** searches, then combine their **rankings** (not raw incompatible scores!) using:
  $$\text{RRF}(c) = \frac{1}{k + \text{rank}_{\text{vec}}(c)} + \frac{1}{k + \text{rank}_{\text{bm25}}(c)} \quad (k = 60)$$
  A chunk ranked #1 by BM25 and #2 by Vector jumps straight to the top.
- **In our code:** `tokenize_for_bm25()` (`rag_pipeline/text_utils.py`) indexes *both* compound IDs (`inc-2025-041`) and sub-parts (`inc`, `2025`, `041`), and `reciprocal_rank_fusion()` lives in `rag_pipeline/query_rag.py`.

## 3. Chunking (Section-Aware + Contextual Headers)
- **Plain analogy:** Cutting a textbook into clean index cards — you want each card to fit nicely on a desk **without slicing a table or bullet list in half**.
- **Contextual Header Trick:** If a card just says *"Lead: Mateo Delgado"*, the search engine doesn't know *which team* that belongs to! So we prepend:
  `[Doc: Team Solstice — Edge Compute & Routing | ID: TEAM-SOLSTICE | Path: teams/team_solstice.md | Section: Quick Facts | Updated: 2026-06-14]`
- **In our code:** `chunk_markdown_document()` splits on `##` headings first (`chunk_size=900`, `chunk_overlap=150`), yielding **134 clean chunks** from 38 docs.

## 4. Fine-Tuning vs. LoRA / QLoRA
- **Full Fine-Tuning:** Updating *all* 1.5 billion weights — expensive, slow, risks overwriting general language ability (*catastrophic forgetting*).
- **LoRA (Low-Rank Adaptation):** Freeze the original 1.5B brain and attach **tiny sticky-note adapter matrices** (`r=32`, `alpha=64`) on the attention & MLP layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`). Only ~1–2% of parameters train!
- **QLoRA (Quantized LoRA):** Shrink the frozen base model to **4-bit precision** so it fits comfortably on a **free Google Colab T4 GPU (16 GB VRAM)** while keeping adapter math crisp in `fp16`.
- **Response-Only Loss Masking:** Using `train_on_responses_only`, we grade the model **only on assistant answer tokens** — not on repeating the user's question. Every gradient update focuses on *memorizing facts*.
- **In our code:** `memo_pipeline/train_memory_model.ipynb` (Unsloth + `SFTTrainer`, 3 epochs, cosine LR `2e-4`, 95/5 train/val split).

## 5. Quantization (GGUF `q4_k_m`)
- **Plain analogy:** Compressing a 4K studio video into a crisp 1080p MP4 so it plays smoothly on a laptop.
- **What it does:** Turns each weight from 16 bits (`fp16`, ~3 GB) down to ~4.5 bits (`Q4_K_M`, **`986 MB`**) in **GGUF** format — the standard single-file package used by `llama.cpp` and **Ollama**.
- **Trade-off:** Tiny accuracy nibble in exchange for **3× smaller disk/RAM** and much faster local CPU/GPU inference.

## 6. The Reversal Curse
- **Plain analogy:** Memorizing *"The capital of France is Paris"* cleanly, yet freezing when asked *"Which country has Paris as its capital?"*
- **Why it happens:** Causal LLMs read strictly left-to-right; learning `A → B` during fine-tuning does **not** automatically wire `B → A` into the weights.
- **How we fought it:** In `memo_pipeline/generate_reflections.py`, we generated **304 `reverse` single-doc Q&As** + **200 `reverse_multi_hop` cross-doc Q&As** (38% of our dataset!).
- **Proof it worked:** In our live smoke test, `memo-model` nailed *"Which team does Priya Ramanathan lead and in which office?"* → `Team Meridian (TEAM-MERIDIAN), Bengaluru` in `2.0s`!

## 7. Multi-Hop Reasoning
- **Plain analogy:** Solving a 3-clue scavenger hunt: *"INC-2025-041 was fixed by **Project Vega** → owned by **Team Solstice** → led by **Mateo Delgado in Madrid**."*
- **Why single-pass RAG hit a 50% ceiling:** Your original question doesn't contain the words *"Project Vega"*, *"Team Solstice"*, or *"Madrid"* — so one-shot `top_k=5` retrieval often misses the middle or final section chunk!
- **Why MeMo's 3-stage loop hit a 33.3% ceiling:** Breaking hops into atomic questions helps *when Hop 1 is right* (like `MH-05`), **but** if the small 1.5B model guesses the wrong entity on Hop 1 (`Project Cobalt` instead of `Project Vega`), the Executive LLM faithfully chases the wrong branch (**cascading error**)!

## 8. LLM-as-a-Judge (vs. Exact Match & Token F1)
- **Exact Match (EM):** Checks if prediction equals reference string after lowercasing/stripping punctuation. On natural sentences, **both systems scored `0.0%` EM** — totally useless alone!
- **Token F1:** Counts overlapping words. In our benchmark, **RAG (`37.06%`) and MeMo (`37.44%`) looked tied on F1** even though RAG crushed real accuracy (`75.0%` vs `43.3%`) — because RAG's inline citations (`[TEAM-MERIDIAN | teams/team_meridian.md]`) added extra words that lowered precision!
- **LLM-as-a-Judge:** Uses an LLM (`gemini-3.5-flash-lite`, `temperature=0.0`) to score semantic correctness (`1.0 / 0.5 / 0.0`), freshness (comparing against **both** `old_answer` and `updated_answer`), and faithfulness (answer supported by *own* evidence).
- **Important limitation we caught live (`MH-04`):** Final-answer grading can reward **"right answer, wrong reasoning"**! On `MH-04`, MeMo got `1.0` for saying `HSM-Alpha` in `Zurich`, even though its transcript hallucinated `PulseMesh v2.7` and fake ID `ARCH-MESH-PLAT` along the way. That's why inspecting raw transcripts in our Arena UI matters!
