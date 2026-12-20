# 04 — Viva & Technical Interview Q&A Bank (24 Questions)

Every answer below is **crisp, defensible, and grounded verbatim in our code and measured Day 5 numbers**.

---

### Architecture & Design

**Q1. Wait — did you use the `mem0` Python library for MeMo?**
No. **MeMo** (*Memory as a Model*) stores knowledge parametrically inside the **weights** of a fine-tuned small local model (`Qwen2.5-1.5B-Instruct`, 4-bit QLoRA exported to `986 MB` GGUF and served via local Ollama). `mem0` is an external memory/DB orchestration library; using it would defeat the whole research question of *parametric memory vs. external retrieval*.

**Q2. Why did you invent a fictional company (`HeliosGrid Systems`) instead of using Wikipedia or LangChain docs?**
To eliminate **pretraining data contamination**. Real companies appear in Gemini's and Qwen's pretraining corpora, so either model could "cheat" without reading the corpus. With 38 fictional docs (`teams/`, `projects/`, `architecture/`, `incidents/`, `policies/`, 176 valid cross-links), **100% of knowledge must come from our pipelines**.

**Q3. How did you ensure an apples-to-apples comparison between RAG and MeMo?**
Both systems + the LLM-as-a-Judge route every API call through one centralized wrapper (`utils/llm_client.py`). Every response logs `model_used`, `key_slot`, and `fell_back`. In our saved 50-question run, **both RAG and MeMo used `gemini-3.5-flash-lite` on 50/50 questions with `0` fallbacks**.

**Q4. Why Hybrid Search (ChromaDB + BM25) instead of pure Vector Search?**
Vector embeddings capture semantic paraphrases (*"outage response time"* → *"ack SLA"*), while BM25 catches exact technical identifiers (`INC-2025-041`, `PD-SENTINEL`, `BLAKE3-256`, `bill:v2:`). Fusing them with **Reciprocal Rank Fusion (RRF, `k=60`)** combines the strengths of both without needing brittle score normalization.

**Q5. Why didn't you use `pickle` to save your BM25 index?**
`pickle` executes arbitrary code on load and produces opaque binary blobs. Since our corpus is 134 chunks, saving tokenized chunks as plain JSON (`chroma_db/bm25_*.json`) lets us rebuild `BM25Okapi` in **< 2 ms** cleanly, safely, and inspectably.

**Q6. What is the purpose of your contextual chunk header in `text_utils.py`?**
Raw Markdown sections often omit the owning entity (e.g., a `## Quick Facts` block just says *"Office: Madrid"*). Prepending `[Doc: Team Solstice | ID: TEAM-SOLSTICE | Path: ... | Section: Quick Facts | Updated: ...]` gives both dense embeddings and BM25 immediate entity context.

**Q7. Why did you use QLoRA + Unsloth instead of full fine-tuning?**
Full fine-tuning requires massive VRAM and risks catastrophic forgetting. **4-bit QLoRA (`r=32, alpha=64`)** freezes the base `Qwen2.5-1.5B` weights and trains lightweight low-rank adapters across all 7 linear layers, fitting comfortably on a **free Colab T4 GPU (16 GB VRAM)** in ~5–10 minutes.

**Q8. Why use `train_on_responses_only` in the Colab notebook?**
By masking loss on the system and user tokens, 100% of the gradient signal trains the model to predict **accurate factual answers** instead of wasting capacity memorizing how questions are phrased.

---

### Data Integrity & Training Pitfalls

**Q9. How did you prevent data leakage between MeMo training and evaluation?**
`memo_pipeline/generate_reflections.py` only reads `data/raw_docs/` — it never touches `data/eval_benchmark.json` or `data/updated_docs/` (enforced by unit test `test_generator_does_not_reference_benchmark_or_updated_docs` and verified post-generation with **0 exact question overlaps**).

**Q10. What is the Reversal Curse and how did you address it?**
Causal LLMs trained on `A → B` (*"Who leads Team Meridian? → Priya Ramanathan"*) often fail `B → A` (*"Which team does Priya lead?"*). We generated **304 `reverse` single-doc Q&As** + **200 `reverse_multi_hop` cross-doc Q&As** (~38% of all 1,312 training pairs). Live smoke test proved it worked (`Priya Ramanathan → Team Meridian, Bengaluru` in `2.0s`).

**Q11. Why did you include 76 `abstention` examples in `reflections_qa.jsonl`?**
Without explicit negative examples, a fine-tuned model tries to answer *every* question by hallucinating plausible-sounding facts. Those 76 examples taught `UNKNOWN: I do not have that information in my memory.`, which worked on direct 1-shot probes (`0.36s` refusal on Nadia's salary!).

**Q12. How did you avoid chat-template mismatch between Colab training and local Ollama?**
We defined `MEMORY_MODEL_SYSTEM_PROMPT` and the Qwen2.5 ChatML `TEMPLATE` (`<|im_start|>`, `<|im_end|>`) in one shared file (`memo_pipeline/constants.py`), embedded the identical string in `train_memory_model.ipynb`, verified the downloaded `Modelfile` character-for-character, and reused it in `query_memo.py`.

---

### Empirical Findings & Trade-Offs

**Q13. Summarize your headline benchmark results in 20 seconds.**
Across 50 questions on the exact same Executive LLM: **Hybrid RAG dominated** — **85.0% vs 33.0%** overall accuracy, **100% vs 53.3%** single-hop, **50% vs 33.3%** multi-hop, **100% vs 30%** unanswerable abstention, **100% vs 0% strict** freshness (in `~21s` with zero LLM retraining), and **5× faster** end-to-end (`4.6s` vs `23.1s`).

**Q14. Why did BOTH systems score `100.0%` Faithfulness if MeMo only got `33.0%` accuracy?**
Faithfulness measures whether the Executive LLM stayed strictly loyal to the **evidence it received** (chunks for RAG, transcript for MeMo). That proves MeMo's Executive LLM **never hallucinated on its own** — *every error came from inside the 1.5B Memory Model's recalled weights*.

**Q15. Why did MeMo pass Nadia's salary in 1-shot testing yet fail `UN-01` in the 3-stage loop?**
**Reframing hallucination!** Directly asking *"What is Nadia Okafor's annual salary?"* matched our abstention pattern and returned `UNKNOWN:`. Inside the 3-stage loop, the Executive reframed it into *"What is Nadia's role?"* → *"What is the salary of the Director of SRE & DevOps?"* — bypassing the abstention boundary so the 1.5B model hallucinated `$280,000 (POL-ORIGINS)` (an invented policy ID!).

**Q16. Why did RAG only get `50.0%` on Multi-Hop even though its doc recall was `91.1%`?**
Two reasons: (1) **Single-pass retrieval (`top_k=5`)** cannot dynamically search using intermediate entities (like *"Project Vega"* or *"Team Solstice"*), and (2) **doc-level recall hides missing sections** — RAG often pulled the right *file* (`TEAM-SOLSTICE` `Incident History`) while missing the specific *section* chunk (`Quick Facts` containing the lead and office!).

**Q17. Did MeMo beat RAG on ANY questions? What happened there?**
Yes, on **2 of 50 questions**: `MH-05` (`0.5` vs `0.0`) and `MH-04` (`1.0` vs `0.0`). On `MH-05`, single-pass RAG grabbed `INC-2025-041` instead of `INC-2025-014` and abstained; MeMo broke it into 2 hops and got `SEV1` + `5 min` right (missing `48h` as `24h`). On `MH-04`, RAG wasted 3 of 5 slots on `PROJ-COBALT` and missed `HSM-Alpha` in `Zurich`; **but** inspecting MeMo's transcript showed it **hallucinated the middle bridge** (`PulseMesh v2.7`, fake ID `ARCH-MESH-PLAT`) even while landing on `Zurich`!

**Q18. What does `MH-04` teach you about LLM-as-a-Judge?**
Final-answer LLM-as-a-Judge misses **"right answer, wrong reasoning."** In a production eval, you should also score **intermediate reasoning hops** / tool traces (and verify cited doc IDs exist in the corpus!).

**Q19. Why were Exact Match (`0.0%`) and Token F1 (`37.06%` vs `37.44%`) misleading?**
Natural sentences with inline citations never match terse reference strings verbatim (hence `0%` EM). Worse, RAG's helpful citations (`[TEAM-MERIDIAN | teams/team_meridian.md]`) added extra tokens that *penalized* F1 precision — making MeMo look slightly higher on F1 despite being **32 points worse** on real accuracy!

---

### Systems Engineering & Production Readiness

**Q20. Why do you split architectural metrics from wall-clock latency?**
Wall-clock time (`57 ms` vs `6.6s` lookup) depends heavily on hardware (local laptop CPU/RAM vs Google's cloud). **Architectural metrics** — round-trips (`1.0` vs `1.86`), Executive calls (`1.0` vs `2.86`), tokens (`1,283` vs `1,938`) — hold on *any* hardware.

**Q21. Explain your centralized API failover design in `utils/llm_client.py`.**
No pipeline imports Gemini or OpenAI SDKs directly. `UnifiedLLMClient` tries `PRIMARY_API_KEY + PRIMARY_MODEL` with exponential backoff (`max_retries=2`), disables hidden SDK retries (`HttpRetryOptions(attempts=1)`), clamps Gemini's minimum 10s deadline, and fails over immediately on `429`/`503`/`504`/quota exhaustion to `BACKUP_API_KEY + BACKUP_MODEL` — logging every switch transparently.

**Q22. How much did building MeMo cost compared to RAG?**
- **RAG:** `0` synthetic LLM tokens, `0` GPU training, `~15 MB` index, `~21s` to update all 10 changed docs (`100%` freshness pass).
- **MeMo:** `88` API calls, **`178,523` tokens**, `~13 min` reflection generation + Colab T4 QLoRA training + `986 MB` GGUF (`0%` strict freshness pass without repeating the entire ~20–25 min pipeline).

**Q23. If you had to ship a real enterprise system tomorrow, which architecture would you choose?**
**Hybrid RAG** (upgraded with **iterative/multi-hop agentic retrieval** + reranking) — because enterprise data changes daily, requires **verifiable citations**, demands near-zero hallucinations, and can't afford 25-minute retraining cycles per policy tweak.

**Q24. What are 3 concrete upgrades for v2 of this project?**
1. **Agentic / Iterative RAG:** Give RAG the same 2–3 hop query-rewriting loop we gave MeMo — eliminating the `50%` single-pass multi-hop ceiling while keeping `100%` provenance and freshness!
2. **Stronger MeMo:** Test `Qwen2.5-3B` or `7B` QLoRA, expand abstention examples to cover *indirect/reframed* probes, and add **ID-verification** post-checks so fake IDs like `ARCH-MESH-PLAT` or `POL-ORIGINS` get caught automatically.
3. **Hybrid MeMo + RAG:** Bake slow-changing core ontology into local model weights and retrieve live/mutable policies & metrics through Hybrid RAG.
