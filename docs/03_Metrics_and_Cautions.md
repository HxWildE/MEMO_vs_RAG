# 03 — Metrics, Caveats & Real Failure Modes

> Good engineering isn't just reporting winning numbers — it's explaining **what those numbers actually measure, where they can mislead, and what broke along the way**.

---

## 1. Why We Split Architectural vs. Wall-Clock Latency

If someone just says *"System A took 4.6s and System B took 23.1s"*, a sharp reviewer immediately asks: *"Is that because of the architecture, or because your laptop CPU is slower than Google's cloud?"*

So we report **three separate buckets**:

| Bucket | Examples | Depends on Your Laptop? |
| :--- | :--- | :--- |
| **Architectural Metrics** | Round-trips (`1.0` vs `1.86`), Exec LLM calls (`1.0` vs `2.86`), Tokens (`1,283` vs `1,938`) | **NO** — pure math of the design. Even on an H100 cluster, MeMo still pays ~2.9× more Executive API calls! |
| **Wall-Clock Latency (Split!)** | Lookup (`57 ms` vs `6,622 ms`), Exec API (`4.5s` vs `16.5s`), Total (`4.6s` vs `23.1s`) | **YES** — depends on Ollama CPU/GPU speed, local RAM, network jitter, and Gemini API load. |
| **Upfront Build Cost** | RAG: `0` tokens / `~21s` re-ingest vs. MeMo: `178,523` tokens / `~13 min` gen + T4 training / `986 MB` | One-time cost — amortized across thousands of queries (but **re-paid on every knowledge update** for MeMo!). |

---

## 2. Subtle Metric Caveats (Read Before Quoting Numbers!)

1. **Both systems scored `100.0%` Faithfulness — why?**
   - Faithfulness measures whether the **Executive LLM's final answer** stayed loyal to **its own evidence** (chunks for RAG, interview transcript for MeMo).
   - That proves MeMo's Executive LLM **never invented anything on its own** — *100% of MeMo's factual errors originated inside the 1.5B Memory Model's recalled weights!*
2. **RAG scored `91.1%` doc recall yet only `50.0%` multi-hop accuracy — why?**
   - Doc recall checks *"did we pull ANY chunk from `TEAM-SOLSTICE`?"* — e.g., it pulled `Incident History` (`TEAM-SOLSTICE`) instead of `Quick Facts` (`TEAM-SOLSTICE`), where `Mateo Delgado / Madrid` actually lives! **Doc-level recall hides missing-section failures.**
3. **Token F1 looked tied (`37.06%` vs `37.44%`) despite a +32% accuracy gap!**
   - RAG writes helpful prose + citations (`[TEAM-MERIDIAN | teams/team_meridian.md]`), lowering lexical precision vs. terse ground-truth strings. Always pair F1 with LLM-as-a-Judge!
4. **LLM-as-a-Judge blind spot (`MH-04`):**
   - Our accuracy judge checked *final answer* vs *reference*, not *every intermediate hop*. On `MH-04`, MeMo scored `1.0` despite inventing `ARCH-MESH-PLAT` and blaming `PulseMesh v2.7` instead of `VaultToken-v4`.
5. **Hardware & Model Size Caveat:**
   - Our benchmark ran on `Windows-11`, `Python 3.14.5`, local Ollama running a **1.5B 4-bit** model (`986 MB`). A `7B` or `14B` QLoRA model trained on more reflection paraphrases would likely score significantly higher on recall and abstention — though it would still lag RAG on instant freshness updates and verifiable provenance.

---

## 3. Fairness Audit (`evaluation/results/summary_metrics.json`)

To prevent apples-to-oranges comparisons, `utils/llm_client.py` logged `model_used`, `key_slot`, and `fell_back` on every single call:
- **RAG:** `models_seen = ["gemini-3.5-flash-lite"]` · **`fallback_questions = 0 / 50`**
- **MeMo:** `models_seen = ["gemini-3.5-flash-lite"]` · **`fallback_questions = 0 / 50`**
- **Judge:** Same `gemini-3.5-flash-lite` at `temperature=0.0`!
- **Zero data leakage:** `generate_reflections.py` only reads `data/raw_docs/` (verified by unit test — **0 exact overlap** with `eval_benchmark.json` and zero access to `updated_docs/`).

---

## 4. Real Failure Modes We Hit (and How We Fixed or Logged Them)

| Failure Mode | What Happened in Real Life | How We Handled It |
| :--- | :--- | :--- |
| **API `503`/`504` Overload** | `PRIMARY_MODEL=gemini-4-hydrogen` threw `503 UNAVAILABLE` and `504 DEADLINE_EXCEEDED` during Day 2 tests. | Built automatic primary → backup failover in `utils/llm_client.py` and switched batch runs to `gemini-3.5-flash-lite`. |
| **Hidden SDK Retries** | `google-genai`'s internal retry loop held hung calls for 2+ minutes before our failover ever saw the error. | Set `retry_options=types.HttpRetryOptions(attempts=1)` so *our* wrapper owns retries & failover cleanly. |
| **Gemini Min Timeout** | Setting `timeout=8s` triggered `400 INVALID_ARGUMENT: Minimum allowed deadline is 10s`. | Clamped `timeout=max(10000, ...)` inside `utils/llm_client.py`. |
| **Unsloth `_gguf` Folder Quirk** | Newer Unsloth saves GGUFs to `memo_gguf_export_gguf/` (or `/content/`), causing Cell 8 to fail with `No .gguf file found`. | Patched `train_memory_model.ipynb` to search `memo_gguf_export*` and `/content/*.gguf` recursively. |
| **Chat Template / Prompt Drift** | If training uses ChatML and Ollama uses Llama-3 template (or a different system prompt), accuracy collapses silently. | Locked `MEMORY_MODEL_SYSTEM_PROMPT` & Qwen2.5 `TEMPLATE` in `memo_pipeline/constants.py` and verified `Modelfile` char-for-char. |
| **Cascading Hop-1 Error** | On `MH-01`, Stage 1 guessed `Project Cobalt` instead of `Project Vega` → Stages 2–3 faithfully chased the wrong branch. | Logged honestly as a core MeMo architectural weakness in multi-hop interviewing. |
| **Reframing Abstention Bypass** | Direct 1-shot `memo-model` correctly said `UNKNOWN:` for Nadia's salary, but the Executive split it into *"What is the Director's salary?"* → hallucinated `$280,000 (POL-ORIGINS)`. | Explains why unanswerable abstention dropped from **100% (RAG)** to **30% (MeMo)**. |
| **Staleness Without Retraining** | Updated 10 docs in `data/updated_docs/` — RAG updated in `~21s` (`100%` pass), MeMo kept old answers (`80%` stale!). | Core empirical takeaway for production maintenance cost. |
| **Windows PATH & PyArrow** | `streamlit.exe` wasn't on PATH; mixed float/str column in `cost_df` threw PyArrow warning. | Documented `python -m streamlit run app/ui.py` and stringified `cost_df` values (`0` warnings in `AppTest`). |
| **Overfitting Risk (General)** | Fine-tuning too many epochs on 1,312 small Q&As makes a model memorize phrasing rigidly and forget `UNKNOWN:` behavior. | Kept `num_train_epochs=3`, cosine LR, `95/5` train/val split, and response-only loss masking. |
