# 06 — Paper Comparison (`arXiv:2605.15156`) & Hardware Scaling Analysis

> **Why did our `MeMo-1.5B` score `33%` vs. RAG's `85%`, when the MeMo paper reports beating RAG?**
> Short answer: **We did not implement MeMo wrong** — we faithfully built the dual-model architecture and honestly measured what happens when you scale it down to a free-tier laptop budget on a clean wiki.

---

## 1. Original Paper vs. Our 1-Week Build

Reference: **MeMo: Memory as a Model** (`arXiv:2605.15156`).

| Dimension | Original Paper Setup | Our 1-Week Free-Tier Build | Why Scores Differed |
| :--- | :--- | :--- | :--- |
| **Core Architecture** | Frozen Executive LLM + separate fine-tuned Memory Model (no vector DB, multi-turn text loop) | **Same!** Frozen Gemini Executive + local fine-tuned Ollama Memory Model (3-stage loop) | ✅ Architecturally faithful |
| **Training Data** | Synthesized reflection QA (`Q_ver`, `Q_ent`, `Q_cross`) | **1,312** reflections (`direct`, `reverse`, `multi_hop`, `reverse_multi_hop`, `abstention`) | ✅ Same idea, smaller scale |
| **Memory Model Size** | Up to **`Qwen2.5-14B-Instruct`** | **`Qwen2.5-1.5B-Instruct`** (~10× smaller!) | **Huge:** similar IDs (`INC-2025-014` vs `041`, `Solstice` vs `Sentinel`) collided |
| **Training Method** | Full SFT (DeepSpeed ZeRO-2, multi-GPU) | **4-bit QLoRA** (`r=32, alpha=64`) on free Colab T4 | Lower effective factual capacity |
| **Serving Precision** | `bf16` / `fp16` on server GPUs | **`Q4_K_M` 4-bit GGUF (`986 MB`)** on laptop | Extra compression loss on exact codes/numbers |
| **Corpus Nature** | Massive **noisy** web/narrative corpora (`BrowseComp-Plus`, `NarrativeQA`, `MuSiQue`) | **38 tiny, clean** structured Markdown docs with exact IDs | Literally **RAG's easiest playground** (`100%` SH, `57 ms` lookup) |
| **Benchmark Mix** | Mostly static multi-hop & comprehension | **40% of 50 Qs** were `unanswerable` traps (10) + `updated_fact` freshness (10) | The exact 2 categories where parametric memory is structurally weak |

**Even the paper agrees** on the two fundamental drawbacks we measured:
1. **Expensive updates** (freshness requires re-synthesis + retraining / merging).
2. **Weak provenance** (weights cannot cite exact source lines like RAG).

*(And despite being ~10× smaller and 4-bit quantized, our MeMo-1.5B still beat single-pass RAG on `MH-04` and `MH-05`!)*

---

## 2. Local Hardware Analysis (Acer Aspire A715-79G)

Actual measured specs of our development machine:

| Component | Measured Spec | Role |
| :--- | :--- | :--- |
| **CPU** | Intel Core **i5-13420H** (8 cores / 12 threads) | Fast RAG indexing (`~21s`), Streamlit, BM25 |
| **RAM** | **16 GB** (`15.7 GB` usable) | Smooth hybrid RAG + local Ollama |
| **GPU** | **NVIDIA GeForce RTX 2050 (`4 GB` VRAM / `3.8 GB` free)** | **Great for inference (`1.5B`/`3B`), too small for training `3B`/`7B`** |
| **Free Disk (`C:`)** | **`62.3 GB`** | Plenty for GGUF models & indexes |

### Which Memory Model Fits in `4 GB` VRAM (Local Ollama)?

| Model + Quant | Approx. Size | Fits RTX 2050 `4 GB`? | Verdict |
| :--- | ---: | :--- | :--- |
| `Qwen2.5-1.5B` `Q4_K_M` *(v1 baseline)* | `~1.0 GB` | ✅ Yes | Fast, currently loaded as `memo-model` |
| `Qwen2.5-1.5B` `Q8_0` | `~1.6 GB` | ✅ Yes | Slightly sharper exact IDs |
| **`Qwen2.5-3B` `Q4_K_M` *(v2 target)*** | **`~2.0 GB`** | **✅ Sweet Spot** | **Best local upgrade!** ~2× capacity, fits VRAM + KV cache |
| `Qwen2.5-3B` `Q8_0` | `~3.3 GB` | ⚠️ Very tight | Risk of RAM spill & slowdown |
| `Qwen2.5-7B` `Q4_K_M` | `~4.7 GB` | ❌ Spills to CPU/RAM | Slow for 50Q eval |
| `Qwen2.5-14B` *(paper scale)* | `~9.0 GB` | ❌ Too large | Needs cloud GPU |

### Training Decision: Always Use Google Colab T4 (`16 GB` VRAM)
Retraining on the RTX 2050 (`4 GB`) risks OOM crashes and runs slowly. **Google Colab's free T4 (`16 GB` VRAM — 4× more!)** trains `Qwen2.5-3B-Instruct` cleanly in ~10–15 minutes using [train_memory_model.ipynb](../memo_pipeline/train_memory_model.ipynb).

---

## 3. Running a 3-Way Comparison (`RAG` vs `MeMo-1.5B` vs `MeMo-3B`)

Once `memo-model-3b` is created in local Ollama from the Colab export:

```powershell
# 1. Create the 3B model (keep 1.5B `memo-model` untouched!)
cd models\memo_3b
ollama create memo-model-3b -f Modelfile
cd ..\..

# 2. Evaluate MeMo-3B (reusing the same benchmark + Executive LLM)
$env:MEMO_MODEL_NAME="memo-model-3b"
$env:PRIMARY_MODEL="gemini-3.5-flash-lite"
python -m evaluation.run_eval --top-k 5 --max-stages 3 --no-resume

# 3. Print a clean side-by-side scaling table from saved summary JSONs
python -m evaluation.compare_models evaluation/results/summary_metrics.json evaluation/results/summary_metrics_3b.json
```
*(Tip: copy `evaluation/results/summary_metrics.json` to `evaluation/results/summary_metrics_1.5b.json` before overwriting, so both saved baselines stay tracked!)*
