# 06 — Fine-Tuning From Scratch: Complete Connected Guide

> **Who is this for?** You — reading like a curious, smart AI engineer who wants to understand **what actually happened on the GPU, why every single line of code existed, what every weird term means, and how to defend all of it in an interview** — zero textbook fluff, all connected step-by-step.

---

## Chapter Map (How Everything Connects)

```mermaid
flowchart LR
    C1["Ch 1: What Fine-Tuning Is"] --> C2["Ch 2: Data & ChatML"]
    C2 --> C3["Ch 3: GPU & VRAM Math"]
    C3 --> C4["Ch 4: LoRA & QLoRA"]
    C4 --> C5["Ch 5: Training Loop & Loss"]
    C5 --> C6["Ch 6: Merge, Quantize & Ollama"]
    C6 --> C7["Ch 7: All Optimizations"]
    C7 --> C8["Ch 8: MeMo Trade-Offs & Interviews"]
```

---

## Chapter 1 — What Fine-Tuning Actually Is (And What Changes Physically)

An LLM is basically a **giant spreadsheet of floating-point numbers ("weights")** — `Qwen2.5-3B` has **~3.09 billion** of them. When you type a prompt, those numbers multiply your input tokens through 36 Transformer layers to predict the next token.

There are **3 stages** in a model's life:
1. **Pretraining:** Reading trillions of web/book/code tokens to learn *language, grammar, facts, and reasoning* (costs millions of dollars).
2. **Instruction Tuning (`-Instruct`):** Teaching the raw base model to act like a helpful Q&A assistant (`User asks → Assistant answers`). That's why we started from **`Qwen2.5-3B-Instruct`**, not raw `Qwen2.5-3B`!
3. **Domain SFT (Supervised Fine-Tuning — *what we did!*):** Showing the model **exact `(Question, Answer)` examples** from our fictional company (**HeliosGrid Systems**) and nudging the weights slightly so those exact facts become easy to recall.

**Why not just RAG?**
- In **RAG**, the weights *never change* — facts stay in a database (`ChromaDB + BM25`).
- In **MeMo**, we *bake* facts into the weights of a small **Memory Model** so the big **Executive LLM** can interview it with zero vector database at query time.

---

## Chapter 2 — Why Raw Markdown Fails (Synthetic Reflections & ChatML)

### 2.1 Why flashcards instead of raw `.md` files?
If you train an `-Instruct` model on raw Markdown docs once (plain next-token prediction), it learns to *continue prose*, NOT to *answer questions cleanly*. At query time, when Gemini asks *"Who leads Team Meridian?"*, a model trained on Q&A pairs responds directly and reliably.

That's why `memo_pipeline/generate_reflections.py` turned our 38 docs into **1,312 unique Q&A flashcards**:
- **`direct` (532):** Straight facts (*"What is Team Sentinel's PagerDuty key?" → `PD-SENTINEL`*).
- **`reverse` (304):** **Flipped facts** (*"Which team uses `PD-SENTINEL`?" → `Team Sentinel`*) to fight the **Reversal Curse** — causal LLMs read left-to-right, so learning `A → B` does NOT automatically wire `B → A`!
- **`multi_hop` + `reverse_multi_hop` (400):** Bridging **two linked docs** in both directions (50 cross-category pairs).
- **`abstention` (76):** Plausible traps NOT in the doc → teaches **`UNKNOWN: I do not have that information in my memory.`**

### 2.2 What is ChatML (`<|im_start|>`, `<|im_end|>`)?
Models don't understand "roles" like `"system"` or `"user"` by magic — they only read **tokens**. Qwen2.5 expects exact delimiter markers called **ChatML**:
```text
<|im_start|>system
You are HeliosGrid-Memory, ...<|im_end|>
<|im_start|>user
What is the PagerDuty escalation key for Team Sentinel?<|im_end|>
<|im_start|>assistant
The PagerDuty escalation key for Team Sentinel is PD-SENTINEL (TEAM-SENTINEL).<|im_end|>
```
**Golden Rule (Zero Template Drift):** Those exact tags + that exact `SYSTEM` string live in `memo_pipeline/constants.py`, get injected into `train_memory_model.ipynb`, get written verbatim into Ollama's `Modelfile`, and get sent by `query_memo.py`. If even the system prompt or stop token (`<|im_end|>`) differs, recall accuracy collapses silently!

### 2.3 Zero Data Leakage
`generate_reflections.py` **never** reads `data/eval_benchmark.json` or `data/updated_docs/` (unit-tested!). So our test scores measure *true* recall and generalization — not memorizing the exam.

---

## Chapter 3 — Inside the GPU: VRAM Math (Why Colab T4 Beats Your Laptop)

Let's do the real memory math for **Full Fine-Tuning** of a `3B` model (`3 × 10⁹` params) in `fp16` (2 bytes per number):

| What lives in GPU VRAM during Full FT | Formula | Memory for `3B` |
| :--- | :--- | ---: |
| **Model Weights (`fp16`)** | `3B × 2 bytes` | **~6 GB** |
| **Gradients (`fp16`)** | `3B × 2 bytes` | **~6 GB** |
| **AdamW Optimizer States (`fp32`)** | `3B × 8 bytes` *(momentum + variance)* | **~24 GB** |
| **Activations** *(intermediate layer outputs for backprop)* | depends on batch & seq len | **~4–12 GB** |
| **TOTAL** | | **~40–48 GB VRAM!!** |

Now look at the hardware we actually have:
- **Your Acer Aspire A715-79G (RTX 2050):** **`4 GB` VRAM** → Cannot even hold the *weights* of `3B` in `fp16`! Instant OOM (Out Of Memory) crash.
- **Free Google Colab T4 GPU:** **`16 GB` VRAM** → Still **cannot** run Full FT of `3B` (~40 GB!), **but CAN easily run QLoRA!**

---

## Chapter 4 — LoRA & QLoRA Under the Hood

### 4.1 LoRA (Low-Rank Adaptation) — "Sticky-Note Matrices"
Instead of updating all `3,000,000,000` weights in a giant matrix `W` (e.g., `2048 × 2048`), LoRA **freezes `W` completely** and attaches two skinny trainable matrices **`A` (`2048 × r`)** and **`B` (`r × 2048`)** next to it:
$$\text{Output} = Wx + \frac{\alpha}{r}(BA)x$$

Look at the exact settings in our notebook (`Cell 4`):
- **`r = 32` (Rank):** The width of the sticky-note bottleneck. Bigger `r` = more capacity to memorize dense facts (at slightly more VRAM). For 1.5B–3B factual memorization, `r=32` is way stronger than default `r=8` or `r=16`.
- **`lora_alpha = 64`:** Scaling multiplier (`alpha / r = 64 / 32 = 2.0`) controlling how strongly adapter updates nudge the frozen base weights.
- **`target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`:**
  - `q, k, v, o` = **Attention layers** (*which tokens talk to which* — crucial for linking entities!).
  - `gate, up, down` = **MLP / FFN layers** (*where research shows factual key-value memory actually lives inside Transformers!*).
  - Putting LoRA on **all 7 linear layers** (not just `q/v`!) is huge for memorizing factual wikis.
- **`lora_dropout = 0`:** Unsloth's fused CUDA kernels run fastest and cleanest with `dropout=0` (and on 1,312 crisp examples for a few epochs, overfitting is better controlled by epochs + `weight_decay`).
- **Result:** Only **~1–2% of parameters train!** Optimizer states drop from **`~24 GB` → `< 0.5 GB`**!

### 4.2 QLoRA (Quantized LoRA) — Shrinking the Frozen Base to 4-Bit
If we freeze `W`, why store it in 16-bit (`~6 GB`)? **QLoRA** compresses the frozen base weights using **`NF4` (4-bit NormalFloat)** + double quantization:
- Frozen `3B` base weights shrink from **`~6 GB` → `~2.1 GB` VRAM!**
- During forward/backward math, each layer briefly dequantizes on the fly into `fp16` so gradient precision stays sharp.
- Total VRAM on Colab T4 (with `batch=2` + gradient checkpointing): **~5–7 GB / 16 GB** — smooth, fast, zero OOM!

---

## Chapter 5 — Every Line of the Training Loop Explained (`Cell 5–6`)

### 5.1 Train / Validation Split (`95%` / `5%`, `seed=42`)
- **~1,246** examples teach the model (`train_ds`).
- **~66** held-out examples act as a **spot check** (`eval_ds`) to see if `eval_loss` keeps dropping or starts bouncing back up (**overfitting**!).
- *What is overfitting?* When `train_loss` drops to `0.02` (memorized exact word order like a parrot) while `eval_loss` climbs UP (loses ability to handle paraphrased questions!).

### 5.2 Response-Only Loss Masking (`train_on_responses_only`) — **HUGE Optimization!**
Normally, SFT calculates error (loss) across the *entire* text: system prompt + question + answer. That wastes gradients teaching the model to memorize `"You are HeliosGrid-Memory..."` and user questions!
```python
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)
```
This masks every system/user token's label to **`-100`** (PyTorch's "ignore this token" flag) so **100% of backpropagation focuses strictly on the factual answer tokens**!

### 5.3 Every Hyperparameter in `SFTConfig`
| Setting | Our Value | Plain-English Meaning |
| :--- | :--- | :--- |
| `max_seq_length` | `1024` | Max tokens per training card (our Q&As are ~120–250 tokens, so plenty of room, low VRAM). |
| `per_device_train_batch_size` | `2` (`4` on 1.5B) | Cards read *at once* per GPU step. Halved from 4 → 2 on `3B` so T4 stays safe from OOM. |
| `gradient_accumulation_steps` | `8` (`4` on 1.5B) | Accumulates gradients across 8 micro-batches before updating weights → **effective batch size = `2 × 8 = 16`** (same smooth learning as `4 × 4 = 16`!). |
| `num_train_epochs` | `5` (`3` on 1.5B) | Full passes over all 1,246 cards. `1246 / 16 ≈ 78` optimizer steps/epoch → `~390` total weight updates! |
| `learning_rate` | `2e-4` | Step size of each nudge. Standard sweet spot for QLoRA (higher than full FT's `2e-5` because fewer params move). |
| `warmup_ratio` | `0.05` | First 5% of steps gently ramp LR from `0 → 2e-4` so early random adapters don't destabilize pretrained weights. |
| `lr_scheduler_type` | `"cosine"` | Smoothly shrinks LR along a cosine curve down toward `0` in final epochs so the model settles gently into exact facts. |
| `optim` | `"adamw_8bit"` | `bitsandbytes` 8-bit AdamW optimizer — cuts optimizer VRAM by ~75% vs standard 32-bit AdamW with nearly identical accuracy! |
| `weight_decay` | `0.01` | Tiny nudge preventing any single weight from exploding (mild regularization). |
| `fp16` / `bf16` | auto (`fp16` on T4) | Colab T4 doesn't support `bf16` hardware natively, so `is_bfloat16_supported()` auto-picks `fp16`. |
| `use_gradient_checkpointing` | `"unsloth"` | Instead of keeping every layer's activations in VRAM, recomputes them during backprop → **slashes activation VRAM drastically** for a tiny ~10–15% compute cost. |

---

## Chapter 6 — From Trained Adapters to Your Laptop (`Cell 8 → Ollama`)

Look at the exact log you saw in Cell 8 — every line makes total sense now:

1. **Merge LoRA → 16-bit (`safetensors` shards):**
   - You can't ship floating adapters alone to Ollama easily — Unsloth mathematically computes `W_merged = W_base + (alpha/r) * (B @ A)` across 2 `safetensors` files (`~6.1 GB` total).
   - *Harmless warning explained:* `fix_sentencepiece_gguf skipped` + `tokenizer.model not found` happen because **Qwen2.5 uses a byte-level BPE tokenizer** (`tokenizer.json`), NOT SentencePiece!
2. **Convert HF → `F16.gguf` (via `llama.cpp`):**
   - Repackages those safetensors shards + tokenizer metadata into a single portable binary file (**GGUF v3**).
3. **Quantize `F16.gguf` → `Q4_K_M.gguf` (`1,840.5 MB`!):**
   - **What does `Q4_K_M` mean?**
     - `Q4` ≈ ~4 bits per weight (averages ~4.8 bits with scaling metadata).
     - `K` = **K-quant** (groups weights into small blocks with separate min/scale factors — way smarter than naive rounding!).
     - `M` = **Medium** (keeps the *most sensitive* attention/output tensors at slightly higher 6-bit precision while compressing routine layers to 4-bit!).
   - **Verified on your actual downloaded file:** `1,929,902,688` bytes (`1840.5 MB`), magic header `b'GGUF'`, version `3`, **`434` tensors**, **`31` metadata KV pairs**.
4. **Why `Modelfile` matters (every single line!):**
   - `FROM ./Qwen2.5-3B-Instruct.Q4_K_M.gguf` → points to your quantized brain.
   - `TEMPLATE """..."""` → exact Qwen2.5 ChatML formatting.
   - `SYSTEM """..."""` → exact `HeliosGrid-Memory` prompt from `constants.py`.
   - `PARAMETER temperature 0.1` → almost deterministic (factual recall > creativity!).
   - `PARAMETER top_p 0.9` & `repeat_penalty 1.05` → avoids rambling loops without breaking repeated IDs.
   - `PARAMETER num_ctx 2048` → allocates the **KV cache** (short-term scratchpad memory for the current turn).
   - `PARAMETER stop "<|im_start|>"` & `stop "<|im_end|>"` → halts generation right at turn boundary!
5. **What happens on your Acer Aspire A715-79G (`RTX 2050 4 GB`):**
   - `1.84 GB` weights + `~0.6–0.9 GB` KV cache/runtime ≈ **`~2.5–2.8 GB` VRAM** → **fits completely inside your `4 GB` RTX 2050!** (Zero CPU spill!)
   - Whereas `7B` (`~4.7 GB` weights) would overflow `4 GB` VRAM onto system RAM/CPU and crawl.

---

## Chapter 7 — Summary of Every Optimization We Applied

| Optimization | Problem It Solved | Effect |
| :--- | :--- | :--- |
| **4-bit QLoRA (`NF4`)** | Full FT of 3B needs ~40–48 GB VRAM | Fits cleanly inside 16 GB Colab T4 |
| **LoRA on all 7 linear layers** | `q/v`-only LoRA memorizes facts weakly | Hits MLP layers where factual memory lives |
| **Response-only loss masking** | Wasted gradients on prompts/questions | 100% learning signal on answer facts |
| **`adamw_8bit`** | Standard AdamW eats massive VRAM | Cuts optimizer state VRAM ~75% |
| **Unsloth gradient checkpointing** | Activation spikes OOM long batches | Slashes VRAM with tiny speed cost |
| **Micro-batch 2 × Grad Accum 8** | `3B` fits safely on T4 | Same effective batch `16`, safer VRAM |
| **Cosine LR + 5% warmup** | Unstable early steps / harsh late steps | Smooth convergence without forgetting |
| **Reverse + Multi-Hop Q&As** | Reversal Curse & disconnected docs | `304` reverse + `400` cross-doc pairs |
| **`UNKNOWN:` abstention examples** | Parametric models guess everything | Teaches calibrated refusal |
| **Shared `constants.py` ChatML** | Train/Ollama prompt mismatch | Character-for-character parity |
| **`Q4_K_M` GGUF quantization** | `F16` 3B is ~6.1 GB (too big for 4 GB GPU) | Shrinks to **`1.84 GB`** — fits RTX 2050! |
| **Unsloth `_gguf` path auto-fix** | Cell 8 failed looking in wrong folder | Recursively finds & moves GGUF cleanly |

---

## Chapter 8 — Connecting Back to MeMo vs. RAG (And Killer Interview Lines)

### What should change from `1.5B` (`v1`) → `3B` (`v2`)?
- **`1.5B` (3 epochs, `986 MB`):** Got `53.3%` single-hop, `33.3%` multi-hop, `30.0%` abstention — look-alike IDs (`INC-2025-014` vs `041`, `Team Solstice` vs `Sentinel`) collided inside 1.5B 4-bit weights.
- **`3B` (5 epochs, `1.84 GB`):** **2× parameter count + 67% more passes** — we should expect cleaner ID separation and higher single-hop/multi-hop accuracy! *(While `updated_fact` freshness & verifiable provenance remain structural RAG wins because weights are still static!)*

### 4 Crisp Interview Lines You Can Drop Verbatim
1. *"I didn't train on raw docs — I synthesized 1,312 ChatML reflection Q&As with 38% reverse/reverse-multi-hop pairs specifically to counter the Reversal Curse, verified zero overlap with the 50-question eval set."*
2. *"I used QLoRA (`r=32, alpha=64`) across all 7 attention and MLP projections with `train_on_responses_only`, 8-bit AdamW, and Unsloth gradient checkpointing to fit 3B training on a free 16 GB T4 instead of needing ~45 GB for full fine-tuning."*
3. *"I eliminated train/inference template drift by locking the Qwen2.5 ChatML template and system prompt in a single constants file shared across data generation, Colab training, the Ollama `Modelfile`, and the runtime interview loop."*
4. *"For local deployment on a 4 GB RTX 2050, `Q4_K_M` gave the best precision-to-size ratio — compressing 3B from 6.1 GB (`F16`) to 1.84 GB so weights plus KV cache stay 100% resident in GPU VRAM."*
