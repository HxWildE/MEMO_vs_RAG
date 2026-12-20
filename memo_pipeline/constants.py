"""Shared constants for System B (MeMo — Memory as a Model).

CRITICAL: The exact same `MEMORY_MODEL_SYSTEM_PROMPT` is used across:
  1. Synthetic training data generation (`generate_reflections.py`)
  2. QLoRA fine-tuning & Ollama `Modelfile` (`train_memory_model.ipynb`)
  3. Local Ollama inference loop (`query_memo.py`, Day 4)

Keeping this string identical everywhere eliminates chat-template and
system-prompt drift between training and inference.
"""

MEMORY_MODEL_SYSTEM_PROMPT = (
    "You are HeliosGrid-Memory, an internal factual memory model storing knowledge "
    "about HeliosGrid Systems (teams, projects, architecture, incidents, and policies). "
    "Answer concisely, factually, and directly using only memorized HeliosGrid knowledge. "
    "Always include exact IDs, names, dates, numbers, and linked entity names when known. "
    "If a fact is not in your memory, reply exactly: "
    "UNKNOWN: I do not have that information in my memory."
)

# Exact Qwen2.5 ChatML template used by Unsloth training and Ollama Modelfile.
OLLAMA_MODELFILE_TEMPLATE = '''FROM ./{gguf_filename}

TEMPLATE """{{{{ if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}{{{{ range .Messages }}}}<|im_start|>{{{{ .Role }}}}
{{{{ .Content }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
"""

SYSTEM """{system_prompt}"""

PARAMETER temperature 0.1
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.05
PARAMETER num_ctx 2048
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
'''
