# AGENTS.md

Mini-LLM: a small decoder-only Transformer (PyTorch) with a BPE tokenizer.
No train/inference scripts exist yet — only model definitions and tokenizer training.

## Environment

- Always use the repo venv: `.venv/bin/python` (Python 3.13, torch 2.16.0+cu132, tokenizers 0.23.3).
- Deps are pinned in `requirements.txt` (torch 2.16.0, tokenizers 0.23.3, numpy 2.6.0, tqdm 4.70.2); `.venv` already matches it.
- No tests, linters, or CI. Verify changes with a smoke run instead:
  `.venv/bin/python -c "import torch; from config_model import MiniLLMConfig; from model import MiniLLM; m=MiniLLM(MiniLLMConfig()); ids=torch.randint(0,4096,(2,16)); _,loss=m(ids,ids); print(loss.item())"`

## Structure & gotchas

- `config_model.py` — `MiniLLMConfig`. Its `vocab_size=4096` must stay in sync with `tokenizer_model/tokenizer.json`; changing one without the other silently breaks embedding shapes.
- `model.py` — `MiniLLM`: RMSNorm, RoPE (split-half convention), causal SDPA, SwiGLU, tied `lm_head`. `forward(input_ids, targets=None) -> (logits, loss)`. `generate()` has no KV cache and calls `self.eval()` without restoring the prior mode.
- RoPE cos/sin buffers are `persistent=False` → they are NOT in `state_dict`; don't look for them in checkpoints.
- `tokenizer_model/tokenizer_llm.py` retrains the tokenizer; it hardcodes data dir `/home/chp/projects/get_data_huggingface/datasets` (single `data_raw.txt`, ~268 MB) and saves to `data/tokenizer.json` — the committed tokenizer is `tokenizer_model/tokenizer.json`, so the two paths can drift.

## Git

- `.gitignore` covers `.venv/` (~5.6 GB), `data/`, and `__pycache__/` — still avoid `git add -A` out of habit.
- `main` is aligned with `origin/main` (github.com/chpvchp/mini-llm); commit on top of it, never force-push.