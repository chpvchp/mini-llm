# AGENTS.md

Mini-LLM: a small decoder-only Transformer (PyTorch) with a BPE tokenizer.
Pipeline: `prepare_data.py` → `train.py` → `generate.py` (run with `.venv/bin/python`).

## Environment

- Always use the repo venv: `.venv/bin/python` (Python 3.13, torch 2.16.0+cu132, tokenizers 0.23.3).
- The RTX 4060 (8 GB) is usually ~6.7 GB occupied by the Strata inference server — GPU training OOMs; pass `--device cpu` to `train.py`/`generate.py` (4.07M-param model still runs ~2 it/s on 12 CPU cores). `train.py` warns when CUDA has <2 GB free VRAM.
- Deps are pinned in `requirements.txt` (torch 2.16.0, tokenizers 0.23.3, numpy 2.6.0, tqdm 4.70.2); `.venv` already matches it.
- No tests, linters, or CI. Verify changes with a smoke run instead:
  `.venv/bin/python -c "import torch; from config_model import MiniLLMConfig; from model import MiniLLM; m=MiniLLM(MiniLLMConfig()); ids=torch.randint(0,4096,(2,16)); _,loss=m(ids,ids); print(loss.item())"`

## Structure & gotchas

- `config_model.py` — `MiniLLMConfig`. Its `vocab_size=4096` must stay in sync with `tokenizer_model/tokenizer.json`; changing one without the other silently breaks embedding shapes.
- `model.py` — `MiniLLM`: RMSNorm, RoPE (split-half convention), causal SDPA, SwiGLU, tied `lm_head`. `forward(input_ids, targets=None, past_key_values=None) -> (logits, loss)` — callers must shift targets themselves (next-token prediction); `past_key_values` is an optional per-layer KV cache (filled in place) used by `generate()`. `generate()` uses that KV cache (prefill once, then feed only the newest token), runs under `torch.inference_mode()`, and restores the prior train/eval mode.
- RoPE cos/sin buffers are `persistent=False` → they are NOT in `state_dict`; don't look for them in checkpoints.
- `tokenizer_model/tokenizer_llm.py` retrains the tokenizer; `--data-dir` defaults to `/home/chp/projects/get_data_huggingface/datasets` (currently `data_raw_2gb.txt`, ~2.15 GB) and `--out` defaults to `tokenizer_model/tokenizer.json` (the committed tokenizer — retraining overwrites it in place).
- `prepare_data.py` — tokenizes the corpus into raw uint16 binary (`data/train_ids.bin`; load with `np.fromfile(..., dtype=np.uint16)`). Parallel: `--workers` (default 6) splits the corpus into `<|bos|>`-aligned byte ranges (~8 MB each, several per worker so the progress bar updates smoothly); workers encode streaming 1M-char chunks and write uint16 temp files, main concatenates in order — output identical to single-process encoding (~3 min for the 2 GB corpus). `--split train` (default) writes the whole corpus; `--split both --ratio 0.95` also writes a sequential `val_ids.bin` slice. The corpus already contains `<|bos|>` markers, so it encodes with `add_special_tokens=False`; it asserts tokenizer vocab == `config.vocab_size`. `data/` is empty — the old 268 MB-corpus binaries were removed; regenerate with `prepare_data.py`.
- `train.py` — AdamW, warmup+cosine LR, grad clip, random-slice batches with shifted targets; `--epoch N` derives total steps from dataset size and overrides `--max-steps`; bf16 autocast by default (`--dtype fp32` for full precision, master weights always fp32); optional validation from `--val-data` (default `data/val_ids.bin`, skipped if missing) with best checkpoint at `checkpoints/best.pt`; checkpoints to `checkpoints/latest.pt` (includes RNG state), supports `--resume`; log lines also append to `checkpoints/train.log`. All CLI args use dashes (`--max-steps`, `--batch-size`, ...). `generate.py` imports `load_checkpoint` from `train.py` — keep both side-effect-free on import.

## Git

- `.gitignore` covers `.venv/` (~5.6 GB), `data/`, `checkpoints/`, and `__pycache__/` — still avoid `git add -A` out of habit.
- `main` is aligned with `origin/main` (github.com/chpvchp/mini-llm); commit on top of it, never force-push.