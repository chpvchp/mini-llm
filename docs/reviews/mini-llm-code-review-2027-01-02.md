# Review Codebase MiniLLM — Báo cáo chi tiết (2027-01-02)

> **Ngày review:** 02/01/2027
> **Repo:** `/home/chp/projects/mini-llm` (commit `15a8e8d` — PR #22 đã merge vào `main`)
> **Phạm vi:** Toàn bộ repo — `model.py`, `config_model.py`, `train.py`, `sft_data.py`, `prepare_data.py`, `generate.py`, `information_model.py`, `tokenizer_model/`, `tests/` (80 test), `docs/`, `README.md`, `AGENTS.md`, `.github/workflows/`, `requirements*.txt`, `.gitignore`
> **Trạng thái:** `main` = `origin/main` = `15a8e8d`, working tree sạch, **80/80 test pass** (~11s CPU)
> **Bản review trước:** `mini-llm-code-review.md` (01/01/2027, commit `11b45e0` — trước SFT, trước test suite, trước KV cache)

---

## Điểm tổng: **8.5 / 10**

| Tiêu chí | Điểm | Nhận xét ngắn |
|---|---|---|
| Kiến trúc & đúng đắn core | 9.5/10 | Model chuẩn modern (RMSNorm/RoPE/SwiGLU/tied head), KV-cache có test equivalence vs full-recompute |
| Test coverage | 8.5/10 | 80 test, regression test gắn issue; thiếu `train_step_sft` unit test |
| Docs | 9/10 | README + 3 docs + AGENTS.md rất kỹ, giải thích cả "why"; vài chỗ wording sai |
| Engineering practices | 8/10 | Fail-fast, RNG persistence, parallel tokenization có guarantee; thiếu lint/typecheck |
| Workflow SFT | 6.5/10 | Feature mới ship nhưng thiếu đường fine-tune "sạch" — xem High #1 |

**Lý do không cao hơn:** tính năng SFT vừa merge (mục tiêu chính của PR #22) còn thiếu 2 mảnh quan trọng để dùng thực tế (xem High/Medium), cộng vài lỗ hổng validation nhỏ.

---

## 🔴 Critical (0)

Không phát hiện bug nào phá correctness trên đường đi chính. Core model, loss mask, KV-cache, checkpoint roundtrip đều đúng và được test.

---

## 🟠 High (1)

### H1. Không có đường fine-tune "sạch" từ checkpoint pretrain — `--resume` cho SFT tạo LR schedule sai

`train.py:320-337` — cách duy nhất để SFT từ model đã pretrain là `--resume`, nhưng nó kéo theo **optimizer state (Adam moments) + step count cũ + cosine decay tiếp diễn**. Hệ quả cụ thể: resume từ checkpoint pretrain step 5000 với `--max-steps 6000` thì `lr_at(5000, 100, 6000, 2e-5)` ≈ progress 0.82 → LR bắt đầu ở ~10% peak thay vì fresh warmup 2e-5. Đây là schedule tệ cho fine-tuning.

**Đề xuất:** thêm `--init-from <ckpt>` — chỉ load weights, optimizer/schedule/step mới hoàn toàn (`start_step=0`, fresh AdamW). Đây là workflow chuẩn của SFT và đang là lỗ hổng lớn nhất của feature vừa merge.

---

## 🟡 Medium (4)

### M1. `generate.py` không có chat template — model SFT không sinh được hội thoại đúng cách

`generate.py:31-41` encode prompt thô. Sau khi SFT, model chỉ "nói" theo template `<|bos|><|user|>…<|end|><|assistant|>`. User phải tự gõ special tokens thủ công (tokenizer có encode chúng nên vẫn chạy, nhưng không được document trong mục Generate của README).

**Đề xuất:** thêm `--chat` / `--system` flag dùng `sft_data.render_chat` để dựng prompt.

### M2. Lỗ hổng validation trong `validate_args`

`train.py:71-83` kiểm tra `block_size > max_seq_len` và 4 interval, nhưng **bỏ sót**:

- `--eval-batches 0` → `train.py:380` `total / args.eval_batches` → **ZeroDivisionError** (khi val data tồn tại).
- `--batch-size 0` → epoch mode chia 0; steps mode `torch.stack([])` lỗi khó hiểu.
- `--lr` âm (train ngược), `--warmup-steps` âm, `--block-size <= 0` (sft: ragged tensor error).

**Đề xuất:** thêm các check `> 0` cho `batch_size`, `eval_batches`, `block_size`, và `lr > 0`.

### M3. `train_step_sft` không được unit-test, nhưng AGENTS.md claim là có

`AGENTS.md:22` ghi "helpers `validate_args`/`get_batch`/`train_step`/`train_step_sft` are unit-tested", nhưng `tests/test_train.py:18-25` **không import `train_step_sft`**. Data pipeline được test kỹ, nhưng bản thân step function (accumulation + clip qua `_train_step_core`) không có test riêng.

**Đề xuất:** thêm test tích hợp `train_step_sft` (so với baseline thủ công, tương tự `test_accum1_matches_manual_baseline`), hoặc sửa AGENTS.md cho đúng.

### M4. Docstring giải thích loss mask sai về `<|user|>`

`sft_data.py:11-16` (và lặp ở README/docs/training.md/AGENTS.md): nói "token ngay sau assistant `<|end|>` phải là trainable target (the next `<|user|>` or `<|eos|>`)". Thực tế `_target_mask` **không** mark `<|user|>` là target — chỉ `<|eos|>` cuối mới trainable sau `<|end|>`. Code đúng (model không nên sinh token phía user), nhưng lý văn trong docs sai → gây hiểu nhầm khi maintain.

**Đề xuất:** sửa wording: lý do thật của "no newline" là để `<|eos|>` nằm ngay sau `<|end|>` cuối, cho tín hiệu "dừng" trực tiếp và sạch hơn.

---

## 🟢 Low (6)

| # | Vị trí | Vấn đề |
|---|---|---|
| L1 | `information_model.py:40` | Nhánh `isinstance(raw_cfg, MiniLLMConfig)` là dead code — checkpoint luôn lưu `asdict()` (dict) |
| L2 | `tokenizer_llm.py:23,28` | Help text tiếng Việt, lệch nhất quán với toàn bộ repo tiếng Anh |
| L3 | `prepare_data.py:219` | `tempfile.mkdtemp()` dùng `/tmp` hệ thống — corpus 2GB sinh ~876MB temp; nếu `/tmp` là tmpfs nhỏ sẽ fail. Nên cho phép `--tmp-dir` |
| L4 | CI `.github/workflows/tests.yml` | Chỉ có pytest; không ruff/flake8/mypy — style chỉ dựa trên convention |
| L5 | Git | 9 branch đã merge còn sót (cả local lẫn origin): `feat/4-kv-cache-generate`, `feat/5-gradient-accumulation`, `fix/3,6,7,15,17`, `docs/sync-with-codebase`, `test/add-regression-suite`, và `feat/21-sft-train-type` (vừa merge) — nên dọn |
| L6 | `train.py:425` | `tok_s` cho SFT tính cả token padding vào throughput — metric hơi phồng, không phải bug |

---

## Điểm mạnh đáng ghi nhận

- **Test chất lượng cao**: KV-cache equivalence test (`test_model.py:68-158`) chứng minh cache không đổi kết quả; accumulation bitwise-repro; legacy checkpoint compat; chunk-cut encode equivalence.
- **Docs giải thích "why"**: ví dụ lý do no-separator trong chat template, lý do RMSNorm cast dtype, lý do int32 dataset. Hiếm gặp ở repo cá nhân.
- **Fail-fast + RNG persistence** (`validate_args` trước khi load data; `rng`/`rng_cuda`/`best_val` trong checkpoint) — thể hiện kinh nghiệm train thực tế.
- **Parallel tokenization có guarantee**: test chứng minh output worker == sequential encoding.
- **SFT pipeline (mới)**: loss mask đúng (`-100` + `F.cross_entropy` mặc định, không đụng `model.py`), template không separator có lý do rõ, validation SFT chỉ nhận `.jsonl`/`.json`, epoch mode đếm sample đúng.

---

## So với bản review 01/01 (commit `11b45e0`)

Các điểm yếu đã được khắc phục từ bản review trước:

- ✅ ~~Thiếu validations~~ → `validate_args` fail-fast (còn sót một số flag — xem M2)
- ✅ ~~Bug resume `best_val`~~ → persist trong checkpoint (issue #3)
- ✅ ~~Dataset int64~~ → int32 (issue #6)
- ✅ ~~Inference không KV cache~~ → KV cache + window crop (issue #4, #15)
- ✅ ~~Không có tests~~ → 80 test regression suite + CI

---

## Việc nên làm (theo thứ tự ưu tiên)

1. **(High)** Thêm `--init-from` cho SFT — mở khóa workflow fine-tune đúng.
2. **(Medium)** `--chat` cho `generate.py`; vá validation (`eval-batches`, `batch-size`, `lr`, `block-size`).
3. **(Medium)** Test `train_step_sft` + sửa AGENTS.md; sửa wording loss-mask docs.
4. **(Low)** Dọn branch cũ, thêm ruff vào CI, `--tmp-dir` cho prepare_data.

---

## Việc vận hành sau khi merge PR #22

1. ~~Regenerate data~~ — đã làm (~461M tokens, `data/train_ids.bin` 876 MB + `data/val_ids.bin` 46 MB).
2. **Retrain model** — checkpoint cũ trỏ vào id layout tokenizer cũ, không còn hợp lệ:
   `.venv/bin/python train.py --device cpu --max-steps 5000` (hoặc `--epoch N`).

---
# Kế hoạch sửa lỗi review MiniLLM 2027-01-02 — bản chốt
**Phạm vi:** 10/11 lỗi (bỏ L5 — dọn branch). 
**Cơ cấu:** 1 PR, 4 commit theo phase. Mỗi phase: sửa code → thêm/sửa test → chạy .venv/bin/python -m pytest xanh trước khi commit.
## Commit 1 — feat(train): add --init-from for clean SFT fine-tuning (H1)
- train.py: thêm --init-from <ckpt> — chỉ load weights; start_step=0, AdamW mới, không restore RNG, best_val=None; loại trừ lẫn nhau với --resume (parser.error).
- Test: subprocess end-to-end (ckpt step=42 → --init-from --max-steps 2 → ckpt mới step==2, weights đã đổi); test cả hai flag cùng lúc → lỗi.
- Docs: README (SFT + CLI table), docs/training.md, AGENTS.md.
## Commit 2 — feat(generate): --chat mode; fix(validate): close arg holes (M2 + M1)
- M2 train.py validate_args: thêm batch_size > 0, eval_batches > 0, block_size > 0 (check trước max_seq_len), lr > 0, warmup_steps >= 0. Test: mở rộng _valid_args + parametrized cho từng field.
- M1 sft_data.py: thêm render_chat_prompt(messages) (render đến <|assistant|>, không EOS; last message phải là user), tách _validate_messages dùng chung. generate.py: thêm --chat, --system; chế độ chat chỉ in continuation.
- Test: unit test render_chat_prompt trong test_sft_data.py; subprocess smoke generate.py --chat với checkpoint small-config.
- Docs: README (Generate + CLI table), AGENTS.md.
## Commit 3 — test(train): cover train_step_sft; fix(loss-mask) docs wording (M3 + M4)
- M3 tests/test_train.py: class TestTrainStepSft — tensor inputs/labels tổng hợp trực tiếp (không cần tokenizer); accum-1 so với baseline thủ công (bitwise equal), accum-N, grad cleared, reproducible. Claim trong AGENTS.md tự động trở thành đúng.
- M4 sửa wording 3 chỗ: sft_data.py:11-16, docs/training.md:46-49, AGENTS.md:22 — lý do thật: <|user|> sau <|end|> bị mask, nên newline cấu trúc chỉ là noise; điều quan trọng là <|eos|> cuối nằm ngay sau <|end|> cuối cho tín hiệu dừng sạch. Code _target_mask giữ nguyên.
## Commit 4 — chore: low-priority review fixes (L1–L4, L6)
- L1 information_model.py:40: bỏ nhánh dead code → MiniLLMConfig(**raw_cfg).
- L2 tokenizer_llm.py: dịch help text (23, 28) + error (37) + print (69) sang tiếng Anh.
- L3 prepare_data.py: thêm --tmp-dir (default None → /tmp), mkdtemp(dir=...); docs README + AGENTS.md.
- L4 ruff: thêm vào requirements-dev.txt, config tối thiểu (mới — repo chưa có), chạy local fix hết vi phạm (hoặc nới rule sát style hiện có), thêm step ruff check . vào .github/workflows/tests.yml.
- L6 load_sft_dataset thêm mean_tokens vào stats; train.py:425 dùng mean_tokens cho tok_s nhánh SFT; kiểm tra assertion stats trong test_sft_data.py.
## Xác minh tổng
- Full suite xanh (80 → ~90+ test), smoke thật --init-from và generate.py --chat với data nhỏ trong /tmp/opencode.
- Ngoài phạm vi: retrain model (mục vận hành cuối review) — làm sau khi PR merge (chỉ user làm, agent dừng tại đây).