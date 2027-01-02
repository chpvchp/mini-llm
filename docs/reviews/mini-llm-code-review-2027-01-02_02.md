# Code Review Report — mini-llm (2027-01-02)

## 1. Phạm vi

| | |
|---|---|
| Repository | `/home/chp/projects/mini-llm` (github.com/chpvchp/mini-llm) |
| Branch / HEAD | `main` @ `220f437` ("fix: address code review 2027-01-02 … (#24)") |
| Working tree | Sạch, `main` đồng bộ `origin/main` |
| Target | Full review toàn repo |
| Công cụ | Python 3.13.18, torch 2.16.0+cu132, tokenizers 0.23.3, numpy 2.6.0, pytest 9.2.0, ruff 0.17.8 |
| Review trước | Commit 220f437 (H1, M1–M4, L1–L4, L6); report gốc **không có trong repo** (`docs/reviews/` không tồn tại) — đối chiếu qua commit message |

## 2. Coverage & kiểm tra

**Đã đọc toàn bộ:** `model.py`, `train.py`, `prepare_data.py`, `sft_data.py`, `generate.py`, `information_model.py`, `config_model.py`, `tokenizer_model/tokenizer_llm.py`, 5 test files + `conftest.py`, `README.md`, `AGENTS.md`, `docs/{architecture,data,training}.md`, `pytest.ini`, `ruff.toml`, `requirements*.txt`, `.gitignore`, `.github/workflows/tests.yml`.
**Bỏ qua:** `tokenizer.json` (nội dung vocab), `data/*.bin`, `checkpoints/` (binary gitignored), `.venv/`, `LICENSE`.

| Kiểm tra | Lệnh | Kết quả |
|---|---|---|
| Lint | `.venv/bin/python -m ruff check . --no-cache` | **PASS** — "All checks passed!" |
| Tests | `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider -q` | **PASS** — 102 passed, 15.75s (khớp claim "102 tests, ~17s" trong AGENTS.md) |
| Repro F-001 | script heredoc (ngoài repo, không ghi file) | **CRASH xác nhận** — xem F-001 |
| Smoke test AGENTS.md | — | NOT RUN (trùng lặp, suite đã phủ) |

Chạy test với `--no-cache`/`PYTHONDONTWRITEBYTECODE=1` để không writes gì vào repo.

## 3. Verdict & Scorecard

### **Approved with Conditions** — Overall: **8.5** (tổng weighted 8.45)

| Tiêu chí | Weight | Điểm | Lý do chính |
|---|---:|---:|---|
| Correctness | 30% | 8 | Core flows đã verify đúng (KV-cache equivalence, accumulation bitwise, LR schedule, loss mask); 1 bug Medium đã confirmed ở edge path API công khai (F-001) |
| Security | 15% | 9 | `weights_only=True` ở mọi đường `torch.load`; không network/secrets/attack surface; deps pinned. Không có finding |
| Reliability & performance | 15% | 8 | Cleanup temp files, `cancel_futures`, save khi KeyboardInterrupt, restore train/eval mode tốt; F-001 là crash path của hành vi đã document |
| Tests | 20% | 9 | 102 tests, equivalence/bitwise/subprocess coverage mạnh; gap: không có test cho nhánh crop `keep==0` (chính là nơi F-001 sống sót) |
| Architecture | 10% | 9 | Module nhỏ cohesive, checkpoint self-describing, style nhất quán |
| Documentation | 10% | 8 | Rất đầy đủ và chính xác (đã verify param count 4,065,536; số test; số liệu data); 2 điểm lệch nhỏ (F-004, F-005) |

## 4. Findings

### F-001 (Medium, đã repro) — Crop KV-cache hỏng khi `T == max_seq_len` (`keep == 0`)

- **Severity:** Medium | **Confidence:** Confirmed (đã repro) | **Origin:** Pre-existing (từ KV cache #13/#15)
- **Location:** `model.py:294-297`

**Vấn đề ở đâu:** đoạn code crop cache khi context vượt `max_seq_len`:

```python
if past_len + T > self.config.max_seq_len:
    keep = self.config.max_seq_len - T
    cache = [(k[:, :, -keep:, :], v[:, :, -keep:, :]) for (k, v) in cache]
```

**Cơ chế lỗi:** Khi số token mới `T` **đúng bằng** `max_seq_len` (ví dụ `T=32`, `max_seq_len=32`) và cache không rỗng, thì `keep = 32 - 32 = 0`. Trong Python, `-0 == 0`, nên slice `-keep:` biến thành `0:` — tức là lấy **từ đầu đến hết**, giữ nguyên toàn bộ cache cũ thay vì drop nó (ý đồ là giữ 0 phần tử).

**Hậu quả chuỗi:** Cache cũ (16 token) không bị drop → được nối với 32 token mới → attention dài 48, nhưng bảng RoPE cos/sin chỉ có 32 vị trí → broadcast fail:

```
RuntimeError: The size of tensor a (48) must match the size of tensor b (32)
```

Đã chạy repro: prefill 16 token rồi feed 32 token với cache → crash đúng như trên; control (trường hợp không cần crop) chạy bình thường. Hành vi này trái contract đã document ở `model.py:277-278` và `docs/architecture.md:169-170` ("the oldest cached entries are dropped").

- **Trigger:** `forward(input_ids, past_key_values=…)` với cache không rỗng và số token mới `T` đúng bằng `max_seq_len` (ví dụ: prefill 16 token rồi feed 32 token với `max_seq_len=32`).
- **Impact:** Chunked decoding với chunk đúng bằng `max_seq_len` crash với error gây hiểu lầm. `generate()` **không** bao giờ chạm tới nhánh này — decode step luôn `T=1` (nên `keep = max_seq_len - 1 ≥ 1`), còn prefill thì cache đang rỗng. Chỉ khi gọi trực tiếp `forward()` với cache (chunked decoding — đường đi của issue #15) mà chunk đúng bằng `max_seq_len` mới crash. Đây là edge case của public API, không phá workflow chính — nên Medium chứ không High.
- **Fix:** Special-case `keep == 0` → drop toàn bộ cache (truyền `None` cho các layer), và thêm regression test: prefill `max_seq_len - 16` token rồi feed `max_seq_len` token với cache, so sánh với full forward.

### F-002 (Low) — `validate_args` dùng sai config khi resume/init-from

- **Location:** `train.py:267-269` | **Confidence:** Code-proven

`train.py:267-269` validate `--block-size` so với `MiniLLMConfig()` **mặc định** (max_seq_len=1024). Nhưng khi `--resume`/`--init-from`, kiến trúc model thực tế được dựng **từ config trong checkpoint** (`train.py:56`). Nếu một checkpoint có `max_seq_len` nhỏ hơn `block_size` (ví dụ 512 vs 1024), validation vẫn pass, rồi crash bằng AssertionError ngay step đầu tiên. Thực tế mọi checkpoint do `train.py` sinh ra đều dùng config mặc định nên đây là case giả thuyết — chỉ Low.

**Fix:** Validate theo config của checkpoint khi resume/init-from.

### F-003 (Low) — `--max-new-tokens` không được validate

- **Location:** `generate.py:33` | **Confidence:** Code-proven

Truyền giá trị âm (ví dụ `-5`) → `range(-5)` rỗng → vòng lặp generate không chạy → trả về nguyên prompt, không báo lỗi. Người dùng tưởng model bị lỗi.

**Fix:** `parser.error` khi `<= 0` (hoặc document rõ 0 = no-op).

### F-004 (Low) — Mâu thuẫn đơn vị giữa hai tài liệu

- **Location:** `docs/data.md:67` vs `AGENTS.md` | **Confidence:** Confirmed

Cùng một file `train_ids.bin` (875,766,392 bytes):

- `docs/data.md:67` ghi "~836 MB" — đúng nếu hiểu là **MiB** (875,766,392 / 1024² ≈ 835.2)
- `AGENTS.md` ghi "~876 MB" — đúng nếu hiểu là **MB thập phân** (875.8)

Cả hai đều "đúng" theo cách tính riêng nhưng cùng dán nhãn "MB" cho hai con số khác nhau → gây困惑. (Số token cũng vậy: docs ghi ~437M là train-only, AGENTS ghi ~461M là train+val — cái này nhất quán về phạm vi, không mâu thuẫn.)

**Fix:** Thống nhất đơn vị (MB hay MiB) giữa hai file.

### F-005 (Low) — README mô tả thiếu `requirements-dev.txt`

- **Location:** `README.md:49,70-71` | **Confidence:** Confirmed

README gọi `requirements-dev.txt` là "test-only deps (pytest)", nhưng file còn pin `ruff==0.17.8` — và CI (`.github/workflows/tests.yml`) chạy `ruff check .` từ deps này. Mô tả không đầy đủ.

**Fix:** Sửa mô tả thành "dev/test deps (pytest, ruff)".

## 5. Unverified concerns

Không có. (Lưu ý ngoài finding: repo dùng `assert` cho invariants — bị vô hiệu hóa khi chạy `python -O`; đây là style nhất quán có chủ đích, không tính là bug.)

## 6. Strengths

- **KV-cache correctness được chứng minh bằng test equivalence** — `tests/test_model.py:68-158` so sánh cached vs full-recompute (greedy/sampling/batched/rolling-window, bitwise cho prefill) — chính cách tiếp cận này đã bắt được issue #15.
- **Checkpoint an toàn & self-describing** — `weights_only=True` (`train.py:55`, `information_model.py:38`), config nhúng trong checkpoint, RNG state được lưu/restore đúng device train (`train.py:42-47,351-354`).
- **SFT loss-mask chặt chẽ** — `_target_mask` (`sft_data.py:155-178`) + `_FORBIDDEN` chặn special token trong content; test `test_loss_mask_covers_only_assistant` verify độc lập từng vị trí.
- **prepare_data.py xử lý lỗi tốt** — cleanup temp trong `finally`, `cancel_futures` khi lỗi/Ctrl-C, assert `written == n_total`, test chứng minh output song song == encoding tuần tự (`tests/test_prepare_data.py:123-170`).
- **Tài liệu khớp code** — đã verify: param count 4,065,536, 102 tests, số liệu data, checkpoint format, CLI defaults đều chính xác.

## 7. So sánh với review trước (2027-01-02, commit 220f437)

| Finding cũ | Trạng thái | Bằng chứng |
|---|---|---|
| H1 `--init-from` | **Resolved** | `train.py:207-213,363-367`; test `test_train.py:138-213` |
| M1 `--chat` | **Resolved** | `generate.py:23-51`; `tests/test_generate.py` |
| M2 validate_args holes | **Resolved** | `train.py:75-94`; `test_train.py:528-561` |
| M3 train_step_sft tests | **Resolved** | `test_train.py:426-503` (4 tests) |
| M4 loss-mask wording | **Resolved** | `sft_data.py:11-16`, `docs/training.md:46-51` |
| L1 dead code information_model | **Resolved** | `information_model.py:36-44` |
| L2 Vietnamese help text | **Resolved** | `tokenizer_llm.py` toàn tiếng Anh |
| L3 `--tmp-dir` | **Resolved** | `prepare_data.py:197-202,225-229` |
| L4 ruff trong CI | **Resolved** | `ruff.toml`, `tests.yml`, `requirements-dev.txt` |
| L5 branch cleanup | Skipped theo quyết định của user (ghi trong commit message) — không phải lỗi code | — |
| L6 tok_s inflation | **Resolved** | `sft_data.py:243-246`, `train.py:303-305` |

Report gốc không nằm trong repo nên không thể đối chiếu toàn văn — chỉ verify được các finding nêu trên qua commit message và code hiện tại. F-001…F-005 là findings mới, không trùng với lần trước.

## 8. Actions (theo thứ tự ưu tiên)

1. **F-001** — sửa crop `keep==0` ở `model.py:294-297` + regression test (prefill rồi feed đúng `max_seq_len` token với cache). Điều kiện để chuyển sang Approved.
2. **F-002** — validate `--block-size` theo config checkpoint khi `--resume`/`--init-from`.
3. **F-003** — validate `--max-new-tokens` trong `generate.py`.
4. **F-004/F-005** — chỉnh 2 chỗ docs/README cho nhất quán.

## 9. Operational tasks

Không có migration/config/deployment nào trong phạm vi review.

---

**Tóm tắt:** Repo ở trạng thái tốt — 102/102 tests pass, ruff sạch, toàn bộ finding của review trước đã được xử lý xác thực. Vấn đề đáng chú ý duy nhất là **F-001** (Medium, đã repro): crop KV-cache crash khi `T == max_seq_len` với cache không rỗng — `generate()` không bị ảnh hưởng nhưng public `forward()` API vi phạm contract đã document. Verdict: **Approved with Conditions** (8.5/10), điều kiện là sửa F-001 + test.