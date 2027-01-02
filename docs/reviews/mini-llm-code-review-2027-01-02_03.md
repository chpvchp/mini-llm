# Code Review Report — mini-llm (2027-01-02, lần 3)

## 1. Phạm vi

| | |
|---|---|
| Repository | `/home/chp/projects/mini-llm` (github.com/chpvchp/mini-llm) |
| Branch / HEAD | `main` @ `09331aa` ("docs: sync docs with the current codebase and archive review reports") — **ahead 1 commit so với `origin/main`** (chưa push) |
| Working tree | Sạch (đã kiểm tra lại sau khi chạy review — không writes gì vào repo) |
| Target | Full review toàn repo + đối chiếu report trước |
| Công cụ | Python 3.13.18, torch 2.16.0+cu132, tokenizers 0.23.3, numpy 2.6.0, pytest 9.2.0, ruff 0.17.8 |
| Review trước | `docs/reviews/mini-llm-code-review-2027-01-02_02.md` @ commit `220f437` — verdict **Approved with Conditions (8.5)**, 5 findings (F-001…F-005). Từ đó có 2 commit: `a9d2342` (fix #25) và `09331aa` (docs sync). Hai report cũ hơn (01/01 @ `11b45e0`, 02/01 @ `15a8e8d`) là bản archive nhất quán. |

## 2. Coverage & kiểm tra

**Đã đọc toàn bộ:** `model.py`, `train.py`, `prepare_data.py`, `sft_data.py`, `generate.py`, `information_model.py`, `config_model.py`, `tokenizer_model/tokenizer_llm.py`, 5 test files + `conftest.py`, `README.md`, `AGENTS.md`, `docs/{architecture,data,training}.md`, cả 3 report trong `docs/reviews/`, `pytest.ini`, `ruff.toml`, `requirements*.txt`, `.gitignore`, `.github/workflows/tests.yml`.
**Bỏ qua:** `tokenizer.json` (nội dung vocab), `data/*.bin` (chỉ kiểm tra kích thước file), `checkpoints/`, `.venv/`, `LICENSE`.

| Kiểm tra | Lệnh | Kết quả |
|---|---|---|
| Lint | `.venv/bin/python -m ruff check . --no-cache` | **PASS** — "All checks passed!" |
| Tests | `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -p no:cacheprovider -q` | **PASS** — 106 passed, 18.00s (khớp claim "106 tests, ~18 s" trong AGENTS.md) |
| Repro F-001 | script heredoc (ngoài repo) | **PASS** — prefill 16 + feed 32 token với cache (`max_seq_len=32`): bitwise equal với full forward, cache cập nhật in-place đúng window 32 |
| Repro F-003 | `generate.py --max-new-tokens -5` và `0` | **PASS** — cả hai exit code 2, error "--max-new-tokens must be > 0" |
| Param count | `information_model.py` | **PASS** — 4,065,536 params, khớp docs |
| Kích thước data | `ls -l data/*.bin` | **PASS** — 875,766,392 / 46,092,970 bytes = 875.8 / 46.1 MB thập phân, khớp docs/data.md & AGENTS.md |
| Stale refs | grep "836 MB" / "test-only" / "102 tests" trong `*.md` | **PASS** — không còn refs cũ nào ngoài `docs/reviews/` (bản archive) |

Chạy test với `--no-cache`/`PYTHONDONTWRITEBYTECODE=1` để không writes gì vào repo; working tree vẫn sạch sau review.

## 3. Verdict & Scorecard

### **Approved** — Overall: **9.0**

| Tiêu chí | Weight | Điểm | Lý do chính |
|---|---:|---:|---|
| Correctness | 30% | 9 | Toàn bộ core flows verify đúng (KV-cache equivalence, accumulation bitwise, LR schedule, loss mask); F-001 đã sửa + regression test; chỉ còn 1 Low edge-case (F-006) |
| Security | 15% | 9 | `weights_only=True` ở mọi đường `torch.load`; không network/secrets/attack surface; deps pinned. Không có finding |
| Reliability & performance | 15% | 9 | Crash path F-001 đã sửa; cleanup temp, `cancel_futures`, save khi KeyboardInterrupt, restore train/eval mode đều tốt |
| Tests | 20% | 9 | 106 tests, equivalence/bitwise/subprocess coverage mạnh; đã có regression test cho F-001/F-002/F-003; gap nhỏ: chưa có test cho F-006 |
| Architecture | 10% | 9 | Module nhỏ cohesive, checkpoint self-describing, style nhất quán |
| Documentation | 10% | 9 | Rất đầy đủ và chính xác (đã verify param count, số test, kích thước data, CLI defaults, crop semantics); F-004/F-005 đã sửa |

**Verdict:** chỉ còn 1 finding Low → **Approved** (điều kiện "sửa F-001 + test" của report trước đã hoàn thành).

## 4. Findings

**Critical:** không có. **High:** không có. **Medium:** không có.

### F-006 (Low) — `validate_args` chưa chặn `--grad-clip` âm (và `--epoch`/`--max-steps` âm)

- **Severity:** Low | **Confidence:** Confirmed (đã repro) | **Origin:** Pre-existing (lỗ hổng validation từ trước, không phải do commit mới đưa vào)
- **Location:** `train.py:82-104` (`validate_args`), `train.py:247` (`--grad-clip`)
- **Trigger:** `train.py --grad-clip -1` (hoặc giá trị âm bất kỳ)
- **Evidence:** đã chạy thực nghiệm — `clip_grad_norm_(params, -1.0)` nhân gradient với `clip_coef = max_norm/(total_norm+1e-6) < 0`, cho gradient **đảo dấu chính xác** so với `clip_grad_norm_(params, 1.0)` (correlation −1.0, tỉ lệ đúng −1.0 ở mọi phần tử). Training sẽ học ngược hướng mà không báo lỗi. Tương tự, `--epoch -1` / `--max-steps -5` → `range()` rỗng → vòng lặp không chạy nhưng vẫn save checkpoint tại step hiện tại (no-op vô hại nhưng message gây nhầm lẫn).
- **Impact:** silent training corruption khi người dùng truyền giá trị vô lý. Trigger đòi hỏi chủ động truyền tham số sai nên Low, không phải Medium — nhưng `--grad-clip` là tham số số duy nhất chưa được validate mà giá trị sai gây **corruption âm thầm** (còn `--weight-decay` âm chỉ là anti-decay lạ, không phá).
- **Fix:** thêm vào `validate_args`: `--grad-clip > 0`, `--epoch` (nếu set) `>= 1`, `--max-steps >= 0`; kèm test.

### Đã điều tra và loại trừ (không phải finding)

- **KV-cache rolling window — xấp xỉ "stale context" sau crop (`keep > 0`):** đã đo — cached forward với crop lệch full-forward của surviving window tối đa **0.0158** (argmax vẫn khớp 100%), trong khi fresh-prefill đúng surviving window chỉ lệch **6e-08**. Cơ chế: cache lưu K/V **theo từng layer**; K/V layer ≥1 của các token sống sót được tính trong prefill với **đầy đủ context cũ** (kể cả các token sau đó bị crop). Đây là tính chất **nội tại** của KV-cache sliding window (mọi implementation đều vậy, `generate()` cũng thế) — không phải lỗi crop. Contract đã document ("the oldest cached entries are dropped") được tôn trọng; test suite dùng đúng tolerance (allclose 1e-2 cho chunked, token-equality cho rolling window), chỉ bitwise cho `keep==0` (nhánh đó drop toàn bộ cache → cùng code path, đã verify bitwise equal). Docs không claim tương đương full-recompute ở đường crop.
- **`--resume`/`--init-from` với checkpoint thiếu/hỏng → raw traceback** thay vì `parser.error` thân thiện: đã được commit `a9d2342` cân nhắc và ghi rõ "Out of scope… left as is" (error tự giải thích được). Không tính finding.

## 5. Unverified concerns

Không có.

## 6. Strengths

- **F-001 được sửa đúng và có regression test bitwise** — `model.py:296-300` special-case `keep == 0`; `tests/test_model.py:134-153` chứng minh bitwise equality với full forward + cache cập nhật in-place. Đã repro độc lập: pass.
- **Validation fail-fast đúng chỗ** — `load_checkpoint_config` (`train.py:62-69`) validate `--block-size` theo config checkpoint **trước khi** load dataset multi-GB (`train.py:279-283`); test subprocess chứng minh (`tests/test_train.py:206-232`).
- **KV-cache correctness được chứng minh bằng test equivalence** — `tests/test_model.py:68-179` so sánh cached vs full-recompute (greedy/sampling/batched/rolling-window/chunked), bitwise cho prefill.
- **Checkpoint an toàn & self-describing** — `weights_only=True` ở mọi đường load (`train.py:55,68`, `information_model.py:38`), config nhúng trong checkpoint, RNG state lưu/restore đúng device.
- **Tài liệu khớp code** — đã verify lại toàn bộ: param count 4,065,536, 106 tests/~18s, kích thước data 876/46 MB, CLI defaults, crop semantics (`docs/architecture.md:169-171`).

## 7. So sánh với review trước (2027-01-02_02, commit `220f437`)

| Finding cũ | Trạng thái | Bằng chứng |
|---|---|---|
| F-001 (Medium) crop `keep==0` | **Resolved** | `model.py:296-300`; test `tests/test_model.py:134-153` pass; repro độc lập bitwise-equal |
| F-002 (Low) validate sai config khi resume/init-from | **Resolved** | `train.py:62-69,279-283`; test `tests/test_train.py:56-62,206-232` pass |
| F-003 (Low) `--max-new-tokens` không validate | **Resolved** | `generate.py:42-45`; test `tests/test_generate.py:75-92` pass; CLI check exit=2 |
| F-004 (Low) mâu thuẫn đơn vị MB/MiB | **Resolved** | `docs/data.md:67-68` giờ ghi ~876 MB / ~46 MB (thập phân), khớp kích thước thực (875.8/46.1 MB) và AGENTS.md |
| F-005 (Low) README thiếu ruff trong mô tả dev deps | **Resolved** | `README.md:50,71-72` ghi "dev/test deps (pytest, ruff)" |

Không có regression. Finding mới duy nhất: **F-006** (Low). Verdict chuyển từ *Approved with Conditions* → **Approved** vì điều kiện (sửa F-001 + test) đã hoàn thành.

## 8. Actions (theo thứ tự ưu tiên)

1. **F-006** — thêm `--grad-clip > 0` (và `--epoch >= 1`, `--max-steps >= 0`) vào `validate_args` + test. Không chặn verdict.
2. (Tùy chọn) push commit `09331aa` lên `origin/main` — HEAD đang ahead 1.

## 9. Operational tasks

Không có migration/config/deployment nào trong phạm vi review.

---

**Tóm tắt:** Repo ở trạng thái tốt — 106/106 tests pass, ruff sạch, **toàn bộ 5 findings của report trước đã được xử lý xác thực** (kèm regression test cho cả 3 fix code). Điều tra sâu đường crop `keep>0` và xác nhận chênh lệch 0.0158 là tính chất nội tại của KV-cache rolling window, không phải bug. Vấn đề mở duy nhất là **F-006** (Low): `--grad-clip` âm đảo dấu gradient âm thầm (đã repro). Verdict: **Approved** (9.0/10).