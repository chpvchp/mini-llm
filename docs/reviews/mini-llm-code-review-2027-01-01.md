# Review Codebase MiniLLM — Báo cáo chi tiết

> **Ngày review:** 01/01/2027  
> **Repo:** `/home/chp/projects/mini-llm` (commit `11b45e0`)  
> **Phạm vi:** Toàn bộ repo — `model.py`, `config_model.py`, `train.py`, `prepare_data.py`, `generate.py`, `information_model.py`, `tokenizer_model/`, `docs/`, `README.md`, `requirements.txt`, `.gitignore`  
> **Trạng thái checkpoint:** step 2573, val loss 3.8931 (đang training trên CPU, ~2 it/s)

---

## 1. Tổng quát chất lượng

**MiniLLM** là một dự án Transformer decoder-only được xây dựng từ đầu bằng PyTorch, với **4.07M parameters**, tokenizer BPE byte-level (vocab 4096), và pipeline training hoàn chỉnh trên corpus tiếng Việt ~2.15 GB (~437M tokens train + ~23M tokens val).

### Điểm mạnh

- ✅ **Kiến trúc hiện đại:** RMSNorm, RoPE (split-half), SwiGLU, bias-free projections, weight tying, GPT-2-style scaled residual init — đúng chuẩn LLM hiện đại.
- ✅ **Code sạch, dễ đọc:** Các file nhỏ, tách bạch rõ ràng, không có framework dependency ngoài PyTorch.
- ✅ **Documentation tốt:** `README.md` + `docs/architecture.md`, `docs/data.md`, `docs/training.md` đầy đủ, chính xác với code.
- ✅ **Pipeline đầy đủ:** `prepare_data.py` → `train.py` → `generate.py`, kèm `information_model.py` để inspect.
- ✅ **Parallel tokenization:** `ProcessPoolExecutor` với các range cắt tại biên `<|bos|>`, output identical với single-process, RAM bounded.
- ✅ **Checkpoint system đầy đủ:** model + optimizer + config + step + RNG state (CPU & CUDA), hỗ trợ `--resume` deterministic.
- ✅ **Validation loop:** val loss mỗi `--eval-every` steps, best model lưu tại `checkpoints/best.pt`, RNG độc lập không perturbation batch stream.
- ✅ **bf16 autocast training:** master weights fp32, compute bf16 — tránh AdamW update underflow.
- ✅ **Numerical care:** RMSNorm tính FP32 rồi cast lại dtype; RoPE cos/sin cast theo dtype input để tránh upcast ngoài ý muốn.
- ✅ **Smoke test passed:** forward + loss, generate (greedy & sampling), weight tying, RoPE buffers không trong state_dict — tất cả hoạt động đúng.

### Điểm yếu

- ⚠️ **Thiếu validations:** một số tham số đầu vào không được kiểm tra (block_size vs max_seq_len, eval_every/save_every/log_interval > 0, temperature/top_k trong generate).
- ⚠️ **Bug resume:** `best_val` không được persist → mất best model tracking khi resume.
- ⚠️ **Memory overhead:** dataset load int64 (3.5 GB) thay vì int32 (1.75 GB).
- ⚠️ **Inference không KV cache:** O(T²) per token — chậm cho long generation.
- ⚠️ **Không có tests:** verify bằng smoke run thủ công (chấp nhận được cho repo cá nhân, nhưng rủi ro regression).

**Trạng thái training hiện tại:** loss giảm đều từ 7.54 (step 100) xuống 3.94 (step 2474), val loss 3.8931 tại step 2560 — mô hình đang học tốt, chưa có dấu hiệu overfitting (437M tokens >> 4M params).

---

## 2. Bug phát hiện

### 2.1. Critical Bugs

#### Bug #1 — Thiếu validation: `block_size > max_seq_len` 🔴

- **File:** `train.py`
- **Mức độ:** Cao
- **Mô tả:** Không kiểm tra `--block-size` có vượt quá `max_seq_len` (1024) hay không. Assertion duy nhất nằm trong `model.forward()` (`T <= max_seq_len`), nên user phải chờ **load toàn bộ dataset 3.5 GB vào RAM** trước khi crash ở step đầu tiên.
- **Tái hiện:**
  ```bash
  .venv/bin/python train.py --block-size 2048 --max-steps 1 --device cpu
  # → load dataset xong mới crash:
  # AssertionError: Input sequence length (2048) exceeds max_seq_len (1024)
  ```
- **Đề xuất fix:** validate ngay sau khi parse args, fail fast:
  ```python
  cfg = MiniLLMConfig()
  if args.block_size > cfg.max_seq_len:
      parser.error(f"--block-size ({args.block_size}) exceeds max_seq_len ({cfg.max_seq_len})")
  ```

#### Bug #2 — `best_val` không được persist trong checkpoint 🟡

- **File:** `train.py`
- **Mức độ:** Trung bình
- **Mô tả:** Khi `--resume`, biến `best_val = None` được reset (checkpoint không lưu `best_val` — đã xác minh: keys = `['model', 'optimizer', 'config', 'step', 'rng', 'rng_cuda']`). Lần eval đầu tiên sau resume **luôn** save `best.pt` dù val loss có thể tệ hơn best trước đó → **ghi đè best model cũ bằng model tệ hơn**.
- **Đề xuất fix:**
  ```python
  # save_checkpoint(): thêm
  state["best_val"] = best_val

  # resume logic: restore
  best_val = ckpt.get("best_val", None)
  ```

#### Bug #3 — `torch.cuda.get_rng_state()` không chỉ định device 🟡

- **File:** `train.py` (dòng 37)
- **Mức độ:** Trung bình
- **Mô tả:** `torch.cuda.get_rng_state()` trả về RNG state của **current device** (mặc định cuda:0). Nếu train trên `cuda:1`, checkpoint lưu RNG sai device → resume không deterministic. Tương tự `torch.cuda.set_rng_state()` khi resume.
- **Đề xuất fix:**
  ```python
  # save
  if torch.cuda.is_available():
      dev_idx = device.index if device.index is not None else torch.cuda.current_device()
      state["rng_cuda"] = torch.cuda.get_rng_state(dev_idx)

  # resume
  torch.cuda.set_rng_state(ckpt["rng_cuda"].cpu(), dev_idx)
  ```

### 2.2. Missing Validations

#### Bug #4 — `--eval-every 0` / `--save-every 0` gây ZeroDivisionError 🟡

- **File:** `train.py`
- **Mô tả:** `done % args.eval_every == 0` và `done % args.save_every == 0` không được bảo vệ. Truyền 0 → crash `ZeroDivisionError` giữa chừng training (sau khi đã load dataset). `--log-interval 0` thì im lặng không bao giờ log (vì `window_steps` luôn ≥ 1 khi so sánh).
- **Đề xuất fix:**
  ```python
  for name, value in [("--eval-every", args.eval_every), ("--save-every", args.save_every),
                      ("--log-interval", args.log_interval)]:
      if value <= 0:
          parser.error(f"{name} must be > 0")
  ```

#### Bug #5 — `generate()` không validate `temperature` / `top_k` 🟢

- **File:** `model.py`
- **Mô tả:**
  - `temperature < 0`: logits bị chia số âm → phân phối sampling sai hoàn toàn (im lặng).
  - `top_k = 0`: `torch.topk(logits, 0)` trả về tensor rỗng → `v[:, [-1]]` IndexError.
  - `top_k > vocab_size`: đã xử lý đúng bằng `min(top_k, logits.size(-1))`.
- **Đề xuất fix:**
  ```python
  if temperature < 0:
      raise ValueError("temperature must be >= 0")
  if top_k is not None and top_k <= 0:
      raise ValueError("top_k must be > 0 or None")
  ```

### 2.3. Edge Cases / Minor

#### Bug #6 — `prepare_data.py`: `_split_ranges` fail trên file nhỏ với nhiều ranges 🟢

- **File:** `prepare_data.py`
- **Mô tả:** Nếu file quá nhỏ và không đủ marker `<|bos|>` cho số ranges yêu cầu → `ValueError: no '<|bos|>' marker found at or after byte N`. Đã tái hiện: file 38 bytes chỉ có 2 markers (`[0, 19]`), split thành 10 ranges → fail tại target byte 20+.
- **Đánh giá:** Đây là **expected behavior** (constraint hợp lý — không thể cắt tại biên không tồn tại), không phải bug. Tuy nhiên error message nên gợi ý giảm `--workers` hoặc dùng corpus lớn hơn.

#### Bug #7 — `evaluate()` không restore train mode khi exception 🟢

- **File:** `train.py`
- **Mô tả:** `evaluate()` gọi `model.eval()` rồi `model.train()` ở cuối. Nếu exception xảy ra giữa chừng (VD: OOM khi eval), model bị leave ở eval mode. Thực tế training sẽ crash ngay sau đó nên ảnh hưởng không lớn, nhưng nên dùng `try/finally` cho đúng pattern (model.py `generate()` đã làm đúng).

#### Bug #8 — `train.txt` untracked trong repo 🟢

- **File:** `train.txt`
- **Mô tả:** File scratch chứa 2 dòng lệnh (train command + generate command) đang untracked. Nên thêm vào `.gitignore` hoặc xóa/commit nếu hữu ích.

#### Ghi nhận — không phải bug nhưng đáng lưu ý

- **`--epoch` mode không phải epoch thật:** sampling ngẫu nhiên có replacement (`torch.randint`), không xáo trộn dataset. Đã được document trong `docs/training.md` — chấp nhận được cho mô hình nhỏ, nhưng "epoch" là step-count approximation.
- **`--split both` cắt val theo token boundary, không theo document boundary:** val set có thể bắt đầu giữa chừng một tài liệu. Ảnh hưởng nhỏ vì `train.py` sample random slices anyway.
- **Weight decay áp dụng cho tied embeddings:** `tok_emb`/`lm_head` (ndim=2) nhận weight decay 0.1. GPT-3 thường exclude embeddings khỏi weight decay. Với 4M params và 437M tokens, ảnh hưởng không đáng kể.
- **`save_checkpoint` cuối training có thể redundant:** nếu step cuối trùng bội số của `--save-every`, checkpoint được save 2 lần (trong loop + sau loop). Vô hại, chỉ lãng phí I/O.
- **`torch.load` mặc định `weights_only=True`** (torch 2.6+): checkpoint hiện tại chỉ chứa tensors/dicts/ints → load an toàn. `information_model.py` đã explicit `weights_only=True`; `train.py` dựa vào default — nên explicit để nhất quán.

---

## 3. Performance Issues

### 3.1. Memory

#### Issue #7 — Dataset load int64: 3.5 GB thay vì 1.75 GB 🟡

- **File:** `train.py` (dòng 118)
- **Mô tả:** `np.fromfile(..., dtype=np.uint16).astype(np.int64)` — 437M tokens × 8 bytes = **3.5 GB RAM** (đỉnh ~4.4 GB khi tính bản uint16 tạm 875 MB trong quá trình cast).
- **Phân tích:** vocab < 65536, index < 2^31 → hoàn toàn đủ `int32`. `torch.randint` vẫn trả int64 index được, slicing hoạt động bình thường.
- **Giải pháp:**
  ```python
  data = torch.from_numpy(np.fromfile(args.data, dtype=np.uint16).astype(np.int32))
  ```
- **Tiết kiệm:** **1.75 GB RAM** — quan trọng trên máy chia sẻ GPU/RAM.

### 3.2. Inference Speed

#### Issue #8 — Không có KV cache trong `generate()` 🔴

- **File:** `model.py`
- **Mô tả:** Mỗi token generated re-run **toàn bộ sequence** → O(T²) per token, O(T²·steps) tổng. Đã được document trung thực trong README và docs, nhưng đây là optimization ảnh hưởng lớn nhất.
- **Benchmark实测 (CPU, untrained model):**

  | max_new_tokens | Thời gian |
  |---|---|
  | 10 | 0.020s |
  | 50 | 0.125s |
  | 100 | 0.327s |

- **Extrapolation:** 1000 tokens ≈ 30–40s; prompt dài + generation dài sẽ càng tệ.
- **Giải pháp:** Implement KV cache (standard: cache K/V per layer, chỉ compute Q của token mới, append K/V). Tăng tốc **5–10x** cho long generation. Đây là optimization ưu tiên số 1 cho inference.

#### Issue #9 — `apply_rope` recomputes `torch.cat((cos, cos))` mỗi forward 🟢

- **File:** `model.py` (dòng 80–81)
- **Mô tả:** Cos/sin đã precompute trong `RotaryEmbedding`, nhưng mỗi lần apply RoPE (mỗi layer, mỗi forward) lại `torch.cat` + `.to(dtype)` tạo tensor mới.
- **Giải pháp:** Precompute bản duplicate `(1, 1, T, head_dim)` ngay trong `RotaryEmbedding.__init__`, chỉ còn việc cast dtype.

#### Issue #10 — `generate()` dùng `torch.cat` grow tensor mỗi step 🟢

- **File:** `model.py` (dòng 327)
- **Mô tả:** `input_ids = torch.cat((input_ids, next_token), dim=1)` — copy toàn bộ buffer mỗi step → O(n²) memory traffic.
- **Giải pháp:** Pre-allocate `(B, T + max_new_tokens)`, ghi incremental, slice khi return. Kết hợp với KV cache sẽ tự nhiên hơn.

### 3.3. Training Throughput

#### Issue #11 — Không gradient accumulation 🟡

- **File:** `train.py`
- **Mô tả:** Effective batch = `batch_size × block_size` = 8 × 512 = 4096 tokens/step mặc định. Muốn batch lớn phải tăng `--batch-size` → tăng linear memory activations.
- **Giải pháp:** Thêm `--accumulation-steps N`: tích lũy gradient N steps rồi mới `optimizer.step()` + zero_grad. Effective batch = N × batch_size mà memory không đổi.

#### Issue #12 — `get_batch` dùng list comprehension + stack 🟢

- **File:** `train.py` (dòng 171–172)
- **Mô tả:** `torch.stack([src[i:i+block_size] for i in ix])` tạo list Python slices rồi stack. Với batch_size=32, block_size=1024 là 256 KB/step — không đáng kể, nhưng có thể vectorize bằng advanced indexing:
  ```python
  idx = ix[:, None] + torch.arange(block_size)[None, :]
  x = src[idx]          # (B, T)
  y = src[idx + 1]
  ```
- **Đánh giá:** Micro-optimization, ưu tiên thấp.

---

## 4. Hướng nâng cấp và tối ưu

### 4.1. High Priority (nên làm ngay)

| # | Hạng mục | Lý do | Effort |
|---|---|---|---|
| 1 | **Implement KV cache cho `generate()`** | Tăng tốc inference 5–10x; standard optimization | Trung bình |
| 2 | **Validate `block_size <= max_seq_len`** (Bug #1) | Fail fast, tránh waste 3.5 GB load + crash | Thấp |
| 3 | **Persist `best_val` trong checkpoint** (Bug #2) | Best model tracking đúng khi resume | Thấp |
| 4 | **Thêm gradient accumulation** | Effective batch lớn hơn không tăng memory | Thấp |
| 5 | **Validate `--eval-every`/`--save-every`/`--log-interval` > 0** (Bug #4) | Tránh ZeroDivisionError giữa chừng | Thấp |

### 4.2. Medium Priority

| # | Hạng mục | Lý do | Effort |
|---|---|---|---|
| 6 | **Dùng int32 thay int64 cho token IDs** (Issue #7) | Tiết kiệm 1.75 GB RAM | Thấp |
| 7 | **Learning curve logging (TensorBoard/W&B)** | Track loss/val/lr/throughput trực quan; `torch.utils.tensorboard` tích hợp dễ | Thấp |
| 8 | **Early stopping dựa trên val loss** | Dừng nếu val loss không cải thiện sau N evals; tránh浪费 compute | Thấp |
| 9 | **Batch generation trong `generate.py`** | `--num-samples`, `--batch-size` để sinh nhiều sequences cùng lúc (cần KV cache trước) | Trung bình |
| 10 | **Fix CUDA RNG device** (Bug #3) | Deterministic resume trên multi-GPU | Thấp |
| 11 | **Validate temperature/top_k trong `generate()`** (Bug #5) | Tránh sai silently | Thấp |
| 12 | **Explicit `weights_only=True` trong `train.py`** | Nhất quán với `information_model.py`, an toàn mặc định torch 2.6+ | Thấp |

### 4.3. Low Priority

| # | Hạng mục | Lý do | Effort |
|---|---|---|---|
| 13 | **Model quantization (INT8) cho inference** | Giảm 4x memory, tăng tốc 2–3x; `torch.ao` | Trung bình |
| 14 | **Attention dropout** | 437M tokens >> 4M params nên overfitting unlikely; chỉ cần nếu corpus giảm | Thấp |
| 15 | **Label smoothing (0.1)** | Cải thiện calibration | Thấp |
| 16 | **Exclude embeddings khỏi weight decay** | Theo GPT-3 practice; ảnh hưởng không đáng kể ở scale này | Thấp |
| 17 | **Precompute RoPE duplication** (Issue #9) | Tránh recompute mỗi forward | Thấp |
| 18 | **Pre-allocate output tensor trong `generate()`** (Issue #10) | Giảm O(n²) memory traffic | Thấp |
| 19 | **Vectorize `get_batch`** (Issue #12) | Micro-optimization | Thấp |
| 20 | **Thêm smoke test / CI tối thiểu** | Regression guard cho model forward shape, checkpoint roundtrip, tokenizer vocab sync | Trung bình |
| 21 | **Document edge case `_split_ranges`** (Bug #6) | Error message gợi ý giảm `--workers` | Thấp |
| 22 | **Xóa/commit `train.txt`** (Bug #8) | Dọn repo | Thấp |

### 4.4. Roadmap đề xuất

- **Phase 1 (Ngắn hạn — fix correctness):** Bug #1, #2, #3, #4, #5 + validations. Tất cả đều là thay đổi nhỏ, an toàn, không ảnh hưởng training run hiện tại.
- **Phase 2 (Trung hạn — performance):** KV cache + gradient accumulation + int32 dataset + TensorBoard logging. Đây là phase tạo khác biệt lớn nhất về cả tốc độ lẫn chất lượng training.
- **Phase 3 (Dài hạn — scale):** Quantization, batch generation, advanced LR schedules (cosine with warm restarts), có thể mở rộng model (d_model 512, 6–8 layers) khi có thêm data/compute.

---

## 5. Đánh giá tiềm năng

### Điểm mạnh cốt lõi

- ✅ **Kiến trúc đúng chuẩn:** Model follow modern LLM conventions một cách chính xác (đã verify: RMSNorm FP32 compute, RoPE split-half đúng, SwiGLU, weight tying hoạt động, scaled residual init đúng std `0.02/√(2·n_layers)`).
- ✅ **Code quality cao:** Clean, readable, nhất quán; documentation sync với code (commit gần nhất là "docs: sync README, training, and data docs").
- ✅ **Pipeline hoàn chỉnh & robust:** Parallel tokenization có boundary alignment chuẩn xác (UTF-8 self-synchronizing + ASCII markers), checkpoint self-describing (config trong checkpoint), resume deterministic.
- ✅ **Scale phù hợp:** 4M params với 437M tokens là vùng underparameterized an toàn — không lo overfitting, loss vẫn giảm đều (7.54 → 3.94 trong 2573 steps).

### Hạn chế hiện tại

- ⚠️ **Inference chậm** chưa có KV cache — rào cản lớn nhất để dùng thực tế.
- ⚠️ **Memory overhead** khi load dataset (fix được bằng int32).
- ⚠️ **Một số bugs resume/validation** cần fix trước khi training dài hạn.
- ⚠️ **Không có tests** — regression risk khi thay đổi.

### Tiềm năng phát triển

MiniLLM có tiềm năng tốt ở 3 hướng:

1. **Educational project (9/10):** Demonstrator xuất sắc về Transformer architecture từ đầu — mỗi component đều có comment + docs giải thích rõ. Phù hợp dạy/học LLM internals.
2. **Research baseline (7/10):** Lightweight model để experiment nhanh (scaling laws, LR schedules, tokenizer ablations) trên corpus tiếng Việt.
3. **Production starter (6/10 → 8/10 sau optimization):** Với KV cache + quantization, có thể deploy làm model nhẹ cho các tác vụ đơn giản (autocomplete, text continuation tiếng Việt). Giới hạn: vocab 4096 nhỏ, corpus 2.15 GB hạn chế knowledge.

### Đánh giá số

| Tiêu chí | Điểm | Ghi chú |
|---|---|---|
| Code quality | 8.5/10 | Sạch, nhất quán, docs tốt; thiếu tests |
| Kiến trúc model | 9/10 | Đúng chuẩn hiện đại, init chính xác |
| Correctness | 7.5/10 | 3 bugs trung bình + thiếu validations |
| Performance | 6.5/10 | Training OK; inference thiếu KV cache |
| Documentation | 9/10 | Đầy đủ, sync với code, honest về limitations |
| **Tổng thể** | **8/10** | |

---

## 6. Kết luận

**MiniLLM là một dự án được xây dựng cẩn thận với kiến trúc hiện đại và code quality cao.** Pipeline end-to-end hoạt động tốt, documentation trung thực và đầy đủ, checkpoint system có tính deterministic. Mô hình đang training tốt (val loss 3.89 và vẫn giảm).

**Ưu tiên fix ngay (trước khi training dài hạn):**

1. Validate `block_size <= max_seq_len` — fail fast thay vì crash sau khi load 3.5 GB dataset.
2. Persist `best_val` trong checkpoint — tránh mất best model khi resume.
3. Implement KV cache cho `generate()` — optimization ảnh hưởng lớn nhất đến trải nghiệm sử dụng.

**Nhận định tổng thể:** Với các fixes và optimizations ở trên (ước tính 1–2 ngày work cho Phase 1 + 2), MiniLLM có thể trở thành một lightweight LLM thực sự hữu ích cho cả mục đích học tập lẫn production nhẹ. Codebase hiện tại đã đạt chất lượng tốt cho một dự án cá nhân/educational, và nền tảng kiến trúc đủ vững để mở rộng dài hạn.

---

*Báo cáo được tổng hợp từ review toàn bộ repo: đọc tĩnh toàn bộ source code, smoke test (forward/generate/weight tying/RoPE buffers), kiểm tra checkpoint thực tế (step 2573, keys, optimizer state), benchmark generate không KV cache, và phân tích memory footprint của dataset load.*
