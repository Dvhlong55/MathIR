# Báo Cáo Tối Ưu Hóa Hệ Thống Tìm Kiếm & Dịch Việt–Anh MathIR

**Nhánh triển khai:** `feat/hybrid-integration`  
**Phạm vi tối ưu:** Query Routing & Cache dịch Việt–Anh, Stage 1 Hybrid Retrieval (RRF), Stage 2 Structural Gate tinh chỉnh, và Stage 3 SymPy CAS song song ($\alpha$-renaming + Numerical Probing).

---

## 1. Tóm Tắt Các Vấn Đề Đã Khắc Phục

1. **Lệch miền Query–Corpus & phụ thuộc mạng khi dịch (`vi_normalizer.py`, `stage1_pipeline.py`, `api_server.py`)**
   - `corpus_formulas.jsonl` lưu thuần LaTeX không dấu `$...$` (6.109 công thức từ MIRB: `mseformula` + `wikiformula`), trong khi `api_server.py` trước đây encode cả câu tiếng Anh có lời văn và giữ `$...$`.
   - `GoogleTranslator` online dễ chậm (200–800ms) hoặc bị chặn `TooManyRequests` (~7.9s timeout trước khi fallback).
   - `LATEX_PATTERN.findall(...)` bị lỗi capture group khi gặp môi trường `\begin{cases}...\end{cases}`.
2. **Stage 1 đơn kênh & thứ tự Stage 2/3 chưa tối ưu (`api_server.py`, `structural_gate.py`)**
   - Stage 1 chỉ dùng 1 kênh dense MathBERT, chưa tận dụng `TangentBaseline` và từ khóa LaTeX.
   - Stage 3 SymPy trước đây chạy trên Top-10 *thô từ FAISS* trước khi lọc qua Stage 2.
   - Regex phân số không lồng nhau bỏ sót phân số lồng; phạt `trig_mismatch` (`0.5`) quá gắt với đồng nhất thức lượng giác; `OPPOSITE_RELATIONS` phạt nhầm đề bài có nhiều ràng buộc.
3. **Stage 3 SymPy chậm & mù khi đổi tên biến (`symbolic_verifier.py`)**
   - Chạy tuần tự 1 worker (trường hợp xấu lên tới `10 × 0.5s = 5s`).
   - Không xử lý được các cặp tương đương khác tên biến (`a + \frac{1}{a}` vs `x + \frac{1}{x}`).
   - Trên Windows, các worker `spawn` re-import `torch` ở top-level gây tốn RAM/paging file.

---

## 2. Các Hạng Mục Đã Triển Khai

### A. Dịch Việt–Anh, Query Router & SQLite Cache (`src/preprocessing/vi_normalizer.py`)
- **Placeholder mới `VAR0`, `VAR1`...** trong `mask_formulas()` (vẫn hỗ trợ khôi phục `MATHTOKENiX` và `__MATH_i__` để tương thích ngược), sửa lỗi bắt công thức bằng `extract_formulas()` dùng `finditer`, và tự kiểm tra `verify_latex_integrity()` sau `unmask_formulas()` để bảo toàn **100%** LaTeX.
- **SQLite Translation Cache (`SQLiteTranslationCache`)** lưu tại `data/processed/vi_en_cache.db`, khóa là câu mẫu tiếng Việt đã mask + khử đa nghĩa; cache hit phản hồi trong **~1–2 ms** và hoạt động hoàn toàn offline.
- **Circuit Breaker & Hook Local NMT**:
  - Thêm `LocalCT2Translator` sẵn sàng nạp `vinai/vinai-translate-vi2en-v2` lượng tử hóa CTranslate2 INT8 khi có thư mục model (`baselines/vinai-translate-vi2en-v2-ct2` hoặc biến môi trường `MATHIR_CT2_MODEL_DIR`).
  - Thêm cơ chế cooldown 60s khi `GoogleTranslator` gặp `TooManyRequests`/lỗi mạng, kết hợp `MATH_DICT` mở rộng.
- **Query Router (`route_query_for_search`)**: nếu sau khi tách công thức, phần lời văn còn `< 2` từ có nghĩa, bỏ qua bước dịch máy và encode trực tiếp LaTeX thuần (đã bỏ dấu `$...$` qua `strip_latex_delimiters()`).

### B. Stage 1 Hybrid Retrieval + RRF & BERT-Whitening (`src/retrieval/stage1_pipeline.py`, `scripts/api_server.py`)
- **Formula-Anchored Embedding (`alpha=0.20`)**: trộn 80% vector thuần LaTeX (đã gỡ `$...$`) + 20% vector toàn câu khi truy vấn có lời văn tiếng Việt.
- **Hybrid RRF 3 kênh (`k=60`, `weights=[1.0, 0.8, 0.2]`)**: kết hợp **FAISS Dense (MathBERT)** + **`TangentBaseline(use_ted=False)`** + **`LaTeXBM25Retriever`** (tự cài đặt bằng Python thuần trên `tokenize_latex`).
- **BERT-Whitening (`fit_whitening`, `apply_whitening`)**: đã cài đặt và hỗ trợ qua cờ `--whitening_dim` trên `api_server.py` (mặc định tắt `0` theo kết quả ablation bên dưới).
- **Lazy import `torch`**: đưa `import torch` vào trong `MathBERTEmbedder.__init__` để các worker SymPy `spawn` trên Windows không nạp lại PyTorch.

### C. Stage 2 Structural Penalty Gate (`src/retrieval/structural_gate.py`, `src/retrieval/hybrid_pipeline.py`)
- Thay regex phân số đơn bằng parser cân bằng ngoặc `_read_braced_group` (bắt được phân số lồng nhau như `\frac{1}{\sqrt{x^2+1}}`).
- Chỉ kích hoạt `polarity_flip` khi cả query và candidate có đúng 1 toán tử quan hệ chính.
- Hạ phạt `trig_mismatch` từ `0.5` xuống `0.85` để các đồng nhất thức lượng giác lọt qua Stage 3 kiểm chứng.
- Tích hợp `compute_ast_overlap()` và chạy **Stage 2 trên toàn bộ 50 ứng viên rồi sort giảm dần trước khi đưa Top-10 vào Stage 3**.

### D. Stage 3 SymPy Song Song, $\alpha$-Renaming & Numerical Probing (`src/retrieval/symbolic_verifier.py`)
- **`canonicalize_symbols()` ($\alpha$-renaming)**: ánh xạ `free_symbols` về `_v0, _v1, ...` khi hai biểu thức dùng tập tên biến khác nhau (nhưng giữ nguyên biểu thức dùng cùng tập biến như `\frac{x}{y}` vs `\frac{y}{x}` là `NOT_EQUIV`).
- **`numerical_probe_equal()`**: thử nhanh 4 điểm phức ngẫu nhiên bằng `sp.lambdify` để loại các cặp không tương đương trong `< 1 ms` trước khi gọi `sp.simplify()`.
- **Worker Pool song song (`num_workers=4`)**: `verify_pairs_batch()` phân phối Top-10 ứng viên qua 4 worker process bền bỉ có per-pair timeout (`0.5s`) và tự phục hồi khi timeout; bổ sung parser thuần Python `_latex_to_sympy_plain` làm fallback khi thiếu `lark` và lọc biểu thức chứa `sp.Tuple` từ Lark.

---

## 3. Kết Quả Thực Nghiệm & Kiểm Thử

### A. Ablation trên 115 truy vấn MIRB (6.109 công thức, có `lark` + `zss`)

Nguồn số liệu: `py scripts/run_hybrid_benchmark.py` → [hybrid_benchmark_results.json](hybrid_benchmark_results.json).

| Cấu hình | `Recall@50` | `P@10` | `mAP` | `nDCG@10` | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Stage1_MathBERT` (Baseline) | `0.6193` | `0.8348` | **`0.8446`** | **`0.8733`** | Chỉ dense MathBERT |
| `Stage1_HybridRRF` (FAISS + Tangent + BM25) | **`0.6451`** | `0.8243` | `0.8416` | `0.8637` | **+2.58% Recall@50** |
| `Stage1+2_RefinedGate` | **`0.6451`** | `0.8348` | `0.8334` | `0.8692` | Khôi phục `P@10`, lọc bẫy cấu trúc |
| `Stage1+2+3_FullHybrid` (Stage 2 → Parallel Stage 3) | **`0.6451`** | `0.8348` | `0.8334` | `0.8692` | Wilcoxon vs Stage1: $p = 0.5147$ |

*(Khảo sát phụ BERT-Whitening trên cùng 115 câu: `Whitening-256` đạt `nDCG@10 = 0.8313`, `Whitening-768` đạt `0.8276` — thấp hơn MathBERT gốc nên được tắt mặc định và giữ dưới dạng tùy chọn `--whitening_dim`.)*

### B. Độ trễ API thực tế (`MathIRSearchEngine.search`)
Đo trên 5 truy vấn Việt/LaTeX thực tế (độ trễ tổng gồm cả dịch + 3 tầng tìm kiếm):
- **Truy vấn thuần LaTeX (`skipped_translation=True`):** `105.27 ms` (`translate: 0.05 ms`, `stage1: 76.72 ms`, `stage2: 10.39 ms`, `stage3: 18.09 ms`).
- **Truy vấn tiếng Việt + LaTeX (cache hit / offline dict):** `148.28 – 215.75 ms` (đạt mục tiêu `< 800 ms`, giảm mạnh so với `3–5s` trước tối ưu).

### C. Kiểm thử phần mềm (`pytest` & script kiểm chứng)
- `py -m pytest` (6 file: `test_symbolic_verifier.py`, `test_optimizations.py`, `test_tangent_baseline.py`, `test_tree_parser.py`, `test_dataset_loader.py`, `test_extension.py`): **27 passed**.
- `py tests/test_vi_normalizer.py` (30 cặp Việt–Anh): **30/30** đạt `Sim >= 90%`, **30/30** bảo toàn LaTeX 100%.
- `py tests/test_upgrade2_resilience.py`: **5/5** đạt.
