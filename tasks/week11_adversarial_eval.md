# Kế hoạch Đánh giá Định lượng (Theo góp ý Recording 34)

**Branch làm việc:** `feat/hybrid-integration` *(KHÔNG push lên `main`)*  
**Định hướng:** Tạm dừng Phương án 3 (`smp-math.com` / Extension), tập trung hoàn thiện **Phương án 1 (Adversarial Benchmark: Hard Positive & Hard Negative)** và **Phương án 2 (Phân 3 nhóm Query: Exact, Structural, Natural Language)** để lấy số liệu định lượng cho Final Report.

---

## Phân công theo 2 vai trò

### 1. Vai trò Exploratory Research — Đỗ Viết Hoàng Long (`25125024` — Leader)
- [ ] Chốt format chuẩn cho bộ **Adversarial Benchmark** (Hard Positive & Hard Negative) và viết script chạy tự động so sánh **Baseline MathBERT** vs. **Full Hybrid** (đo Accuracy / MRR / P@1).
- [ ] Chốt quy trình phân **3 nhóm Query** (`Exact`, `Structural`, `Natural Language`) và tổng hợp bảng số liệu + kiểm định thống kê vào Final Report.

### 2. Vai trò Thực thi lặp lại — 3 Thành viên
- **Trần Đức Toàn (`25125091`) — Nhóm Structural:**
  - [ ] Soạn **15–20 cặp Hard Positive / Hard Negative** về cấu trúc (đảo phân số $\frac{x}{y}$ vs $\frac{y}{x}$, đảo dấu bất đẳng thức $>, <, \ge, \le$, hàm lượng giác/mũ).
  - [ ] Chạy script đánh giá lặp lại để lấy số liệu nhóm *Structural*.
- **Phạm Trung Duy (`25125010`) — Nhóm Natural Language (Việt–Anh):**
  - [ ] Soạn **15–20 cặp câu hỏi tiếng Việt** kèm LaTeX (Hard Positive: cùng nghĩa Việt–Anh; Hard Negative: khác nghĩa/khác điều kiện).
  - [ ] Chạy script đánh giá lặp lại qua `vi_normalizer` + FAISS để lấy số liệu nhóm *Natural Language*.
- **Nguyễn Nguyễn Gia Bảo (`25125006`) — Nhóm Exact / Symbolic Equivalence:**
  - [ ] Soạn **15–20 cặp biến đổi đại số** (Hard Positive: tương đương đại số $\Delta = 0$; Hard Negative: lỗi sai kinh điển như $(a+b)^2$ vs $a^2+b^2$).
  - [ ] Chạy script đánh giá lặp lại qua SymPy CAS để lấy số liệu nhóm *Exact*.
