# Quy trình Thực hiện Phần Code (100% `.ipynb` trên Colab qua VS Code)

Quy trình này tuân thủ nguyên tắc: **toàn bộ code thực thi chạy hoàn toàn trong `.ipynb` trên Google Colab (VS Code + Colab extension), không chạy code thực nghiệm hay phân tích trên máy local**. Chỉ tạo `.venv` ở local nếu cần build/sinh tự động file `.ipynb`.

---

## Tổng quan 6 Phase

```text
[Phase 0: Khung thư mục & .gitignore]  (chỉ tạo .venv local nếu cần build .ipynb)
        │
        ▼
[Phase 1: notebooks/01_setup_and_check.ipynb]      ──(lỗi)──▶ memory/error_and_ai_log.md
        │
        ▼
[Phase 2: notebooks/02_reproduce_cifar10.ipynb]    ──▶ logs/reproduce/ ──▶ memory/claims_and_results.md
        │
        ▼
[Phase 3: notebooks/03_extension_cifar10.ipynb]    ──▶ logs/extension/ ──▶ memory/claims_and_results.md
        │
        ▼
[Phase 4: notebooks/04_analyze_and_plot.ipynb]     ──▶ Bảng mean ± std + report/figures/
        │
        ▼
[Phase 5: README.md (1-lệnh) + notebooks/05_demo_patchguard.ipynb] ──▶ Sẵn sàng nộp & thuyết trình
```

---

## Phase 0 — Khởi tạo khung dự án & Git

**Mục tiêu:** Chuẩn bị cấu trúc thư mục sạch và `.gitignore` trước khi tạo các notebook.

1. Tạo cấu trúc thư mục trong `NHOM 6-PatchGuard2/`:
   - `notebooks/` — chứa toàn bộ `.ipynb` chạy trên Colab.
   - `logs/reproduce/` và `logs/extension/` — lưu log thô (`.txt`, `.json`, `.csv`) đồng bộ từ Colab về để commit Git.
   - `report/figures/` — lưu biểu đồ, bài báo Word/PDF, slides, tài liệu kèm theo.
   - `docs/` — tài liệu phương pháp, sơ đồ thuật toán.
   - `.ai_guides/` — bộ file hướng dẫn chuẩn cho 3 phiên AI (nằm trong `.gitignore`, chia sẻ nội bộ nhóm).
2. Tạo `.gitignore` bỏ qua: `.ai_guides/`, `.venv/`, `data/`, `checkpoints/`, `PatchGuard/`, `*.pth`, `*.pt`, `*.tar*`, `__pycache__/`, `.ipynb_checkpoints/`.
3. **Local `.venv` (chỉ tạo khi cần):** Không cài thư viện chạy model hay phân tích ở local; chỉ khởi tạo `.venv` nếu cần chạy script Python (ví dụ `nbformat`) để build/validate file `.ipynb`.
4. Kết nối GitHub/GitLab của nhóm để ghi nhận commit đều đặn theo từng thành viên (tiêu chí **G**).

---

## Phase 1 — Khảo sát Repo gốc & Dựng môi trường Colab (`notebooks/01_setup_and_check.ipynb`)

**Mục tiêu:** Kết nối runtime Colab GPU từ VS Code, kiểm tra cấu trúc `inspire-group/PatchGuard`, chạy thông smoke test và khóa thông số môi trường (tiêu chí **B**).

1. **Mount Google Drive (cell đầu):** Cache `data/` (CIFAR-10) và `checkpoints/` trên Drive để không mất dữ liệu khi Colab reset runtime.
2. **Clone repo gốc & khảo sát:**
   - Clone `https://github.com/inspire-group/PatchGuard`.
   - Kiểm tra `README.md`, `example_cmd.sh`, `mask_bn.py`, `mask_ds.py` và các checkpoint CIFAR-10 sẵn có (đối chiếu xem có đủ checkpoint cho cả **Claim C3** không).
3. **Lưu thông số môi trường cố định:**
   - Ghi lại `python --version`, `nvidia-smi`, `torch.__version__`, `torchvision.__version__`, và xuất `pip freeze > logs/requirements_colab.txt`.
4. **Gỡ lỗi tương thích & Smoke test:**
   - Chạy thử 1 lượt ngắn `Mask-BN` và `Mask-DS` trên CIFAR-10.
   - Mọi lỗi phát sinh (ví dụ API PyTorch 1.7 cũ trên môi trường Colab mới, lỗi tải checkpoint...) **ghi ngay lập tức** vào `memory/error_and_ai_log.md` (Thông báo lỗi → Nguyên nhân → Cách khắc phục).

---

## Phase 2 — Tái lập Thực nghiệm Gốc (`notebooks/02_reproduce_cifar10.ipynb`)

**Mục tiêu:** Chạy lại đầy đủ các cấu hình cho **Claims C1, C2, C3** trên CIFAR-10, kiểm soát seed và xuất log thô (tiêu chí **B & C**).

1. **Tổ chức cell theo từng nhóm Claim:**
   - **Section A (C1 & C2 — PatchGuard):** Chạy `mask_bn.py` (`Mask-BN` / `BagNet-17`) và `mask_ds.py` (`Mask-DS` / `DS-4-ResNet-18`) với patch **0.4%** và **2.4%** (mặc định $c_l=0, c_h=\infty, T=0$).
   - **Section B (C2 — Baselines):** Chạy `CBN`, `DS`, `BagNet` / `ResNet` undefended trên CIFAR-10 (và `IBP` nếu có trong repo, hoặc ghi rõ phạm vi nếu không đi kèm repo).
   - **Section C (C3 — Provable Adversarial Training):** Chạy `Mask-BN-17` giữa bản *conventional training* và *provable adversarial training* (nếu thiếu checkpoint *conventional*, ghi nhận vào kế hoạch xem có train nhanh trên Colab hay báo cáo phạm vi).
2. **Kiểm soát seed & số lần chạy:**
   - Đặt seed cố định (`42, 123, 456`) và chạy tối thiểu **3 lần** cho các bước có yếu tố ngẫu nhiên (đồng thời kiểm chứng tính tất định của Algorithm 2) để lấy `mean ± std`.
3. **Xuất log thô & cập nhật memory:**
   - Lưu stdout/JSON theo quy ước: `logs/reproduce/<phuong_phap>_cifar10_patch<size>_seed<seed>.json` (hoặc `.txt`).
   - Đồng bộ về `NHOM 6-PatchGuard2/logs/reproduce/` và cập nhật ngay bảng đối chiếu trong `memory/claims_and_results.md`.

---

## Phase 3 — Thực nghiệm Mở rộng (`notebooks/03_extension_cifar10.ipynb`)

**Mục tiêu:** Chạy thực nghiệm mở rộng có **nhóm đối chứng vs nhóm biến đổi** trên cùng GPU Colab (tiêu chí **D**).

*(Theo hướng nhóm chốt trong `memory/claims_and_results.md`, ví dụ Hướng 1):*
1. **Đối chứng:** Kết quả tái lập chuẩn (`Mask-BN`, `Mask-DS` tại patch 0.4%, 2.4%, mask khớp kích thước).
2. **E1 — Stress-test kích thước patch:** Tăng dần kích thước patch (0.4% → 2.4% → 5% → 10% → ...) để xác định ngưỡng suy giảm PRA trên ảnh `32×32`.
3. **E2 — Over-conservative mask:** Dùng cửa sổ mask lớn hơn kích thước patch thực tế để đo độ sụt Clean Acc & PRA trên CIFAR-10.
4. **E3 — Chi phí suy luận thực tế (Inference Latency):** Dùng warm-up + `torch.cuda.synchronize()` trên cùng GPU Colab để đo ms/ảnh của `ResNet`, `BagNet-17`, `DS-4-ResNet-18`, `Mask-BN`, `Mask-DS`.
5. **Xuất log:** Lưu toàn bộ log ra `logs/extension/` và cập nhật `memory/claims_and_results.md`.

---

## Phase 4 — Tổng hợp Log, Tính toán & Vẽ Biểu đồ (`notebooks/04_analyze_and_plot.ipynb`)

**Mục tiêu:** Xử lý toàn bộ log thô, tính `mean ± std`, kiểm tra sai lệch và xuất hình/bảng ngay trong Colab `.ipynb` (không chạy script phân tích local).

1. Đọc toàn bộ `.json` / `.txt` từ `logs/reproduce/` và `logs/extension/`.
2. Tự động tổng hợp bảng **Original vs. Reproduced (`mean ± std`)** và xuất CSV/Markdown để chép thẳng vào bài báo và `memory/claims_and_results.md`.
3. Vẽ biểu đồ bằng `matplotlib` (độ phân giải 300 DPI) lưu vào `report/figures/` (tải về máy để chèn vào Word & Slides).
4. Kiểm chứng lại nguyên nhân sai lệch số liệu (nếu có) bằng cell kiểm tra trực tiếp trên Colab.

---

## Phase 5 — Đóng gói Repo 1-Lệnh & Demo (`README.md` + `notebooks/05_demo_patchguard.ipynb`)

**Mục tiêu:** Đảm bảo người chấm mở Colab/CLI theo `README.md` chạy lại được từng bảng bằng 1 lệnh, và nhóm có demo mượt lúc thuyết trình (tiêu chí **B & F**).

1. **Notebook Demo trực quan (`notebooks/05_demo_patchguard.ipynb`):**
   - Hiển thị ảnh gốc CIFAR-10 → ảnh gắn adversarial patch → dự đoán sai của mô hình thường vs vùng feature bị phát hiện & masked → dự đoán đúng của PatchGuard.
   - Chạy thử trên Colab và **quay sẵn video 1–2 phút** để dự phòng khi thuyết trình.
2. **`README.md` chuẩn tái lập 1 lệnh:**
   - Hướng dẫn mở notebook trên Colab (hoặc chạy bằng `papermill` / lệnh CLI trong cell/Colab terminal tương ứng với từng bảng trong bài báo).
   - Ghi rõ nguồn tải CIFAR-10, checkpoint và file `logs/requirements_colab.txt`.
3. **Checklist trước khi nộp:**
   - [ ] Test chạy lại sạch từ đầu (`Restart & Run All`) trên 1 Colab runtime mới?
   - [ ] `logs/` và `memory/` khớp 100% số liệu trong bài báo & slides?
   - [ ] Không đẩy dataset/checkpoint nặng hay `.venv/` lên Git?
   - [ ] Lịch sử commit có đủ thành viên khớp với bảng phân công?

---

## Phân công Git, Nhánh & Quy tắc Commit (3 thành viên — chạy song song)

| Thành viên | Nhánh Git | Phần Code & Colab phụ trách | Phần Báo cáo / Slides / Tài liệu | File sở hữu & Commit (tránh conflict) |
| :--- | :--- | :--- | :--- | :--- |
| **TV1 — T.Nhân** *(Setup & Tái lập gốc)* | `feat/tv1-reproduce` | Chạy trọn `01_setup` + `02_reproduce` (**14 lượt**); xuất `requirements_colab.txt` và `logs/reproduce/*` | Viết phần **Môi trường & Thiết lập thực nghiệm**, điền **Nhật ký lỗi**, hoàn thiện `README.md` 1 lệnh | `.gitignore`, `01_setup_and_check.ipynb`, `02_reproduce_cifar10.ipynb`, `logs/requirements_colab.txt`, `logs/env_info.json`, `logs/reproduce/*`, `README.md` |
| **TV2 — M.Trí** *(Phương pháp & Demo)* | `feat/tv2-method-demo` | Làm song song ngay: dựng `05_demo_patchguard.ipynb` (minh họa 2–3 ảnh CIFAR-10 + quay video 1–2 phút) | Viết phần **Giới thiệu, Phương pháp, Threat model, Sơ đồ Algorithm 1 & 2**; tổng hợp khung Slides & file Excel Nhật ký | `docs/*`, `05_demo_patchguard.ipynb`, `report/Nhom6_PatchGuard_NhatKyThucNghiem.xlsx`, khung Slides & bài báo |
| **TV3 — K.Minh** *(Mở rộng & Đánh giá)* | `feat/tv3-extension-eval` | Chạy song song ngay trên Colab: `03_extension` (**E1, E2, E3**) → ghép log của T.Nhân vào `04_analyze_and_plot` xuất bảng & hình | Viết phần **Kết quả, So sánh sai khác, Mở rộng & Kết luận**; cập nhật `memory/claims_and_results.md` | `03_extension_cifar10.ipynb`, `04_analyze_and_plot.ipynb`, `logs/extension/*`, `report/figures/*`, `memory/claims_and_results.md` |

- **Quy tắc Git:**
  - Chia nhỏ commit theo từng mốc (4–6 commit/người).
  - Cài đúng `user.name` và `user.email` khớp tài khoản GitHub trên máy từng thành viên.
  - Không để 2 người sửa cùng 1 file `.ipynb`.
  - Khi gộp nhánh vào `main`, dùng **Merge commit** (*không dùng Squash & Merge*) để giữ nguyên tên tác giả từng commit cho tiêu chí **G**.

---

## Chuẩn thống nhất Code giữa 3 phiên AI (`.ai_guides/` — không commit)

Thư mục `.ai_guides/` nằm trong `.gitignore` (chia sẻ nội bộ qua Zalo/Drive, không push lên GitHub) gồm:
- `.ai_guides/00_SHARED_CONTRACT.md` — Quy chuẩn chung:
  - Đường dẫn Google Drive cố định: `BASE_DIR = "/content/drive/MyDrive/PatchGuard_NHOM6"` (`PatchGuard/`, `data/`, `checkpoints/`, `logs/`).
  - Schema JSON log thống nhất (`claim`, `exp_type`, `method`, `model`, `dataset`, `patch_size_pct`, `mask_size`, `threshold_T`, `clip_bounds`, `feature_type`, `seed`, `clean_acc`, `provable_acc`, `latency_ms`, `runtime_sec`, `timestamp`, `cmd`, `notes`) và tên file `<method>_cifar10_p<patch>_s<seed>.json`.
  - Cấu trúc chuẩn đầu mỗi notebook (Cell 1: Mount Drive + in GPU/PyTorch; Cell 2: Config + `set_seed()` + `save_result_json()`).
  - Nhắc AI giải thích ngắn gọn logic từng cell để thành viên kiểm chứng và kê khai vào `memory/error_and_ai_log.md`.
- `.ai_guides/TV1_GUIDE.md`, `TV2_GUIDE.md`, `TV3_GUIDE.md` — Phạm vi file, đầu vào/đầu ra và ràng buộc `.gitignore` riêng của từng người.
