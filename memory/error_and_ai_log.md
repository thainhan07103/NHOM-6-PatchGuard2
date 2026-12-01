# Nhật ký Lỗi, Phân công Công việc & Kê khai AI

> Tài liệu này được cập nhật xuyên suốt quá trình làm bài để xuất thành **Tài liệu riêng kèm theo** dạng **file Excel (`.xlsx`)**: `report/Nhom6_PatchGuard_NhatKyThucNghiem.xlsx` (gồm các sheet: `NhatKyLoi`, `PhanCongCongViec`, `KeKhaiAI`, và `LogThucNghiem`).

---

## 1. Nhật ký lỗi và cách khắc phục

| STT | Ngày | Giai đoạn / Notebook | Mô tả lỗi (kèm thông báo lỗi chính) | Nguyên nhân | Cách khắc phục đã áp dụng | Trạng thái |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 2026-11-30 | Phase 1 (`01_setup_and_check.ipynb`, Cell 8) | `python misc/test_acc.py --help` báo `ModuleNotFoundError: No module named 'nets'` | Script nằm trong thư mục con `misc/` nên Python không tự thêm thư mục gốc `PatchGuard/` vào `sys.path` | Truyền biến môi trường `PYTHONPATH=PATCHGUARD_DIR` khi gọi `misc/test_acc.py` trong `02_reproduce_cifar10.ipynb` (không cần sửa repo gốc) | Đã khắc phục |
| 2 | 2026-12-01 | Phase 2 (`02_reproduce_cifar10.ipynb`, Cell 2 & 8) | `parse_metrics()` ghi nhầm `clean_acc` của `Mask-BN`/`CBN` thành `85.38` (undefended) và của `mask_ds.py --ds` thành `None` / `Certified Wrong class` (`4.55`, `1.68`) trong `.json` | Regex bắt dòng cuối chứa `accuracy` (bị `Clean accuracy without defense` ghi đè `Clean accuracy with defense`) và chưa khớp format `Correct: X (Y%)` / `Certified Correct class:` của `--ds` | Toàn bộ stdout gốc đã được giữ nguyên vẹn trong `logs/reproduce/*.txt` và output notebook (**không cần chạy lại GPU**); sẽ re-parse chuẩn từ file `.txt` thô trong `04_analyze_and_plot.ipynb` | Đã có phương án xử lý ở Phase 4 |

---

## 2. Bảng phân công công việc và mức độ đóng góp

*(Cập nhật tên thật & MSSV/MSHV của từng thành viên, đối chiếu khớp với lịch sử commit trên GitHub/GitLab và bảng trong Slides)*

| Thành viên | Vai trò chính | Nhiệm vụ cụ thể đã thực hiện | Sản phẩm / File / Commit liên quan | Tỷ lệ đóng góp (%) |
| :--- | :--- | :--- | :--- | :---: |
| **TV1 — T.Nhân** | Setup & Tái lập gốc | Dựng môi trường Colab/repo, chạy trọn 14 lượt tái lập CIFAR-10, lưu log thô, Nhật ký lỗi, phần Môi trường & `README.md` 1 lệnh | `.gitignore`, `01_setup_and_check.ipynb`, `02_reproduce_cifar10.ipynb`, `logs/reproduce/*`, `logs/requirements_colab.txt`, `README.md` | — |
| **TV2 — M.Trí** | Phương pháp & Demo | Đọc hiểu bài gốc, phân tích Algorithm 1 & 2, threat model, dựng `05_demo_patchguard.ipynb` (+ video), viết Giới thiệu/Phương pháp, khung Slides & Excel Nhật ký | `docs/*`, `05_demo_patchguard.ipynb`, `report/Nhom6_PatchGuard_NhatKyThucNghiem.xlsx`, khung Slides | — |
| **TV3 — K.Minh** | Mở rộng & Đánh giá | Chạy Hướng mở rộng 1 (`03_extension_cifar10.ipynb`), tổng hợp log & vẽ hình (`04_analyze_and_plot.ipynb`), viết Kết quả, So sánh sai khác & Kết luận | `03_extension_cifar10.ipynb`, `04_analyze_and_plot.ipynb`, `logs/extension/*`, `report/figures/*`, `memory/claims_and_results.md` | — |

---

## 3. Kê khai sử dụng công cụ AI

| STT | Công cụ AI sử dụng | Phạm vi / Phần việc sử dụng | Mục đích (gỡ lỗi, tra cứu, tóm tắt, kiểm tra chính tả...) | Cách nhóm kiểm chứng lại kết quả |
| :---: | :--- | :--- | :--- | :--- |
| 1 | Trợ lý AI trong VS Code (Antigravity) | Đọc đề bài & bài gốc `sec21-xiang.pdf`, trích xuất số liệu CIFAR-10, dựng cấu trúc `memory/`, `.gitignore`, `.ai_guides/` | Tóm tắt yêu cầu đề bài, chuẩn hóa quy trình 6 Phase và schema log JSON chung | Nhóm tự đối chiếu lại số liệu với Tables 2, 3, 4, 5, 14 trong `sec21-xiang.pdf` và kiểm tra `git status` không lọt file ignore |
| 2 | Trợ lý AI trong VS Code (Antigravity) | Tạo khung `notebooks/01_setup_and_check.ipynb` | Tạo notebook tự động mount Drive, clone `PatchGuard`, tải CIFAR-10 và kiểm tra tương thích môi trường | Thành viên tự chạy từng cell trên Colab GPU, kiểm tra logic code và đối chiếu output thực tế |
| 3 | Trợ lý AI trong VS Code (Antigravity) | Tạo khung `notebooks/02_reproduce_cifar10.ipynb` | Tạo notebook chạy tái lập các thực nghiệm CIFAR-10 (`Mask-BN`, `CBN`, `Mask-DS`, `DS`, `ResNet/BagNet`) và xuất log JSON theo schema | Thành viên chạy smoke test và đối chiếu log thô thu được với số liệu gốc trong paper |
| 4 | Trợ lý AI trong VS Code (Antigravity) | Tạo khung `notebooks/03_extension_cifar10.ipynb` | Tạo notebook chạy Hướng mở rộng 1 (E1 stress-test patch, E2 over-conservative mask, E3 benchmark latency GPU vs CPU trên 5 mô hình) với parser đã sửa lỗi | Thành viên kiểm tra logic từng cell, đối chứng baseline (E2 khớp 84,50%/63,81% và 83,86%/47,32%) và lưu log thô |
| 5 | Trợ lý AI trong VS Code (Antigravity) | Soạn `README.md` chuẩn tái lập 1 lệnh | Tổng hợp cấu trúc kho mã, thông số môi trường thực tế, nguồn tải CIFAR-10/checkpoint và lệnh tái lập từng bảng | TV1 (T.Nhân) tự đối chiếu lại toàn bộ số liệu và lệnh CLI với output trong `01_setup_and_check.ipynb` và `02_reproduce_cifar10.ipynb` |
| 5 | Trợ lý AI trong VS Code (Antigravity) | Soạn `README.md` chuẩn tái lập 1 lệnh | Tổng hợp cấu trúc kho mã, thông số môi trường, nguồn tải CIFAR-10/checkpoint và lệnh CLI 1 dòng cho từng bảng | Thành viên đối chiếu toàn bộ lệnh CLI, tên file checkpoint và số liệu với output thực tế trong `01_setup` & `02_reproduce` |
