# Ngữ cảnh Dự án: Tái lập & Mở rộng PatchGuard

## 1. Thông tin chung
- **Nhóm thực hiện:** Nhóm 6 · **Kho mã GitHub:** https://github.com/thainhan07103/NHOM-6-PatchGuard2.git
- **Môn học:** Chuyên đề Chính sách và quản trị an ninh mạng (CTC003) — tỷ trọng 40% điểm môn học.
- **Đề tài đã chọn:** Đề tài 14 — *PatchGuard: A Provably Robust Defense against Adversarial Patches via Small Receptive Fields and Masking* (USENIX Security 2021).
  - Bài báo gốc: `DeBai/sec21-xiang.pdf` · Slides gốc: `DeBai/sec21_slides_xiang.pdf`
  - Link bài báo: https://www.usenix.org/conference/usenixsecurity21/presentation/xiang
  - Kho mã nguồn gốc: https://github.com/inspire-group/PatchGuard
- **Mức độ theo đề bài:** Trung bình (có checkpoint; gợi ý dùng ImageNette hoặc CIFAR-10 thay vì ImageNet đầy đủ).
- **Bộ dữ liệu nhóm chọn:** **CIFAR-10** (theo ghi chú trong `DeBai/PatchGuard Notes.md`).

## 2. Thang điểm đánh giá (10 điểm = 9,0 nhóm + 1,0 cá nhân)

| Tiêu chí | Điểm | Yêu cầu để đạt mức Xuất sắc (≥ 85%) |
| :--- | :---: | :--- |
| **A. Đọc hiểu, chọn claim** | 1,0 | Claim cụ thể, gắn với bảng/hình của bài gốc; nắm vững mô hình đe dọa. |
| **B. Tái lập và kho mã** | 2,5 | Chạy lại được bằng một lệnh theo README; môi trường cố định; nhiều lần chạy, có seed; log đầy đủ. |
| **C. So sánh, phân tích sai khác** | 1,5 | So sánh định lượng có độ lệch chuẩn; giải thích sai khác bằng thực nghiệm kiểm chứng. |
| **D. Mở rộng** | 1,5 | **Bắt buộc** ít nhất 01 mở rộng có thực nghiệm đầy đủ (đề tài mức Trung bình): giả thuyết rõ, thiết kế chặt chẽ (có đối chứng, độ đo phù hợp), kết luận đúng dữ liệu. |
| **E. Bài báo** | 1,5 | Đúng mẫu đã chọn (Tạp chí Khoa học ĐHCT hoặc CTU JISD); viết bằng lời của nhóm; lập luận chặt, trích dẫn APA chuẩn. |
| **F. Slides và trình bày** | 1,0 | Rõ ràng, đúng giờ, demo chạy được, trả lời tốt. |
| **G. Cá nhân** | 1,0 | Trả lời vấn đáp tốt về phần mình và toàn bài; commit và phân công tương xứng. |

## 3. Bốn sản phẩm bắt buộc phải nộp (đặt tên `STT Nhóm_TenDeTai_*`)
1. **Bài báo tái lập (Word + PDF):**
   - Định dạng: Chọn 1 trong 2 mẫu — *Tạp chí Khoa học Đại học Cần Thơ* (Tiếng Việt; tên bài, tác giả/đơn vị, tóm tắt, từ khóa song ngữ Việt–Anh; dấu `,` thập phân, dấu `.` hàng nghìn) hoặc *CTU Journal of Innovation and Sustainable Development* (Tiếng Anh; viết tắt ≥ 3 lần phải định nghĩa trong tóm tắt; dấu `.` thập phân, `,` hàng nghìn).
   - Quy cách: Tối đa **15 trang**, **không có phụ lục trong bài**, tóm tắt ≤ 200 từ (in nghiêng, không trích dẫn), 4–6 từ khóa (in nghiêng, xếp theo thứ tự chữ cái), bảng ≤ 7 cột dữ liệu, trích dẫn & TLTK chuẩn **APA**.
   - Cấu trúc: Tên bài & Tác giả → Tóm tắt & Từ khóa → 1. Giới thiệu → 2. Phương pháp → 3. Kết quả và Thảo luận → 4. Kết luận → Lời cảm tạ (nếu có) → Tài liệu tham khảo.
2. **Tài liệu kèm theo (file Excel `.xlsx` riêng do mẫu Tạp chí không cho phép phụ lục):**
   - Định dạng nhóm chọn: **Excel (`.xlsx`)** — dự kiến `report/Nhom6_PatchGuard_NhatKyThucNghiem.xlsx` gồm các sheet: `NhatKyLoi`, `PhanCongCongViec`, `KeKhaiAI` (kèm sheet `LogThucNghiem` nếu cần).
   - Nhật ký lỗi và cách khắc phục.
   - Bảng phân công công việc.
   - Kê khai sử dụng AI (công cụ, phần sử dụng, cách kiểm chứng).
3. **Slides & Trình bày (PDF + file gốc PowerPoint/Google Slides):**
   - Khoảng 12–18 trang, trình bày 15 phút + hỏi đáp 5–10 phút; tất cả thành viên đều trình bày một phần.
   - Có **demo ngắn** (video 1–2 phút hoặc chạy trực tiếp).
4. **Link kho mã (GitHub hoặc GitLab, công khai hoặc mời giảng viên):**
   - Gồm: `README` hướng dẫn chạy lại từng bảng kết quả bằng 1 lệnh, file môi trường (`environment.yml` / `requirements.txt` / `Dockerfile`), script, log và kết quả thô.
   - **Không đẩy dữ liệu lớn** (dataset/checkpoint nặng) lên kho; ghi rõ nguồn tải.

## 4. Phân công chính thức (hoán vị TV1 ↔ TV2 khớp lịch sử commit Git)
- **TV1 — T.Nhân (Setup & Tái lập gốc 14 lượt):** Phân tích GitHub gốc, dựng môi trường Colab, chạy tái lập CIFAR-10 (`01_setup_and_check.ipynb`, `02_reproduce_cifar10.ipynb`), quản lý `logs/reproduce/*`, viết phần Môi trường & Thiết lập thực nghiệm, Nhật ký lỗi, `README.md` 1 lệnh.
- **TV2 — M.Trí (Phương pháp, Tài liệu & Demo):** Phân tích bài gốc, adversarial patch, receptive field, robust masking, Algorithm 1 & 2, threat model, dựng `05_demo_patchguard.ipynb` (+ video demo 1–2 phút), viết phần Giới thiệu & Phương pháp, khung Slides và xuất file Excel Nhật ký thực nghiệm (`report/Nhom6_PatchGuard_NhatKyThucNghiem.xlsx`).
- **TV3 — K.Minh (Mở rộng Hướng 1 & Đánh giá):** Chạy `03_extension_cifar10.ipynb` (E1 stress-test patch, E2 over-conservative mask, E3 latency 5 model), dựng `04_analyze_and_plot.ipynb` ghép log của T.Nhân + K.Minh xuất bảng `mean ± std` & biểu đồ 300 DPI, cập nhật `memory/claims_and_results.md`, viết phần Kết quả, So sánh sai khác, Mở rộng & Kết luận.
- **Công việc chung cả nhóm:** Đọc toàn bộ bài báo, thống nhất 3 claim, kiểm chứng log/số liệu, đọc phản biện báo cáo, nắm toàn bài để trình bày & vấn đáp.

## 5. Quy ước làm việc & Môi trường thực thi
- **Chạy 100% trên Colab qua `.ipynb` (VS Code + Colab extension):** Toàn bộ code thực thi của dự án (dựng môi trường, tải dữ liệu/checkpoint, tái lập thực nghiệm, thực nghiệm mở rộng, tổng hợp log, tính `mean ± std`, vẽ biểu đồ, và demo) đều viết và chạy hoàn toàn trong các file `.ipynb` ở `notebooks/` trên runtime Google Colab.
- **Không chạy code dự án trên máy local:** Chỉ tạo và dùng `.venv` trên máy local trong trường hợp cần chạy Python để tự động sinh/build/chỉnh sửa file `.ipynb` (và thêm `.venv/` vào `.gitignore`).
- **Lưu trữ trí nhớ (`memory/`):** Mọi quyết định về claim, cấu hình siêu tham số, kết quả chạy, lỗi phát sinh và phần việc có AI hỗ trợ đều phải được ghi lại ngay vào `memory/`.
- **Liêm chính & An toàn:** Chỉ thử nghiệm trên mô hình/dữ liệu của nhóm (CIFAR-10); không sao chép hay dịch máy văn bản bài gốc; báo cáo trung thực mọi kết quả (kể cả khi không tái lập được).
