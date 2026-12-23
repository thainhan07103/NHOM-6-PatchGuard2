# Thư mục Memory — Bộ nhớ Dự án PatchGuard

Thư mục này lưu trữ toàn bộ ngữ cảnh, quyết định kỹ thuật, kết quả thực nghiệm và nhật ký lỗi/AI của nhóm nhằm tránh quên giữa các phiên làm việc và phục vụ trực tiếp cho việc viết bài báo tái lập, slides và tài liệu kèm theo.

## Danh sách file

| File | Mục đích | Khi nào cần cập nhật |
| :--- | :--- | :--- |
| [`project_context.md`](project_context.md) | Ngữ cảnh đề bài, rubric chấm điểm, 4 sản phẩm nộp, phân công nhóm, quy ước môi trường (Colab `.ipynb` + `.venv` local). | Khi chốt thay đổi về phạm vi, định dạng bài báo, hoặc phân công thành viên. |
| [`coding_workflow.md`](coding_workflow.md) | Quy trình chi tiết 6 Phase cho phần code (`.venv` local, Colab `.ipynb`, log, demo, 1-command README). | Khi bắt đầu phase mới hoặc điều chỉnh luồng chạy thực nghiệm. |
| [`claims_and_results.md`](claims_and_results.md) | Danh sách 2–4 claim đã chọn, bảng so sánh Gốc vs Tái lập (`mean ± std`), và thiết kế + kết quả thực nghiệm mở rộng. | Ngay sau khi chốt claim và sau mỗi lần chạy xong notebook trên Colab. |
| [`error_and_ai_log.md`](error_and_ai_log.md) | Nhật ký lỗi & cách khắc phục, bảng phân công chi tiết, kê khai sử dụng AI — xuất thẳng thành tài liệu kèm theo khi nộp. | Ngay khi gặp lỗi môi trường/code hoặc dùng AI hỗ trợ một phần việc cụ thể. |

## Trạng thái Tiến độ (Live Tracker)

| Giai đoạn / Hạng mục | Trạng thái | Chi tiết & Việc tiếp theo |
| :--- | :--- | :--- |
| **Phase 0: Khung repo, `.gitignore`, `.ai_guides/`** | Hoàn tất | Đã dựng cấu trúc chuẩn, khóa `.gitignore` (bỏ qua `.ai_guides/`, `data/`, `*.pth`, `PatchGuard/`). |
| **Phase 1: `notebooks/01_setup_and_check.ipynb`** | Hoàn tất | Đã tải đủ 5 checkpoint CIFAR-10 (`bagnet9/17/33_192_cifar.pth`, `ds_cifar.pth`, `resnet50_192_cifar.pth`), load `[OK]`, `mask_bn.py`/`mask_ds.py` CLI OK. |
| **Phase 2: `notebooks/02_reproduce_cifar10.ipynb`** | Hoàn tất (14/14 lượt) | Khớp sát Table 4 & 5 (`Mask-BN`, `Mask-DS`, `DS`, `ResNet`, `BagNet-9/17/33`); `CBN` +10% PRA do dùng chung checkpoint adv. training. **Đã sửa 10 file `logs/reproduce/*.json` khớp stdout `.txt` thô.** |
| **Phase 3: `notebooks/03_extension_cifar10.ipynb`** | Hoàn tất (26/26 lượt) | Hoàn tất Hướng mở rộng 1 (6 E1 + 5 E2 + 15 E3) trên Colab Tesla T4; đã sửa nhãn mô tả `23×23` → `22×22` trong source Cell 2 & 4 (giữ nguyên output). |
| **Phase 4: `notebooks/04_analyze_and_plot.ipynb`** | Hoàn tất | Đã chạy lại sau khi sửa `parse_companion_txt()`, nhãn `fig3` (`22×22`) và chống đè chữ `fig2`; đã xác minh 4 hình 300 DPI (`report/figures/*.png`) & 4 bảng (`report/tables/*.csv`) khớp 100% log thô. |
| **Phase 5: Demo, `README.md`, Bài báo, Slides, Excel Nhật ký** | Đang hoàn thiện | Đã chạy `05_demo_patchguard.ipynb` (9/9 cell pass, đã sửa nhãn động `[ĐÚNG]`/`[SAI]`) và dựng giao diện tương tác Streamlit tại `demo/` (`app.py`, `patchguard_engine.py`, `requirements.txt`, `README.md`). Còn lại: thay ảnh mới vào Slide 8/11/12 & Slide 14, rà soát/xuất PDF bài báo `main.tex` (và DOCX nếu GV yêu cầu). |

---

## Quy ước cập nhật sau mỗi lần chạy thực nghiệm

1. **Không sửa số liệu cho khớp bài gốc:** Mọi kết quả tái lập và mở rộng phải ghi đúng theo log thô (kể cả khi không tái lập được).
2. **Gắn kèm đường dẫn log & seed:** Mỗi dòng kết quả trong `claims_and_results.md` phải trỏ tới file log cụ thể và ghi rõ random seed (chạy tối thiểu 3 lần nếu có yếu tố ngẫu nhiên).
3. **Cập nhật nhật ký lỗi ngay lập tức:** Khi xử lý lỗi thư viện (ví dụ PyTorch 1.7 cũ trên Colab) hay sai lệch script, ghi luôn vào `error_and_ai_log.md` để không quên lúc tổng hợp cuối kỳ.
