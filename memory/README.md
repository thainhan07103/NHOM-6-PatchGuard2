# Thư mục Memory — Bộ nhớ Dự án PatchGuard

Thư mục này lưu trữ toàn bộ ngữ cảnh, quyết định kỹ thuật, kết quả thực nghiệm và nhật ký lỗi/AI của nhóm nhằm tránh quên giữa các phiên làm việc và phục vụ trực tiếp cho việc viết bài báo tái lập, slides và tài liệu kèm theo.

## Danh sách file

| File | Mục đích | Khi nào cần cập nhật |
| :--- | :--- | :--- |
| [`project_context.md`](project_context.md) | Ngữ cảnh đề bài, rubric chấm điểm, 4 sản phẩm nộp, phân công nhóm, quy ước môi trường (Colab `.ipynb` + `.venv` local). | Khi chốt thay đổi về phạm vi, định dạng bài báo, hoặc phân công thành viên. |
| [`coding_workflow.md`](coding_workflow.md) | Quy trình chi tiết 6 Phase cho phần code (`.venv` local, Colab `.ipynb`, log, demo, 1-command README). | Khi bắt đầu phase mới hoặc điều chỉnh luồng chạy thực nghiệm. |
| [`claims_and_results.md`](claims_and_results.md) | Danh sách 2–4 claim đã chọn, bảng so sánh Gốc vs Tái lập (`mean ± std`), và thiết kế + kết quả thực nghiệm mở rộng. | Ngay sau khi chốt claim và sau mỗi lần chạy xong notebook trên Colab. |
| [`error_and_ai_log.md`](error_and_ai_log.md) | Nhật ký lỗi & cách khắc phục, bảng phân công chi tiết, kê khai sử dụng AI — xuất thẳng thành tài liệu kèm theo khi nộp. | Ngay khi gặp lỗi môi trường/code hoặc dùng AI hỗ trợ một phần việc cụ thể. |

## Quy ước cập nhật sau mỗi lần chạy thực nghiệm

1. **Không sửa số liệu cho khớp bài gốc:** Mọi kết quả tái lập và mở rộng phải ghi đúng theo log thô (kể cả khi không tái lập được).
2. **Gắn kèm đường dẫn log & seed:** Mỗi dòng kết quả trong `claims_and_results.md` phải trỏ tới file log cụ thể và ghi rõ random seed (chạy tối thiểu 3 lần nếu có yếu tố ngẫu nhiên).
3. **Cập nhật nhật ký lỗi ngay lập tức:** Khi xử lý lỗi thư viện (ví dụ PyTorch 1.7 cũ trên Colab) hay sai lệch script, ghi luôn vào `error_and_ai_log.md` để không quên lúc tổng hợp cuối kỳ.
