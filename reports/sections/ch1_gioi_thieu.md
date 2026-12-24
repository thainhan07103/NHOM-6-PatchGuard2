# CHƯƠNG 1: GIỚI THIỆU

## 1.1. Đặt vấn đề

Các mạng nơ-ron tích chập (Convolutional Neural Network — CNN) hiện nay đạt độ chính xác cao trong bài toán phân loại ảnh và được ứng dụng rộng rãi trong nhận diện biển báo, giám sát thông minh và kiểm duyệt nội dung. Tuy nhiên, độ tin cậy của các mô hình này bị đe dọa nghiêm trọng bởi tấn công miếng dán đối kháng (*adversarial patch*). Khác với nhiễu đối kháng chuẩn Lp đòi hỏi thay đổi đồng thời trên toàn bộ ảnh, adversarial patch chỉ cần thay đổi tùy ý giá trị điểm ảnh trong một vùng vuông cục bộ nhỏ nhưng vẫn đủ sức điều hướng dự đoán của mô hình (Brown et al., 2017; Karmon et al., 2018). Do tính chất cục bộ và độc lập với ngữ cảnh, kẻ tấn công có thể in miếng dán ra ngoài đời thực và gắn trực tiếp lên vật thể, tạo ra mối đe dọa thực tiễn đối với các hệ thống thị giác máy tính trong an ninh mạng.

Để đối phó, nhiều phương pháp phòng thủ thực nghiệm đã được đề xuất nhưng thường nhanh chóng bị vô hiệu hóa khi kẻ tấn công điều chỉnh thuật toán tối ưu thích ứng (*adaptive attack*). Thực tế đó thúc đẩy hướng nghiên cứu **phòng thủ có thể chứng minh được** (*provably robust defense*), trong đó độ chính xác của mô hình được đảm bảo bằng toán học trước mọi miếng dán nằm trong một mô hình đe dọa xác định. Các công trình tiên phong như Interval Bound Propagation (IBP) (Chiang et al., 2020) hay De-randomized Smoothing (DS) (Levine & Feizi, 2020) đã thiết lập những cận dưới bền vững đầu tiên, song còn bộc lộ hạn chế về độ chính xác sạch (*clean accuracy*), chi phí tính toán hoặc khả năng mở rộng. Tại hội nghị USENIX Security 2021, Xiang et al. (2021) đề xuất **PatchGuard** — cơ chế kết hợp mạng có vùng tiếp nhận nhỏ (*small receptive field*) và kỹ thuật che phủ đặc trưng bền vững (*robust masking*) nhằm cô lập ảnh hưởng của miếng dán cục bộ trước bước tổng hợp dự đoán.

Vì lý do an toàn và khả năng triển khai, việc tái lập độc lập kết quả của PatchGuard có ý nghĩa thiết thực nhằm kiểm chứng độ tin cậy của các khẳng định gốc, làm rõ nguyên nhân sai khác giữa lý thuyết và mã nguồn công khai, đồng thời đánh giá giới hạn thực tế của cơ chế phòng thủ trên ảnh độ phân giải thấp. Đây là cơ sở để nghiên cứu này chọn tập dữ liệu CIFAR-10 làm trọng tâm kiểm chứng và mở rộng.

## 1.2. Mục tiêu và phạm vi nghiên cứu

Nghiên cứu hướng đến bốn mục tiêu cụ thể trong phạm vi bài toán phân loại ảnh CIFAR-10 dưới mô hình đe dọa miếng dán vuông đơn liên tiếp không mục tiêu tại thời điểm kiểm thử:

1. **Tái lập kết quả gốc trên trọn bộ 10.000 ảnh kiểm thử CIFAR-10:** Tái lập có kiểm soát các biến thể phòng thủ PatchGuard (`Mask-BN` với nền BagNet-17 và `Mask-DS` với nền DS-4-ResNet-18) cùng các mô hình cơ sở (`CBN`, `DS`, `ResNet-50`, `BagNet-17`) ở hai kích thước miếng dán chuẩn là 0,4% và 2,4% diện tích ảnh.
2. **Kiểm chứng ba khẳng định (claim) trọng tâm C1–C3:**
   - **C1 (Hiệu năng chính trên CIFAR-10):** Kiểm chứng độ chính xác sạch (Clean Acc) và độ chính xác bền vững chứng minh được (Provable Robust Accuracy — PRA) của `Mask-BN` và `Mask-DS`, đặc biệt là ưu thế của `Mask-DS` trên ảnh độ phân giải thấp.
   - **C2 (So sánh baseline và độ sụt giảm Clean Acc):** Đối chiếu PatchGuard với `CBN`, `DS` và mô hình không phòng thủ (`ResNet-50`, `BagNet-17`) về đánh đổi giữa độ chính xác sạch và PRA.
   - **C3 (Tác động của provable adversarial training):** Xác minh mức tăng hiệu năng khi mô hình `Mask-BN-17` được huấn luyện đối kháng chứng minh được ở kích thước miếng dán 2,4%.
3. **Thực hiện các hướng mở rộng thực nghiệm có đối chứng (E1–E3 và RF Ablation):** Do các phân tích chuyên sâu trong bài báo gốc chủ yếu thực hiện trên ImageNette, nhóm thực hiện mở rộng trực tiếp trên CIFAR-10 gồm: khảo sát ngưỡng gãy chứng minh khi tăng miếng dán từ 0,4% đến 25,0% (**E1**); đánh giá mặt nạ bảo thủ (*over-conservative mask*) từ 6×6 đến 14×14 theo Bổ đề 2 (**E2**); đo độ trễ suy luận đơn ảnh thực tế phân tách phần GPU Forward và CPU Masking Overhead (**E3**); và phân tích ảnh hưởng của kích thước vùng tiếp nhận (*receptive field ablation*) trên họ BagNet-9, BagNet-17 và BagNet-33.
4. **Xây dựng bản trình diễn (demo) tương tác:** Thiết kế notebook minh họa trên Google Colab và ứng dụng web Streamlit cho phép quan sát trực quan tác động của miếng dán, bản đồ đặc trưng và quyết định phòng thủ của PatchGuard.

## 1.3. Đối tượng, môi trường và phân công thực hiện

**Đối tượng và dữ liệu nghiên cứu:** Toàn bộ thực nghiệm sử dụng tập kiểm thử chuẩn CIFAR-10 gồm 10.000 ảnh màu kích thước 32×32 thuộc 10 lớp đối tượng. Với nhóm mô hình BagNet, ảnh đầu vào được nội suy lên 192×192 theo đúng quy ước của kho mã gốc; với nhóm De-randomized Smoothing, mô hình xử lý trực tiếp ảnh 32×32 theo cấu hình dải (*band size*) bằng 4. Các kiến trúc được đánh giá bao gồm: `ResNet-50`, `BagNet-9`, `BagNet-17`, `BagNet-33` và `DS-4-ResNet-18`.

**Môi trường thực thi:** Toàn bộ quy trình tái lập, mở rộng và phân tích log được chạy thống nhất trên nền tảng Google Colab sử dụng GPU NVIDIA Tesla T4, ngôn ngữ Python 3.13.16 và thư viện PyTorch 2.14.1+cu130. Để đảm bảo tính lặp lại, nhóm thực hiện sử dụng các seed cố định (seed 42 cho toàn bộ cấu hình chuẩn và bộ 3 seed 42, 123, 456 cho các phép đo có độ lệch chuẩn như `Mask-BN` tại patch 2,4% và bài đo độ trễ E3). Tổng cộng có 40 lượt chạy thực nghiệm được lưu trữ thành log JSON/TXT thô gồm 14 lượt tái lập gốc và 26 lượt mở rộng.

**Bảng 1.1:** Phân công thực hiện của Nhóm 6

| STT | Họ và tên | Mã số học viên | Vai trò chính và nhiệm vụ phụ trách |
| :---: | :--- | :---: | :--- |
| 1 | Đặng Nguyễn Thái Nhân | M5125008 | Thiết lập môi trường Colab, tái lập 14 lượt thực nghiệm CIFAR-10, quản lý log `logs/reproduce/*`, viết phần Môi trường – Thiết lập, Nhật ký lỗi và hướng dẫn tái lập `README.md`. |
| 2 | Nguyễn Thị Minh Trí | M5125026 | Phân tích cơ sở lý thuyết (mô hình đe dọa, receptive field, Thuật toán 1 & 2), xây dựng demo Colab & Streamlit, viết phần Giới thiệu – Phương pháp, thiết kế slide và xuất bảng Excel nhật ký thực nghiệm. |
| 3 | Hồ Khải Minh | M5125017 | Thực thi 26 lượt mở rộng E1, E2, E3, tổng hợp 40 log xuất bảng `mean ± std` và biểu đồ 300 DPI, viết phần Kết quả – Phân tích sai khác – Mở rộng và Kết luận. |

## 1.4. Bố cục báo cáo

Ngoài phần mở đầu và tài liệu tham khảo, báo cáo được tổ chức thành 5 chương:

- **Chương 1 — Giới thiệu:** Trình bày bối cảnh tấn công adversarial patch, mục tiêu tái lập và mở rộng, đối tượng, môi trường thực thi và phân công nhóm.
- **Chương 2 — Cơ sở lý thuyết và phương pháp:** Mô tả mô hình đe dọa, kiến trúc mạng có vùng tiếp nhận nhỏ, cơ chế che phủ đặc trưng bền vững (Thuật toán 1 & 2), độ đo PRA và phương pháp kiểm chứng sai khác.
- **Chương 3 — Tái lập thực nghiệm bài báo gốc:** Trình bày thiết lập tái lập, kiểm chứng độ ổn định qua 3 seed, đối chiếu định lượng trên CIFAR-10, khảo sát cắt giảm trường tiếp nhận (RF Ablation) và phân tích các phần không tái lập được hoàn toàn.
- **Chương 4 — Thực nghiệm mở rộng và xây dựng Demo:** Trình bày ba thực nghiệm mở rộng E1 (patch stress-test), E2 (mặt nạ quá bảo thủ và bản vá Lemma 2), E3 (độ trễ suy luận đơn ảnh GPU/CPU), cùng hệ thống demo trên Colab và Streamlit.
- **Chương 5 — Kết luận và hướng phát triển:** Tổng hợp các đóng góp chính, những hạn chế còn tồn tại và đề xuất hướng nghiên cứu tiếp theo.
