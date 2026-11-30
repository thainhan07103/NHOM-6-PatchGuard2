Đề tài 14 : PatchGuard: A Provably Robust Defense against Adversarial Patches via Small Receptive Fields and Masking   
[Bài báo](https://www.usenix.org/conference/usenixsecurity21/presentation/xiang) · [GitHub](https://github.com/inspire-group/PatchGuard)

**Sản phẩm cần nộp:** 

1. Code \+ demo (có mở rộng 1 thực nghiệm)  
2. Papers tái lập (có mở rộng 1 thực nghiệm)  
3. Slides  
4. Nhật ký thực nghiệm: Một tài liệu riêng kèm theo gồm: nhật ký lỗi và cách khắc phục, bảng phân công công việc, và kê khai sử dụng AI.   
   Mở rộng thực nghiệm ở ít nhất một khía cạnh mới (dữ liệu khác, tham số khác, tấn công hoặc phòng thủ khác).

   Báo cáo kết quả trung thực: một kết quả "không tái lập được" có phân tích nguyên nhân thuyết phục được đánh giá cao ngang với kết quả tái lập thành công.

\=\> Dùng CIFAR10

# **\*\*\*Trí notes**

Bài báo có các thực nghiệm như sau

### **Nhóm 1: Thực nghiệm khảo sát nguyên nhân cốt lõi (Case Study / Motivation Analysis)**

* **Mục đích:** Chứng minh hai điểm yếu chí mạng của mạng CNN thông thường trước các miếng dán đối kháng (adversarial patches) nhỏ: (1) Trường thu nhận (receptive field) quá lớn khiến một patch nhỏ ảnh hưởng đến hầu hết các feature; (2) Cơ chế tổng hợp tuyến tính thông thường (như trung bình/tổng) không bảo mật trước các giá trị feature độc hại lớn.  
* **Cách thực hiện:**  
  * Lấy mẫu **5.000 ảnh ngẫu nhiên** từ tập validation của ImageNet, toàn bộ tập validation của **ImageNette** (10 lớp) và **CIFAR-10**.  
  * Sử dụng một patch có kích thước chiếm **3% tổng số pixel** của ảnh để thực hiện tấn công thực nghiệm.  
  * Trích xuất các local logits (logits cục bộ) từ các ảnh bị tấn công và ảnh sạch để phân tích tỷ lệ dự đoán cục bộ sai, đồng thời vẽ biểu đồ tần suất (histogram) phân bố giá trị logits cục bộ.

### **Nhóm 2: Đánh giá hiệu năng tổng thể của PatchGuard (Main Evaluation)**

* **Mục đích:** Đo lường độ chính xác trên dữ liệu sạch (**Clean Accuracy**) và độ chính xác kháng nhiễu chứng minh được (**Provable Robust Accuracy**) của PatchGuard, đồng thời so sánh trực tiếp với các phương pháp phòng thủ tiên tiến trước đó như IBP, CBN (Clipped BagNet), và DS (De-randomized Smoothing).  
* **Cách thực hiện:**  
  * **Bộ dữ liệu sử dụng:** ImageNet (1000 lớp), ImageNette (10 lớp), và CIFAR-10 (10 lớp).  
  * **Các mô hình thực thi:** Thử nghiệm hai nhánh kiến trúc tận dụng receptive field nhỏ:  
    * *Nhánh dùng nhân tích chập nhỏ:* BagNet (cụ thể là BagNet-33, BagNet-17, BagNet-9) kết hợp cơ chế Robust Masking gọi là **Mask-BN**.  
    * *Nhánh dùng mô hình ensemble (làm trơn phi ngẫu nhiên):* DS-ResNet (cụ thể là DS-25-ResNet-50 cho ImageNet/ImageNette và DS-4-ResNet-18 cho CIFAR-10) kết hợp Robust Masking gọi là **Mask-DS**.  
  * **Kích thước patch thử nghiệm:**  
    * Trên ImageNet và ImageNette: Thử nghiệm với các patch chiếm **1%, 2%, và 3%** tổng số pixel ảnh.  
    * Trên CIFAR-10: Thử nghiệm với các patch chiếm **0.4% và 2.4%** pixel ảnh.  
  * **Phương pháp tính toán:** Sử dụng thuật toán phân tích chứng minh độ robust (Algorithm 2 và Theorem 1 trong bài báo) để kiểm tra xem mô hình có luôn trả về kết quả đúng với mọi hình ảnh adversarial nằm trong ràng buộc đe dọa hay không.

### **Nhóm 3: Thực nghiệm phân tích chi tiết các thành phần (Detailed Analysis of PatchGuard)**

Nhóm này gồm nhiều thí nghiệm nhỏ để bóc tách ảnh hưởng của từng thành phần cấu thành hệ thống:

1. **Khảo sát ảnh hưởng của việc cắt xén giá trị logits (Clipping):** Thay đổi các cận cắt xén ${c}_{l},{c}_{h}$ trên các mô hình thuần (vanilla models) như ResNet-50 và các biến thể BagNet để xem độ chính xác trên ảnh sạch suy giảm thế nào.  
2. **Khảo sát tính bất biến của dự đoán với việc che miền đặc trưng (Feature Masking Invariance):** Dùng mô hình BagNet-17 (có $26\times 26$ local features), tiến hành che các vùng trượt (sliding windows) với nhiều kích thước khác nhau ($0\times 0$ đến $8\times 8$) trên ảnh sạch để đo tỷ lệ thay đổi dự đoán (masked accuracy và % windows per image).  
3. **Khảo sát kích thước Receptive Field:** So sánh hiệu năng giữa BagNet-33, BagNet-17 và BagNet-9 để tìm điểm cân bằng giữa độ chính xác sạch và độ chính xác robust.  
4. **Khảo sát ngưỡng phát hiện (Detection Threshold $T$):** Thay đổi ngưỡng $T$ từ $0.0$ đến $1.0$ trên BagNet-17 để đo lường độ chính xác sạch, độ robust, và tỷ lệ dương tính giả (False Positive \- FP).  
5. **Khảo sát các loại đặc trưng (Feature Types):** Đánh giá hiệu quả khi sử dụng các loại đặc trưng khác nhau đầu vào cho cơ chế robust masking: Logits, Confidence values (Xác suất tự tin), và Predictions (Nhãn dự đoán một chiều \- one-hot) trên cả Mask-BN và Mask-DS.  
6. **Khảo sát kích thước mặt nạ bảo vệ quá thận trọng (Over-conservative Masks):** Kiểm tra xem khi bộ bảo vệ sử dụng kích thước mặt nạ lớn hơn thực tế (dự trù cho patch lớn nhưng thực tế gặp patch nhỏ) thì độ chính xác bị ảnh hưởng ra sao.  
7. **Đánh giá hiệu suất thời gian (Efficiency):** Đo thời gian suy luận (inference time) trên mỗi bức ảnh (tính bằng mili-giây \- ms) của các mô hình ResNet-50, BagNet-17, DS-25-ResNet, Mask-BN và Mask-DS trên tập validation của ImageNette.

### **Nhóm 4: Thực nghiệm giới hạn của hệ thống và các biến thể nâng cao (Limitations and Limits of PatchGuard)**

* **Mục đích:** Tìm hiểu giới hạn chịu đựng của phương pháp khi đối mặt với các patch cực lớn (che khuất phần lớn vật thể) và đánh giá hiệu quả của phương pháp huấn luyện đối kháng chứng minh được (**Provable Adversarial Training**).  
* **Cách thực hiện:**  
  * **Khảo sát giới hạn kích thước patch:** Lấy mô hình Mask-BN-17 trên ImageNette và thử nghiệm với các patch tăng dần kích thước (từ các patch nhỏ đến các ô vuông che khuất khổng lồ lên tới $96\times 96$ pixels, tương đương che gần hết vật thể chính) để ghi nhận sự sụt giảm của Clean Accuracy và Provable Robust Accuracy.  
  * **Đánh giá Provable Adversarial Training (Phụ lục A):** Huấn luyện mô hình BagNet với một mặt nạ nằm ở vùng có bằng chứng lớp đúng lớn nhất (mô phỏng thuật toán kiểm chứng) và so sánh kết quả độ robust trước và sau khi áp dụng phương pháp huấn luyện này.

Phân công công việc đề xuất:

# **\*\*\*Nhân notes**

# **1\. Phân công cụ thể**

THÀNH VIÊN 1  
Research & Method

## **Nghiên cứu phương pháp**

Nhiệm vụ:

* Đọc toàn bộ paper và phân tích sâu phương pháp PatchGuard.  
* Tìm hiểu adversarial patch, receptive field, robust masking.  
* Phân tích Algorithm 1 từng bước.  
* Tìm hiểu cơ sở lý thuyết và phần chứng minh robustness.  
* Xác định các giả định và giới hạn của phương pháp.  
* Đề xuất cách diễn giải thuật toán bằng sơ đồ hoặc pseudocode.

Sản phẩm bàn giao:

1. Tài liệu tóm tắt phương pháp.  
2. Sơ đồ hoạt động PatchGuard.  
3. Giải thích Algorithm 1\.  
4. Phân tích các giả định và giới hạn.  
5. Nội dung phần phương pháp trong báo cáo.

THÀNH VIÊN 2  
Implementation & Reproduction

## **Nghiên cứu mã nguồn và tái lập**

Nhiệm vụ:

* Đọc toàn bộ paper và xác định quy trình thực nghiệm.  
* Phân tích GitHub chính thức: cấu trúc thư mục, module, file cấu hình.  
* Đối chiếu code với phương pháp mô tả trong paper.  
* Kiểm tra dataset, pretrained model, checkpoint.  
* Thiết lập môi trường và chạy lại thí nghiệm.  
* Ghi lại các vấn đề phát sinh khi tái lập.

Sản phẩm bàn giao:

1. Sơ đồ cấu trúc repository.  
2. Tài liệu hướng dẫn cài đặt và chạy.  
3. Bảng đối chiếu paper với code.  
4. Source code và cấu hình môi trường.  
5. Log và kết quả reproduction.

THÀNH VIÊN 3  
Evaluation & Extension

## **Nghiên cứu kết quả và mở rộng**

Nhiệm vụ:

* Đọc toàn bộ paper và phân tích thiết kế đánh giá.  
* Xác định các claims, hình và bảng kết quả quan trọng.  
* Tìm hiểu các metric như Clean Accuracy và PRA.  
* Xây dựng bảng so sánh kết quả paper gốc với kết quả tái lập.  
* Phân tích nguyên nhân sai lệch.  
* Đề xuất và thiết kế một thí nghiệm mở rộng.  
* Phân tích ý nghĩa, hạn chế và khả năng ứng dụng của kết quả.

Sản phẩm bàn giao:

1. Bảng tổng hợp claims và kết quả gốc.  
2. Bảng Original vs Reproduced.  
3. Thiết kế thí nghiệm Extension.  
4. Bảng và biểu đồ kết quả mở rộng.  
5. Nội dung đánh giá, thảo luận và kết luận.

# **2\. Lộ trình 5 ngày theo từng thành viên**

| Ngày | TV1 – Phương pháp | TV2 – Mã nguồn | TV3 – Đánh giá |
| ----- | ----- | ----- | ----- |
| 1 | Đọc paper, phân tích thuật toán | Đọc paper, khảo sát repository | Đọc paper, phân tích thực nghiệm |
| 2 | Hoàn thiện sơ đồ và cơ sở lý thuyết | Cài môi trường, kiểm tra code | Chốt claims, metric, số liệu gốc |
| 3 | Kiểm tra phương pháp thực thi | Chạy reproduction | Đối chiếu kết quả, phân tích sai lệch |
| 4 | Phân tích cơ sở extension | Triển khai và chạy extension | Phân tích kết quả extension |
| 5 | Viết phần lý thuyết, phương pháp | Hoàn thiện code, môi trường, log | Viết phần kết quả, đánh giá, kết luận |

# **3\. Những phần cả 3 phải cùng thực hiện**

Đây là những đầu việc không giao độc quyền cho bất kỳ thành viên nào.

| Công việc chung | Cách thực hiện |
| ----- | ----- |
| Đọc paper | Mỗi người đọc toàn bộ |
| Thảo luận paper | Cùng giải thích và thống nhất cách hiểu |
| Chọn claims | Cùng quyết định 2–4 claims |
| Thiết kế reproduction | Cùng thống nhất cấu hình và quy trình |
| Kiểm chứng kết quả | Cùng xem log, số liệu và đối chiếu |
| Extension | Cùng thống nhất giả thuyết và phương pháp |
| Báo cáo | Cùng đọc và phản biện bản hoàn chỉnh |
| Thuyết trình | Cả 3 đều phải hiểu toàn bộ nội dung |

