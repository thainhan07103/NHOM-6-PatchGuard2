# CHƯƠNG 3: TÁI LẬP THỰC NGHIỆM BÀI BÁO GỐC

Chương này trình bày quá trình tái lập các kết quả cốt lõi của bài báo PatchGuard trên bộ dữ liệu CIFAR-10, kiểm chứng tính ổn định theo hạt giống ngẫu nhiên (*seed*), đánh giá ảnh hưởng của kích thước trường tiếp nhận (*receptive field*) và báo cáo trung thực các hạng mục không thể tái lập trọn vẹn cùng nguyên nhân kỹ thuật tương ứng.

## 3.1. Thiết lập tái lập và kiểm chứng độ ổn định

Toàn bộ 14 lượt chạy tái lập gốc được thực hiện trên tập kiểm thử đầy đủ gồm 10.000 ảnh của bộ dữ liệu CIFAR-10 (10 lớp, độ phân giải gốc 32 × 32 pixel). Nhóm thực hiện sử dụng môi trường điện toán đám mây Google Colab với GPU NVIDIA Tesla T4 (15.360 MiB VRAM, driver 580.82.07), hệ điều hành Linux 6.6.159-x86_64, Python 3.13.16, PyTorch 2.14.1+cu130 và torchvision 0.29.1+cu130 (CUDA 13.0). Năm bộ trọng số huấn luyện sẵn cho CIFAR-10 (`bagnet9_192_cifar.pth`, `bagnet17_192_cifar.pth`, `bagnet33_192_cifar.pth`, `ds_cifar.pth` và `resnet50_192_cifar.pth`) được tải trực tiếp từ thư mục Google Drive công khai đính kèm trong kho mã nguồn chính thức của tác giả.

Về tiền xử lý dữ liệu và cấu hình phòng thủ, các mô hình thuộc họ BagNet và ResNet-50 sử dụng phép nội suy Bicubic để phóng đại ảnh từ 32 × 32 lên 192 × 192 pixel rồi chuẩn hóa theo thống kê CIFAR-10; trong khi các mô hình De-randomized Smoothing (`DS` và `Mask-DS`) giữ nguyên độ phân giải gốc 32 × 32 với miền giá trị `[0, 1]` và kích thước dải `band_size = 4` (ngưỡng phiếu bầu `threshold = 0,2`). Tham số mặt nạ của PatchGuard tuân theo Bảng 3 trong bài báo gốc gồm `c_l = 0`, `c_h = ∞` và `T = 0`, trong đó `Mask-BN` trích xuất đặc trưng `logits` còn `Mask-DS` sử dụng `confidence`. Hai kích thước miếng dán (*patch*) tái lập chuẩn là 0,4% diện tích ảnh (12 × 12 pixel trên 192 × 192; 2 × 2 pixel trên 32 × 32) và 2,4% diện tích ảnh (30 × 30 pixel trên 192 × 192; 5 × 5 pixel trên 32 × 32). Để bảo đảm tương thích với PyTorch 2.14.1, nhóm thiết lập biến môi trường `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` khi nạp trọng số và truyền `PYTHONPATH` cho kịch bản `misc/test_acc.py`.

Do quá trình đánh giá độ chính xác sạch (*Clean Accuracy*) và độ chính xác bền vững chứng minh được (*Provable Robust Accuracy* – PRA) theo Thuật toán 2 diễn ra trực tiếp trên mô hình đã đóng băng trọng số, nhóm thực hiện kiểm chứng tính tất định bằng cách lặp lại cấu hình trọng tâm `Mask-BN` (BagNet-17, patch 2,4%, cửa sổ `w = 6`) trên 3 hạt giống ngẫu nhiên độc lập `seed ∈ {42, 123, 456}`. Kết quả thu được hoàn toàn trùng khớp giữa cả ba lần chạy với `Clean Accuracy = 83,86 ± 0,00%` và `PRA = 47,32 ± 0,00%` (thời gian chạy trung bình `597,5 ± 3,3 s`). Độ lệch chuẩn bằng 0,00% khẳng định tính tái lập tất định của quy trình kiểm chứng trên CIFAR-10 và cho phép nhóm sử dụng `seed = 42` cho các cấu hình đối chiếu còn lại mà không phát sinh nhiễu ngẫu nhiên đáng kể.

## 3.2. Kết quả tái lập trên tập CIFAR-10

Bảng 3.1 tổng hợp đối chiếu định lượng giữa các số liệu công bố trong bài báo gốc (Bảng 4, Bảng 5 và Bảng 14 của Xiang et al.) với kết quả tái lập thực tế của nhóm trên trọn 10.000 ảnh kiểm thử CIFAR-10.

**Bảng 3.1:** So sánh kết quả bài báo gốc và tái lập trên CIFAR-10

| Phương pháp / Mô hình | Cỡ patch | Clean gốc (%) | Clean tái lập (%) | PRA gốc (%) | PRA tái lập (%) | Thời gian (s) | Kết luận |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Undefended ResNet-50 | — | 97,0 | 97,01 | — | — | 50,4 | Tái lập được |
| Undefended BagNet-17 | — | 85,4 | 85,38 | — | — | 118,2 | Tái lập được |
| CBN (BagNet-17, w=4) | 0,4% | 84,2 | 82,87 | 44,2 | 53,79 | 125,5 | Tái lập một phần |
| CBN (BagNet-17, w=6) | 2,4% | 84,2 | 82,86 | 9,3 | 19,82 | 120,0 | Tái lập một phần |
| Mask-BN (BagNet-17, w=4) | 0,4% | 84,5 | 84,50 | 63,8 | 63,81 | 547,4 | Tái lập được |
| Mask-BN (BagNet-17, w=6) | 2,4% | 83,9 | 83,86 ± 0,00 | 47,3 | 47,32 ± 0,00 | 597,5 ± 3,3 | Tái lập được |
| DS (DS-4-ResNet-18) | 0,4% | 83,9 | 83,86 | 68,9 | 68,86 | 129,6 | Tái lập được |
| DS (DS-4-ResNet-18) | 2,4% | 83,9 | 83,86 | 56,2 | 56,25 | 129,6 | Tái lập được |
| Mask-DS (DS-4-ResNet-18) | 0,4% | 84,7 | 84,71 | 69,2 | 69,15 | 148,7 | Tái lập được |
| Mask-DS (DS-4-ResNet-18) | 2,4% | 84,6 | 84,59 | 57,7 | 57,71 | 151,0 | Tái lập được |

*Ghi chú:* Kết quả `Mask-BN (2,4%)` là giá trị trung bình và độ lệch chuẩn qua 3 seed `{42, 123, 456}`. Các sai lệch ở `CBN` do khác biệt trọng số huấn luyện được phân tích cụ thể tại Mục 3.4.

[FIGURE:fig1_reproduce_original_vs_reproduced.png|Hình 3.1: So sánh Clean Accuracy và Provable Robust Accuracy giữa bài báo gốc và kết quả tái lập trên CIFAR-10]

Từ số liệu tại Bảng 3.1 và biểu đồ trực quan ở Hình 3.1, nhóm thực hiện rút ra ba nhận xét quan trọng đối với các tuyên bố (*claim*) của bài báo gốc:

- **Kiểm chứng C1 (Hiệu năng cốt lõi — Tái lập được):** Toàn bộ cấu hình của `Mask-BN` và `Mask-DS` đều khớp với bài báo gốc trong sai số tuyệt đối tối đa 0,05 điểm phần trăm (chẳng hạn `Mask-DS` ở patch 0,4% đạt `69,15%` so với `69,2%`; `Mask-BN` ở patch 2,4% đạt `47,32%` so với `47,3%`). Kết quả tái lập đồng thời tái khẳng định ưu thế của `Mask-DS` so với `Mask-BN` trên bộ ảnh độ phân giải thấp CIFAR-10 ở cả hai độ đo: `Clean Accuracy` cao hơn `0,21` điểm phần trăm tại patch 0,4% (`84,71%` so với `84,50%`) và `0,73` điểm phần trăm tại patch 2,4% (`84,59%` so với `83,86%`); `PRA` cao hơn `5,34` điểm phần trăm tại patch 0,4% (`69,15%` so với `63,81%`) và `10,39` điểm phần trăm tại patch 2,4% (`57,71%` so với `47,32%`).
- **Kiểm chứng C2 (Đối chiếu các phương pháp cơ sở — Tái lập được phần cốt lõi):** Các mô hình nền không phòng thủ (`ResNet-50` đạt `97,01%`, `BagNet-17` đạt `85,38%`) và phương pháp `DS` (`83,86% / 68,86%` ở patch 0,4%; `83,86% / 56,25%` ở patch 2,4%) đều khớp sát trong biên độ sai số `≤ 0,05` điểm phần trăm. Độ suy giảm `Clean Accuracy` của `Mask-BN` (patch 2,4%) so với `BagNet-17` gốc đúng khoảng `1,52` điểm phần trăm (từ `85,38%` xuống `83,86%`), phù hợp với nhận định của tác giả (~1,5%). Riêng `Mask-DS` vượt `DS` ở cả `Clean Accuracy` (`+0,73` điểm phần trăm ở 2,4%) lẫn `PRA` (`+1,46` điểm phần trăm ở 2,4%).
- **Hiệu năng thời gian kiểm chứng trái ngược trên CIFAR-10:** Dù bài báo gốc báo cáo `Mask-BN` suy luận nhanh hơn `Mask-DS` trên ImageNette (224 × 224), khi chạy vòng lặp kiểm chứng toán học (Thuật toán 2) trên trọn 10.000 ảnh CIFAR-10, `Mask-DS` chỉ mất `148,7–151,0 s`, nhanh hơn gần 4 lần so với `Mask-BN` (`547,4–597,5 s`). Nguyên nhân là lưới đặc trưng 2 chiều (22 × 22) của BagNet tạo gánh nặng duyệt vét cạn lớn trên CPU hơn so với trục 1 chiều (32 dải) của `DS`. Hiện tượng này sẽ được phân tách định lượng giữa pha GPU suy luận thực tế và pha CPU quét mặt nạ trong Chương 4.

## 3.3. Nghiên cứu cắt giảm trường tiếp nhận (RF Ablation)

Kích thước trường tiếp nhận (*receptive field* – RF) quyết định trực tiếp sự đánh đổi giữa khả năng giữ ngữ cảnh nhận dạng ảnh sạch và mức độ cô lập ảnh hưởng của miếng dán đối nghịch. Bên cạnh cấu hình mặc định `BagNet-17`, nhóm tiến hành bổ sung hai lượt đánh giá `Mask-BN` với `BagNet-9` và `BagNet-33` trên cùng điều kiện patch 2,4% (`p = 30` pixel trên ảnh 192 × 192, `seed = 42`). Bảng 3.2 trình bày chi tiết kết quả khảo sát.

**Bảng 3.2:** Ảnh hưởng của kích thước trường tiếp nhận trên CIFAR-10 (patch 2,4%, seed 42)

| Mô hình | Cửa sổ `w` | Undef Clean (%) | Clean Acc (%) | PRA (%) | Thời gian (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BagNet-9 (w=5) | 5 | 76,36 | 75,56 | 51,66 | 615,6 |
| BagNet-17 (w=6) | 6 | 85,38 | 83,86 | 47,32 | 597,1 |
| BagNet-33 (w=8) | 8 | 91,28 | 88,99 | 42,75 | 468,3 |

Kết quả tại Bảng 3.2 bộc lộ rõ quy luật đánh đổi đơn điệu khi thay đổi RF từ 9 × 9 lên 33 × 33 pixel:

- Khi thu hẹp trường tiếp nhận từ `BagNet-33` về `BagNet-9`, mỗi miền đặc trưng cục bộ bị miếng dán 30 × 30 làm nhiễm bẩn có phạm vi nhỏ hơn (cửa sổ `w` giảm từ 8 xuống 5 ô), giúp `PRA` tăng đều **`+8,91` điểm phần trăm** (từ `42,75%` lên `51,66%`).
- Đổi lại, khả năng khai thác thông tin toàn cục bị giới hạn khiến `Undef Clean` giảm mạnh `−14,92` điểm phần trăm (từ `91,28%` xuống `76,36%`) và `Clean Acc` sau khi áp dụng `Mask-BN` sụt giảm **`−13,43` điểm phần trăm** (từ `88,99%` xuống `75,56%`).
- Về chi phí kiểm chứng, `BagNet-33` có thời gian chạy ngắn nhất (`468,3 s`) do kích thước lưới đặc trưng đầu ra nhỏ hơn và số lượng ảnh bị trả về sớm ở bước kiểm tra nhãn sạch/mô phỏng nhỏ hơn `BagNet-17` (`597,1 s`) và `BagNet-9` (`615,6 s`).

Từ đó có thể thấy `BagNet-17` đóng vai trò điểm cân bằng hợp lý nhất trên CIFAR-10, duy trì được `Clean Acc` ở mức `83,86%` trong khi vẫn đạt `PRA` `47,32%`.

## 3.4. Các phần không tái lập được hoàn toàn và nguyên nhân

Để bảo đảm tính trung thực khoa học trong đánh giá tái lập, nhóm báo cáo rõ ba hạng mục không thể tái lập trọn vẹn so với bài báo gốc:

1. **Phương pháp đối chứng `CBN` (C2) và nhánh `Mask-BN (Conventional)` trong C3:** Theo Mục 6.1 của bài báo gốc, tác giả đánh giá `CBN` trên mô hình `BagNet-17` huấn luyện thông thường (*conventional training*), trong khi `Mask-BN` sử dụng mô hình huấn luyện đối kháng chứng minh được (*provable adversarial training*). Tương tự, Bảng 14 (tuyên bố C3) đối chiếu `Mask-BN-17` giữa huấn luyện thường (`82,6% / 31,7%`) và huấn luyện đối kháng (`83,9% / 47,3%`). Tuy nhiên, thư mục Google Drive chính thức của dự án chỉ phát hành duy nhất tệp trọng số `bagnet17_192_cifar.pth` đã qua huấn luyện đối kháng chứng minh được (minh chứng qua `Clean Acc` không phòng thủ `85,38%` và `Mask-BN` `PRA = 47,32%`), hoàn toàn không kèm theo trọng số huấn luyện thông thường. Khi nhóm chạy `CBN` trên chính trọng số này, `PRA` đạt `53,79%` (patch 0,4%) và `19,82%` (patch 2,4%), cao hơn bài báo gốc từ `+9,59` đến `+10,52` điểm phần trăm nhưng `Clean Acc` giảm nhẹ khoảng `1,3` điểm phần trăm (`82,87%` và `82,86%`). Dù vậy, kết quả này vẫn chứng minh gián tiếp một nhận định quan trọng của bài báo: ngay cả trên cùng một bộ trọng số đã huấn luyện đối kháng, cơ chế phát hiện và che mặt nạ của `Mask-BN` (`63,81%` và `47,32%`) vẫn vượt xa cơ chế cắt ngưỡng `tanh` của `CBN` (`53,79%` và `19,82%`).
2. **Phương pháp đối chứng `IBP` của Chiang et al. (trong C2):** Trong Bảng 4 của bài báo gốc, `IBP` được liệt kê như một mốc đối chứng với hiệu năng trên CIFAR-10 khá thấp (`65,8% / 51,9%` ở patch 0,4% và `47,8% / 30,8%` ở patch 2,4%). Tuy nhiên, mã nguồn chính thức của PatchGuard không tích hợp kịch bản triển khai hay trọng số cho `IBP` (đây là phương pháp từ công trình độc lập của nhóm tác giả khác). Do đó, nhóm không chạy lại `IBP` mà chỉ giữ số liệu công bố gốc để tham khảo trong phần so sánh lý thuyết.
3. **Các tập dữ liệu độ phân giải cao `ImageNette` và `ImageNet`:** Bài báo gốc còn đánh giá PatchGuard trên `ImageNette` (224 × 224) và `ImageNet` (224 × 224, quy mô lớn). Trong phạm vi đề tài môn học với giới hạn tài nguyên của Google Colab bản miễn phí (GPU Tesla T4, giới hạn thời gian phiên và dung lượng lưu trữ tạm), đồng thời để đảm bảo trọng tâm khảo sát sâu và lặp kiểm chứng đầy đủ trên cùng một nền dữ liệu chuẩn, nhóm không tái lập hai tập dữ liệu này mà tập trung toàn bộ 40 lượt thực nghiệm (14 lượt tái lập và 26 lượt mở rộng) trên trọn 10.000 ảnh kiểm thử CIFAR-10.
