# CHƯƠNG 4: THỰC NGHIỆM MỞ RỘNG VÀ XÂY DỰNG DEMO

Trong bài báo gốc của Xiang và cộng sự (USENIX Security 2021), các phân tích sâu về giới hạn kích thước miếng dán, ảnh hưởng của mặt nạ bảo vệ quá bảo thủ và độ trễ suy luận thực tế chủ yếu được thực hiện trên bộ dữ liệu ImageNette có độ phân giải `224×224`, trong khi chưa có số liệu đầy đủ trên CIFAR-10 (`32×32`). Để lấp đầy khoảng trống này, nhóm thực hiện triển khai 26 lượt chạy mở rộng có đối chứng trên nền tảng Google Colab (GPU NVIDIA Tesla T4, PyTorch 2.14.1+cu130, Python 3.13.16), gồm ba thí nghiệm E1, E2 và E3. Các kết quả tái lập ở Chương 3 (patch `0,4%`, `2,4%` và mặt nạ khớp chuẩn `v = w`) đóng vai trò nhóm đối chứng trực tiếp.

## 4.1. E1: Kiểm thử giới hạn chịu tải kích thước patch (Patch Stress-Test)

Thí nghiệm E1 kiểm tra giả thuyết rằng trên ảnh độ phân giải thấp CIFAR-10, cả `Mask-BN` (`BagNet-17`) và `Mask-DS` (`DS-4-ResNet-18`) sẽ sụp đổ độ chính xác bền vững chứng minh được (PRA) nhanh hơn khi diện tích miếng dán vượt mức `2,4%`. Nhóm thực hiện mở rộng diện tích patch qua ba ngưỡng mới là `4,8%`, `9,8%` và `25,0%` (tổng cộng 6 lượt chạy mới) trên trọn bộ `10.000` ảnh kiểm thử CIFAR-10, đặt cạnh hai mốc đối chứng `0,4%` và `2,4%`. Với `Mask-BN`, kích thước ảnh đầu vào sau nâng cấp là `192×192`, tương ứng kích thước miếng dán tăng từ `12×12` lên `96×96` pixel và cửa sổ đặc trưng bị ảnh hưởng `w` tăng từ `4` lên `14`. Với `Mask-DS`, kích thước ảnh giữ nguyên `32×32`, miếng dán tăng từ `2×2` lên `16×16` pixel và số dải bị nhiễm `w` tăng từ `5/32` lên `19/32`.

**Bảng 4.1:** Kết quả thực nghiệm mở rộng E1 trên CIFAR-10

| Phương pháp (Mô hình) | Cỡ patch | Kích thước pixel (Cửa sổ `w`) | Vai trò | Clean Acc (%) | PRA (%) | Thời gian (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Mask-BN` (`BagNet-17`) | 0,4% | 12×12 (`w = 4`) | Đối chứng | 84,50 | 63,81 | 547,4 |
| `Mask-BN` (`BagNet-17`) | 2,4% | 30×30 (`w = 6`) | Đối chứng (3 seeds) | 83,86 ± 0,00 | 47,32 ± 0,00 | 597,5 |
| `Mask-BN` (`BagNet-17`) | 4,8% | 42×42 (`w = 8`) | Mở rộng E1 | 83,35 | 26,75 | 501,8 |
| `Mask-BN` (`BagNet-17`) | 9,8% | 60×60 (`w = 10`) | Mở rộng E1 | 81,81 | 8,86 | 248,7 |
| `Mask-BN` (`BagNet-17`) | 25,0% | 96×96 (`w = 14`) | Mở rộng E1 | 76,20 | 0,18 | 129,4 |
| `Mask-DS` (`DS-4-ResNet-18`) | 0,4% | 2×2 (`w = 5/32`) | Đối chứng | 84,71 | 69,15 | 148,7 |
| `Mask-DS` (`DS-4-ResNet-18`) | 2,4% | 5×5 (`w = 8/32`) | Đối chứng | 84,59 | 57,71 | 151,0 |
| `Mask-DS` (`DS-4-ResNet-18`) | 4,8% | 7×7 (`w = 10/32`) | Mở rộng E1 | 84,65 | 47,58 | 148,0 |
| `Mask-DS` (`DS-4-ResNet-18`) | 9,8% | 10×10 (`w = 13/32`) | Mở rộng E1 | 84,22 | 27,96 | 140,4 |
| `Mask-DS` (`DS-4-ResNet-18`) | 25,0% | 16×16 (`w = 19/32`) | Mở rộng E1 | 84,10 | 0,00 | 132,9 |

Số liệu tại Bảng 4.1 và Hình 4.1 cho thấy ba xu hướng kỹ thuật quan trọng. Thứ nhất, `Mask-DS` duy trì ưu thế bền vững vượt trội so với `Mask-BN` suốt dải patch từ `0,4%` đến `9,8%`. Ngay tại mức patch `9,8%`, `Mask-DS` vẫn bảo toàn được `27,96%` PRA — cao hơn gấp ba lần mức `8,86%` của `Mask-BN` — trong khi độ chính xác trên ảnh sạch (Clean Acc) chỉ giảm nhẹ còn `84,22%` (so với `81,81%` của `Mask-BN`). Thứ hai, tại ngưỡng cực hạn `25,0%` diện tích ảnh, vùng bị nhiễm của `Mask-DS` đã chiếm `19/32` dải (vượt quá `50%` tổng số dải quan sát) và vùng bị nhiễm của `Mask-BN` chiếm `14×14` ô trên lưới đặc trưng `22×22` (xấp xỉ `40,5%` số đặc trưng cục bộ). Hệ quả là cả hai cơ chế phòng thủ đều chạm ngưỡng gãy chứng minh: PRA rơi xuống `0,00%` đối với `Mask-DS` và `0,18%` đối với `Mask-BN`, xác nhận đầy đủ giả thuyết ban đầu. Thứ ba, thời gian chạy chứng nhận của `Mask-BN` giảm dần từ `597,5 s` xuống `129,4 s` khi tăng cỡ patch do phần lớn mẫu sớm bị loại khỏi diện chứng nhận thành công ngay ở các bước kiểm tra đầu.

[FIGURE:fig2_e1_patch_stress_and_rf_tradeoff.png|Hình 4.1: Suy giảm PRA theo kích thước patch (E1) và đánh đổi trường tiếp nhận (RF Ablation)]

## 4.2. E2: Đánh giá mặt nạ quá bảo thủ (Over-Conservative Mask, Lemma 2)

Trong thực tế triển khai, người phòng thủ thường không biết chính xác kích thước miếng dán của kẻ tấn công mà phải đặt mặt nạ `m×m` lớn hơn cửa sổ nhiễu thực tế `w×w` để đảm bảo an toàn theo Bổ đề 2 (Lemma 2). Thí nghiệm E2 cố định miếng dán thực tế ở mức `2,4%` (`w = 6`) trên mô hình `Mask-BN-17` (`seed = 42`) và tăng dần kích thước mặt nạ phòng thủ `m` qua năm mức `6×6`, `8×8`, `10×10`, `12×12` và `14×14` trên `10.000` ảnh kiểm thử CIFAR-10.

Trong quá trình chạy lại mã nguồn gốc, nhóm thực hiện phát hiện và khắc phục hai lỗi lập trình ẩn trong hàm `provable_masking_large_mask()` tại tệp `utils/defense_utils.py`. Cụ thể, tại các dòng `318` và `325`, mã nguồn gốc sử dụng nhầm tên biến cục bộ chưa được khai báo gây lỗi `NameError`, đồng thời thiếu điều kiện kiểm soát biên dẫn đến phép chia `0/0` ở một số cấu hình cửa sổ. Sau khi vá độc lập hai vị trí này bằng phiên bản `provable_masking_large_mask_fixed()`, toàn bộ năm lượt chạy E2 đã hoàn tất ổn định và cho kết quả nhất quán.

**Bảng 4.2:** Ảnh hưởng của mặt nạ quá bảo thủ trên Mask-BN (w=6)

| Mặt nạ phòng thủ (`m×m`) | Patch giả định tương đương | Clean Acc (%) | `Δ` Clean (điểm %) | PRA (%) | `Δ` PRA (điểm %) | Thời gian (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `6×6` *(đối chứng)* | 2,4% | 83,86 | 0,00 | 47,32 | 0,00 | 651,0 |
| `8×8` | ~4,8% – 6,2% | 83,35 | -0,51 | 41,67 | -5,65 | 561,0 |
| `10×10` | ~9,8% | 81,81 | -2,05 | 34,46 | -12,86 | 503,4 |
| `12×12` | ~15,6% | 79,49 | -4,37 | 26,25 | -21,07 | 408,2 |
| `14×14` | 25,0% | 76,20 | -7,66 | 17,87 | -29,45 | 313,5 |

Kết quả tại Bảng 4.2 và Hình 4.2 khẳng định độ tin cậy của bản vá mã nguồn: tại mốc đối chứng `m = 6×6`, Clean Acc và PRA đạt đúng `83,86% / 47,32%`; tại mốc `m = 8×8`, kết quả đạt `83,35% / 41,67%`, khớp sát tuyệt đối với số liệu công bố trong phụ lục bản thảo arXiv của tác giả (`83,3% / 41,7%`). Khi người phòng thủ nới rộng mặt nạ lên `10×10`, `12×12` và `14×14`, chi phí đánh đổi trên ảnh độ phân giải thấp CIFAR-10 tăng rất nhanh: Clean Acc giảm `-7,66` điểm phần trăm (từ `83,86%` xuống `76,20%`) và PRA sụt `-29,45` điểm phần trăm (từ `47,32%` xuống `17,87%`). Mức suy giảm này nhạy hơn nhiều so với ImageNette trong bài báo gốc (vốn chỉ sụt khoảng `3` điểm phần trăm PRA). Dù vậy, cần lưu ý rằng mức PRA `17,87%` theo phân tích cận chặt của Lemma 2 (khi patch thật chỉ `2,4%`) vẫn cao hơn gần `100` lần so với mức `0,18%` ở E1 khi giả định patch thật đạt `25,0%`.

[FIGURE:fig3_e2_overconservative_mask.png|Hình 4.2: Ảnh hưởng của mặt nạ quá bảo thủ lên Clean Accuracy và PRA (E2)]

## 4.3. E3: Đánh giá độ trễ suy luận đơn ảnh (Single-Image Latency)

Để lượng hóa chi phí triển khai thời gian thực, thí nghiệm E3 đo độ trễ suy luận đơn ảnh (`bs = 1`) trên GPU NVIDIA Tesla T4 cho năm mô hình/cơ chế phòng thủ: `ResNet-50`, `BagNet-17`, `Mask-BN-17`, `DS-4-ResNet-18` và `Mask-DS`. Mỗi cấu hình chạy `20` ảnh làm nóng (warm-up) trước khi đo trung bình trên `200` ảnh CIFAR-10 thật, lặp lại qua `3` seeds (`42`, `123`, `456`), tổng cộng `15` lượt đo. Đồng thời, thời gian xử lý được đồng bộ bằng `torch.cuda.synchronize()` và tách bạch thành hai thành phần: lan truyền thuận trên GPU (GPU Forward) và tính toán mặt nạ/bỏ phiếu trên CPU (CPU Masking/Voting).

**Bảng 4.3:** Độ trễ suy luận đơn ảnh của các mô hình trên Tesla T4

| Mô hình / Cơ chế | Đầu vào | GPU Forward (ms/ảnh) | CPU Masking (ms/ảnh) | Tổng độ trễ (ms/ảnh) | Tỷ trọng CPU (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ResNet-50` *(gốc)* | 192×192 | 8,67 ± 1,58 | 0,00 ± 0,00 | 8,67 ± 1,58 | 0,00% |
| `BagNet-17` *(gốc)* | 192×192 | 9,73 ± 0,03 | 0,00 ± 0,00 | 9,73 ± 0,03 | 0,00% |
| `Mask-BN-17` *(Alg. 1)* | 192×192 (`w = 6×6`) | 9,44 ± 0,24 | 1,82 ± 0,14 | 11,26 ± 0,38 | 16,18% |
| `DS-4-ResNet-18` *(gốc)* | 32×32 (32 dải) | 102,86 ± 3,33 | 0,16 ± 0,01 | 103,02 ± 3,34 | 0,15% |
| `Mask-DS` *(Alg. 1)* | 32×32 (`w = 8×1`) | 101,62 ± 1,49 | 0,48 ± 0,02 | 102,10 ± 1,51 | 0,47% |

Bảng 4.3 và Hình 4.3 làm rõ một nghịch lý tốc độ rất đáng chú ý giữa hai chế độ vận hành của PatchGuard:

- **Suy luận phòng thủ thời gian thực (Algorithm 1):** `Mask-BN-17` chỉ mất `11,26 ± 0,38 ms/ảnh` (tăng thêm `1,53 ms` so với `BagNet-17` gốc do bước quét mặt nạ CPU tốn `1,82 ms`, chiếm `16,18%` tổng độ trễ). Tốc độ này **nhanh gấp `9,1×`** so với `Mask-DS` (`102,10 ± 1,51 ms/ảnh`) và `DS-4-ResNet-18` (`103,02 ± 3,34 ms/ảnh`). Nguyên nhân trực tiếp là cơ chế De-randomized Smoothing phải thực hiện tuần tự `32` lượt lan truyền thuận trên GPU cho `32` dải ảnh con, làm chi phí GPU Forward vọt lên hơn `101 ms/ảnh`.
- **Chứng nhận bền vững ngoại tuyến (Algorithm 2):** Ngược lại hoàn toàn, trong pha tái lập trên `10.000` ảnh kiểm thử, `Mask-BN-17` lại tốn trung bình `597 s` — **chậm hơn xấp xỉ `4×`** so với `Mask-DS` (`151 s`). Lý do nằm ở độ phức tạp tổ hợp của Algorithm 2: `Mask-BN` phải duyệt vét cạn mọi cặp cửa sổ nhiễu và mặt nạ chồng lấp trên lưới không gian hai chiều `22×22` bằng CPU (biến CPU thành nút thắt cổ chai trong khi GPU rảnh rỗi), còn `Mask-DS` chỉ phải duyệt trên trục một chiều gồm `32` dải.

Phát hiện này dẫn tới khuyến nghị triển khai thực tế rõ ràng: hệ thống thời gian thực ưu tiên độ trễ thấp nên lựa chọn `Mask-BN` (`~11,3 ms/ảnh`), còn bài toán ảnh độ phân giải thấp đặt nặng độ bền vững chứng minh tối đa và chấp nhận trễ `~102 ms/ảnh` nên lựa chọn `Mask-DS`.

[FIGURE:fig4_e3_inference_latency.png|Hình 4.3: So sánh độ trễ suy luận đơn ảnh (GPU và CPU) giữa các phương pháp phòng thủ (E3)]

## 4.4. Xây dựng hệ thống Demo trực quan

Nhằm minh họa trực quan cơ chế phát hiện và che phủ miếng dán của PatchGuard, nhóm thực hiện xây dựng hai thành phần trình diễn song song:

1. **Notebook thực nghiệm tương tác (`notebooks/05_demo_patchguard.ipynb`):** Trực quan hóa trực tiếp trên `3` ảnh CIFAR-10 thật đạt chứng nhận bền vững `Case 2`. Khi gắn miếng dán tấn công PGD kích thước `30×30` pixel (`2,4%` diện tích ảnh), các mô hình không phòng thủ (`ResNet-50` và `BagNet-17`) bị đánh lừa nhãn dự đoán. Trên bản đồ đặc trưng cục bộ `22×22`, cụm nhiễu đối kháng được cô lập rõ rệt và bị hàm `DETECT` khoanh trúng khung `6×6` để xóa về `0`, giúp `Mask-BN` bảo toàn đúng nhãn cả `3/3` ảnh phù hợp với Định lý 1.
2. **Ứng dụng web Streamlit (`demo/app.py`):** Thiết kế giao diện trực quan gồm ba tab chức năng chính:
   - *Tab 1 — Demo Tương tác Phòng thủ (Alg. 1 & 2):* Cho phép chọn ảnh mẫu CIFAR-10 thật hoặc tải ảnh riêng lên, điều chỉnh vị trí/cỡ patch tấn công PGD và ngưỡng `T`, so sánh tức thời kết quả giữa `ResNet-50`, `BagNet-17` và `Mask-BN`, xem biểu đồ bằng chứng `10` lớp trước/sau khi che mặt nạ cùng bảng chạy nhanh minh họa E1 và E2 ngay trên ảnh đang chọn.
   - *Tab 2 — Kết quả Thực nghiệm Nhóm 6 (40 lượt Colab T4):* Tích hợp trực tiếp các bảng CSV (`report/tables/*.csv`) và biểu đồ `300 DPI` (`report/figures/*.png`), giúp người xem lọc và tra cứu toàn bộ số liệu của `40` lượt chạy (tái lập gốc, E1, E2 và E3).
   - *Tab 3 — Nguyên lý & Thuật toán PatchGuard:* Tóm tắt ngắn gọn mô hình đe dọa, cơ chế mặt nạ bền vững và quy trình kiểm chứng toán học phục vụ trình bày báo cáo.
