# CHƯƠNG 2: CƠ SỞ LÝ THUYẾT VÀ PHƯƠNG PHÁP PATCHGUARD

Chương này trình bày nền tảng lý thuyết của khung phòng thủ có chứng minh toán học PatchGuard (Xiang và cs., 2021), bao gồm mô hình mối đe dọa, hai kiến trúc mạng có trường tiếp nhận nhỏ (BagNet và De-randomized Smoothing), cơ chế che chắn mạnh (*Robust Masking* — Algorithm 1), thủ tục chứng minh độ bền vững (*Provable Analysis* — Algorithm 2) và bảng thông số cấu hình thực nghiệm trên bộ dữ liệu CIFAR-10.

## 2.1. Mô hình mối đe dọa (Threat Model)

Xét mô hình phân loại ảnh f với đầu vào sạch x ∈ [0, 1]^(H × W × C) thuộc nhãn đúng y ∈ {0, 1, ..., K − 1}, trong đó K = 10 đối với CIFAR-10. Trong kịch bản tấn công né tránh không mục tiêu ở thời điểm kiểm thử (*untargeted test-time evasion*), kẻ tấn công thay đổi tùy ý giá trị điểm ảnh (pixel) bên trong **một vùng vuông liên tiếp duy nhất** kích thước tối đa p × p tại bất kỳ vị trí nào trên ảnh, kể cả đè trực tiếp lên đối tượng chính. Tập hợp toàn bộ ảnh đối kháng hợp lệ tạo ra từ x được ký hiệu là A_p(x).

Kẻ tấn công được giả định là kẻ tấn công hộp trắng thích nghi (*white-box adaptive attacker*), có toàn quyền biết kiến trúc mô hình, trọng số, thuật toán phòng thủ và không bị giới hạn bởi phương pháp tối ưu cụ thể. Về phía phòng thủ, hệ thống chỉ biết cận trên kích thước miếng dán p (trên CIFAR-10, hai mức đánh giá chuẩn chiếm 0,4% và 2,4% tổng diện tích ảnh), hoàn toàn không biết vị trí đặt hay nội dung bên trong miếng dán.

Để lượng hóa hiệu năng một cách chặt chẽ và độc lập với thuật toán tấn công, nghiên cứu sử dụng hai độ đo chuẩn:

- **Độ chính xác trên ảnh sạch (Clean Accuracy):** tỷ lệ ảnh sạch x trong tập kiểm thử (10.000 ảnh CIFAR-10) được hệ thống phòng thủ phân loại đúng nhãn y.
- **Độ chính xác bền vững chứng minh được (Provable Robust Accuracy — PRA):** tỷ lệ ảnh sạch x vừa được phân loại đúng, vừa được chứng minh toán học rằng với mọi ảnh đối kháng hợp lệ x' ∈ A_p(x) thì f(x') = y. Do bảo chứng dựa trên phân tích cận toán học thay vì chạy tấn công mô phỏng, PRA là cận dưới chắc chắn cho độ chính xác thực tế trước mọi kẻ tấn công nằm trong mô hình mối đe dọa.

## 2.2. Kiến trúc mạng có trường tiếp nhận nhỏ

Trong các mạng nơ-ron tích chập sâu tiêu chuẩn như ResNet-50 (trường tiếp nhận 483 × 483), một miếng dán nhỏ chiếm 3% diện tích ảnh đã đủ lan truyền ảnh hưởng ra phần lớn bản đồ đặc trưng cục bộ. Khi kết hợp với phép gộp trung bình toàn cục (*global average pooling*) không có chặn, các giá trị *local logits* độc hại cực lớn dễ dàng áp đảo nhãn đúng (tỷ lệ lỗi toàn cục đạt 95,5% trên CIFAR-10 theo công bố gốc). PatchGuard khắc phục lỗ hổng này ở tầng trích xuất đặc trưng bằng cách sử dụng các mạng có trường tiếp nhận (*receptive field*) nhỏ kích thước r × r dịch chuyển theo bước nhảy (*stride*) s.

Mỗi phần tử trên bản đồ đặc trưng cục bộ u = g_θ(x) ∈ R^(H' × W' × K) chỉ phụ thuộc vào một vùng nhỏ của ảnh đầu vào. Do đó, khi có một miếng dán p × p, số đặc trưng cục bộ tối đa bị ảnh hưởng luôn nằm gọn trong một cửa sổ liên tiếp kích thước w × w, xác định bởi công thức:

**w = ⌈(p + r − 1) / s⌉**

Trong khung PatchGuard trên CIFAR-10 (K = 10), hai nhánh kiến trúc tiêu biểu được triển khai gồm:

- **Nhánh BagNet (Mask-BN):** Được xây dựng theo thiết kế của Brendel và Bethge (2019), BagNet thay thế phần lớn các nhân tích chập 3 × 3 của ResNet-50 bằng nhân 1 × 1 với bước nhảy s = 8 nhằm cố định trường tiếp nhận nhỏ tại r ∈ {9, 17, 33}, tương ứng ba biến thể **BagNet-9**, **BagNet-17** và **BagNet-33**. Biến thể có r càng nhỏ giúp cô lập miếng dán càng chặt (cửa sổ w nhỏ hơn), song làm giảm khả năng nắm bắt ngữ cảnh toàn cục của vật thể. Trên CIFAR-10, ảnh gốc 32 × 32 được phóng to lên 192 × 192 bằng nội suy Bicubic. Riêng cấu hình chuẩn **BagNet-17** tạo ra lưới bản đồ đặc trưng (*local logits*) kích thước 22 × 22 × 10. Với miếng dán chiếm 0,4% diện tích (p = 12) và 2,4% (p = 30), kích thước cửa sổ bị ảnh hưởng tối đa lần lượt là w = 4 và w = 6. Khi huấn luyện có đối kháng chứng minh được (*provable adversarial training*), BagNet trừ sẵn cửa sổ 6 × 6 lớn nhất của lớp đúng trong quá trình lan truyền thuận để mạng học phân bổ bằng chứng đồng đều hơn trên ảnh.
- **Nhánh De-randomized Smoothing (Mask-DS):** Dựa trên phương pháp của Levine và Feizi (2020), biến thể **DS-4-ResNet-18** hoạt động trực tiếp trên ảnh gốc 32 × 32 mà không cần phóng to. Ảnh đầu vào được chia thành 32 dải cột dọc cuộn vòng quanh biên với bề rộng dải **band_size = 4** (b = 4, bước nhảy s = 1). Bộ phân loại ResNet-18 xử lý từng dải rồi gom xác suất softmax (*confidence*) thành bản đồ đặc trưng một chiều kích thước 32 × 1 × 10. Với cấu trúc dải này, miếng dán p × p chạm tối đa w = p + b − 1 dải; cụ thể, patch 0,4% (2 × 2 điểm ảnh) tương ứng w = 5 và patch 2,4% (5 × 5 điểm ảnh) tương ứng w = 8.

## 2.3. Cơ chế che chắn mạnh (Robust Masking - Algorithm 1)

Việc giới hạn trường tiếp nhận chỉ cô lập được vị trí bị nhiễm chứ chưa ngăn được kẻ tấn công bơm giá trị đặc trưng cực lớn vào cửa sổ w × w. Tầng phòng thủ thứ hai của PatchGuard giải quyết vấn đề này bằng thuật toán **ROBUSTMASKING** (Algorithm 1), gồm bước cắt chặn (*clipping*) và bước phát hiện – che chắn (*detect-and-mask*) trên từng lớp phân loại.

Quy trình thực hiện của **Algorithm 1 (ROBUSTMASKING)** với đầu vào là ảnh x, bộ trích xuất đặc trưng g_θ, kích thước cửa sổ w, cận cắt [c_l, c_h] và ngưỡng phát hiện `thres` (ký hiệu T ∈ [0, 1]) như sau:

1. **Bước cắt chặn đặc trưng:** Tính bản đồ cục bộ và cắt về miền không âm: u ← clip(g_θ(x), c_l, c_h) ∈ R^(H' × W' × K), mặc định c_l = 0 và c_h = +∞. Việc đặt c_l = 0 nhằm ngăn chặn kẻ tấn công chèn các giá trị âm cực lớn vào vùng patch để kéo tụt điểm số của lớp đúng.
2. **Bước phát hiện vùng nghi ngờ (DETECT):** Với từng lớp c ∈ {0, ..., K − 1}, tính tổng bằng chứng toàn bản đồ S_c = ∑ u_(i,j,c) và trượt cửa sổ kích thước w trên mọi vị trí hợp lệ W_w để tìm vùng có tổng đặc trưng lớn nhất M_c = max_(m ∈ W_w) ∑_((i,j) ∈ m) u_(i,j,c).
3. **Bước che chắn và tổng hợp:** Nếu S_c > 0 và tỷ lệ tập trung bằng chứng M_c / S_c > T (tức vượt ngưỡng `thres`), hệ thống coi vùng cực đại đó là vùng nghi ngờ chứa miếng dán độc hại và loại bỏ khỏi tổng điểm: e_c ← S_c − M_c. Ngược lại, giữ nguyên e_c ← S_c. Khi cấu hình mặc định T = 0, cửa sổ lớn nhất của mỗi lớp luôn bị che bỏ bất kể ảnh sạch hay bị tấn công.
4. **Bước quyết định nhãn:** Trả về nhãn dự đoán ŷ = argmax_c e_c.

So với cơ chế cắt chặn của **Clipped BagNet (CBN)** do Zhang và cs. (2020) đề xuất — vốn áp dụng hàm nén tanh hoặc cắt biên cứng lên toàn bộ giá trị đặc trưng cục bộ rồi vẫn cộng trực tiếp vùng bị nhiễm vào tổng điểm — cách tiếp cận *detect-and-mask* của PatchGuard loại bỏ hoàn toàn đóng góp của cửa sổ nghi ngờ w × w ra khỏi phép tổng hợp. Nhờ đó, CBN vẫn bị suy giảm độ bền vững đáng kể khi diện tích patch tăng lên (ví dụ trên patch 2,4%, tổng các giá trị bị cắt vẫn đủ gây nhiễu), trong khi PatchGuard giữ được giới hạn sai số chặt hơn mà chỉ làm giảm nhẹ độ chính xác trên ảnh sạch.

## 2.4. Thủ tục chứng minh độ bền vững (Provable Robustness - Algorithm 2)

Thay vì thử nghiệm với từng thuật toán tấn công cụ thể, PatchGuard chứng nhận độ bền vững trực tiếp trên bản đồ đặc trưng sạch u = clip(g_θ(x), 0, c_h) bằng thuật toán **PROVABLE ANALYSIS** (Algorithm 2). Thủ tục duyệt vét cạn mọi vị trí vùng nhiễm độc hợp lệ w* ∈ W_w (chẳng hạn 289 vị trí đối với Mask-BN trên lưới 22 × 22 với w = 6, hoặc 32 vị trí đối với Mask-DS trên lưới 32 × 1 với w = 8).

Dựa trên cơ sở toán học của **Bổ đề 1 (Lemma 1)** và **Bổ đề 2 (Lemma 2)** trong bài báo gốc, cận điểm số xấu nhất sau che chắn được xác lập cho từng vị trí giả định w*:

- **Cận trên của lớp sai c ≠ y (Lemma 1):** Gọi W_c(w*) là tổng bằng chứng sạch của lớp c nằm bên trong vùng w*, và t_c = S_c − W_c(w*) là tổng sạch nằm ngoài vùng bị tấn công. Khi T = 0 hoặc T > 0, điểm sau bước che chắn của lớp sai c không thể vượt quá cận trên: **ē_c(w*) = (S_c − W_c(w*)) / (1 − T)** (rút gọn thành ē_c(w*) = t_c khi T = 0). Kể cả khi kẻ tấn công bơm giá trị lớn tùy ý vào w*, bước `DETECT` sẽ phát hiện và che vùng có tổng lớn nhất nên phần đóng góp ròng còn lại không vượt qua cận trên này.
- **Cận dưới của lớp đúng y (Lemma 1):** Trong kịch bản tệ nhất đối với lớp đúng y, miếng dán xóa sạch toàn bộ bằng chứng trong w* về 0, đồng thời bước `DETECT` tiếp tục trừ nhầm một cửa sổ sạch lớn nhất M_y^(out) nằm ở phần bản đồ còn lại u_y^(out) = u_y ⊙ (1 − 1_(w*)). Khi T = 0, cận dưới điểm của lớp đúng là: **e̲_y(w*) = (S_y − W_y(w*)) − M_y^(out)**.
- **Trường hợp mặt nạ bảo thủ lớn hơn patch (Lemma 2):** Khi người phòng thủ sử dụng cửa sổ mặt nạ v > w để bao trùm bất định về kích thước patch, thủ tục phân tích mở rộng việc đánh giá phần dư và vùng che tối đa trên cửa sổ v × v. Trong quá trình tái lập, nhóm thực hiện đã khắc phục hai lỗi kỹ thuật (`NameError` và phép chia 0/0) trong hàm kiểm chứng mặt nạ lớn gốc thông qua bản vá `provable_masking_large_mask_fixed()`.

Các bước của **Algorithm 2 (PROVABLE ANALYSIS)** diễn ra như sau:

1. Tính tổng sạch S_c = ∑ u_(i,j,c) cho mọi lớp. Nếu argmax_c S_c ≠ y thì trả về **0** (dự đoán sai ngay trên ảnh sạch).
2. Lặp qua mọi vị trí vùng nhiễm độc hợp lệ w* ∈ W_w:
   - Tính cận trên ē_c ← (S_c − W_c(w*)) / (1 − T) với mọi lớp sai c ≠ y theo Lemma 1.
   - Xóa vùng w* trên bản đồ lớp đúng u_y^(out) ← u_y ⊙ (1 − 1_(w*)), tìm cửa sổ cực đại M_y^(out) và tính cận dưới e̲_y.
   - Nếu e̲_y ≤ max_(c ≠ y) ē_c thì trả về **1** (có khả năng bị tấn công — không chứng nhận được).
3. Nếu bất đẳng thức e̲_y > max_(c ≠ y) ē_c thỏa mãn tại mọi vị trí w*, trả về **2** (chứng minh bền vững thành công).

Toàn bộ thông số cấu hình và nguồn gốc thiết lập cho quá trình thực nghiệm PatchGuard trên CIFAR-10 được tổng hợp trong Bảng 2.1.

**Bảng 2.1:** Thông số cấu hình thực nghiệm PatchGuard trên CIFAR-10

| Hạng mục | Giá trị / Thiết lập áp dụng | Nguồn gốc |
| :--- | :--- | :--- |
| Tham số phòng thủ | c_l = 0, c_h = ∞, T = 0; `Mask-BN` dùng `logits`, `Mask-DS` dùng `confidence` | Bài báo gốc (Bảng 3) |
| Cỡ patch tái lập | 0,4% (12×12 trên 192×192; 2×2 trên 32×32) và 2,4% (30×30; 5×5) | Bài báo gốc (Bảng 4) |
| Tiền xử lý ảnh | `BagNet`/`ResNet`: Resize Bicubic 192×192 + Normalize CIFAR-10; `DS`: raw [0, 1] 32×32 | Mã nguồn gốc (`mask_bn/ds.py`) |
| Tham số `DS` | `band_size = 4`, ngưỡng phiếu bầu `threshold = 0,2`, `--skip 1` (10.000 ảnh) | Mã nguồn gốc (`mask_ds.py`) |
| Kiểm soát *seed* | Chạy chuẩn `seed = 42`; lặp 3 *seed* {42, 123, 456} cho `Mask-BN` 2,4% và E3 | Nhóm tự quyết định |
| Tương thích PyTorch | Truyền `PYTHONPATH` cho `misc/test_acc.py`; đặt `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` | Nhóm tự xử lý lỗi |
| Bản vá Lemma 2 | Viết hàm `provable_masking_large_mask_fixed()` sửa 2 lỗi `NameError` và 0/0 | Nhóm tự quyết định |
