# Claims đã chọn, Kết quả Tái lập & Mở rộng (PatchGuard — CIFAR-10)

> **Trạng thái hiện tại:** Đã chốt 3 claim (**C1, C2, C3**) và **Hướng mở rộng 1** (*Kiểm tra giới hạn Threat Model & Chi phí triển khai thực tế trên CIFAR-10*). Đang ở **Phase 1**: đã tạo `notebooks/01_setup_and_check.ipynb`, chờ chạy kiểm tra trên Colab.

---

## 1. Threat Model & Cấu hình gốc trên CIFAR-10

- **Threat model (Mục 2.2 & 2.3):**
  - Tấn công né tránh không mục tiêu (*untargeted evasion attack*) tại thời điểm kiểm thử (*test time*).
  - Kẻ tấn công thay đổi tùy ý giá trị pixel bên trong **một vùng vuông liên tiếp** (*single contiguous square patch*) đặt ở **bất kỳ vị trí nào** trên ảnh (kể cả che lên vật thể chính).
  - Người phòng thủ biết cận trên kích thước vùng patch $p$.
  - Đánh giá **Provable Robust Accuracy (PRA)** bằng Algorithm 2 & Theorem 1 (không phụ thuộc thuật toán tấn công — đúng với mọi kẻ tấn công nằm trong threat model).
- **Thiết lập trên CIFAR-10 (Mục 5.1, Table 3, Appendix B):**
  - Bộ dữ liệu: CIFAR-10 (10 lớp, ảnh gốc `32×32`; với BagNet ảnh được resize lên `192×192`, với DS-4-ResNet-18 dùng band size `4`).
  - Kích thước patch thử nghiệm: **0.4%** và **2.4%** tổng số pixel ảnh.
  - Tham số mặc định (Table 3):
    - `Mask-BN`: BagNet-17, feature = `logits`, $c_l = 0, c_h = \infty, T = 0$.
    - `Mask-DS`: DS-4-ResNet-18, feature = `confidence`, $c_l = 0, c_h = \infty, T = 0$.
  - Kích thước cửa sổ phát hiện: $w = \lceil(p + r - 1)/s\rceil$, với stride $s = 8$ cho BagNet và $s = 1$ cho DS-ResNet.

---

## 2. Danh sách Claim đề xuất kiểm chứng (chọn 2–4 claim)

| ID | Nội dung Claim (tóm tắt bằng lời của nhóm) | Nguồn bài gốc | Mô hình & Cấu hình trên CIFAR-10 | Trạng thái |
| :--- | :--- | :--- | :--- | :--- |
| **C1** | **Hiệu năng chính trên CIFAR-10:** `Mask-BN` và `Mask-DS` đều đạt độ chính xác sạch (Clean Acc) và độ chính xác bền vững chứng minh được (PRA) cao; trên bộ ảnh độ phân giải thấp CIFAR-10, **`Mask-DS` vượt trội `Mask-BN`** ở cả Clean Acc lẫn PRA. | Table 4, Mục 5.2 (tr. 2245) | `Mask-BN` (BagNet-17), `Mask-DS` (DS-4-ResNet-18); patch 0.4% và 2.4%; $c_l=0, c_h=\infty, T=0$ | Đề xuất — chờ chốt |
| **C2** | **So sánh baseline & độ sụt Clean Acc:** `Mask-BN` vượt `CBN` về PRA (đặc biệt ở patch 2.4%) trong khi Clean Acc chỉ giảm trong khoảng ~1,5% so với `BagNet` không phòng thủ (85,4%; `ResNet` là 97,0%); `Mask-DS` vượt `DS` và `IBP` ở cả Clean Acc lẫn PRA trên CIFAR-10. | Table 4 & Table 5, Mục 5.2 (tr. 2245) | `Mask-BN`, `Mask-DS`, `IBP`, `CBN`, `DS`, `ResNet`, `BagNet` trên CIFAR-10 | Đề xuất — chờ chốt |
| **C3** | **Tác động của Provable Adversarial Training:** Huấn luyện đối kháng chứng minh được giúp tăng mạnh PRA của `Mask-BN-17` trên CIFAR-10 (patch 2.4%) từ 31,7% (huấn luyện thường) lên 47,3% (+15,6 điểm %), đồng thời tăng Clean Acc từ 82,6% lên 83,9%. | Table 14, Appendix A (tr. 2252) | `Mask-BN-17` (Conventional training vs Provable adv. training), patch 2.4% | Đề xuất — chờ kiểm tra checkpoint trên repo |

> *Ghi chú tham khảo thêm (tùy chọn):* **Table 2 (Mục 3.1, tr. 2240)** khảo sát `ResNet-50` trên CIFAR-10 với patch 3% pixel: tỷ lệ dự đoán cục bộ sai trên ảnh sạch 27,0% tăng lên 67,0% khi bị tấn công (+40,0%), dẫn tới 95,5% dự đoán toàn cục sai.

---

## 3. Bảng đối chiếu Kết quả Tái lập (Original vs. Reproduced)

> **Quy tắc:** Cố định seed và chạy tối thiểu **3 lần** nếu thực nghiệm có yếu tố ngẫu nhiên; ghi `trung bình ± độ lệch chuẩn` và đường dẫn tới log thô.

| Claim | Mô hình / Phương pháp | Patch size | Độ đo | Bài gốc (%) | Tái lập (Mean ± Std) | Seeds đã chạy | File Log thô | Kết luận |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **C1, C2** | `Mask-BN` (BagNet-17) | 0.4% | Clean Acc | 84.5 | — | — | — | Chưa chạy |
| **C1, C2** | `Mask-BN` (BagNet-17) | 0.4% | PRA | 63.8 | — | — | — | Chưa chạy |
| **C1, C2** | `Mask-BN` (BagNet-17) | 2.4% | Clean Acc | 83.9 | — | — | — | Chưa chạy |
| **C1, C2** | `Mask-BN` (BagNet-17) | 2.4% | PRA | 47.3 | — | — | — | Chưa chạy |
| **C1, C2** | `Mask-DS` (DS-4-ResNet-18) | 0.4% | Clean Acc | 84.7 | — | — | — | Chưa chạy |
| **C1, C2** | `Mask-DS` (DS-4-ResNet-18) | 0.4% | PRA | 69.2 | — | — | — | Chưa chạy |
| **C1, C2** | `Mask-DS` (DS-4-ResNet-18) | 2.4% | Clean Acc | 84.6 | — | — | — | Chưa chạy |
| **C1, C2** | `Mask-DS` (DS-4-ResNet-18) | 2.4% | PRA | 57.7 | — | — | — | Chưa chạy |
| **C2** | `CBN` | 0.4% | Clean / PRA | 84.2 / 44.2 | — | — | — | Chưa chạy |
| **C2** | `CBN` | 2.4% | Clean / PRA | 84.2 / 9.3 | — | — | — | Chưa chạy |
| **C2** | `DS` | 0.4% | Clean / PRA | 83.9 / 68.9 | — | — | — | Chưa chạy |
| **C2** | `DS` | 2.4% | Clean / PRA | 83.9 / 56.2 | — | — | — | Chưa chạy |
| **C2** | `IBP` *(tham khảo)* | 0.4% | Clean / PRA | 65.8 / 51.9 | — | — | — | Chưa chạy |
| **C2** | `IBP` *(tham khảo)* | 2.4% | Clean / PRA | 47.8 / 30.8 | — | — | — | Chưa chạy |
| **C2** | `ResNet` / `BagNet` (undefended) | — | Clean Acc | 97.0 / 85.4 | — | — | — | Chưa chạy |
| **C3** | `Mask-BN-17` (Conventional train) | 2.4% | Clean / PRA | 82.6 / 31.7 | — | — | — | Chưa chạy |
| **C3** | `Mask-BN-17` (Provable adv. train) | 2.4% | Clean / PRA | 83.9 / 47.3 | — | — | — | Chưa chạy |

### Phân tích nguyên nhân sai khác (nếu có)
- *(Điền sau khi chạy tái lập: so sánh phiên bản PyTorch/CUDA trên Colab với PyTorch 1.7 gốc, kiểm tra checkpoint có sẵn hay tự train, kích thước input/resize/seed.)*

---

## 4. Thực nghiệm Mở rộng (ĐÃ CHỐT Hướng 1)

> **Lưu ý từ bài gốc:** Các phân tích chi tiết trong Mục 5.3 (Tables 6–13) và giới hạn patch trong Appendix F (Figure 8) trong bài báo USENIX đều chỉ trình bày số liệu trên **ImageNette**, chưa có bảng đầy đủ trên **CIFAR-10**. Đây là khoảng trống tự nhiên để mở rộng trên CIFAR-10.

### Hướng 1 (ĐÃ CHỐT): Kiểm tra giới hạn Threat Model & Chi phí triển khai thực tế trên CIFAR-10
- **Giả thuyết:** Trên ảnh độ phân giải thấp `32×32` (CIFAR-10), khi tăng dần kích thước patch vượt khỏi mức 2.4% hoặc dùng mặt nạ bảo vệ quá thận trọng (*over-conservative mask*), PRA của cả `Mask-BN` và `Mask-DS` sẽ sụt giảm nhanh hơn so với ImageNette; đồng thời `Mask-DS` tuy robust hơn nhưng có độ trễ suy luận (ms/ảnh) cao hơn đáng kể so với `Mask-BN`, tạo ra đánh đổi rõ rệt khi triển khai thực tế.
- **Thiết kế thực nghiệm (có đối chứng):**
  - *Đối chứng:* Cấu hình gốc CIFAR-10 (patch 0.4%, 2.4%, mask khớp đúng kích thước patch).
  - *Mở rộng:* (a) Tăng kích thước patch qua nhiều mức lớn hơn (ví dụ 0.4% → 2.4% → 5% → 10% → ...); (b) Đánh giá *over-conservative mask* (dùng mask lớn hơn patch thực tế); (c) Đo thời gian suy luận trung bình mỗi ảnh (ms/ảnh) giữa `ResNet`, `BagNet-17`, `DS-4-ResNet-18`, `Mask-BN`, `Mask-DS` trên cùng GPU Colab.
- **Độ đo:** Clean Accuracy (%), PRA (%), Inference Time (ms/ảnh).

### Hướng 2 (Dự phòng — không chọn): Phân tích độ nhạy siêu tham số ($T$, $c_h$) và loại đặc trưng (*Feature Types*) trên CIFAR-10
- **Giả thuyết:** Ngưỡng phát hiện $T \in [0, 1]$, cận cắt trên $c_h$, và loại đặc trưng đầu vào (`logits`, `confidence`, `prediction`) ảnh hưởng khác nhau lên `Mask-BN` và `Mask-DS` trên CIFAR-10 tương tự như quan sát trên ImageNette (Tables 6, 9, 10, 11), nhưng mức độ nhạy của `Mask-BN` có thể cao hơn do độ phân giải thấp.
- **Thiết kế thực nghiệm (có đối chứng):**
  - *Đối chứng:* Mặc định Table 3 ($c_l=0, c_h=\infty, T=0$; `Mask-BN` dùng `logits`, `Mask-DS` dùng `confidence`).
  - *Mở rộng:* Quét $T \in \{0.0, 0.2, 0.4, 0.6, 0.8, 1.0\}$ (đo Clean Acc, PRA, Detection FP); thử cả 3 loại đặc trưng (`logits`, `confidence`, `prediction`) cho cả hai mô hình trên CIFAR-10.
- **Độ đo:** Clean Accuracy (%), PRA (%), Detection False Positive Rate (%).

---

### Kết quả Mở rộng (Điền sau khi chạy)

| Thử nghiệm | Cấu hình (Đối chứng / Mở rộng) | Độ đo | Kết quả (Mean ± Std) | Seeds | File Log thô | Ghi chú |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **E1** | *(Chờ chạy)* | — | — | — | — | — |
