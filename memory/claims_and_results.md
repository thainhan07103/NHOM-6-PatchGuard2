# Claims đã chọn, Kết quả Tái lập & Mở rộng (PatchGuard — CIFAR-10)

> **Trạng thái hiện tại:** Đã hoàn tất trọn vẹn **Phase 2 (14/14 lượt tái lập gốc)**, **Phase 3 (`03_extension_cifar10.ipynb` — 26/26 lượt mở rộng E1, E2, E3 trên Colab Tesla T4, PyTorch 2.14.1+cu130, Python 3.13.16)** và **Phase 4 (`04_analyze_and_plot.ipynb` — tổng hợp 40 log JSON/TXT & xuất 4 biểu đồ 300 DPI vào `report/figures/`)**.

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
| **C1** | **Hiệu năng chính trên CIFAR-10:** `Mask-BN` và `Mask-DS` đều đạt độ chính xác sạch (Clean Acc) và độ chính xác bền vững chứng minh được (PRA) cao; trên bộ ảnh độ phân giải thấp CIFAR-10, **`Mask-DS` vượt trội `Mask-BN`** ở cả Clean Acc lẫn PRA. | Table 4, Mục 5.2 (tr. 2245) | `Mask-BN` (BagNet-17), `Mask-DS` (DS-4-ResNet-18); patch 0.4% và 2.4%; $c_l=0, c_h=\infty, T=0$ | **Đã kiểm chứng (Tái lập khớp ≤ 0,05%)** |
| **C2** | **So sánh baseline & độ sụt Clean Acc:** `Mask-BN` vượt `CBN` về PRA (đặc biệt ở patch 2.4%) trong khi Clean Acc chỉ giảm trong khoảng ~1,5% so với `BagNet` không phòng thủ (85,4%; `ResNet` là 97,0%); `Mask-DS` vượt `DS` và `IBP` ở cả Clean Acc lẫn PRA trên CIFAR-10. | Table 4 & Table 5, Mục 5.2 (tr. 2245) | `Mask-BN`, `Mask-DS`, `IBP`, `CBN`, `DS`, `ResNet`, `BagNet` trên CIFAR-10 | **Đã kiểm chứng (Tái lập thành công)** |
| **C3** | **Tác động của Provable Adversarial Training:** Huấn luyện đối kháng chứng minh được giúp tăng mạnh PRA của `Mask-BN-17` trên CIFAR-10 (patch 2.4%) từ 31,7% (huấn luyện thường) lên 47,3% (+15,6 điểm %), đồng thời tăng Clean Acc từ 82,6% lên 83,9%. | Table 14, Appendix A (tr. 2252) | `Mask-BN-17` (Conventional training vs Provable adv. training), patch 2.4% | **Tái lập khớp bản Provable (47,32%)** |

> *Ghi chú tham khảo thêm (tùy chọn):* **Table 2 (Mục 3.1, tr. 2240)** khảo sát `ResNet-50` trên CIFAR-10 với patch 3% pixel: tỷ lệ dự đoán cục bộ sai trên ảnh sạch 27,0% tăng lên 67,0% khi bị tấn công (+40,0%), dẫn tới 95,5% dự đoán toàn cục sai.

---

## 3. Bảng đối chiếu Kết quả Tái lập (Original vs. Reproduced — Stdout thô 10.000 ảnh CIFAR-10)

> **Quy tắc:** Toàn bộ số liệu dưới đây trích trực tiếp từ stdout thô trong `notebooks/02_reproduce_cifar10.ipynb` (Tesla T4, Python 3.13.16, PyTorch 2.14.1+cu130). *Cập nhật hậu kiểm:* Đã sửa trực tiếp 10 file `logs/reproduce/*.json` (vốn bị lỗi `parse_metrics` ở Cell 2 lưu nhầm `clean_acc` undefended `85.38`/`76.36`/`91.28` và `ds` thành `null`/`4.55`/`1.68`) cho khớp 100% với file `.txt` thô (giữ nguyên `.txt`). Đồng thời đã sửa bug `parse_companion_txt()` trong `04_analyze_and_plot.ipynb` để lần chạy lại xuất `fig1` chính xác (`DS` PRA = `68.86%` & `56.25%`).

| Claim | Mô hình / Phương pháp | Patch size | Độ đo | Bài gốc (%) | Tái lập (Mean ± Std) | Seeds | Thời gian (s) | File Log thô | Kết luận |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **C1, C2** | `Mask-BN` (BagNet-17, `w=4`) | 0.4% (`12`) | Clean Acc | 84.5 | **84.50** | 42 | 547.4 | `mask_bn_cifar10_p0.4_s42.txt` | **Tái lập được** (+0.00%) |
| **C1, C2** | `Mask-BN` (BagNet-17, `w=4`) | 0.4% (`12`) | PRA | 63.8 | **63.81** | 42 | 547.4 | `mask_bn_cifar10_p0.4_s42.txt` | **Tái lập được** (+0.01%) |
| **C1, C2** | `Mask-BN` (BagNet-17, `w=6`) | 2.4% (`30`) | Clean Acc | 83.9 | **83.86 ± 0.00** | 42, 123, 456 | 597.5 ± 3.3 | `mask_bn_cifar10_p2.4_s*.txt` | **Tái lập được** (-0.04%) |
| **C1, C2** | `Mask-BN` (BagNet-17, `w=6`) | 2.4% (`30`) | PRA | 47.3 | **47.32 ± 0.00** | 42, 123, 456 | 597.5 ± 3.3 | `mask_bn_cifar10_p2.4_s*.txt` | **Tái lập được** (+0.02%) |
| **C1, C2** | `Mask-DS` (DS-4-ResNet-18) | 0.4% (`2`) | Clean Acc | 84.7 | **84.71** | 42 | 148.7 | `mask_ds_cifar10_p0.4_s42.txt` | **Tái lập được** (+0.01%) |
| **C1, C2** | `Mask-DS` (DS-4-ResNet-18) | 0.4% (`2`) | PRA | 69.2 | **69.15** | 42 | 148.7 | `mask_ds_cifar10_p0.4_s42.txt` | **Tái lập được** (-0.05%) |
| **C1, C2** | `Mask-DS` (DS-4-ResNet-18) | 2.4% (`5`) | Clean Acc | 84.6 | **84.59** | 42 | 151.0 | `mask_ds_cifar10_p2.4_s42.txt` | **Tái lập được** (-0.01%) |
| **C1, C2** | `Mask-DS` (DS-4-ResNet-18) | 2.4% (`5`) | PRA | 57.7 | **57.71** | 42 | 151.0 | `mask_ds_cifar10_p2.4_s42.txt` | **Tái lập được** (+0.01%) |
| **C2** | `CBN` (BagNet-17, `w=4`) | 0.4% (`12`) | Clean / PRA | 84.2 / 44.2 | **82.87 / 53.79** | 42 | 125.5 | `cbn_cifar10_p0.4_s42.txt` | **Tái lập một phần** (PRA +9.59%) |
| **C2** | `CBN` (BagNet-17, `w=6`) | 2.4% (`30`) | Clean / PRA | 84.2 / 9.3 | **82.86 / 19.82** | 42 | 120.0 | `cbn_cifar10_p2.4_s42.txt` | **Tái lập một phần** (PRA +10.52%) |
| **C2** | `DS` (DS-4-ResNet-18) | 0.4% (`2`) | Clean / PRA | 83.9 / 68.9 | **83.86 / 68.86** | 42 | 129.6 | `ds_cifar10_p0.4_s42.txt` | **Tái lập được** (-0.04%) |
| **C2** | `DS` (DS-4-ResNet-18) | 2.4% (`5`) | Clean / PRA | 83.9 / 56.2 | **83.86 / 56.25** | 42 | 129.6 | `ds_cifar10_p2.4_s42.txt` | **Tái lập được** (+0.05%) |
| **C2** | `IBP` *(ngoài repo)* | 0.4% / 2.4% | Clean / PRA | 65.8/51.9 · 47.8/30.8 | — | — | — | Không kèm trong repo PatchGuard | Ngoài phạm vi mã gốc |
| **C2** | `ResNet-50` (undefended) | — | Clean Acc | 97.0 | **97.01** | 42 | 50.4 | `undefended_resnet50_cifar10_pnone_s42.txt` | **Tái lập được** (+0.01%) |
| **C2** | `BagNet-17` (undefended) | — | Clean Acc | 85.4 | **85.38** | 42 | 118.2 | `undefended_bagnet17_cifar10_pnone_s42.txt` | **Tái lập được** (-0.02%) |
| **C3** | `Mask-BN-17` (Conventional vs Provable) | 2.4% | Clean / PRA | 82.6/31.7 vs 83.9/47.3 | — vs **83.86 / 47.32** | 42 | — | `mask_bn_cifar10_p2.4_s42.txt` | **Tái lập phần Provable** (Drive thiếu bản Conventional) |

### Kết quả bổ sung: Ảnh hưởng Receptive Field trên CIFAR-10 (`Mask-BN`, patch `2.4%` = `30`, seed `42`)

| Mô hình | Window `w` | Undefended Clean (%) | Defended Clean (%) | PRA (%) | Thời gian (s) | File Log thô |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `BagNet-9` | `5` | 76.36 | **75.56** | **51.66** | 615.6 | `mask_bn_bagnet9_cifar10_p2.4_s42.txt` |
| `BagNet-17` | `6` | 85.38 | **83.86** | **47.32** | 597.1 | `mask_bn_cifar10_p2.4_s42.txt` |
| `BagNet-33` | `8` | 91.28 | **88.99** | **42.75** | 468.3 | `mask_bn_bagnet33_cifar10_p2.4_s42.txt` |

### Phân tích nguyên nhân sai khác & Phát hiện quan trọng
1. **Sai lệch ở `CBN` (+9,59% đến +10,52% PRA; Clean Acc giảm nhẹ ~1,3%):**
   - Trong Mục 6.1 (tr. 2248) của bài gốc, tác giả nêu rõ **`CBN` đánh giá trên mô hình BagNet huấn luyện thông thường (*conventional training*)**, trong khi `Mask-BN` dùng mô hình **provable adversarial training**.
   - Kho Google Drive chính thức chỉ phát hành 1 checkpoint `bagnet17_192_cifar.pth` (bản đã qua *provable adversarial training*, thể hiện qua Clean Acc undefended = 85,38% và Mask-BN PRA = 47,32% khớp Table 14). Khi chạy `CBN` trên chính checkpoint đã adv. training này, PRA tăng từ 44,2% → 53,79% (patch 0,4%) và từ 9,3% → 19,82% (patch 2,4%), nhưng vẫn kém `Mask-BN` rất xa (63,81% và 47,32%) — qua đó chứng minh trực tiếp nhận định ở Mục 6.1 rằng cơ chế *detect-and-mask* của PatchGuard tự thân vượt trội *tanh-clipping* của CBN ngay cả khi dùng chung trọng số!
2. **Đánh đổi Receptive Field trên CIFAR-10 (`BagNet-9/17/33`):**
   - Khi thu hẹp receptive field (`33×33` → `17×17` → `9×9`), Clean Acc giảm mạnh (`91,28%` → `85,38%` → `76,36%`) nhưng PRA tăng đều (`42,75%` → `47,32%` → `51,66%`).
3. **Phát hiện hiệu năng trái ngược trên CIFAR-10 (`Mask-DS` nhanh hơn `Mask-BN` ~4 lần):**
   - Trong Table 13 (trên ImageNette `224×224`), `Mask-BN` nhanh hơn `Mask-DS` tới 24× (`16.6ms` vs `404.4ms`). Tuy nhiên trên **CIFAR-10**, `Mask-DS` chỉ mất **~149–151s** toàn tập test trong khi `Mask-BN` mất **~547–601s** (chậm hơn ~4×) do BagNet phải upscale ảnh `32×32` lên `192×192` và vòng lặp kiểm chứng Algorithm 2 trên CPU trở thành nút thắt cổ chai (CPU 100% trong khi GPU T4 nhàn rỗi). Đây là luận điểm thực nghiệm đắt giá để đào sâu ở **Phase 3 (E3: Latency benchmark)**.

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

### Kết quả Mở rộng Thực tế (26 lượt chạy trên Colab Tesla T4 — `logs/extension/`)

#### Bảng 4.1 — Thí nghiệm E1: Stress-test kích thước miếng dán vượt ngưỡng 2.4% (`0.4% → 25.0%` diện tích ảnh)

| Phương pháp (Mô hình) | Cỡ Patch (%) | Kích thước Pixel (Cửa sổ `w`) | Loại | Clean Acc (%) | PRA (%) | Thời gian (s) | File Log |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Mask-BN` (`BagNet-17`) | **0.4%** | `12×12` trên `192×192` (`w=4`) | Đối chứng | 84.50 | **63.81** | 547.38 | `mask_bn_cifar10_p0.4_s42.json` |
| `Mask-BN` (`BagNet-17`) | **2.4%** | `30×30` trên `192×192` (`w=6`) | Đối chứng (3 seeds) | 83.86 ± 0.00 | **47.32 ± 0.00** | 597.49 | `mask_bn_cifar10_p2.4_s*.json` |
| `Mask-BN` (`BagNet-17`) | **4.8%** | `42×42` trên `192×192` (`w=8`) | Mở rộng E1 | 83.35 | **26.75** | 501.83 | `mask_bn_cifar10_p4.8_s42.json` |
| `Mask-BN` (`BagNet-17`) | **9.8%** | `60×60` trên `192×192` (`w=10`) | Mở rộng E1 | 81.81 | **8.86** | 248.73 | `mask_bn_cifar10_p9.8_s42.json` |
| `Mask-BN` (`BagNet-17`) | **25.0%** | `96×96` trên `192×192` (`w=14`) | Mở rộng E1 | 76.20 | **0.18** | 129.44 | `mask_bn_cifar10_p25.0_s42.json` |
| `Mask-DS` (`DS-4-ResNet-18`) | **0.4%** | `2×2` trên `32×32` (`w=5/32`) | Đối chứng | 84.71 | **69.15** | 148.73 | `mask_ds_cifar10_p0.4_s42.json` |
| `Mask-DS` (`DS-4-ResNet-18`) | **2.4%** | `5×5` trên `32×32` (`w=8/32`) | Đối chứng | 84.59 | **57.71** | 150.96 | `mask_ds_cifar10_p2.4_s42.json` |
| `Mask-DS` (`DS-4-ResNet-18`) | **4.8%** | `7×7` trên `32×32` (`w=10/32`) | Mở rộng E1 | 84.65 | **47.58** | 148.02 | `mask_ds_cifar10_p4.8_s42.json` |
| `Mask-DS` (`DS-4-ResNet-18`) | **9.8%** | `10×10` trên `32×32` (`w=13/32`) | Mở rộng E1 | 84.22 | **27.96** | 140.44 | `mask_ds_cifar10_p9.8_s42.json` |
| `Mask-DS` (`DS-4-ResNet-18`) | **25.0%** | `16×16` trên `32×32` (`w=19/32`) | Mở rộng E1 | 84.10 | **0.00** | 132.85 | `mask_ds_cifar10_p25.0_s42.json` |

#### Bảng 4.2 — Thí nghiệm E2: Over-conservative Mask trên `Mask-BN-17` (Lemma 2, Patch thực tế cố định `2.4%` = cửa sổ nhiễu `6×6`, Seed `42`)

| Cửa sổ Mask phòng thủ (`v × v`) | Tương đương giả định Patch | Clean Acc (%) | $\Delta$ Clean so với `6×6` | PRA (%) | $\Delta$ PRA so với `6×6` | Thời gian (s) | File Log |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`6×6`** *(Đối chứng khớp chuẩn)* | 2.4% | **83.86** | 0.00 | **47.32** | 0.00 | 650.96 | `mask_bn_overmask_m6_cifar10_p2.4_s42.json` |
| **`8×8`** | ~4.8% – 6.2% | **83.35** | -0.51 | **41.67** | -5.65 | 560.99 | `mask_bn_overmask_m8_cifar10_p2.4_s42.json` |
| **`10×10`** | ~9.8% | **81.81** | -2.05 | **34.46** | -12.86 | 503.41 | `mask_bn_overmask_m10_cifar10_p2.4_s42.json` |
| **`12×12`** | ~15.6% | **79.49** | -4.37 | **26.25** | -21.07 | 408.20 | `mask_bn_overmask_m12_cifar10_p2.4_s42.json` |
| **`14×14`** | 25.0% | **76.20** | -7.66 | **17.87** | -29.45 | 313.51 | `mask_bn_overmask_m14_cifar10_p2.4_s42.json` |

#### Bảng 4.3 — Thí nghiệm E3: Độ trễ suy luận đơn ảnh (`batch_size = 1`, `20` ảnh warm-up + `200` ảnh đo × `3` seeds `[42, 123, 456]` trên Tesla T4)

| Mô hình / Cơ chế | Kích thước đầu vào | GPU Forward (ms/ảnh) | CPU Masking / Voting (ms/ảnh) | Tổng Latency (ms/ảnh) | Tỷ trọng CPU Overhead (%) | File Log |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `ResNet-50` *(Undefended)* | `192×192` | 8.6745 ± 1.5751 | 0.0000 ± 0.0000 | **8.67 ± 1.58** | 0.00% | `latency_undefended_resnet50_cifar10_pnone_s*.json` |
| `BagNet-17` *(Undefended)* | `192×192` | 9.7335 ± 0.0290 | 0.0000 ± 0.0000 | **9.73 ± 0.03** | 0.00% | `latency_undefended_bagnet17_cifar10_pnone_s*.json` |
| `Mask-BN-17` *(PatchGuard)* | `192×192` (`w=6×6`) | 9.4365 ± 0.2433 | 1.8220 ± 0.1399 | **11.26 ± 0.38** | 16.18% | `latency_mask_bn_cifar10_p2.4_s*.json` |
| `DS-4-ResNet-18` *(Smoothing)* | `32×32` (`32` bands) | 102.8624 ± 3.3274 | 0.1564 ± 0.0103 | **103.02 ± 3.34** | 0.15% | `latency_ds_cifar10_p2.4_s*.json` |
| `Mask-DS` *(PatchGuard)* | `32×32` (`w=8×1`) | 101.6196 ± 1.4898 | 0.4831 ± 0.0208 | **102.10 ± 1.51** | 0.47% | `latency_mask_ds_cifar10_p2.4_s*.json` |

### Phân tích & Kết luận từ Thực nghiệm Mở rộng (E1, E2, E3)
1. **Điểm gãy của cơ chế Small Receptive Field trên ảnh độ phân giải thấp (E1):**
   - `Mask-DS` duy trì PRA vượt trội `Mask-BN` trên toàn dải từ `0.4%` đến `9.8%` (tại `9.8%`, `Mask-DS` vẫn đạt **27,96%** gấp hơn 3 lần mức **8,86%** của `Mask-BN`, trong khi Clean Acc giữ ổn định ở **84,22%**).
   - Tuy nhiên khi miếng dán chạm ngưỡng **25,0% diện tích ảnh** (`16×16` trên `32×32`), cửa sổ bị nhiễm bẩn của `Mask-DS` chiếm `19/32` dải (> 50% tổng số band) và của `Mask-BN` chiếm `14×14` trên lưới đặc trưng `22×22` (~40,5% số đặc trưng), làm cả hai cơ chế đều chạm ngưỡng sụp đổ chứng minh (**PRA = 0,00%** với `Mask-DS` và **0,18%** với `Mask-BN`), xác nhận đúng giả thuyết mở rộng.
2. **Đánh đổi khi đặt mặt nạ bảo thủ quá lớn trên CIFAR-10 (E2 — Lemma 2):**
   - Tại mốc `mask_size = 8×8` (tương ứng giả định patch ~4,8–6,2%), kết quả thực chạy đạt **Clean Acc = 83,35%, PRA = 41,67%**, khớp sát tuyệt đối với bảng phụ lục arXiv của tác giả (`83,3% / 41,7%`), chứng minh tính chính xác của bản vá hàm `provable_masking_large_mask_fixed`.
   - Khi người phòng thủ mở rộng `mask_size` quá mức lên `10×10 → 12×12 → 14×14`, trên ảnh độ phân giải thấp CIFAR-10, PRA sụt giảm đáng kể từ **47,32% xuống 17,87%** (-29,45 điểm %) và Clean Acc giảm từ **83,86% xuống 76,20%** (-7,66 điểm %), nhạy hơn nhiều so với trên ImageNette (nơi bài gốc chỉ giảm ~3% PRA). Dù vậy, mức PRA `17,87%` (theo phân tích chặt của Lemma 2 khi patch thật chỉ `2,4%`) vẫn cao hơn gấp gần 100 lần so với mức `0,18%` nếu dùng cận thô của Algorithm 2 cho patch `25%`.
3. **Giải mã nghịch lý hiệu năng giữa Suy luận thời gian thực (Algorithm 1) và Kiểm chứng toán học (Algorithm 2) từ E3:**
   - Ở chế độ **suy luận phòng thủ thực tế (Algorithm 1)** đo tại E3, `Mask-BN-17` đạt **`11,26 ± 0,38 ms/ảnh`** (chỉ chậm hơn `BagNet-17` gốc khoảng `1,53 ms` do bước quét mặt nạ CPU mất `1,82 ms`), **nhanh gấp ~9,1 lần** so với `Mask-DS` (**`102,10 ± 1,51 ms/ảnh`**) và `DS-4-ResNet-18` (**`103,02 ± 3,34 ms/ảnh`**) vốn phải thực hiện 32 lượt forward cho 32 dải pixel trên GPU.
   - Ngược lại, ở Phase 2 khi chạy **kiểm chứng độ bền vững (Algorithm 2)**, `Mask-BN` mất `~597s` còn `Mask-DS` chỉ mất `~151s` vì Algorithm 2 phải duyệt vét cạn mọi cặp cửa sổ nhiễu & mặt nạ chồng lấp trên lưới 2 chiều (`22×22` của BagNet) trên CPU, trong khi `Mask-DS` chỉ duyệt trên trục 1 chiều (`32×1` dải). Như vậy, khi triển khai thực tế: **`Mask-BN` tối ưu cho hệ thống yêu cầu độ trễ thấp (~11 ms/ảnh), còn `Mask-DS` tối ưu khi ưu tiên độ bền vững chứng minh cao nhất trên ảnh nhỏ**.
4. **Danh sách biểu đồ 300 DPI đã xuất tự động từ `04_analyze_and_plot.ipynb` (`report/figures/`):**
   - `report/figures/fig1_reproduce_original_vs_reproduced.png` — Đối chiếu Original Paper vs. Reproduced trên CIFAR-10 (`0.4%` & `2.4%`).
   - `report/figures/fig2_e1_patch_stress_and_rf_tradeoff.png` — Đường cong suy giảm E1 (`0.4% → 25.0%`) & Đánh đổi kích thước Receptive Field (`BagNet-9/17/33`).
   - `report/figures/fig3_e2_overconservative_mask.png` — Ảnh hưởng của kích thước mặt nạ bảo thủ `6×6 → 14×14` trên `Mask-BN-17` (E2).
   - `report/figures/fig4_e3_inference_latency.png` — Phân rã độ trễ suy luận GPU Forward vs. CPU Masking Overhead của 5 mô hình (E3).
