# PatchGuard Interactive Demo (Streamlit) — Nhóm 6 (CTC003)

Thư mục `demo/` chứa ứng dụng web **Streamlit** chạy trực tiếp trên **mô hình PyTorch thật** và **ảnh CIFAR-10 test thật**, trình bày trọn vẹn bộ thực nghiệm của cả 3 thành viên Nhóm 6:

- **Đặng Nguyễn Thái Nhân (TV1):** 14 lượt tái lập gốc trên 10.000 ảnh CIFAR-10 + Khảo sát trường tiếp nhận (`BagNet-9`, `BagNet-17`, `BagNet-33`).
- **Nguyễn Thị Minh Trí (TV2):** Cơ sở lý thuyết (Algorithm 1 & 2), tấn công miếng dán PGD thật theo gradient & giao diện demo trực quan.
- **Hồ Khải Minh (TV3):** 26 lượt mở rộng có đối chứng gồm **E1** (Stress-test cỡ patch `0,4% → 25,0%` trên cả `Mask-BN` và `Mask-DS`), **E2** (Over-conservative Mask theo Lemma 2 kèm bản vá `provable_masking_large_mask_fixed()`), **E3** (Đo độ trễ GPU Forward vs. CPU Masking cho 5 mô hình) và tổng hợp 40 lượt chạy.

## 1. Cấu trúc thư mục `demo/`

- [`setup_models.py`](setup_models.py): Clone kho `PatchGuard` gốc vào `demo/PatchGuard/`, xuất 10 ảnh CIFAR-10 test thật vào `demo/samples/` và kiểm tra 5 file trọng số trong `demo/checkpoints/`.
- [`patchguard_engine.py`](patchguard_engine.py): Engine PyTorch nạp `resnet50_192_cifar.pth`, `bagnet17_192_cifar.pth`, `bagnet9_192_cifar.pth`, `bagnet33_192_cifar.pth`, `ds_cifar.pth`; tạo patch PGD thật; chạy Algorithm 1, Algorithm 2 (2D `Mask-BN` & 1D vòng tròn `Mask-DS`), Lemma 2 và các bài test live E1/E2/E3/RF.
- [`app.py`](app.py): Giao diện Streamlit gồm 4 tab:
  1. **Demo Bắt Miếng dán Trực tiếp:** Tấn công PGD thật / họa tiết tĩnh lên ảnh CIFAR-10 thật, đối chiếu `ResNet-50`, `BagNet-17`, `Mask-BN` (và `DS` / `Mask-DS`), vẽ bản đồ đặc trưng `22×22` trước/sau che mặt nạ và bằng chứng 10 lớp.
  2. **Chạy Trực tiếp Thực nghiệm Mở rộng (E1–E3 & RF):** Chạy live E1 (`Mask-BN` + `Mask-DS`), E2 (`Lemma 2` quét `m=6..14`), E3 (benchmark `ms/ảnh` 5 mô hình) và RF Ablation (`BagNet-9/17/33`) ngay trên ảnh đang chọn.
  3. **Tổng hợp 40 Lượt Colab T4:** Hiển thị 4 bảng CSV và 4 biểu đồ 300 DPI từ `report/tables/` và `report/figures/`.
  4. **Phân công Nhóm 6 & Nguyên lý:** Bảng phân công chi tiết 3 thành viên, tóm tắt Algorithm 1/2, bản vá Lemma 2 và báo cáo minh bạch các phần không tái lập trọn vẹn.

## 2. Cách cài đặt và chạy trên máy cá nhân

Chép 5 file checkpoint (`.pth`) của nhóm vào `demo/checkpoints/`, sau đó mở terminal tại gốc dự án `NHOM 6-PatchGuard2` và chạy:

```powershell
pip install -r demo/requirements.txt
python demo/setup_models.py
streamlit run demo/app.py
```

Trình duyệt sẽ tự mở tại `http://localhost:8501`.
