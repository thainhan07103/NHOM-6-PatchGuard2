# PatchGuard Interactive Demo (Streamlit) — Nhóm 6

Thư mục `demo/` chứa ứng dụng web tương tác bằng **Streamlit** phục vụ trình chiếu trực tiếp trước giảng viên cho đề tài:
> **PatchGuard: A Provably Robust Defense against Adversarial Patches via Small Receptive Fields and Masking** (USENIX Security '21) — Tập dữ liệu CIFAR-10.

## Cấu trúc thư mục

- [`app.py`](app.py): Giao diện Streamlit gồm 3 tab:
  1. **Demo Tương tác Phòng thủ (Alg. 1 & 2):** Cho phép chọn ảnh mẫu có sẵn hoặc tải ảnh `.png`/`.jpg` bất kỳ lên, tùy chỉnh kích thước miếng dán (`0.4%` → `25.0%`), kéo tọa độ `(X, Y)`, đổi kiểu họa tiết miếng dán, lớp mục tiêu, cường độ tấn công, cỡ mặt nạ phòng thủ `m×m` (Mở rộng E2) và ngưỡng `T`.
  2. **Kết quả Thực nghiệm Nhóm 6:** Hiển thị trực tiếp 4 bảng CSV và 4 biểu đồ 300 DPI từ `report/tables/` và `report/figures/`.
  3. **Nguyên lý & Thuật toán:** Tóm tắt BagNet-17, Algorithm 1, Algorithm 2 và bản vá Lemma 2.
- [`patchguard_engine.py`](patchguard_engine.py): Cài đặt chính xác Algorithm 1 (`robust_masking_with_trace`) và bản vá Algorithm 2 / Lemma 2 (`provable_masking_large_mask_fixed`), hỗ trợ cả **chế độ Mô phỏng nhanh** (không cần GPU/PyTorch) và **chế độ Checkpoint PyTorch thật** (`bagnet17_192_cifar.pth`, `resnet50_192_cifar.pth`).
- [`requirements.txt`](requirements.txt): Các gói Python tối thiểu để chạy demo.

## Cách chạy trên máy cá nhân (Local)

Mở terminal tại thư mục gốc repo `NHOM 6-PatchGuard2`:

```bash
pip install -r demo/requirements.txt
streamlit run demo/app.py
```

Trình duyệt sẽ tự mở tại `http://localhost:8501`.

## Thêm ảnh CIFAR-10 / ảnh thử nghiệm riêng

- Cách 1: Bấm **Tải ảnh lên (Upload)** trực tiếp trên thanh bên trái của giao diện Streamlit.
- Cách 2: Chép các file `.png` / `.jpg` vào thư mục `demo/samples/` — ứng dụng sẽ tự động quét và đưa vào danh sách **Ảnh mẫu có sẵn**.

## Chạy bằng Checkpoint PyTorch thật (tùy chọn)

Nếu máy có cài `torch`/`torchvision` kèm thư mục `PatchGuard/` gốc và 2 file trọng số `bagnet17_192_cifar.pth`, `resnet50_192_cifar.pth` trong `checkpoints/`, hãy mở mục **"🔌 Tùy chọn nâng cao: Chạy Checkpoint PyTorch thật"** ở cuối thanh bên trái để chuyển sang suy luận trực tiếp trên mô hình thật.
