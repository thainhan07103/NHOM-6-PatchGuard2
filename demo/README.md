# PatchGuard Interactive Demo (Streamlit) — Nhóm 6

Ứng dụng web tương tác **Streamlit** chạy trực tiếp trên **model PyTorch thật (`BagNet-17` + `ResNet-50`)** từ `demo/checkpoints/` để trình chiếu trước giảng viên.

## 1. Chuẩn bị Checkpoint
Chép 2 file checkpoint CIFAR-10 từ Google Drive của nhóm vào thư mục `demo/checkpoints/`:
- `demo/checkpoints/bagnet17_192_cifar.pth`
- `demo/checkpoints/resnet50_192_cifar.pth`

## 2. Cài đặt & Chạy Demo
Mở terminal tại thư mục gốc `D:\CD_QTAnNinhMang\NHOM 6-PatchGuard2`:

```bash
pip install -r demo/requirements.txt
python demo/setup_models.py
streamlit run demo/app.py
```

- `python demo/setup_models.py` sẽ tự chuẩn bị kiến trúc mạng `PatchGuard/nets/` và xuất **10 ảnh CIFAR-10 test thật (`192×192`)** vào `demo/samples/`.
- Trên giao diện web (`http://localhost:8501`):
  1. Chọn **ảnh CIFAR-10** (hoặc tải ảnh bất kỳ lên).
  2. Chọn kích thước & kéo tọa độ **vùng tấn công** trên khung xem trước.
  3. Bấm **🚀 CHẠY TẤN CÔNG & ĐỂ PATCHGUARD BẮT** để xem kết luận trực diện **BẮT ĐƯỢC** hay **KHÔNG BẮT ĐƯỢC** cùng bản đồ `22×22` trước/sau khi xóa đỉnh nhiễu.
