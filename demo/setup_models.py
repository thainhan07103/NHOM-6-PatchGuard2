"""
Script chuẩn bị mã nguồn mạng & ảnh mẫu CIFAR-10 thật cho PatchGuard Demo (Nhóm 6 — CTC003).

Chức năng:
1. Đảm bảo có kiến trúc mạng `PatchGuard/nets/bagnet.py` và `resnet.py`.
2. Xuất 10 ảnh CIFAR-10 test thật (192x192 Bicubic, đủ 10 lớp) vào `demo/samples/`.
3. Kiểm tra 2 file checkpoint thật (`bagnet17_192_cifar.pth`, `resnet50_192_cifar.pth`)
   trong `demo/checkpoints/` (hoặc `checkpoints/` ở thư mục gốc).

Chạy từ thư mục gốc repo:
    python demo/setup_models.py
"""

from __future__ import annotations

import argparse
import os
import subprocess
import urllib.request
from typing import List, Optional, Tuple

CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

PATCHGUARD_GIT_URL = "https://github.com/inspire-group/PatchGuard.git"
RAW_NETS_BASE = "https://raw.githubusercontent.com/inspire-group/PatchGuard/master/nets"
REQUIRED_CKPTS = ("bagnet17_192_cifar.pth", "resnet50_192_cifar.pth")


def ensure_patchguard_nets(repo_root: str) -> Tuple[bool, str]:
    """Đảm bảo `<repo_root>/PatchGuard/nets/` có `bagnet.py`, `resnet.py` và `dsresnet_cifar.py`."""
    pg_dir = os.path.join(repo_root, "PatchGuard")
    nets_dir = os.path.join(pg_dir, "nets")
    required_py = ("bagnet.py", "resnet.py", "dsresnet_cifar.py")

    if all(os.path.isfile(os.path.join(nets_dir, fn)) for fn in required_py):
        return True, f"Đã có sẵn kiến trúc mạng tại {nets_dir}"

    if not os.path.exists(pg_dir):
        try:
            proc = subprocess.run(
                ["git", "clone", "--depth", "1", PATCHGUARD_GIT_URL, pg_dir],
                capture_output=True,
                text=True,
                timeout=90,
            )
            if proc.returncode == 0 and all(os.path.isfile(os.path.join(nets_dir, fn)) for fn in required_py):
                return True, f"Đã clone kiến trúc PatchGuard vào {pg_dir}"
        except (OSError, subprocess.SubprocessError):
            pass

    os.makedirs(nets_dir, exist_ok=True)
    init_py = os.path.join(nets_dir, "__init__.py")
    if not os.path.isfile(init_py):
        with open(init_py, "w", encoding="utf-8") as f:
            f.write("# PatchGuard nets package\n")

    try:
        for fname in required_py:
            dst = os.path.join(nets_dir, fname)
            if not os.path.isfile(dst):
                urllib.request.urlretrieve(f"{RAW_NETS_BASE}/{fname}", dst)
        return True, f"Đã tải {', '.join(required_py)} vào {nets_dir}"
    except Exception as exc:
        return False, f"Không tải được kiến trúc mạng từ GitHub: {exc}"


def list_available_optional_ckpts(ckpt_dir: str) -> dict:
    """Kiểm tra các checkpoint mở rộng tùy chọn (BagNet-9, BagNet-33, DS-4-ResNet-18)."""
    optional_files = {
        "BagNet-9": "bagnet9_192_cifar.pth",
        "BagNet-33": "bagnet33_192_cifar.pth",
        "DS-4-ResNet-18": "ds_cifar.pth",
    }
    return {
        name: os.path.isfile(os.path.join(ckpt_dir, fn))
        for name, fn in optional_files.items()
    }


def check_checkpoints(demo_ckpt_dir: str, root_ckpt_dir: str) -> Tuple[Optional[str], List[str]]:
    """
    Kiểm tra 2 file checkpoint bắt buộc trong `demo/checkpoints/` trước,
    nếu không có thì kiểm tra tiếp `<repo_root>/checkpoints/`.
    Trả về `(thư_mục_hợp_lệ, danh_sách_file_thiếu)`.
    """
    for candidate in (demo_ckpt_dir, root_ckpt_dir):
        if os.path.isdir(candidate):
            missing = [fn for fn in REQUIRED_CKPTS if not os.path.isfile(os.path.join(candidate, fn))]
            if not missing:
                return candidate, []

    target_dir = demo_ckpt_dir if os.path.isdir(demo_ckpt_dir) else demo_ckpt_dir
    missing = [fn for fn in REQUIRED_CKPTS if not os.path.isfile(os.path.join(target_dir, fn))]
    return None, missing


def export_cifar10_samples(
    data_dir: str,
    samples_dir: str,
    models_bundle: Optional[dict] = None,
) -> Tuple[bool, str]:
    """
    Xuất 10 ảnh CIFAR-10 test thật (192x192 Bicubic, đủ 10 lớp) vào `demo/samples/`.
    Nếu có `models_bundle`, ưu tiên chọn các ảnh mà ResNet-50 đoán đúng sạch VÀ
    BagNet-17 đạt chứng nhận Algorithm 2 = Case 2 (bền vững ở w=6).
    """
    try:
        import numpy as np
        import torchvision
        from PIL import Image
    except ImportError as exc:
        return False, f"Cần `torchvision`, `numpy` và `pillow` để xuất ảnh CIFAR-10 thật ({exc})."

    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(samples_dir, exist_ok=True)

    has_local = os.path.isdir(os.path.join(data_dir, "cifar-10-batches-py"))
    try:
        testset = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=not has_local)
    except Exception as exc:
        return False, f"Không tải/đọc được CIFAR-10 trong {data_dir}: {exc}"

    # Giữ 3 ảnh chuẩn trong notebook 05: test[1] ship, test[3] airplane, test[6] automobile
    chosen_by_cls = {8: 1, 0: 3, 1: 6}

    if models_bundle is not None:
        try:
            import torch
            from patchguard_engine import (
                CIFAR10_MEAN,
                CIFAR10_STD,
                provable_masking_large_mask_fixed,
            )

            device = models_bundle["device"]
            bagnet17 = models_bundle["bagnet17"]
            resnet50 = models_bundle["resnet50"]
            mean_t = torch.tensor(CIFAR10_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
            std_t = torch.tensor(CIFAR10_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

            for idx in range(min(400, len(testset))):
                if len(chosen_by_cls) == len(CIFAR10_CLASSES):
                    break
                pil_img, lbl = testset[idx]
                if lbl in chosen_by_cls:
                    continue
                arr = np.asarray(pil_img.resize((192, 192), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
                x_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
                x_norm = (x_t - mean_t) / std_t
                with torch.no_grad():
                    pred_rn = int(resnet50(x_norm).argmax(dim=1).item())
                    local_bn = bagnet17(x_norm).squeeze(0).detach().cpu().numpy()
                if pred_rn == lbl:
                    st_cert = provable_masking_large_mask_fixed(
                        local_bn, label=lbl, thres=0.0, window_shape=(6, 6), mask_shape=(6, 6)
                    )
                    if st_cert == 2:
                        chosen_by_cls[lbl] = idx
        except Exception:
            pass

    # Fallback cho các lớp chưa tìm thấy Case 2 trong 400 ảnh đầu
    for idx in range(len(testset)):
        if len(chosen_by_cls) == len(CIFAR10_CLASSES):
            break
        _, lbl = testset[idx]
        if lbl not in chosen_by_cls:
            chosen_by_cls[lbl] = idx

    saved = 0
    for lbl in range(len(CIFAR10_CLASSES)):
        idx = chosen_by_cls[lbl]
        pil_img, _ = testset[idx]
        resized = pil_img.resize((192, 192), Image.Resampling.BICUBIC)
        out_name = f"cifar10_idx{idx:04d}_{CIFAR10_CLASSES[lbl]}.png"
        resized.save(os.path.join(samples_dir, out_name))
        saved += 1

    return True, f"Đã xuất {saved} ảnh CIFAR-10 thật (192×192) vào {samples_dir}"


def main() -> None:
    demo_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(demo_dir, ".."))
    demo_ckpt_dir = os.path.join(demo_dir, "checkpoints")
    root_ckpt_dir = os.path.join(repo_root, "checkpoints")

    parser = argparse.ArgumentParser(description="Chuẩn bị kiến trúc mạng & ảnh mẫu cho PatchGuard Demo.")
    parser.add_argument("--skip-samples", action="store_true", help="Bỏ qua bước xuất 10 ảnh CIFAR-10 mẫu")
    args = parser.parse_args()

    print("=== [1/3] Kiểm tra kiến trúc mạng PatchGuard (nets/) ===")
    ok1, msg1 = ensure_patchguard_nets(repo_root)
    print(f"[{'OK' if ok1 else 'ERR'}] {msg1}")

    print("\n=== [2/3] Kiểm tra checkpoint trong demo/checkpoints/ ===")
    found_dir, missing = check_checkpoints(demo_ckpt_dir, root_ckpt_dir)
    if found_dir:
        print(f"[OK] Đã tìm thấy đủ checkpoint tại: {found_dir}")
    else:
        print(f"[WARN] Thiếu checkpoint: {', '.join(missing)}")
        print(f"       Hãy chép 2 file này vào: {demo_ckpt_dir}")

    if not args.skip_samples:
        print("\n=== [3/3] Xuất 10 ảnh CIFAR-10 test thật vào demo/samples/ ===")
        ok3, msg3 = export_cifar10_samples(
            os.path.join(repo_root, "data"),
            os.path.join(demo_dir, "samples"),
        )
        print(f"[{'OK' if ok3 else 'WARN'}] {msg3}")

    print("\nChạy giao diện demo: streamlit run demo/app.py")


if __name__ == "__main__":
    main()
