"""Chuẩn bị mã nguồn PatchGuard gốc, ảnh CIFAR-10 test thật và kiểm tra 5 checkpoint cục bộ.

Chạy 1 lần trước khi mở Streamlit demo:
    python demo/setup_models.py
"""

from __future__ import annotations

import os
import sys

from patchguard_engine import (
    DEFAULT_CKPT_DIR,
    DEFAULT_PATCHGUARD_DIR,
    DEFAULT_SAMPLES_DIR,
    ensure_patchguard_source,
    export_real_cifar10_samples,
)

EXPECTED_CKPTS = (
    "bagnet17_192_cifar.pth",
    "resnet50_192_cifar.pth",
    "bagnet9_192_cifar.pth",
    "bagnet33_192_cifar.pth",
    "ds_cifar.pth",
)


def check_checkpoints() -> None:
    """Kiểm tra trạng thái 5 file trọng số (.pth) trong demo/checkpoints/."""
    os.makedirs(DEFAULT_CKPT_DIR, exist_ok=True)
    print(f"\n=== KIỂM TRA CHECKPOINT TRONG {DEFAULT_CKPT_DIR} ===")
    missing = []
    for ckpt in EXPECTED_CKPTS:
        p = os.path.join(DEFAULT_CKPT_DIR, ckpt)
        if os.path.isfile(p):
            size_mb = os.path.getsize(p) / (1024 * 1024)
            print(f"  [OK] {ckpt} ({size_mb:.2f} MB)")
        else:
            print(f"  [THIẾU] {ckpt}")
            missing.append(ckpt)

    if missing:
        print(
            "\nLưu ý: Hãy chép các file .pth còn thiếu từ Google Drive đã tải sẵn của nhóm "
            f"vào thư mục:\n  {DEFAULT_CKPT_DIR}"
        )
    else:
        print("\n[HOÀN TẤT] Đã có đủ cả 5 checkpoint cho ResNet-50, BagNet-9/17/33 và DS-4-ResNet-18!")


def main() -> int:
    ok_pg, msg_pg = ensure_patchguard_source(DEFAULT_PATCHGUARD_DIR)
    print(("[OK] " if ok_pg else "[ERR] ") + msg_pg)

    ok_smp, msg_smp = export_real_cifar10_samples(DEFAULT_SAMPLES_DIR, force=True)
    print(("[OK] " if ok_smp else "[WARN] ") + msg_smp)

    check_checkpoints()
    return 0 if ok_pg else 1


if __name__ == "__main__":
    sys.exit(main())
