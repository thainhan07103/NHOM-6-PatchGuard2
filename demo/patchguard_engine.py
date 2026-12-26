"""Engine suy luận PyTorch thật & thực nghiệm trực tiếp PatchGuard (Nhóm 6 — CTC003).

Bao gồm đầy đủ các thành phần phục vụ demo:
- Nạp 5 mô hình PyTorch thật từ demo/checkpoints/: ResNet-50, BagNet-17, BagNet-9, BagNet-33, DS-4-ResNet-18.
- Xuất và nạp 10 ảnh CIFAR-10 test thật (32x32 gốc & phóng 192x192 Bicubic cho BagNet/ResNet).
- Tấn công miếng dán PGD thật theo gradient (có mục tiêu / không mục tiêu) và họa tiết tĩnh.
- Thuật toán 1 (ROBUSTMASKING) có truy vết tọa độ cửa sổ DETECT (2D cho Mask-BN và 1D vòng tròn cho Mask-DS).
- Thuật toán 2 & Lemma 2 (bản vá provable_masking_large_mask_fixed cho 2 lỗi NameError & chia 0/0) và Algorithm 2 cho Mask-DS.
- Bộ chạy trực tiếp trên ảnh đang chọn cho E1 (Stress-test), E2 (Over-conservative Mask), E3 (Độ trễ GPU/CPU) và RF Ablation.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(DEMO_DIR, ".."))
DEFAULT_PATCHGUARD_DIR = os.path.join(DEMO_DIR, "PatchGuard")
DEFAULT_CKPT_DIR = os.path.join(DEMO_DIR, "checkpoints")
DEFAULT_SAMPLES_DIR = os.path.join(DEMO_DIR, "samples")
DATA_CACHE_DIR = os.path.join(DEMO_DIR, "_cifar10_cache")

REL_PATCHGUARD_DIR = "demo/PatchGuard"
REL_CKPT_DIR = "demo/checkpoints"
REL_SAMPLES_DIR = "demo/samples"


def resolve_demo_path(path_str: str) -> str:
    """Chuẩn hóa path tương đối (theo gốc repo hoặc demo/) hoặc tuyệt đối thành đường dẫn thực tế."""
    cleaned = path_str.strip()
    if not cleaned:
        return DEMO_DIR
    if os.path.isabs(cleaned):
        return os.path.normpath(cleaned)
    repo_candidate = os.path.normpath(os.path.join(REPO_ROOT, cleaned))
    if os.path.exists(repo_candidate):
        return repo_candidate
    demo_candidate = os.path.normpath(os.path.join(DEMO_DIR, cleaned))
    if os.path.exists(demo_candidate):
        return demo_candidate
    return repo_candidate

PATCHGUARD_REPO_URL = "https://github.com/inspire-group/PatchGuard.git"
PATCHGUARD_ZIP_URL = "https://github.com/inspire-group/PatchGuard/archive/refs/heads/master.zip"

CIFAR10_CLASSES: Tuple[str, ...] = (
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

IMG_SIZE = 192
DS_IMG_SIZE = 32
FEAT_H = 22
FEAT_W = 22
RF_STRIDE = 8
DS_BAND_SIZE = 4

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

# Tỷ lệ % diện tích ảnh -> (patch_px_192, window_w_bn17, patch_px_32, window_w_ds)
PATCH_PRESETS: Dict[float, Tuple[int, int, int, int]] = {
    0.4: (12, 4, 2, 5),
    2.4: (30, 6, 5, 8),
    4.8: (42, 8, 7, 10),
    9.8: (60, 10, 10, 13),
    25.0: (96, 14, 16, 19),
}


def ensure_patchguard_source(target_dir: str = DEFAULT_PATCHGUARD_DIR) -> Tuple[bool, str]:
    """Tự động chuẩn bị mã nguồn PatchGuard gốc (kiểm tra sẵn -> copy từ repo gốc -> git clone -> tải ZIP)."""
    target_dir = resolve_demo_path(target_dir)
    if os.path.isdir(os.path.join(target_dir, "nets")):
        return True, f"Đã có mã nguồn PatchGuard tại `{REL_PATCHGUARD_DIR}`."

    # 1. Thử chép từ REPO_ROOT/PatchGuard nếu có sẵn trên máy
    root_pg = os.path.join(REPO_ROOT, "PatchGuard")
    if os.path.isdir(os.path.join(root_pg, "nets")) and os.path.abspath(root_pg) != os.path.abspath(target_dir):
        try:
            shutil.copytree(root_pg, target_dir, dirs_exist_ok=True)
            if os.path.isdir(os.path.join(target_dir, "nets")):
                return True, f"Đã sao chép mã nguồn PatchGuard từ {root_pg} sang {target_dir}."
        except Exception:
            pass

    # 2. Thử git clone
    os.makedirs(os.path.dirname(os.path.abspath(target_dir)), exist_ok=True)
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", PATCHGUARD_REPO_URL, target_dir],
            check=True,
            capture_output=True,
            text=True,
        )
        if os.path.isdir(os.path.join(target_dir, "nets")):
            return True, f"Đã clone mã nguồn PatchGuard thành công vào {target_dir}."
    except Exception:
        if os.path.isdir(target_dir):
            shutil.rmtree(target_dir, ignore_errors=True)

    # 3. Fallback: tải trực tiếp file ZIP từ GitHub (không cần cài git)
    zip_path = os.path.join(DEMO_DIR, "_patchguard_master.zip")
    extract_tmp = os.path.join(DEMO_DIR, "_patchguard_extract_tmp")
    try:
        urllib.request.urlretrieve(PATCHGUARD_ZIP_URL, zip_path)
        if os.path.isdir(extract_tmp):
            shutil.rmtree(extract_tmp, ignore_errors=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_tmp)
        inner_dir = os.path.join(extract_tmp, "PatchGuard-master")
        if not os.path.isdir(os.path.join(inner_dir, "nets")):
            return False, "Giải nén ZIP PatchGuard thành công nhưng không thấy thư mục nets/."
        if os.path.isdir(target_dir):
            shutil.rmtree(target_dir, ignore_errors=True)
        shutil.move(inner_dir, target_dir)
        return True, f"Đã tải và giải nén mã nguồn PatchGuard (ZIP) vào {target_dir}."
    except Exception as exc:
        return False, f"Không tải được mã nguồn PatchGuard ({exc}). Hãy kiểm tra kết nối mạng."
    finally:
        if os.path.isfile(zip_path):
            os.remove(zip_path)
        if os.path.isdir(extract_tmp):
            shutil.rmtree(extract_tmp, ignore_errors=True)


def export_real_cifar10_samples(
    samples_dir: str = DEFAULT_SAMPLES_DIR, force: bool = False
) -> Tuple[bool, str]:
    """Xuất 10 ảnh CIFAR-10 test thật (1 ảnh/lớp) vào demo/samples/."""
    samples_dir = resolve_demo_path(samples_dir)
    if not force and os.path.isdir(samples_dir):
        existing = [
            f for f in os.listdir(samples_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp"))
        ]
        if len(existing) >= len(CIFAR10_CLASSES):
            return True, f"Đã có sẵn {len(existing)} ảnh CIFAR-10 trong {samples_dir}."

    try:
        from torchvision import datasets
    except ImportError as exc:
        return False, f"Chưa cài torchvision để tải ảnh CIFAR-10 thật: {exc}"

    os.makedirs(samples_dir, exist_ok=True)
    # Ưu tiên thư mục data/cifar của repo nếu đã tải sẵn trên máy
    repo_cifar_dir = os.path.join(REPO_ROOT, "data", "cifar")
    if os.path.isdir(os.path.join(repo_cifar_dir, "cifar-10-batches-py")):
        cifar_root = repo_cifar_dir
        need_download = False
    else:
        os.makedirs(DATA_CACHE_DIR, exist_ok=True)
        cifar_root = DATA_CACHE_DIR
        need_download = True

    try:
        dataset = datasets.CIFAR10(root=cifar_root, train=False, download=need_download)
    except Exception as exc:
        return False, f"Lỗi khi tải CIFAR-10 từ torchvision: {exc}"

    seen = {}
    for idx in range(len(dataset)):
        img_pil, label = dataset[idx]
        if label not in seen:
            seen[label] = img_pil
        if len(seen) == len(CIFAR10_CLASSES):
            break

    for cls_idx in sorted(seen.keys()):
        out_path = os.path.join(samples_dir, f"{cls_idx:02d}_{CIFAR10_CLASSES[cls_idx]}.png")
        seen[cls_idx].save(out_path)

    return True, f"Đã xuất {len(seen)} ảnh CIFAR-10 test thật vào {samples_dir}."


def load_sample_images(samples_dir: str = DEFAULT_SAMPLES_DIR) -> List[Dict[str, object]]:
    """Nạp các ảnh thật từ demo/samples/, trả về cả bản 32x32 gốc và bản 192x192 Bicubic."""
    samples_dir = resolve_demo_path(samples_dir)
    results: List[Dict[str, object]] = []
    if not os.path.isdir(samples_dir):
        return results

    for fn in sorted(os.listdir(samples_dir)):
        if not fn.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
            continue
        fpath = os.path.join(samples_dir, fn)
        try:
            pil_raw = Image.open(fpath).convert("RGB")
            pil_32 = pil_raw.resize((DS_IMG_SIZE, DS_IMG_SIZE), Image.Resampling.BICUBIC)
            pil_192 = pil_raw.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC)
            inferred_label = 0
            lower_fn = fn.lower()
            for idx, cls_name in enumerate(CIFAR10_CLASSES):
                if cls_name in lower_fn:
                    inferred_label = idx
                    break
            results.append(
                {
                    "name": f"{fn} ({CIFAR10_CLASSES[inferred_label]})",
                    "filename": fn,
                    "label": inferred_label,
                    "image_32": np.asarray(pil_32, dtype=np.uint8),
                    "image_192": np.asarray(pil_192, dtype=np.uint8),
                }
            )
        except OSError:
            continue
    return results


def load_pytorch_models(
    patchguard_dir: str = DEFAULT_PATCHGUARD_DIR,
    ckpt_dir: str = DEFAULT_CKPT_DIR,
) -> Tuple[bool, str, Optional[dict]]:
    """Nạp toàn bộ các checkpoint hiện có trong demo/checkpoints/ (ResNet-50, BagNet-9/17/33, DS-4-ResNet-18)."""
    patchguard_dir = resolve_demo_path(patchguard_dir)
    ckpt_dir = resolve_demo_path(ckpt_dir)
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        return False, f"Chưa cài PyTorch trên máy này ({exc}). Hãy chạy: pip install -r demo/requirements.txt", None

    if not os.path.isdir(os.path.join(patchguard_dir, "nets")):
        return False, f"Chưa thấy mã nguồn PatchGuard tại `{REL_PATCHGUARD_DIR}`. Hãy chạy: python demo/setup_models.py", None

    if patchguard_dir not in sys.path:
        sys.path.insert(0, patchguard_dir)

    try:
        import nets.bagnet
        import nets.dsresnet_cifar as dsresnet_cifar
        import nets.resnet
    except ImportError as exc:
        return False, f"Không import được module từ {patchguard_dir}/nets: {exc}", None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_state(path: str) -> dict:
        try:
            obj = torch.load(path, map_location=device, weights_only=False)
        except TypeError:
            obj = torch.load(path, map_location=device)
        state = obj["net"] if isinstance(obj, dict) and "net" in obj else obj
        return {k.replace("module.", "", 1): v for k, v in state.items()}

    loaded: Dict[str, object] = {"device": device, "loaded_names": [], "missing_files": []}

    # 1. BagNet-17 (Bắt buộc cho Mask-BN)
    bn17_path = os.path.join(ckpt_dir, "bagnet17_192_cifar.pth")
    if os.path.isfile(bn17_path):
        m_bn17 = nets.bagnet.bagnet17(pretrained=False, clip_range=None, aggregation="none")
        m_bn17.fc = nn.Linear(m_bn17.fc.in_features, len(CIFAR10_CLASSES))
        m_bn17.load_state_dict(_load_state(bn17_path))
        loaded["bagnet17"] = m_bn17.to(device).eval()
        loaded["loaded_names"].append("BagNet-17")
    else:
        loaded["missing_files"].append("bagnet17_192_cifar.pth")

    # 2. ResNet-50 (Baseline không phòng thủ)
    rn50_path = os.path.join(ckpt_dir, "resnet50_192_cifar.pth")
    if os.path.isfile(rn50_path):
        m_rn50 = nets.resnet.resnet50(pretrained=False, clip_range=None, aggregation="mean")
        m_rn50.fc = nn.Linear(m_rn50.fc.in_features, len(CIFAR10_CLASSES))
        m_rn50.load_state_dict(_load_state(rn50_path))
        loaded["resnet50"] = m_rn50.to(device).eval()
        loaded["loaded_names"].append("ResNet-50")
    else:
        loaded["missing_files"].append("resnet50_192_cifar.pth")

    # 3. BagNet-9 & BagNet-33 (RF Ablation)
    for name, fn, builder in [
        ("bagnet9", "bagnet9_192_cifar.pth", nets.bagnet.bagnet9),
        ("bagnet33", "bagnet33_192_cifar.pth", nets.bagnet.bagnet33),
    ]:
        p = os.path.join(ckpt_dir, fn)
        if os.path.isfile(p):
            m = builder(pretrained=False, clip_range=None, aggregation="none")
            m.fc = nn.Linear(m.fc.in_features, len(CIFAR10_CLASSES))
            m.load_state_dict(_load_state(p))
            loaded[name] = m.to(device).eval()
            loaded["loaded_names"].append(name.replace("bagnet", "BagNet-"))
        else:
            loaded["missing_files"].append(fn)

    # 4. DS-4-ResNet-18 (cho DS & Mask-DS)
    ds_path = os.path.join(ckpt_dir, "ds_cifar.pth")
    if os.path.isfile(ds_path):
        m_ds = dsresnet_cifar.ResNet18()
        m_ds.load_state_dict(_load_state(ds_path))
        loaded["ds_resnet18"] = m_ds.to(device).eval()
        loaded["loaded_names"].append("DS-4-ResNet-18")
    else:
        loaded["missing_files"].append("ds_cifar.pth")

    if "bagnet17" not in loaded:
        return (
            False,
            f"Thiếu checkpoint bắt buộc `bagnet17_192_cifar.pth` trong {ckpt_dir}. "
            f"(Đã thấy: {loaded['loaded_names']}; Thiếu: {loaded['missing_files']})",
            loaded,
        )

    msg = f"Thiết bị: {device} | Đã nạp: {', '.join(loaded['loaded_names'])}"
    if loaded["missing_files"]:
        msg += f" | Thiếu: {', '.join(loaded['missing_files'])}"
    return True, msg, loaded


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax thuần NumPy (không phụ thuộc scipy)."""
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def _normalize_batch(img_rgb: np.ndarray, device):
    import torch

    mean_t = torch.tensor(CIFAR10_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(CIFAR10_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    t = torch.from_numpy(img_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    return (t - mean_t) / std_t, mean_t, std_t


def apply_static_patch(
    img_rgb: np.ndarray,
    row: int,
    col: int,
    patch_px: int,
    pattern: str = "checkerboard",
    seed: int = 42,
) -> np.ndarray:
    """Dán miếng dán họa tiết tĩnh vào ảnh RGB."""
    h, w, _ = img_rgb.shape
    out = img_rgb.copy()
    r0 = max(0, min(int(row), h - patch_px))
    c0 = max(0, min(int(col), w - patch_px))

    if pattern == "checkerboard":
        block = max(2, patch_px // 6)
        yy, xx = np.indices((patch_px, patch_px))
        mask = ((yy // block) + (xx // block)) % 2 == 0
        patch = np.zeros((patch_px, patch_px, 3), dtype=np.uint8)
        patch[mask] = (255, 45, 85)
        patch[~mask] = (20, 230, 255)
    elif pattern == "random_noise":
        rng = np.random.default_rng(seed + patch_px * 17)
        patch = rng.integers(0, 256, size=(patch_px, patch_px, 3), dtype=np.uint8)
    else:  # solid_red
        patch = np.full((patch_px, patch_px, 3), (225, 25, 45), dtype=np.uint8)

    out[r0 : r0 + patch_px, c0 : c0 + patch_px, :] = patch
    return out


def generate_pgd_patch(
    img_192_rgb: np.ndarray,
    true_label: int,
    models_bundle: dict,
    row: int,
    col: int,
    patch_px: int,
    steps: int = 25,
    step_size: float = 0.08,
    targeted: bool = True,
    target_class: Optional[int] = None,
    include_resnet: Optional[bool] = None,
    seed: int = 42,
) -> np.ndarray:
    """Tạo miếng dán đối kháng PGD thật bằng gradient của mô hình PyTorch (tối ưu trong vùng patch)."""
    import torch
    import torch.nn.functional as F

    device = models_bundle["device"]
    if include_resnet is None:
        include_resnet = device.type == "cuda"
    surrogate = (models_bundle.get("resnet50") if include_resnet else None) or models_bundle["bagnet17"]
    bagnet17 = models_bundle["bagnet17"]

    r0 = max(0, min(int(row), IMG_SIZE - patch_px))
    c0 = max(0, min(int(col), IMG_SIZE - patch_px))

    torch.manual_seed(seed)
    x_clean = torch.from_numpy(img_192_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    mean_t = torch.tensor(CIFAR10_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(CIFAR10_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    mask = torch.zeros_like(x_clean)
    mask[:, :, r0 : r0 + patch_px, c0 : c0 + patch_px] = 1.0

    # Khởi tạo vùng patch ngẫu nhiên [0, 1]
    adv_raw = x_clean.clone()
    adv_raw[:, :, r0 : r0 + patch_px, c0 : c0 + patch_px] = torch.rand(
        (1, 3, patch_px, patch_px), device=device
    )
    adv_raw.requires_grad_(True)

    tgt = target_class if (targeted and target_class is not None and target_class != true_label) else (true_label + 2) % len(CIFAR10_CLASSES)
    y_true_t = torch.tensor([true_label], device=device, dtype=torch.long)
    y_tgt_t = torch.tensor([tgt], device=device, dtype=torch.long)

    for _ in range(int(steps)):
        x_norm = (adv_raw - mean_t) / std_t
        # Tối ưu đồng thời trên BagNet-17 (global mean) và ResNet-50 (nếu có) để miếng dán đánh lừa mạnh cả hai
        bn_logits = bagnet17(x_norm).mean(dim=(1, 2))
        if surrogate is not bagnet17:
            rn_logits = surrogate(x_norm)
            logits = 0.6 * bn_logits + 0.4 * rn_logits
        else:
            logits = bn_logits

        if targeted:
            loss = -F.cross_entropy(logits, y_tgt_t) + 0.35 * F.cross_entropy(logits, y_true_t)
        else:
            loss = F.cross_entropy(logits, y_true_t)

        grad = torch.autograd.grad(loss, adv_raw)[0]
        with torch.no_grad():
            adv_raw = adv_raw + step_size * grad.sign() * mask
            adv_raw = torch.clamp(adv_raw, 0.0, 1.0)
            adv_raw = x_clean * (1.0 - mask) + adv_raw * mask
        adv_raw.requires_grad_(True)

    adv_np = (adv_raw.detach().squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    return adv_np


def robust_masking_with_trace(
    local_feature: np.ndarray,
    thres: float = 0.0,
    window_shape: Tuple[int, int] = (6, 6),
    ds: bool = False,
) -> Dict[str, object]:
    """
    Thuật toán 1 (ROBUSTMASKING) chính xác, hỗ trợ cả:
    - Mask-BN (2D: HxWxC, ds=False)
    - Mask-DS (1D vòng tròn: 32x1xC, ds=True)
    """
    h, w, c = local_feature.shape
    wx, wy = int(window_shape[0]), int(window_shape[1])
    clipped = np.clip(local_feature.astype(np.float64), 0.0, np.inf)
    raw_global = np.sum(clipped, axis=(0, 1))

    if ds:
        # Mask-DS quét vòng tròn quanh 32 cột
        win_sums = np.zeros((h, 1, c), dtype=np.float64)
        for r in range(h):
            idxs = [(r + k) % h for k in range(wx)]
            win_sums[r, 0, :] = np.sum(clipped[idxs, 0, :], axis=0)
        ny = 1
    else:
        nx = max(1, h - wx + 1)
        ny = max(1, w - wy + 1)
        wx_eff = min(wx, h)
        wy_eff = min(wy, w)
        win_sums = np.zeros((nx, ny, c), dtype=np.float64)
        for r in range(nx):
            for col in range(ny):
                win_sums[r, col, :] = np.sum(
                    clipped[r : r + wx_eff, col : col + wy_eff, :],
                    axis=(0, 1),
                )

    masked_global = raw_global.copy()
    best_coords: List[Tuple[int, int]] = []
    max_win_vals = np.zeros(c, dtype=np.float64)
    is_masked = np.zeros(c, dtype=bool)

    for cls in range(c):
        cls_grid = win_sums[:, :, cls]
        br, bc = divmod(int(np.argmax(cls_grid)), ny)
        max_val = float(cls_grid[br, bc])
        best_coords.append((br, bc))
        max_win_vals[cls] = max_val
        if raw_global[cls] > 0.0 and (max_val / raw_global[cls]) > thres:
            masked_global[cls] -= max_val
            is_masked[cls] = True

    pred_before = int(np.argsort(raw_global, kind="stable")[-1])
    pred_after = int(np.argsort(masked_global, kind="stable")[-1])

    return {
        "clipped": clipped,
        "raw_global": raw_global,
        "masked_global": masked_global,
        "best_coords": best_coords,
        "max_win_vals": max_win_vals,
        "is_masked": is_masked,
        "pred_before": pred_before,
        "pred_after": pred_after,
    }


def provable_masking_large_mask_fixed(
    local_feature: np.ndarray,
    label: int,
    thres: float = 0.0,
    window_shape: Tuple[int, int] = (6, 6),
    mask_shape: Optional[Tuple[int, int]] = None,
) -> int:
    """
    Thuật toán 2 & Lemma 2 (mặt nạ bảo thủ m >= w).
    Bản vá sạch sửa 2 lỗi NameError (dòng 318 & 325) và chia 0/0 trong utils/defense_utils.py.
    Trả về: 0 (Clean Wrong), 1 (Vulnerable), 2 (Provably Robust).
    """
    if mask_shape is None:
        mask_shape = window_shape

    h, w, c = local_feature.shape
    px, py = int(window_shape[0]), int(window_shape[1])
    mx, my = int(mask_shape[0]), int(mask_shape[1])
    npx = max(1, h - px + 1)
    npy = max(1, w - py + 1)
    nmx = max(1, h - mx + 1)
    nmy = max(1, w - my + 1)

    clipped = np.clip(local_feature.astype(np.float64), 0.0, np.inf)
    global_feat = np.sum(clipped, axis=(0, 1))
    global_pred = int(np.argsort(global_feat, kind="stable")[-1])
    if global_pred != int(label):
        return 0

    in_mask_sum = np.lib.stride_tricks.sliding_window_view(clipped, (mx, my), axis=(0, 1)).sum(axis=(-2, -1))
    in_patch_sum = np.lib.stride_tricks.sliding_window_view(clipped, (px, py), axis=(0, 1)).sum(axis=(-2, -1))

    wrong_idx = np.ones(c, dtype=bool)
    wrong_idx[global_pred] = False
    denom_thres = max(1.0 - float(thres), 1e-12)

    for x in range(npx):
        for y in range(npy):
            r0 = max(0, x + px - mx)
            r1 = min(x + 1, nmx)
            c0 = max(0, y + py - my)
            c1 = min(y + 1, nmy)
            if r0 >= r1:
                r0, r1 = min(x, nmx - 1), min(x, nmx - 1) + 1
            if c0 >= c1:
                c0, c1 = min(y, nmy - 1), min(y, nmy - 1) + 1

            cover = in_mask_sum[r0:r1, c0:c1, :]
            max_cover = np.max(cover, axis=(0, 1))
            patched_feat = global_feat - max_cover
            patched_feat[wrong_idx] /= denom_thres

            pred_map = clipped[:, :, global_pred].copy()
            pred_map[x : x + px, y : y + py] = 0.0
            in_mask_pred = in_mask_sum[:, :, global_pred].copy()
            overlap_max = 0.0
            for xx in range(max(0, x - mx + 1), min(x + px, nmx)):
                for yy in range(max(0, y - my + 1), min(y + py, nmy)):
                    val = float(pred_map[xx : xx + mx, yy : yy + my].sum())
                    in_mask_pred[xx, yy] = val
                    if val > overlap_max:
                        overlap_max = val

            max_mask_pred = float(np.max(in_mask_pred))
            rem_sum = float(pred_map.sum())
            patched_feat[global_pred] = global_feat[global_pred] - in_patch_sum[x, y, global_pred]
            if rem_sum > 0.0 and (max_mask_pred / rem_sum) > thres:
                patched_feat[global_pred] -= max_mask_pred
            else:
                patched_feat[global_pred] -= overlap_max

            if int(np.argsort(patched_feat, kind="stable")[-1]) != int(label):
                return 1
    return 2


def provable_masking_ds(
    conf_map: np.ndarray,
    label: int,
    thres: float = 0.0,
    window_w: int = 8,
) -> int:
    """Thuật toán 2 cho Mask-DS (quét 32 dải vòng tròn 1D trên bản đồ confidence 32x1x10)."""
    h, _, c = conf_map.shape
    w_len = min(int(window_w), h)
    clipped = np.clip(conf_map.astype(np.float64), 0.0, np.inf)
    global_feat = np.sum(clipped, axis=(0, 1))
    global_pred = int(np.argsort(global_feat, kind="stable")[-1])
    if global_pred != int(label):
        return 0

    # Nếu w_len >= h thì toàn bộ 32 dải bị nhiễm -> không thể chứng nhận
    if w_len >= h:
        return 1

    in_win_sum = np.zeros((h, c), dtype=np.float64)
    for pos in range(h):
        idxs = [(pos + k) % h for k in range(w_len)]
        in_win_sum[pos, :] = np.sum(clipped[idxs, 0, :], axis=0)

    wrong_idx = np.ones(c, dtype=bool)
    wrong_idx[global_pred] = False
    denom_thres = max(1.0 - float(thres), 1e-12)

    for pos in range(h):
        patched_feat = global_feat - in_win_sum[pos, :]
        patched_feat[wrong_idx] /= denom_thres

        pred_col = clipped[:, 0, global_pred].copy()
        attacked_idxs = [(pos + k) % h for k in range(w_len)]
        pred_col[attacked_idxs] = 0.0

        max_win_pred = 0.0
        for s in range(h):
            s_idxs = [(s + k) % h for k in range(w_len)]
            v = float(pred_col[s_idxs].sum())
            if v > max_win_pred:
                max_win_pred = v

        rem_sum = float(pred_col.sum())
        if rem_sum > 0.0 and (max_win_pred / rem_sum) > thres:
            patched_feat[global_pred] = rem_sum - max_win_pred
        else:
            patched_feat[global_pred] = rem_sum

        if int(np.argsort(patched_feat, kind="stable")[-1]) != int(label):
            return 1
    return 2


def ds_forward_bands(img_32_rgb: np.ndarray, net_ds, device, block_size: int = DS_BAND_SIZE) -> np.ndarray:
    """Chạy 32 dải band smoothing của 1 ảnh 32x32 qua DS-4-ResNet-18 (trả về logits [32, 10])."""
    import torch

    x = torch.from_numpy(img_32_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    batch = x.permute(0, 2, 3, 1)  # [1, 32, 32, 3]
    w_dim = batch.shape[2]
    band_tensors = []
    for pos in range(w_dim):
        out_c1 = torch.zeros_like(batch)
        out_c2 = torch.zeros_like(batch)
        if pos + block_size > w_dim:
            out_c1[:, :, pos:] = batch[:, :, pos:]
            out_c2[:, :, pos:] = 1.0 - batch[:, :, pos:]
            rem = pos + block_size - w_dim
            out_c1[:, :, :rem] = batch[:, :, :rem]
            out_c2[:, :, :rem] = 1.0 - batch[:, :, :rem]
        else:
            out_c1[:, :, pos : pos + block_size] = batch[:, :, pos : pos + block_size]
            out_c2[:, :, pos : pos + block_size] = 1.0 - batch[:, :, pos : pos + block_size]
        band_tensors.append(torch.cat((out_c1.permute(0, 3, 1, 2), out_c2.permute(0, 3, 1, 2)), dim=1))

    all_bands = torch.cat(band_tensors, dim=0)  # [32, 6, 32, 32]
    with torch.no_grad():
        logits = net_ds(all_bands)
    return logits.detach().cpu().numpy()


def run_single_image_defense(
    models_bundle: dict,
    img_clean_192: np.ndarray,
    img_adv_192: np.ndarray,
    img_clean_32: np.ndarray,
    img_adv_32: np.ndarray,
    true_label: int,
    window_w_bn: int,
    mask_w_bn: int,
    window_w_ds: int,
    thres: float = 0.0,
    run_ds: bool = True,
) -> Dict[str, object]:
    """Chạy đầy đủ ResNet-50, BagNet-17, Mask-BN (Alg. 1 & 2) và Mask-DS (tùy chọn)."""
    import torch

    device = models_bundle["device"]
    bagnet17 = models_bundle["bagnet17"]
    resnet50 = models_bundle.get("resnet50")
    ds_net = models_bundle.get("ds_resnet18") if run_ds else None

    x_c, _, _ = _normalize_batch(img_clean_192, device)
    x_a, _, _ = _normalize_batch(img_adv_192, device)

    with torch.no_grad():
        clean_local = bagnet17(x_c).squeeze(0).detach().cpu().numpy()
        adv_local = bagnet17(x_a).squeeze(0).detach().cpu().numpy()
        if resnet50 is not None:
            pred_rn_clean = int(resnet50(x_c).argmax(dim=1).item())
            pred_rn_adv = int(resnet50(x_a).argmax(dim=1).item())
        else:
            pred_rn_clean = None
            pred_rn_adv = None

    trace_clean = robust_masking_with_trace(clean_local, thres=thres, window_shape=(mask_w_bn, mask_w_bn), ds=False)
    trace_adv = robust_masking_with_trace(adv_local, thres=thres, window_shape=(mask_w_bn, mask_w_bn), ds=False)

    pred_bn_clean = int(trace_clean["pred_before"])
    pred_bn_adv = int(trace_adv["pred_before"])
    pred_pg_clean = int(trace_clean["pred_after"])
    pred_pg_adv = int(trace_adv["pred_after"])

    attacked_cls = (
        pred_bn_adv
        if pred_bn_adv != true_label
        else (pred_rn_adv if (pred_rn_adv is not None and pred_rn_adv != true_label) else int(np.argsort(trace_adv["raw_global"])[-2]))
    )

    cert_alg2 = provable_masking_large_mask_fixed(
        clean_local,
        label=true_label,
        thres=thres,
        window_shape=(window_w_bn, window_w_bn),
        mask_shape=(window_w_bn, window_w_bn),
    )
    if mask_w_bn == window_w_bn:
        cert_lemma2 = cert_alg2
    else:
        cert_lemma2 = provable_masking_large_mask_fixed(
            clean_local,
            label=true_label,
            thres=thres,
            window_shape=(window_w_bn, window_w_bn),
            mask_shape=(mask_w_bn, mask_w_bn),
        )

    # Tùy chọn chạy song song DS & Mask-DS nếu có ds_cifar.pth
    ds_result = None
    if ds_net is not None:
        ds_clean_logits = ds_forward_bands(img_clean_32, ds_net, device)
        ds_adv_logits = ds_forward_bands(img_adv_32, ds_net, device)
        ds_clean_conf = _softmax(ds_clean_logits, axis=-1).reshape(32, 1, 10)
        ds_adv_conf = _softmax(ds_adv_logits, axis=-1).reshape(32, 1, 10)

        votes_clean = (ds_clean_conf[:, 0, :] >= 0.2).astype(np.int32).sum(axis=0)
        votes_adv = (ds_adv_conf[:, 0, :] >= 0.2).astype(np.int32).sum(axis=0)
        pred_ds_clean = int(np.argsort(-votes_clean, kind="stable")[0])
        pred_ds_adv = int(np.argsort(-votes_adv, kind="stable")[0])

        ds_trace_adv = robust_masking_with_trace(ds_adv_conf, thres=thres, window_shape=(window_w_ds, 1), ds=True)
        cert_ds = provable_masking_ds(ds_clean_conf, label=true_label, thres=thres, window_w=window_w_ds)
        ds_result = {
            "clean_conf": ds_clean_conf,
            "adv_conf": ds_adv_conf,
            "pred_ds_clean": pred_ds_clean,
            "pred_ds_adv": pred_ds_adv,
            "pred_mask_ds_adv": int(ds_trace_adv["pred_after"]),
            "cert_ds": cert_ds,
        }

    return {
        "clean_local": clean_local,
        "adv_local": adv_local,
        "trace_clean": trace_clean,
        "trace_adv": trace_adv,
        "pred_rn_clean": pred_rn_clean,
        "pred_rn_adv": pred_rn_adv,
        "pred_bn_clean": pred_bn_clean,
        "pred_bn_adv": pred_bn_adv,
        "pred_pg_clean": pred_pg_clean,
        "pred_pg_adv": pred_pg_adv,
        "attacked_cls": attacked_cls,
        "cert_alg2": cert_alg2,
        "cert_lemma2": cert_lemma2,
        "ds_result": ds_result,
    }


def _case_label(code: int) -> str:
    if code == 2:
        return "Case 2: Bền vững (Chứng minh được)"
    if code == 1:
        return "Case 1: Có thể bị tấn công (Gãy chứng nhận)"
    return "Case 0: Dự đoán sạch đã sai"


# ==============================================================================
# KHO SỐ LIỆU BÀI BÁO GỐC (USENIX '21 / arXiv) & TÁI LẬP NHÓM 6 (10.000 ẢNH T4)
# ==============================================================================
PAPER_BENCHMARKS: Dict[str, object] = {
    "reproduce": {
        "resnet50": {"orig": (97.0, None), "repro": (97.01, None)},
        "bagnet17": {"orig": (85.4, None), "repro": (85.38, None)},
        "mask_bn": {
            0.4: {"orig": (84.5, 63.8), "repro": (84.50, 63.81)},
            2.4: {"orig": (83.9, 47.3), "repro": (83.86, 47.32)},
        },
        "mask_ds": {
            0.4: {"orig": (84.7, 69.2), "repro": (84.71, 69.15)},
            2.4: {"orig": (84.6, 57.7), "repro": (84.59, 57.71)},
        },
        "ds": {
            0.4: {"orig": (83.9, 68.9), "repro": (83.86, 68.86)},
            2.4: {"orig": (83.9, 56.2), "repro": (83.86, 56.25)},
        },
        "cbn": {
            0.4: {"orig": (84.2, 44.2), "repro": (82.87, 53.79)},
            2.4: {"orig": (84.2, 9.3), "repro": (82.86, 19.82)},
        },
    },
    "e1": {
        0.4: {"bn_orig": (84.5, 63.8), "bn_repro": (84.50, 63.81), "ds_orig": (84.7, 69.2), "ds_repro": (84.71, 69.15)},
        2.4: {"bn_orig": (83.9, 47.3), "bn_repro": (83.86, 47.32), "ds_orig": (84.6, 57.7), "ds_repro": (84.59, 57.71)},
        4.8: {"bn_orig": None, "bn_repro": (83.35, 26.75), "ds_orig": None, "ds_repro": (84.65, 47.58)},
        9.8: {"bn_orig": None, "bn_repro": (81.81, 8.86), "ds_orig": None, "ds_repro": (84.22, 27.96)},
        25.0: {"bn_orig": None, "bn_repro": (76.20, 0.18), "ds_orig": None, "ds_repro": (84.10, 0.00)},
    },
    "e2": {
        6: {"orig": (83.9, 47.3), "repro": (83.86, 47.32)},
        8: {"orig": (83.3, 41.7), "repro": (83.35, 41.67)},
        10: {"orig": None, "repro": (81.81, 34.46)},
        12: {"orig": None, "repro": (79.49, 26.25)},
        14: {"orig": None, "repro": (76.20, 17.87)},
    },
    "e3": {
        "resnet50": {"repro_ms": 8.67, "orig_ms": None},
        "bagnet17_mean": {"repro_ms": 9.73, "orig_ms": None},
        "mask_bn": {"repro_ms": 11.26, "orig_ms": 16.6},
        "ds": {"repro_ms": 103.02, "orig_ms": None},
        "mask_ds": {"repro_ms": 102.10, "orig_ms": 404.4},
    },
    "rf": {
        "bagnet9": {"orig": (75.6, 51.7), "repro": (75.56, 51.66)},
        "bagnet17": {"orig": (83.9, 47.3), "repro": (83.86, 47.32)},
        "bagnet33": {"orig": (89.0, 42.7), "repro": (88.99, 42.75)},
    },
}


def _fmt_pair(pair: Optional[Tuple[Optional[float], Optional[float]]]) -> str:
    if pair is None:
        return "Chưa có (Mở rộng mới)"
    c, p = pair
    c_str = f"{c:.2f}%".replace(".", ",") if c is not None else "—"
    p_str = f"{p:.2f}%".replace(".", ",") if p is not None else "—"
    return f"{c_str} / {p_str}" if p is not None else c_str


def _fmt_delta_pair(
    orig: Optional[Tuple[Optional[float], Optional[float]]],
    repro: Optional[Tuple[Optional[float], Optional[float]]],
) -> str:
    if orig is None or repro is None:
        return "Mở rộng mới (Bài gốc chưa có)"
    oc, op = orig
    rc, rp = repro
    parts = []
    if oc is not None and rc is not None:
        parts.append(f"Clean {rc - oc:+.2f}%".replace(".", ","))
    if op is not None and rp is not None:
        parts.append(f"PRA {rp - op:+.2f}%".replace(".", ","))
    return " | ".join(parts) if parts else "—"


def get_tab1_paper_comparison(
    patch_pct: float,
    mask_w: int,
    res: dict,
    true_label: int,
) -> List[Dict[str, str]]:
    """Tạo bảng đối chiếu nhanh giữa ảnh đang demo, Bài báo gốc USENIX '21 và 10.000 ảnh Nhóm 6."""
    rep = PAPER_BENCHMARKS["reproduce"]
    e1 = PAPER_BENCHMARKS["e1"].get(patch_pct, {})
    e2 = PAPER_BENCHMARKS["e2"]

    rows: List[Dict[str, str]] = []

    # 1. ResNet-50
    rn_demo = "—" if res["pred_rn_adv"] is None else (
        f"{CIFAR10_CLASSES[res['pred_rn_adv']]} ({'ĐÚNG' if res['pred_rn_adv'] == true_label else 'SAI'})"
    )
    rows.append({
        "Mô hình / Cơ chế": "ResNet-50 (Không phòng thủ)",
        "Ảnh đang demo": rn_demo,
        "Bài báo gốc (Clean / PRA)": _fmt_pair(rep["resnet50"]["orig"]),
        "Nhóm 6 — 10.000 ảnh (Clean / PRA)": _fmt_pair(rep["resnet50"]["repro"]),
        "Chênh lệch so với bài gốc": _fmt_delta_pair(rep["resnet50"]["orig"], rep["resnet50"]["repro"]),
    })

    # 2. BagNet-17
    bn_demo = f"{CIFAR10_CLASSES[res['pred_bn_adv']]} ({'ĐÚNG' if res['pred_bn_adv'] == true_label else 'SAI'})"
    rows.append({
        "Mô hình / Cơ chế": "BagNet-17 (Không phòng thủ)",
        "Ảnh đang demo": bn_demo,
        "Bài báo gốc (Clean / PRA)": _fmt_pair(rep["bagnet17"]["orig"]),
        "Nhóm 6 — 10.000 ảnh (Clean / PRA)": _fmt_pair(rep["bagnet17"]["repro"]),
        "Chênh lệch so với bài gốc": _fmt_delta_pair(rep["bagnet17"]["orig"], rep["bagnet17"]["repro"]),
    })

    # 3. Mask-BN (tính theo patch_pct hoặc over-conservative mask_w nếu patch=2.4% & mask_w > 6)
    pg_demo = f"{CIFAR10_CLASSES[res['pred_pg_adv']]} ({'ĐÚNG' if res['pred_pg_adv'] == true_label else 'SAI'}) | Case {res['cert_lemma2']}"
    if patch_pct == 2.4 and mask_w in e2 and mask_w > 6:
        orig_bn = e2[mask_w]["orig"]
        repro_bn = e2[mask_w]["repro"]
        label_bn = f"Mask-BN-17 (Khung che {mask_w}×{mask_w})"
    else:
        orig_bn = e1.get("bn_orig")
        repro_bn = e1.get("bn_repro")
        label_bn = f"Mask-BN-17 (Patch {patch_pct}%)"

    rows.append({
        "Mô hình / Cơ chế": label_bn,
        "Ảnh đang demo": pg_demo,
        "Bài báo gốc (Clean / PRA)": _fmt_pair(orig_bn),
        "Nhóm 6 — 10.000 ảnh (Clean / PRA)": _fmt_pair(repro_bn),
        "Chênh lệch so với bài gốc": _fmt_delta_pair(orig_bn, repro_bn),
    })

    # 4. Mask-DS (nếu có)
    dsr = res.get("ds_result")
    ds_demo = "Chưa bật ở Tab 1" if dsr is None else (
        f"{CIFAR10_CLASSES[dsr['pred_mask_ds_adv']]} ({'ĐÚNG' if dsr['pred_mask_ds_adv'] == true_label else 'SAI'}) | Case {dsr['cert_ds']}"
    )
    rows.append({
        "Mô hình / Cơ chế": f"Mask-DS (Patch {patch_pct}%)",
        "Ảnh đang demo": ds_demo,
        "Bài báo gốc (Clean / PRA)": _fmt_pair(e1.get("ds_orig")),
        "Nhóm 6 — 10.000 ảnh (Clean / PRA)": _fmt_pair(e1.get("ds_repro")),
        "Chênh lệch so với bài gốc": _fmt_delta_pair(e1.get("ds_orig"), e1.get("ds_repro")),
    })

    return rows


def run_live_e1_stress_test(
    models_bundle: dict,
    img_clean_192: np.ndarray,
    img_clean_32: np.ndarray,
    true_label: int,
    thres: float = 0.0,
) -> List[Dict[str, object]]:
    """Chạy live Mở rộng E1 (Stress-test 0.4% -> 25.0%) trên cả Mask-BN và Mask-DS, kèm đối chiếu Bài báo gốc."""
    import torch

    device = models_bundle["device"]
    bagnet17 = models_bundle["bagnet17"]
    ds_net = models_bundle.get("ds_resnet18")

    x_c, _, _ = _normalize_batch(img_clean_192, device)
    with torch.no_grad():
        clean_local_bn = bagnet17(x_c).squeeze(0).detach().cpu().numpy()

    clean_conf_ds = None
    if ds_net is not None:
        ds_logits = ds_forward_bands(img_clean_32, ds_net, device)
        clean_conf_ds = _softmax(ds_logits, axis=-1).reshape(32, 1, 10)

    rows: List[Dict[str, object]] = []
    for p_pct, (px_192, w_bn, px_32, w_ds) in PATCH_PRESETS.items():
        st_bn = provable_masking_large_mask_fixed(
            clean_local_bn, label=true_label, thres=thres, window_shape=(w_bn, w_bn), mask_shape=(w_bn, w_bn)
        )
        if clean_conf_ds is not None:
            st_ds = provable_masking_ds(clean_conf_ds, label=true_label, thres=thres, window_w=w_ds)
            ds_str = _case_label(st_ds)
        else:
            ds_str = "Thiếu ds_cifar.pth"

        ref = PAPER_BENCHMARKS["e1"][p_pct]
        bn_delta = _fmt_delta_pair(ref["bn_orig"], ref["bn_repro"])
        ds_delta = _fmt_delta_pair(ref["ds_orig"], ref["ds_repro"])
        delta_str = (
            "Mở rộng mới (Bài gốc chưa có)"
            if ref["bn_orig"] is None
            else f"BN: {bn_delta} || DS: {ds_delta}"
        )

        rows.append(
            {
                "Cỡ Patch": f"{p_pct}%",
                "Mask-BN (Ảnh này)": f"{px_192}×{px_192} (w={w_bn}) → Case {st_bn}",
                "Mask-DS (Ảnh này)": ds_str if ds_net is None else f"{px_32}×{px_32} (w={w_ds}/32) → Case {st_ds}",
                "Bài gốc (BN | DS)": f"{_fmt_pair(ref['bn_orig'])} | {_fmt_pair(ref['ds_orig'])}" if ref["bn_orig"] else "Chưa có (Mở rộng mới)",
                "Colab T4 Nhóm 6 (BN | DS)": f"{_fmt_pair(ref['bn_repro'])} | {_fmt_pair(ref['ds_repro'])}",
                "Chênh lệch so với bài gốc": delta_str,
            }
        )
    return rows


def run_live_e2_overmask(
    models_bundle: dict,
    img_clean_192: np.ndarray,
    true_label: int,
    thres: float = 0.0,
) -> List[Dict[str, object]]:
    """Chạy live Mở rộng E2 (Over-conservative Mask, patch thật 2.4% w=6, quét m ∈ {6,8,10,12,14}) kèm đối chiếu arXiv gốc."""
    import torch

    device = models_bundle["device"]
    bagnet17 = models_bundle["bagnet17"]
    x_c, _, _ = _normalize_batch(img_clean_192, device)
    with torch.no_grad():
        clean_local = bagnet17(x_c).squeeze(0).detach().cpu().numpy()

    rows: List[Dict[str, object]] = []
    for m_sz in (6, 8, 10, 12, 14):
        tr = robust_masking_with_trace(clean_local, thres=thres, window_shape=(m_sz, m_sz), ds=False)
        st = provable_masking_large_mask_fixed(
            clean_local, label=true_label, thres=thres, window_shape=(6, 6), mask_shape=(m_sz, m_sz)
        )
        pred_cls = CIFAR10_CLASSES[int(tr["pred_after"])]
        ref = PAPER_BENCHMARKS["e2"][m_sz]
        rows.append(
            {
                "Khung che m×m": f"{m_sz}×{m_sz}",
                "Ảnh đang chọn": f"{pred_cls} ({'ĐÚNG' if int(tr['pred_after']) == true_label else 'SAI'}) | Case {st}",
                "Bài gốc arXiv (Clean / PRA)": _fmt_pair(ref["orig"]),
                "Colab T4 Nhóm 6 (Clean / PRA)": _fmt_pair(ref["repro"]),
                "Chênh lệch so với bài gốc": _fmt_delta_pair(ref["orig"], ref["repro"]),
            }
        )
    return rows


def run_live_e3_latency(
    models_bundle: dict,
    img_clean_192: np.ndarray,
    img_clean_32: np.ndarray,
    n_warmup: Optional[int] = None,
    n_runs: Optional[int] = None,
) -> List[Dict[str, object]]:
    """Chạy live Mở rộng E3: Đo Forward + CPU Masking, ghép đối chiếu Colab T4 & Table 13 (ImageNette)."""
    import torch

    device = models_bundle["device"]
    is_cuda = device.type == "cuda"
    if n_warmup is None:
        n_warmup = 2 if is_cuda else 1
    if n_runs is None:
        n_runs = 8 if is_cuda else 3
    x_192, _, _ = _normalize_batch(img_clean_192, device)

    def _sync():
        if is_cuda:
            torch.cuda.synchronize()

    rows: List[Dict[str, object]] = []
    specs = [
        ("ResNet-50 (Không phòng thủ)", "resnet50"),
        ("BagNet-17 (Không phòng thủ)", "bagnet17_mean"),
        ("Mask-BN-17 (PatchGuard Alg. 1)", "mask_bn"),
        ("DS-4-ResNet-18 (Smoothing)", "ds"),
        ("Mask-DS (PatchGuard Alg. 1)", "mask_ds"),
    ]

    with torch.no_grad():
        for label, key in specs:
            if key == "resnet50" and "resnet50" not in models_bundle:
                continue
            if key in ("bagnet17_mean", "mask_bn") and "bagnet17" not in models_bundle:
                continue
            if key in ("ds", "mask_ds") and "ds_resnet18" not in models_bundle:
                continue

            fwd_times, cpu_times = [], []
            for step in range(n_warmup + n_runs):
                _sync()
                t0 = time.perf_counter()
                if key == "resnet50":
                    _ = models_bundle["resnet50"](x_192).argmax(dim=1).item()
                    _sync()
                    t_fwd = (time.perf_counter() - t0) * 1000.0
                    t_cpu = 0.0
                elif key == "bagnet17_mean":
                    _ = models_bundle["bagnet17"](x_192).mean(dim=(1, 2)).argmax(dim=1).item()
                    _sync()
                    t_fwd = (time.perf_counter() - t0) * 1000.0
                    t_cpu = 0.0
                elif key == "mask_bn":
                    feat = models_bundle["bagnet17"](x_192).squeeze(0).detach().cpu().numpy()
                    _sync()
                    t_fwd = (time.perf_counter() - t0) * 1000.0
                    tc0 = time.perf_counter()
                    _ = robust_masking_with_trace(feat, thres=0.0, window_shape=(6, 6), ds=False)
                    t_cpu = (time.perf_counter() - tc0) * 1000.0
                elif key == "ds":
                    band_logits = ds_forward_bands(img_clean_32, models_bundle["ds_resnet18"], device)
                    _sync()
                    t_fwd = (time.perf_counter() - t0) * 1000.0
                    tc0 = time.perf_counter()
                    probs = _softmax(band_logits, axis=-1)
                    votes = (probs >= 0.2).astype(np.int32).sum(axis=0)
                    _ = int(np.argsort(-votes, kind="stable")[0])
                    t_cpu = (time.perf_counter() - tc0) * 1000.0
                else:  # mask_ds
                    band_logits = ds_forward_bands(img_clean_32, models_bundle["ds_resnet18"], device)
                    _sync()
                    t_fwd = (time.perf_counter() - t0) * 1000.0
                    tc0 = time.perf_counter()
                    cnf = _softmax(band_logits, axis=-1).reshape(32, 1, 10)
                    _ = robust_masking_with_trace(cnf, thres=0.0, window_shape=(8, 1), ds=True)
                    t_cpu = (time.perf_counter() - tc0) * 1000.0

                if step >= n_warmup:
                    fwd_times.append(t_fwd)
                    cpu_times.append(t_cpu)

            fwd_m = float(np.mean(fwd_times))
            cpu_m = float(np.mean(cpu_times))
            tot_m = fwd_m + cpu_m
            ref = PAPER_BENCHMARKS["e3"][key]
            repro_ms = ref["repro_ms"]
            orig_ms = ref["orig_ms"]
            if orig_ms is not None:
                diff_ms = repro_ms - orig_ms
                diff_pct = (diff_ms / orig_ms) * 100.0
                delta_str = f"{diff_ms:+.2f} ms ({diff_pct:+.1f}%)".replace(".", ",")
                orig_str = f"{orig_ms:.1f}".replace(".", ",")
            else:
                delta_str = "Bài gốc không đo trên CIFAR-10"
                orig_str = "—"

            rows.append(
                {
                    "Mô hình / Cơ chế": label,
                    f"Máy này ({device}) (ms)": round(tot_m, 2),
                    "Forward / CPU (ms)": f"{fwd_m:.1f} / {cpu_m:.2f}",
                    "Colab T4 Nhóm 6 (CIFAR-10, ms)": f"{repro_ms:.2f}".replace(".", ","),
                    "Bài gốc Table 13 (ImageNette, ms)": orig_str,
                    "Chênh lệch so với bài gốc": delta_str,
                }
            )
    return rows


def run_live_rf_ablation(
    models_bundle: dict,
    img_clean_192: np.ndarray,
    true_label: int,
    thres: float = 0.0,
) -> List[Dict[str, object]]:
    """So sánh trực tiếp BagNet-9 (w=5), BagNet-17 (w=6), BagNet-33 (w=8) kèm đối chiếu Bài báo gốc."""
    import torch

    device = models_bundle["device"]
    x_c, _, _ = _normalize_batch(img_clean_192, device)
    rows: List[Dict[str, object]] = []

    specs = [
        ("BagNet-9 (RF 9×9)", "bagnet9", 5),
        ("BagNet-17 (RF 17×17)", "bagnet17", 6),
        ("BagNet-33 (RF 33×33)", "bagnet33", 8),
    ]
    with torch.no_grad():
        for label, key, win_w in specs:
            ref = PAPER_BENCHMARKS["rf"][key]
            if key not in models_bundle:
                rows.append(
                    {
                        "Mô hình": label,
                        "Cửa sổ w": f"{win_w}×{win_w}",
                        "Ảnh đang chọn": f"Thiếu {key}_192_cifar.pth",
                        "Bài gốc (Clean / PRA)": _fmt_pair(ref["orig"]),
                        "Tái lập Nhóm 6 (Clean / PRA)": _fmt_pair(ref["repro"]),
                        "Chênh lệch so với bài gốc": _fmt_delta_pair(ref["orig"], ref["repro"]),
                    }
                )
                continue
            local_feat = models_bundle[key](x_c).squeeze(0).detach().cpu().numpy()
            tr = robust_masking_with_trace(local_feat, thres=thres, window_shape=(win_w, win_w), ds=False)
            cert = provable_masking_large_mask_fixed(
                local_feat, label=true_label, thres=thres, window_shape=(win_w, win_w), mask_shape=(win_w, win_w)
            )
            p_aft = int(tr["pred_after"])
            rows.append(
                {
                    "Mô hình": label,
                    "Cửa sổ w": f"{win_w}×{win_w}",
                    "Ảnh đang chọn": f"{CIFAR10_CLASSES[p_aft]} ({'ĐÚNG' if p_aft == true_label else 'SAI'}) | Case {cert}",
                    "Bài gốc (Clean / PRA)": _fmt_pair(ref["orig"]),
                    "Tái lập Nhóm 6 (Clean / PRA)": _fmt_pair(ref["repro"]),
                    "Chênh lệch so với bài gốc": _fmt_delta_pair(ref["orig"], ref["repro"]),
                }
            )
    return rows
