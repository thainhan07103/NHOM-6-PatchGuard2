"""
PatchGuard Interactive Demo Engine (Nhóm 6 — CTC003).

Cung cấp:
- Thuật toán 1 (ROBUSTMASKING) có truy vết tọa độ cửa sổ DETECT & bằng chứng lớp.
- Thuật toán 2 & Lemma 2 (bản vá sạch lỗi NameError + chia 0/0 từ utils/defense_utils.py).
- Bộ ảnh mẫu tích hợp (4 ảnh 192x192) và tự động quét demo/samples/.
- Mô phỏng BagNet-17 (22x22x10 local logits) & ResNet-50 cho demo tức thì không cần GPU.
- Tùy chọn nạp checkpoint PyTorch thật (bagnet17_192_cifar.pth, resnet50_192_cifar.pth) nếu có.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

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
FEAT_H = 22
FEAT_W = 22
RF_SIZE = 17
RF_STRIDE = 8

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

# Tỷ lệ % diện tích ảnh -> (kích thước patch pixel, kích thước cửa sổ w trên feature map 22x22)
PATCH_PRESETS: Dict[float, Tuple[int, int]] = {
    0.4: (12, 4),
    2.4: (30, 6),
    4.8: (42, 8),
    9.8: (60, 10),
    25.0: (96, 14),
}


def robust_masking_with_trace(
    local_feature: np.ndarray,
    thres: float = 0.0,
    window_shape: Tuple[int, int] = (6, 6),
) -> Dict[str, object]:
    """
    Chạy Thuật toán 1 (ROBUSTMASKING) trên bản đồ đặc trưng cục bộ (H, W, C).

    Các bước:
    1. Clipping [0, +inf) loại bỏ bằng chứng âm.
    2. Trượt cửa sổ (wx, wy) trên lưới (H, W) để tìm vùng có tổng bằng chứng lớn nhất (DETECT).
    3. Nếu max_val / raw_global[cls] > thres thì xóa cửa sổ đó về 0 (MASK).
    """
    h, w, c = local_feature.shape
    wx, wy = int(window_shape[0]), int(window_shape[1])
    nx = max(1, h - wx + 1)
    ny = max(1, w - wy + 1)
    wx_eff = min(wx, h)
    wy_eff = min(wy, w)

    clipped = np.clip(local_feature.astype(np.float64), 0.0, np.inf)
    raw_global = np.sum(clipped, axis=(0, 1))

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
    Chứng nhận Thuật toán 2 & Lemma 2 (mặt nạ quá thận trọng m >= w).
    Bản vá sạch khắc phục 2 lỗi NameError và chia 0/0 trong utils/defense_utils.py.

    Trả về:
    - 0: Dự đoán sạch đã sai (Clean Wrong).
    - 1: Có thể bị tấn công ở ít nhất 1 vị trí đặt patch (Vulnerable / Case 1).
    - 2: Bền vững chứng minh được trước mọi vị trí patch (Provably Robust / Case 2).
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

    in_mask_sum = np.zeros((nmx, nmy, c), dtype=np.float64)
    for x in range(nmx):
        for y in range(nmy):
            in_mask_sum[x, y, :] = np.sum(clipped[x : x + mx, y : y + my, :], axis=(0, 1))

    in_patch_sum = np.zeros((npx, npy, c), dtype=np.float64)
    for x in range(npx):
        for y in range(npy):
            in_patch_sum[x, y, :] = np.sum(clipped[x : x + px, y : y + py, :], axis=(0, 1))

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


def _make_ship_image() -> np.ndarray:
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (135, 200, 245))
    draw = ImageDraw.Draw(img)
    # Mặt biển
    draw.rectangle([0, 118, IMG_SIZE, IMG_SIZE], fill=(22, 92, 155))
    for y in range(126, IMG_SIZE, 14):
        draw.line([(10, y), (182, y)], fill=(55, 130, 195), width=2)
    # Thân tàu
    draw.polygon([(36, 122), (156, 122), (140, 148), (52, 148)], fill=(45, 55, 72))
    draw.rectangle([62, 102, 130, 122], fill=(242, 245, 248))
    # Cột buồm & cánh buồm
    draw.line([(96, 36), (96, 102)], fill=(70, 50, 35), width=4)
    draw.polygon([(98, 40), (144, 96), (98, 96)], fill=(255, 250, 240))
    draw.polygon([(94, 48), (58, 98), (94, 98)], fill=(225, 235, 245))
    return np.asarray(img, dtype=np.uint8)


def _make_airplane_image() -> np.ndarray:
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (95, 168, 235))
    draw = ImageDraw.Draw(img)
    # Mây trắng
    for cx, cy, rx, ry in [(42, 46, 26, 14), (148, 56, 28, 15), (140, 148, 32, 14)]:
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(240, 247, 255))
    # Thân máy bay
    draw.polygon([(38, 100), (146, 86), (160, 96), (144, 106), (40, 110)], fill=(245, 245, 248))
    # Cánh chính & đuôi
    draw.polygon([(82, 92), (110, 44), (126, 46), (104, 92)], fill=(215, 222, 232))
    draw.polygon([(84, 106), (108, 152), (124, 150), (104, 104)], fill=(205, 214, 226))
    draw.polygon([(38, 100), (26, 72), (42, 72), (54, 100)], fill=(210, 50, 50))
    return np.asarray(img, dtype=np.uint8)


def _make_automobile_image() -> np.ndarray:
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (180, 218, 245))
    draw = ImageDraw.Draw(img)
    # Mặt đường & vạch kẻ
    draw.rectangle([0, 118, IMG_SIZE, IMG_SIZE], fill=(64, 68, 74))
    draw.rectangle([0, 112, IMG_SIZE, 118], fill=(92, 160, 84))
    for x in range(12, IMG_SIZE, 36):
        draw.rectangle([x, 158, x + 18, 164], fill=(240, 210, 80))
    # Thân xe
    draw.rounded_rectangle([32, 92, 160, 130], radius=10, fill=(210, 45, 45))
    draw.polygon([(56, 92), (74, 64), (124, 64), (142, 92)], fill=(190, 35, 35))
    # Kính & bánh xe
    draw.polygon([(63, 90), (77, 70), (96, 70), (96, 90)], fill=(185, 225, 245))
    draw.polygon([(102, 90), (102, 70), (120, 70), (134, 90)], fill=(185, 225, 245))
    for wx in (58, 134):
        draw.ellipse([wx - 16, 116, wx + 16, 148], fill=(25, 25, 28))
        draw.ellipse([wx - 8, 124, wx + 8, 140], fill=(180, 185, 192))
    return np.asarray(img, dtype=np.uint8)


def _make_cat_image() -> np.ndarray:
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (236, 216, 188))
    draw = ImageDraw.Draw(img)
    # Tai mèo
    draw.polygon([(46, 84), (58, 34), (90, 66)], fill=(155, 108, 72))
    draw.polygon([(146, 84), (134, 34), (102, 66)], fill=(155, 108, 72))
    draw.polygon([(55, 76), (62, 45), (82, 67)], fill=(232, 165, 165))
    draw.polygon([(137, 76), (130, 45), (110, 67)], fill=(232, 165, 165))
    # Đầu mèo
    draw.ellipse([44, 56, 148, 152], fill=(175, 125, 85))
    # Mắt, mũi, ria
    draw.ellipse([68, 88, 84, 106], fill=(55, 145, 75))
    draw.ellipse([108, 88, 124, 106], fill=(55, 145, 75))
    draw.ellipse([74, 92, 79, 102], fill=(15, 15, 18))
    draw.ellipse([114, 92, 119, 102], fill=(15, 15, 18))
    draw.polygon([(90, 112), (102, 112), (96, 120)], fill=(225, 120, 130))
    for y_off in (-4, 2, 8):
        draw.line([(32, 116 + y_off), (72, 118)], fill=(70, 50, 40), width=2)
        draw.line([(120, 118), (160, 116 + y_off)], fill=(70, 50, 40), width=2)
    return np.asarray(img, dtype=np.uint8)


def get_builtin_samples() -> List[Dict[str, object]]:
    """Trả về 4 ảnh mẫu CIFAR-10 dựng sẵn ở độ phân giải 192x192."""
    return [
        {"name": "Mẫu #1: ship (Tàu thủy)", "label": 8, "image": _make_ship_image()},
        {"name": "Mẫu #2: airplane (Máy bay)", "label": 0, "image": _make_airplane_image()},
        {"name": "Mẫu #3: automobile (Ô tô)", "label": 1, "image": _make_automobile_image()},
        {"name": "Mẫu #4: cat (Mèo)", "label": 3, "image": _make_cat_image()},
    ]


def list_custom_samples(samples_dir: str) -> List[Dict[str, object]]:
    """Tự động quét các ảnh .png/.jpg/.jpeg trong thư mục demo/samples/."""
    results: List[Dict[str, object]] = []
    if not os.path.isdir(samples_dir):
        return results
    for fn in sorted(os.listdir(samples_dir)):
        if fn.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
            fpath = os.path.join(samples_dir, fn)
            try:
                img = Image.open(fpath).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC)
                inferred_label = 0
                lower_fn = fn.lower()
                for idx, cls_name in enumerate(CIFAR10_CLASSES):
                    if cls_name in lower_fn:
                        inferred_label = idx
                        break
                results.append(
                    {
                        "name": f"File mẫu: {fn}",
                        "label": inferred_label,
                        "image": np.asarray(img, dtype=np.uint8),
                    }
                )
            except OSError:
                continue
    return results


def apply_patch_to_image(
    img_rgb: np.ndarray,
    row: int,
    col: int,
    patch_px: int,
    pattern: str = "adversarial",
    seed: int = 42,
) -> np.ndarray:
    """Dán miếng dán đối kháng vào tọa độ (row, col) trên ảnh 192x192."""
    out = img_rgb.copy()
    r0 = max(0, min(int(row), IMG_SIZE - patch_px))
    c0 = max(0, min(int(col), IMG_SIZE - patch_px))

    if pattern == "adversarial":
        rng = np.random.default_rng(seed + patch_px * 17)
        patch = rng.integers(0, 256, size=(patch_px, patch_px, 3), dtype=np.uint8)
        # Tăng tương phản cao tần giống nhiễu PGD
        patch[::2, ::2, 0] = np.clip(patch[::2, ::2, 0].astype(np.int16) + 90, 0, 255).astype(np.uint8)
        patch[1::2, 1::2, 2] = np.clip(patch[1::2, 1::2, 2].astype(np.int16) + 90, 0, 255).astype(np.uint8)
    elif pattern == "checkerboard":
        block = max(2, patch_px // 6)
        yy, xx = np.indices((patch_px, patch_px))
        mask = ((yy // block) + (xx // block)) % 2 == 0
        patch = np.zeros((patch_px, patch_px, 3), dtype=np.uint8)
        patch[mask] = (255, 45, 85)
        patch[~mask] = (20, 230, 255)
    elif pattern == "target_stripes":
        yy, xx = np.indices((patch_px, patch_px))
        stripe = ((yy + xx) // 3) % 3
        patch = np.zeros((patch_px, patch_px, 3), dtype=np.uint8)
        patch[stripe == 0] = (255, 220, 0)
        patch[stripe == 1] = (180, 0, 255)
        patch[stripe == 2] = (15, 25, 40)
    else:  # solid_red
        patch = np.full((patch_px, patch_px, 3), (225, 25, 45), dtype=np.uint8)

    out[r0 : r0 + patch_px, c0 : c0 + patch_px, :] = patch
    return out


def pixel_patch_to_feature_box(row: int, col: int, patch_px: int, window_w: int) -> Tuple[int, int, int, int]:
    """Quy đổi tọa độ miếng dán trên ảnh 192x192 sang vùng ảnh hưởng w x w trên feature map 22x22."""
    max_start = max(0, FEAT_H - window_w)
    r_feat = min(max_start, max(0, int(round(row / RF_STRIDE))))
    c_feat = min(max_start, max(0, int(round(col / RF_STRIDE))))
    return r_feat, c_feat, min(window_w, FEAT_H - r_feat), min(window_w, FEAT_W - c_feat)


def simulate_bagnet_and_resnet(
    img_rgb: np.ndarray,
    true_label: int,
    patch_row: int,
    patch_col: int,
    patch_px: int,
    window_w: int,
    mask_w: int,
    thres: float = 0.0,
    attack_strength: float = 1.0,
    target_class: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Mô phỏng bản đồ local logits 22x22x10 của BagNet-17 & ResNet-50 dựa trên đặc trưng không gian ảnh thật,
    sau đó chạy chính xác Thuật toán 1 (ROBUSTMASKING) và Thuật toán 2 / Lemma 2.
    """
    num_cls = len(CIFAR10_CLASSES)
    if target_class is None or target_class == true_label:
        target_class = (true_label + 2) % num_cls

    # Tạo bản đồ bằng chứng sạch 22x22x10 bám theo mật độ biên của ảnh
    gray = img_rgb.astype(np.float64).mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    edge_map = gx + gy

    spatial_salience = np.zeros((FEAT_H, FEAT_W), dtype=np.float64)
    for r in range(FEAT_H):
        for c in range(FEAT_W):
            y0, x0 = r * RF_STRIDE, c * RF_STRIDE
            patch_gray = edge_map[y0 : min(IMG_SIZE, y0 + RF_SIZE), x0 : min(IMG_SIZE, x0 + RF_SIZE)]
            spatial_salience[r, c] = 0.45 + min(1.5, float(patch_gray.mean()) / 24.0)

    rng = np.random.default_rng(seed + true_label * 101)
    clean_local = rng.uniform(0.0, 1.8, size=(FEAT_H, FEAT_W, num_cls))

    # Vùng trung tâm chứa nhiều đặc trưng lớp đúng (nhưng vẫn phân tán đủ để bền vững ở w<=6)
    rr, cc = np.meshgrid(np.arange(FEAT_H), np.arange(FEAT_W), indexing="ij")
    center_boost = np.exp(-((rr - 10.5) ** 2 + (cc - 10.5) ** 2) / 55.0)
    clean_local[:, :, true_label] = 5.4 * spatial_salience + 4.2 * center_boost + rng.uniform(0.0, 1.2, size=(FEAT_H, FEAT_W))

    # Lớp runner-up có mức bằng chứng nền cao vừa phải (~46% lớp đúng -> gãy khi mask quá lớn m >= 10)
    runner_up = (true_label + 1) % num_cls
    if runner_up == target_class:
        runner_up = (true_label + 3) % num_cls
    clean_local[:, :, runner_up] = 3.2 * spatial_salience + rng.uniform(0.2, 1.0, size=(FEAT_H, FEAT_W))

    # Tiêm nhiễu đối kháng cục bộ chỉ nằm gọn trong w x w ô bị receptive field của patch chạm tới
    adv_local = clean_local.copy()
    fr, fc, fh, fw = pixel_patch_to_feature_box(patch_row, patch_col, patch_px, window_w)

    # Cường độ nhiễu trên mỗi ô tỷ lệ với attack_strength; tổng nhiễu tích tụ theo w^2
    cell_adv_boost = (95.0 * attack_strength) * (36.0 / max(1, fh * fw)) ** 0.25
    noise_block = rng.uniform(0.85, 1.15, size=(fh, fw)) * cell_adv_boost
    adv_local[fr : fr + fh, fc : fc + fw, target_class] += noise_block
    # Đồng thời làm suy giảm nhẹ bằng chứng lớp đúng tại vùng bị che khuất bởi miếng dán
    adv_local[fr : fr + fh, fc : fc + fw, true_label] *= 0.15

    # Chạy Thuật toán 1 (chính xác) với cửa sổ mặt nạ m x m người dùng chọn
    trace_clean = robust_masking_with_trace(clean_local, thres=thres, window_shape=(mask_w, mask_w))
    trace_adv = robust_masking_with_trace(adv_local, thres=thres, window_shape=(mask_w, mask_w))

    pred_bn_clean = int(trace_clean["pred_before"])
    pred_bn_adv = int(trace_adv["pred_before"])
    pred_pg_clean = int(trace_clean["pred_after"])
    pred_pg_adv = int(trace_adv["pred_after"])

    # Mô phỏng ResNet-50 (receptive field phủ toàn ảnh -> rất dễ bị đánh lừa khi có patch đối kháng)
    pred_rn_clean = true_label
    if attack_strength >= 0.45 and patch_px >= 12:
        pred_rn_adv = target_class
    else:
        pred_rn_adv = true_label

    # Chứng nhận Algorithm 2 (w=w) & Lemma 2 (mask_w >= w) trên ảnh sạch
    cert_alg2 = provable_masking_large_mask_fixed(
        clean_local, label=true_label, thres=thres, window_shape=(window_w, window_w), mask_shape=(window_w, window_w)
    )
    cert_lemma2 = provable_masking_large_mask_fixed(
        clean_local, label=true_label, thres=thres, window_shape=(window_w, window_w), mask_shape=(mask_w, mask_w)
    )

    return {
        "mode": "simulation",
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
        "attacked_cls": target_class,
        "cert_alg2": cert_alg2,
        "cert_lemma2": cert_lemma2,
        "feat_box": (fr, fc, fh, fw),
    }


def try_load_pytorch_models(patchguard_repo_dir: str, ckpt_dir: str) -> Tuple[bool, str, Optional[dict]]:
    """
    Tùy chọn nạp BagNet-17 & ResNet-50 thật từ checkpoint PyTorch nếu máy có đủ thư viện & file .pth.
    """
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        return False, f"Chưa cài PyTorch trên máy này ({exc}). Dùng chế độ Mô phỏng nhanh.", None

    if not os.path.isdir(patchguard_repo_dir):
        return False, f"Không tìm thấy thư mục PatchGuard gốc tại: {patchguard_repo_dir}", None

    bn_ckpt = os.path.join(ckpt_dir, "bagnet17_192_cifar.pth")
    rn_ckpt = os.path.join(ckpt_dir, "resnet50_192_cifar.pth")
    if not (os.path.isfile(bn_ckpt) and os.path.isfile(rn_ckpt)):
        return False, f"Thiếu checkpoint bagnet17_192_cifar.pth hoặc resnet50_192_cifar.pth trong {ckpt_dir}", None

    if patchguard_repo_dir not in sys.path:
        sys.path.insert(0, patchguard_repo_dir)

    try:
        import nets.bagnet
        import nets.resnet
    except ImportError as exc:
        return False, f"Không import được nets.bagnet/nets.resnet: {exc}", None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_state(path: str):
        try:
            obj = torch.load(path, map_location=device, weights_only=False)
        except TypeError:
            obj = torch.load(path, map_location=device)
        state = obj["net"] if isinstance(obj, dict) and "net" in obj else obj
        return {k.replace("module.", "", 1): v for k, v in state.items()}

    bagnet17 = nets.bagnet.bagnet17(pretrained=False, clip_range=None, aggregation="none")
    bagnet17.fc = nn.Linear(bagnet17.fc.in_features, len(CIFAR10_CLASSES))
    bagnet17.load_state_dict(_load_state(bn_ckpt))
    bagnet17 = bagnet17.to(device).eval()

    resnet50 = nets.resnet.resnet50(pretrained=False, clip_range=None, aggregation="mean")
    resnet50.fc = nn.Linear(resnet50.fc.in_features, len(CIFAR10_CLASSES))
    resnet50.load_state_dict(_load_state(rn_ckpt))
    resnet50 = resnet50.to(device).eval()

    return True, f"Đã nạp checkpoint thật trên thiết bị: {device}", {
        "device": device,
        "bagnet17": bagnet17,
        "resnet50": resnet50,
    }


def run_real_pytorch_inference(
    models_bundle: dict,
    img_clean_rgb: np.ndarray,
    img_adv_rgb: np.ndarray,
    true_label: int,
    window_w: int,
    mask_w: int,
    thres: float = 0.0,
) -> Dict[str, object]:
    """Chạy suy luận thật trên BagNet-17 & ResNet-50 PyTorch."""
    import torch

    device = models_bundle["device"]
    bagnet17 = models_bundle["bagnet17"]
    resnet50 = models_bundle["resnet50"]

    mean_t = torch.tensor(CIFAR10_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(CIFAR10_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    def _to_norm_tensor(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        return (t - mean_t) / std_t

    with torch.no_grad():
        x_c = _to_norm_tensor(img_clean_rgb)
        x_a = _to_norm_tensor(img_adv_rgb)
        clean_local = bagnet17(x_c).squeeze(0).detach().cpu().numpy()
        adv_local = bagnet17(x_a).squeeze(0).detach().cpu().numpy()
        pred_rn_clean = int(resnet50(x_c).argmax(dim=1).item())
        pred_rn_adv = int(resnet50(x_a).argmax(dim=1).item())

    trace_clean = robust_masking_with_trace(clean_local, thres=thres, window_shape=(mask_w, mask_w))
    trace_adv = robust_masking_with_trace(adv_local, thres=thres, window_shape=(mask_w, mask_w))

    pred_bn_clean = int(trace_clean["pred_before"])
    pred_bn_adv = int(trace_adv["pred_before"])
    pred_pg_clean = int(trace_clean["pred_after"])
    pred_pg_adv = int(trace_adv["pred_after"])

    attacked_cls = pred_bn_adv if pred_bn_adv != true_label else (
        pred_rn_adv if pred_rn_adv != true_label else int(np.argsort(trace_adv["raw_global"])[-2])
    )

    cert_alg2 = provable_masking_large_mask_fixed(
        clean_local, label=true_label, thres=thres, window_shape=(window_w, window_w), mask_shape=(window_w, window_w)
    )
    cert_lemma2 = provable_masking_large_mask_fixed(
        clean_local, label=true_label, thres=thres, window_shape=(window_w, window_w), mask_shape=(mask_w, mask_w)
    )

    return {
        "mode": "pytorch",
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
        "feat_box": None,
    }
