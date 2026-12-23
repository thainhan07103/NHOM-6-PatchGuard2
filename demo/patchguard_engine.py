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

import math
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

# Tỷ lệ % diện tích ảnh -> (cỡ patch pixel trên 32x32, số dải w trên 32 bands cho Mask-DS)
DS_PATCH_PRESETS: Dict[float, Tuple[int, int]] = {
    0.4: (2, 5),
    2.4: (5, 8),
    4.8: (7, 10),
    9.8: (10, 13),
    25.0: (16, 19),
}

BAGNET_RF_MAP: Dict[str, int] = {
    "BagNet-9": 9,
    "BagNet-17": 17,
    "BagNet-33": 33,
}


def calc_bagnet_window(patch_px: int, rf_size: int = 17, stride: int = 8) -> int:
    """Tính kích thước cửa sổ w trên feature map BagNet: ceil((p + r - 1) / s)."""
    return int(math.ceil((int(patch_px) + int(rf_size) - 1) / float(stride)))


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

    bagnets: Dict[str, object] = {"BagNet-17": bagnet17}
    for bn_name, fn_builder, ckpt_fn in (
        ("BagNet-9", nets.bagnet.bagnet9, "bagnet9_192_cifar.pth"),
        ("BagNet-33", nets.bagnet.bagnet33, "bagnet33_192_cifar.pth"),
    ):
        p_opt = os.path.join(ckpt_dir, ckpt_fn)
        if os.path.isfile(p_opt):
            try:
                m_opt = fn_builder(pretrained=False, clip_range=None, aggregation="none")
                m_opt.fc = nn.Linear(m_opt.fc.in_features, len(CIFAR10_CLASSES))
                m_opt.load_state_dict(_load_state(p_opt))
                bagnets[bn_name] = m_opt.to(device).eval()
            except Exception:
                pass

    ds_resnet18 = None
    ds_ckpt = os.path.join(ckpt_dir, "ds_cifar.pth")
    if os.path.isfile(ds_ckpt):
        try:
            import nets.dsresnet_cifar as resnet_cifar

            m_ds = resnet_cifar.ResNet18()
            m_ds.load_state_dict(_load_state(ds_ckpt))
            ds_resnet18 = m_ds.to(device).eval()
        except Exception:
            ds_resnet18 = None

    loaded_extras = [k for k in ("BagNet-9", "BagNet-33") if k in bagnets]
    if ds_resnet18 is not None:
        loaded_extras.append("DS-4-ResNet-18")
    extra_msg = f" (+ {', '.join(loaded_extras)})" if loaded_extras else ""

    return True, f"Đã nạp BagNet-17 & ResNet-50{extra_msg} trên thiết bị: {device}", {
        "device": device,
        "bagnet17": bagnet17,
        "bagnets": bagnets,
        "resnet50": resnet50,
        "ds_resnet18": ds_resnet18,
    }


def generate_adversarial_patch_pgd_real(
    models_bundle: dict,
    img_clean_rgb: np.ndarray,
    true_label: int,
    patch_row: int,
    patch_col: int,
    patch_px: int,
    steps: int = 20,
    step_size: float = 0.05,
    targeted: bool = False,
    target_class: Optional[int] = None,
    seed: int = 42,
    progress_cb=None,
    bagnet_name: str = "BagNet-17",
) -> Tuple[np.ndarray, bool, float]:
    """
    Chạy tấn công PGD thật bằng PyTorch tối ưu trực tiếp pixel trong vùng miếng dán
    để đánh lừa đồng thời ResNet-50 và BagNet thường (không dùng mặt nạ).
    """
    import time
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    device = models_bundle["device"]
    bagnet_model = models_bundle.get("bagnets", {}).get(bagnet_name, models_bundle["bagnet17"])
    resnet50 = models_bundle["resnet50"]

    mean_t = torch.tensor(CIFAR10_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(CIFAR10_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    x_pix_clean = (
        torch.from_numpy(img_clean_rgb.astype(np.float32) / 255.0)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device)
    )

    r0 = max(0, min(int(patch_row), IMG_SIZE - patch_px))
    c0 = max(0, min(int(patch_col), IMG_SIZE - patch_px))
    patch_mask = torch.zeros((1, 1, IMG_SIZE, IMG_SIZE), dtype=torch.bool, device=device)
    patch_mask[:, :, r0 : r0 + patch_px, c0 : c0 + patch_px] = True

    y_true_t = torch.tensor([int(true_label)], dtype=torch.long, device=device)
    if target_class is None:
        target_class = (int(true_label) + 2) % len(CIFAR10_CLASSES)
    y_tgt_t = torch.tensor([int(target_class)], dtype=torch.long, device=device)

    rand_patch = torch.rand((1, 3, IMG_SIZE, IMG_SIZE), device=device)
    x_adv = torch.where(patch_mask, rand_patch, x_pix_clean).detach()

    best_x = x_adv.clone()
    best_score = -1e9
    fooled_both = False
    t0 = time.perf_counter()

    for step_idx in range(int(steps)):
        x_adv.requires_grad_(True)
        x_in = torch.where(patch_mask, x_adv, x_pix_clean)
        x_norm = (x_in - mean_t) / std_t

        logits_rn = resnet50(x_norm)
        logits_bn = bagnet_model(x_norm).mean(dim=(1, 2))
        pred_rn = int(logits_rn.argmax(dim=1).item())
        pred_bn = int(logits_bn.argmax(dim=1).item())

        if targeted:
            # Tấn công có mục tiêu: giảm CrossEntropy về target_class (nên tối đa hóa -loss)
            loss_rn = -F.cross_entropy(logits_rn, y_tgt_t)
            loss_bn = -F.cross_entropy(logits_bn, y_tgt_t)
            w_rn = 2.0 if pred_rn != target_class else 0.4
            w_bn = 2.0 if pred_bn != target_class else 0.4
            both_ok = (pred_rn == target_class) and (pred_bn == target_class)
        else:
            # Tấn công không mục tiêu: tăng CrossEntropy với nhãn thật
            loss_rn = F.cross_entropy(logits_rn, y_true_t)
            loss_bn = F.cross_entropy(logits_bn, y_true_t)
            w_rn = 2.0 if pred_rn == true_label else 0.4
            w_bn = 2.0 if pred_bn == true_label else 0.4
            both_ok = (pred_rn != true_label) and (pred_bn != true_label)

        total_loss = w_rn * loss_rn + w_bn * loss_bn
        score = (100.0 if both_ok else 0.0) + float(loss_rn.item() + loss_bn.item())
        if score > best_score:
            best_score = score
            best_x = x_in.detach().clone()
            fooled_both = both_ok

        grad = torch.autograd.grad(total_loss, x_adv)[0]
        with torch.no_grad():
            x_adv = x_adv + float(step_size) * grad.sign()
            x_adv = torch.where(patch_mask, x_adv.clamp(0.0, 1.0), x_pix_clean).detach()

        if progress_cb is not None:
            progress_cb(step_idx + 1, int(steps), pred_rn, pred_bn)

    elapsed = time.perf_counter() - t0
    adv_rgb = (
        best_x.squeeze(0).detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0
    ).round().astype(np.uint8)
    return adv_rgb, fooled_both, elapsed


def run_real_pytorch_inference(
    models_bundle: dict,
    img_clean_rgb: np.ndarray,
    img_adv_rgb: np.ndarray,
    true_label: int,
    window_w: int,
    mask_w: int,
    thres: float = 0.0,
    patch_row: int = 80,
    patch_col: int = 80,
    patch_px: int = 30,
    bagnet_name: str = "BagNet-17",
) -> Dict[str, object]:
    """Chạy suy luận thật trên BagNet & ResNet-50 PyTorch kèm xác suất Softmax và độ trễ."""
    import time
    import torch

    device = models_bundle["device"]
    bagnet_model = models_bundle.get("bagnets", {}).get(bagnet_name, models_bundle["bagnet17"])
    resnet50 = models_bundle["resnet50"]

    mean_t = torch.tensor(CIFAR10_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(CIFAR10_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    def _to_norm_tensor(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
        return (t - mean_t) / std_t

    with torch.no_grad():
        x_c = _to_norm_tensor(img_clean_rgb)
        x_a = _to_norm_tensor(img_adv_rgb)

        clean_local_t = bagnet_model(x_c)
        t0 = time.perf_counter()
        adv_local_t = bagnet_model(x_a)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        rn_c_probs = torch.softmax(resnet50(x_c), dim=1).squeeze(0).detach().cpu().numpy()
        rn_a_probs = torch.softmax(resnet50(x_a), dim=1).squeeze(0).detach().cpu().numpy()
        bn_c_probs = torch.softmax(clean_local_t.mean(dim=(1, 2)), dim=1).squeeze(0).detach().cpu().numpy()
        bn_a_probs = torch.softmax(adv_local_t.mean(dim=(1, 2)), dim=1).squeeze(0).detach().cpu().numpy()

        clean_local = clean_local_t.squeeze(0).detach().cpu().numpy()
        adv_local = adv_local_t.squeeze(0).detach().cpu().numpy()

    pred_rn_clean = int(np.argmax(rn_c_probs))
    pred_rn_adv = int(np.argmax(rn_a_probs))

    trace_clean = robust_masking_with_trace(clean_local, thres=thres, window_shape=(mask_w, mask_w))
    trace_adv = robust_masking_with_trace(adv_local, thres=thres, window_shape=(mask_w, mask_w))

    pred_bn_clean = int(trace_clean["pred_before"])
    pred_bn_adv = int(trace_adv["pred_before"])
    pred_pg_clean = int(trace_clean["pred_after"])
    pred_pg_adv = int(trace_adv["pred_after"])

    attacked_cls = (
        pred_bn_adv
        if pred_bn_adv != true_label
        else (
            pred_rn_adv
            if pred_rn_adv != true_label
            else int(np.argsort(trace_adv["raw_global"])[-2])
        )
    )

    cert_alg2 = provable_masking_large_mask_fixed(
        clean_local,
        label=true_label,
        thres=thres,
        window_shape=(window_w, window_w),
        mask_shape=(window_w, window_w),
    )
    cert_lemma2 = provable_masking_large_mask_fixed(
        clean_local,
        label=true_label,
        thres=thres,
        window_shape=(window_w, window_w),
        mask_shape=(mask_w, mask_w),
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
        "conf_rn_clean": float(rn_c_probs[pred_rn_clean] * 100.0),
        "conf_rn_adv": float(rn_a_probs[pred_rn_adv] * 100.0),
        "conf_bn_clean": float(bn_c_probs[pred_bn_clean] * 100.0),
        "conf_bn_adv": float(bn_a_probs[pred_bn_adv] * 100.0),
        "infer_ms": float(infer_ms),
        "attacked_cls": attacked_cls,
        "cert_alg2": cert_alg2,
        "cert_lemma2": cert_lemma2,
        "feat_box": pixel_patch_to_feature_box(patch_row, patch_col, patch_px, window_w),
    }


def run_mask_ds_single_image(
    ds_model,
    device,
    img_rgb_192: np.ndarray,
    band_size: int = 4,
    win_bands: int = 8,
    thres: float = 0.0,
) -> Tuple[np.ndarray, int]:
    """Chạy suy luận Mask-DS trên 1 ảnh CIFAR-10 (32 dải 6 kênh -> softmax -> Algorithm 1)."""
    import torch

    pil_32 = Image.fromarray(img_rgb_192).resize((32, 32), Image.Resampling.BICUBIC)
    arr_32 = np.asarray(pil_32, dtype=np.float32) / 255.0
    batch = torch.from_numpy(arr_32).unsqueeze(0).to(device)  # (1, 32, 32, 3)

    w_img = batch.shape[2]
    bands_6ch = []
    for pos in range(w_img):
        c1 = torch.zeros_like(batch)
        c2 = torch.zeros_like(batch)
        if pos + band_size > w_img:
            rem = pos + band_size - w_img
            c1[:, :, pos:] = batch[:, :, pos:]
            c2[:, :, pos:] = 1.0 - batch[:, :, pos:]
            c1[:, :, :rem] = batch[:, :, :rem]
            c2[:, :, :rem] = 1.0 - batch[:, :, :rem]
        else:
            c1[:, :, pos : pos + band_size] = batch[:, :, pos : pos + band_size]
            c2[:, :, pos : pos + band_size] = 1.0 - batch[:, :, pos : pos + band_size]
        bands_6ch.append(torch.cat((c1.permute(0, 3, 1, 2), c2.permute(0, 3, 1, 2)), dim=1))

    all_bands = torch.cat(bands_6ch, dim=0)  # (32, 6, 32, 32)
    with torch.no_grad():
        confs = torch.softmax(ds_model(all_bands), dim=1).detach().cpu().numpy()

    local_ds = confs.reshape(w_img, 1, len(CIFAR10_CLASSES))
    trace_ds = robust_masking_with_trace(local_ds, thres=thres, window_shape=(win_bands, 1))
    return local_ds, int(trace_ds["pred_after"])


def run_extension_suite_on_image(
    models_bundle: dict,
    img_clean_rgb: np.ndarray,
    true_label: int,
    thres: float = 0.0,
    n_bench_runs: int = 15,
) -> Dict[str, object]:
    """
    Chạy trọn bộ 4 thực nghiệm mở rộng trực tiếp trên ảnh đang chọn:
    - E1: Stress-test cỡ patch (0.4% -> 25.0%) cho Mask-BN-17 (và Mask-DS nếu có ds_cifar.pth)
    - E2: Over-conservative Mask (Lemma 2: m=6,8,10,12,14 với patch thật w=6)
    - E3: Đo nóng độ trễ suy luận 1 ảnh (ms/ảnh) trên thiết bị hiện tại
    - RF: So sánh đánh đổi Receptive Field (BagNet-9 / BagNet-17 / BagNet-33 nếu có)
    """
    import time
    import torch

    device = models_bundle["device"]
    bagnet17 = models_bundle["bagnet17"]
    resnet50 = models_bundle["resnet50"]
    ds_model = models_bundle.get("ds_resnet18")
    bagnets = models_bundle.get("bagnets", {"BagNet-17": bagnet17})

    mean_t = torch.tensor(CIFAR10_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(CIFAR10_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    x_192 = torch.from_numpy(img_clean_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    x_norm = (x_192 - mean_t) / std_t

    with torch.no_grad():
        clean_local_bn17 = bagnet17(x_norm).squeeze(0).detach().cpu().numpy()

    local_ds_32 = None
    if ds_model is not None:
        local_ds_32, _ = run_mask_ds_single_image(ds_model, device, img_clean_rgb, band_size=4, win_bands=8, thres=thres)

    # 1. E1: Patch Stress-test (0.4% -> 25.0%)
    e1_rows = []
    for p_pct, (p_px, w_bn) in PATCH_PRESETS.items():
        st_bn = provable_masking_large_mask_fixed(
            clean_local_bn17, label=true_label, thres=thres, window_shape=(w_bn, w_bn), mask_shape=(w_bn, w_bn)
        )
        p_ds, w_ds = DS_PATCH_PRESETS[p_pct]
        st_ds = None
        if local_ds_32 is not None:
            st_ds = provable_masking_large_mask_fixed(
                local_ds_32, label=true_label, thres=thres, window_shape=(w_ds, 1), mask_shape=(w_ds, 1)
            )
        e1_rows.append(
            {
                "patch_pct": p_pct,
                "patch_px": p_px,
                "w_bn": w_bn,
                "status_bn": st_bn,
                "p_ds": p_ds,
                "w_ds": w_ds,
                "status_ds": st_ds,
            }
        )

    # 2. E2: Over-conservative Mask (Lemma 2, w=6, m=6..14)
    e2_rows = []
    e2_coords = {}
    for m_sz in (6, 8, 10, 12, 14):
        st_m = provable_masking_large_mask_fixed(
            clean_local_bn17, label=true_label, thres=thres, window_shape=(6, 6), mask_shape=(m_sz, m_sz)
        )
        tr_m = robust_masking_with_trace(clean_local_bn17, thres=thres, window_shape=(m_sz, m_sz))
        ev_true = float(tr_m["masked_global"][true_label])
        ev_runner = float(max(tr_m["masked_global"][k] for k in range(len(CIFAR10_CLASSES)) if k != true_label))
        e2_coords[m_sz] = tr_m["best_coords"][true_label]
        e2_rows.append(
            {
                "mask_size": m_sz,
                "status": st_m,
                "margin": ev_true - ev_runner,
                "pred_clean": int(tr_m["pred_after"]),
            }
        )

    # 3. E3: Live single-image latency benchmark
    def _bench(fn, n_warm=3, n_run=n_bench_runs) -> float:
        with torch.no_grad():
            for _ in range(n_warm):
                fn()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n_run):
                fn()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            return (time.perf_counter() - t0) / float(n_run) * 1000.0

    latency = {
        "ResNet-50": _bench(lambda: resnet50(x_norm)),
        "BagNet-17": _bench(lambda: bagnet17(x_norm).mean(dim=(1, 2))),
        "Mask-BN-17": _bench(
            lambda: robust_masking_with_trace(bagnet17(x_norm).squeeze(0).detach().cpu().numpy(), thres=thres, window_shape=(6, 6))
        ),
    }
    if ds_model is not None:
        latency["Mask-DS"] = _bench(
            lambda: run_mask_ds_single_image(ds_model, device, img_clean_rgb, band_size=4, win_bands=8, thres=thres)
        )

    # 4. RF Trade-off across loaded BagNets (patch 2.4% = 30x30)
    rf_rows = []
    for bn_name in ("BagNet-9", "BagNet-17", "BagNet-33"):
        if bn_name not in bagnets:
            continue
        m_bn = bagnets[bn_name]
        rf_sz = BAGNET_RF_MAP[bn_name]
        w_rf = calc_bagnet_window(30, rf_size=rf_sz, stride=8)
        with torch.no_grad():
            loc_t = m_bn(x_norm)
            probs = torch.softmax(loc_t.mean(dim=(1, 2)), dim=1).squeeze(0).detach().cpu().numpy()
            loc_np = loc_t.squeeze(0).detach().cpu().numpy()
        pred_c = int(np.argmax(probs))
        st_rf = provable_masking_large_mask_fixed(
            loc_np, label=true_label, thres=thres, window_shape=(w_rf, w_rf), mask_shape=(w_rf, w_rf)
        )
        rf_rows.append(
            {
                "model": bn_name,
                "rf_size": f"{rf_sz}×{rf_sz}",
                "window_w": f"{w_rf}×{w_rf}",
                "clean_pred": CIFAR10_CLASSES[pred_c],
                "clean_conf": float(probs[pred_c] * 100.0),
                "status_24pct": st_rf,
            }
        )

    return {
        "device": str(device),
        "clean_local_bn17": clean_local_bn17,
        "e1_rows": e1_rows,
        "e2_rows": e2_rows,
        "e2_coords": e2_coords,
        "latency": latency,
        "rf_rows": rf_rows,
        "has_ds": ds_model is not None,
    }
