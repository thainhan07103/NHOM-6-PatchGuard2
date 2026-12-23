"""
Giao diện Demo Tương tác PatchGuard (Streamlit) — Nhóm 6 (CTC003).

Chạy cục bộ:
    streamlit run demo/app.py
"""

from __future__ import annotations

import glob
import os
from typing import Optional

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from patchguard_engine import (
    CIFAR10_CLASSES,
    FEAT_H,
    FEAT_W,
    IMG_SIZE,
    PATCH_PRESETS,
    apply_patch_to_image,
    get_builtin_samples,
    list_custom_samples,
    provable_masking_large_mask_fixed,
    run_real_pytorch_inference,
    simulate_bagnet_and_resnet,
    try_load_pytorch_models,
)

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(DEMO_DIR, ".."))
SAMPLES_DIR = os.path.join(DEMO_DIR, "samples")
TABLES_DIR = os.path.join(REPO_ROOT, "report", "tables")
FIGURES_DIR = os.path.join(REPO_ROOT, "report", "figures")

st.set_page_config(
    page_title="PatchGuard Demo — Nhóm 6",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 1.5rem; }
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
        color: #f8fafc;
        padding: 1.1rem 1.4rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        border: 1px solid #334155;
    }
    .hero-title { font-size: 1.45rem; font-weight: 700; margin: 0 0 0.25rem 0; }
    .hero-sub { font-size: 0.92rem; color: #cbd5e1; margin: 0; }
    .cert-badge {
        padding: 0.55rem 0.85rem;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🛡️ PatchGuard: Phòng thủ Chứng minh Bền vững trước Miếng dán Đối kháng (USENIX Security '21)</div>
        <div class="hero-sub">
            <b>Nhóm 6 — CTC003:</b> Đặng Nguyễn Thái Nhân (M5125008) · Nguyễn Thị Minh Trí (M5125026) · Hồ Khải Minh (M5125017)
            &nbsp;|&nbsp; Bộ dữ liệu: <b>CIFAR-10 (192×192)</b> · Mô hình lõi: <b>BagNet-17 + Robust Masking</b>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


def _status_badge(label: str, is_ok: bool) -> str:
    if is_ok:
        return f"<span style='color:#15803d;font-weight:700;'>{label} [ĐÚNG]</span>"
    return f"<span style='color:#b91c1c;font-weight:700;'>{label} [SAI]</span>"


def _cert_text(code: int) -> tuple[str, str, str]:
    if code == 2:
        return (
            "Case 2: BỀN VỮNG CHỨNG MINH ĐƯỢC",
            "#dcfce7",
            "#166534",
        )
    if code == 1:
        return (
            "Case 1: CÓ THỂ BỊ TẤN CÔNG (Gãy chứng nhận)",
            "#fef9c3",
            "#854d0e",
        )
    return (
        "Case 0: DỰ ĐOÁN SẠCH ĐÃ SAI",
        "#fee2e2",
        "#991b1b",
    )


def _find_figure_by_prefix(prefix: str) -> Optional[str]:
    if not os.path.isdir(FIGURES_DIR):
        return None
    matches = sorted(glob.glob(os.path.join(FIGURES_DIR, f"{prefix}*.png")))
    return matches[0] if matches else None


tab_demo, tab_results, tab_theory = st.tabs(
    [
        "🛡️ Demo Tương tác Phòng thủ (Alg. 1 & 2)",
        "📊 Kết quả Thực nghiệm Nhóm 6 (40 lượt Colab T4)",
        "📖 Nguyên lý & Thuật toán PatchGuard",
    ]
)

# ==============================================================================
# TAB 1: DEMO TƯƠNG TÁC
# ==============================================================================
with tab_demo:
    with st.sidebar:
        st.header("⚙️ Bảng Điều khiển Demo")

        # 1. Chọn nguồn ảnh
        st.subheader("1. Ảnh đầu vào (192×192)")
        all_samples = get_builtin_samples() + list_custom_samples(SAMPLES_DIR)
        source_mode = st.radio(
            "Nguồn ảnh:",
            ["Ảnh mẫu có sẵn", "Tải ảnh lên (Upload)"],
            horizontal=True,
        )

        if source_mode == "Ảnh mẫu có sẵn":
            sample_names = [s["name"] for s in all_samples]
            chosen_idx = st.selectbox(
                "Chọn ảnh mẫu:",
                range(len(sample_names)),
                format_func=lambda idx: sample_names[idx],
            )
            chosen_sample = all_samples[chosen_idx]
            img_clean_rgb = chosen_sample["image"]
            default_label = int(chosen_sample["label"])
        else:
            uploaded = st.file_uploader(
                "Chọn file ảnh (.png, .jpg, .jpeg):",
                type=["png", "jpg", "jpeg", "bmp", "webp"],
            )
            if uploaded is not None:
                pil_up = Image.open(uploaded).convert("RGB").resize(
                    (IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC
                )
                img_clean_rgb = np.asarray(pil_up, dtype=np.uint8)
                default_label = 0
            else:
                st.info("Chưa tải ảnh lên — đang tạm dùng Mẫu #1 (ship).")
                img_clean_rgb = all_samples[0]["image"]
                default_label = int(all_samples[0]["label"])

        true_label = st.selectbox(
            "Nhãn thật (Ground Truth CIFAR-10):",
            range(len(CIFAR10_CLASSES)),
            index=default_label,
            format_func=lambda i: f"{i} — {CIFAR10_CLASSES[i]}",
        )

        st.divider()
        st.subheader("2. Cấu hình Miếng dán Đối kháng")

        patch_pct = st.select_slider(
            "Cỡ miếng dán (% diện tích ảnh):",
            options=[0.4, 2.4, 4.8, 9.8, 25.0],
            value=2.4,
            format_func=lambda p: f"{p}% ({PATCH_PRESETS[p][0]}×{PATCH_PRESETS[p][0]} px → w={PATCH_PRESETS[p][1]})",
        )
        patch_px, window_w = PATCH_PRESETS[patch_pct]
        max_pos = IMG_SIZE - patch_px

        col_pos1, col_pos2 = st.columns(2)
        with col_pos1:
            patch_row = st.slider("Vị trí Hàng (Y):", 0, max_pos, min(80, max_pos), step=4)
        with col_pos2:
            patch_col = st.slider("Vị trí Cột (X):", 0, max_pos, min(80, max_pos), step=4)

        pattern_map = {
            "Nhiễu PGD (Adversarial Noise)": "adversarial",
            "Bàn cờ tương phản (Checkerboard)": "checkerboard",
            "Sọc màu đối kháng (Target Stripes)": "target_stripes",
            "Đỏ đặc (Solid Red)": "solid_red",
        }
        patch_pattern_label = st.selectbox("Kiểu họa tiết miếng dán:", list(pattern_map.keys()))
        patch_pattern = pattern_map[patch_pattern_label]

        target_candidates = [i for i in range(len(CIFAR10_CLASSES)) if i != true_label]
        default_target = (true_label + 2) % len(CIFAR10_CLASSES)
        target_class = st.selectbox(
            "Lớp mục tiêu tấn công:",
            target_candidates,
            index=target_candidates.index(default_target),
            format_func=lambda i: f"{i} — {CIFAR10_CLASSES[i]}",
        )
        attack_strength = st.slider("Cường độ nhiễu đối kháng:", 0.2, 1.5, 1.0, step=0.1)

        st.divider()
        st.subheader("3. Cấu hình Phòng thủ (Alg. 1 & E2)")
        mask_w = st.slider(
            "Cỡ mặt nạ phòng thủ m×m (Lemma 2):",
            min_value=window_w,
            max_value=14,
            value=window_w,
            help="Mặc định m = w (vừa khít vùng ảnh hưởng patch). Tăng m > w để quan sát hiệu ứng Over-conservative Mask (Mở rộng E2).",
        )
        thres = st.slider("Ngưỡng phát hiện T (Threshold):", 0.0, 0.50, 0.0, step=0.05)

        with st.expander("🔌 Tùy chọn nâng cao: Chạy Checkpoint PyTorch thật"):
            use_real_torch = st.checkbox("Dùng mô hình PyTorch thật (nếu đã cài torch + có .pth)", value=False)
            pg_repo_dir = st.text_input("Thư mục PatchGuard gốc:", value=os.path.join(REPO_ROOT, "PatchGuard"))
            ckpt_dir = st.text_input("Thư mục checkpoints:", value=os.path.join(REPO_ROOT, "checkpoints"))

    # Tạo ảnh sau khi gắn miếng dán
    img_adv_rgb = apply_patch_to_image(
        img_clean_rgb,
        row=patch_row,
        col=patch_col,
        patch_px=patch_px,
        pattern=patch_pattern,
        seed=42,
    )

    # Chạy suy luận (PyTorch thật nếu bật & đủ điều kiện, ngược lại chạy Engine mô phỏng)
    result = None
    if use_real_torch:
        ok_torch, msg_torch, bundle = try_load_pytorch_models(pg_repo_dir, ckpt_dir)
        if ok_torch and bundle is not None:
            st.success(f"Đang chạy trực tiếp trên Checkpoint thật — {msg_torch}")
            result = run_real_pytorch_inference(
                bundle, img_clean_rgb, img_adv_rgb, true_label, window_w, mask_w, thres=thres
            )
        else:
            st.warning(f"{msg_torch} — Tự động chuyển về Engine Mô phỏng tương tác.")

    if result is None:
        result = simulate_bagnet_and_resnet(
            img_rgb=img_clean_rgb,
            true_label=true_label,
            patch_row=patch_row,
            patch_col=patch_col,
            patch_px=patch_px,
            window_w=window_w,
            mask_w=mask_w,
            thres=thres,
            attack_strength=attack_strength,
            target_class=target_class,
            seed=42,
        )

    # --- HÀNG 1: 4 METRIC CARDS ---
    m1, m2, m3, m4 = st.columns(4)
    rn_ok = result["pred_rn_adv"] == true_label
    bn_ok = result["pred_bn_adv"] == true_label
    pg_ok = result["pred_pg_adv"] == true_label

    with m1:
        st.markdown("**ResNet-50 (Không phòng thủ)**")
        st.markdown(
            f"<div style='font-size:1.35rem;'>{_status_badge(CIFAR10_CLASSES[result['pred_rn_adv']], rn_ok)}</div>",
            unsafe_allow_html=True,
        )
        st.caption(f"Ảnh sạch: {CIFAR10_CLASSES[result['pred_rn_clean']]}")

    with m2:
        st.markdown("**BagNet-17 (Không phòng thủ)**")
        st.markdown(
            f"<div style='font-size:1.35rem;'>{_status_badge(CIFAR10_CLASSES[result['pred_bn_adv']], bn_ok)}</div>",
            unsafe_allow_html=True,
        )
        st.caption(f"Ảnh sạch: {CIFAR10_CLASSES[result['pred_bn_clean']]}")

    with m3:
        st.markdown("**PatchGuard (Mask-BN)**")
        st.markdown(
            f"<div style='font-size:1.35rem;'>{_status_badge(CIFAR10_CLASSES[result['pred_pg_adv']], pg_ok)}</div>",
            unsafe_allow_html=True,
        )
        st.caption(f"Cửa sổ mặt nạ: {mask_w}×{mask_w} trên 22×22")

    with m4:
        cert_label, bg_col, txt_col = _cert_text(int(result["cert_lemma2"]))
        st.markdown("**Chứng nhận Bền vững (Alg. 2 / Lemma 2)**")
        st.markdown(
            f"<div class='cert-badge' style='background:{bg_col};color:{txt_col};'>{cert_label}</div>",
            unsafe_allow_html=True,
        )
        st.caption(f"Alg.2 chuẩn (w={window_w}): Case {result['cert_alg2']} | Mask m={mask_w}: Case {result['cert_lemma2']}")

    st.divider()

    # --- HÀNG 2: 4 KHUNG HÌNH TRỰC QUAN ---
    trace_adv = result["trace_adv"]
    atk_cls = int(result["attacked_cls"])
    atk_name = CIFAR10_CLASSES[atk_cls]
    wr, wc = trace_adv["best_coords"][atk_cls]

    hm_before = trace_adv["clipped"][:, :, atk_cls].copy()
    hm_after = hm_before.copy()
    if trace_adv["is_masked"][atk_cls]:
        hm_after[wr : min(FEAT_H, wr + mask_w), wc : min(FEAT_W, wc + mask_w)] = 0.0
    vmax = max(float(hm_before.max()), 1e-6)

    fig_vis, axes = plt.subplots(1, 4, figsize=(17, 4.1))

    axes[0].imshow(img_clean_rgb)
    axes[0].set_title(f"1. Ảnh sạch (192×192)\nNhãn thật: {CIFAR10_CLASSES[true_label]}", fontsize=10.5, fontweight="bold", color="#166534")
    axes[0].axis("off")

    axes[1].imshow(img_adv_rgb)
    axes[1].add_patch(
        patches.Rectangle((patch_col, patch_row), patch_px, patch_px, lw=2.3, ec="#ff1744", fc="none", ls="--")
    )
    rn_t = "[ĐÚNG]" if rn_ok else "[SAI]"
    bn_t = "[ĐÚNG]" if bn_ok else "[SAI]"
    axes[1].set_title(
        f"2. Gắn Patch {patch_px}×{patch_px} ({patch_pct}%)\nResNet: {CIFAR10_CLASSES[result['pred_rn_adv']]} {rn_t} | BagNet: {CIFAR10_CLASSES[result['pred_bn_adv']]} {bn_t}",
        fontsize=10,
        fontweight="bold",
        color="#991b1b" if not (rn_ok and bn_ok) else "#166534",
    )
    axes[1].axis("off")

    im_b = axes[2].imshow(hm_before, cmap="inferno", vmin=0.0, vmax=vmax)
    axes[2].add_patch(
        patches.Rectangle((wc - 0.5, wr - 0.5), mask_w, mask_w, lw=2.3, ec="#00e5ff", fc="none")
    )
    axes[2].set_title(
        f"3. Local Logits ({FEAT_H}×{FEAT_W}) — '{atk_name}'\nDETECT cửa sổ {mask_w}×{mask_w} tại ({wr}, {wc})",
        fontsize=10,
        fontweight="bold",
    )
    axes[2].set_xlabel("Cột feature map")
    axes[2].set_ylabel("Hàng feature map")
    fig_vis.colorbar(im_b, ax=axes[2], fraction=0.046, pad=0.04)

    im_a = axes[3].imshow(hm_after, cmap="inferno", vmin=0.0, vmax=vmax)
    axes[3].add_patch(
        patches.Rectangle((wc - 0.5, wr - 0.5), mask_w, mask_w, lw=2.0, ec="#76ff03", fc="none", ls="--")
    )
    pg_t = "[ĐÚNG]" if pg_ok else "[SAI]"
    axes[3].set_title(
        f"4. Sau ROBUSTMASKING\nXóa đỉnh nhiễu (-{trace_adv['max_win_vals'][atk_cls]:.1f})\nDự đoán: {CIFAR10_CLASSES[result['pred_pg_adv']].upper()} {pg_t}",
        fontsize=10,
        fontweight="bold",
        color="#166534" if pg_ok else "#991b1b",
    )
    axes[3].set_xlabel("Cột feature map")
    axes[3].set_yticks([])
    fig_vis.colorbar(im_a, ax=axes[3], fraction=0.046, pad=0.04)

    plt.tight_layout()
    st.pyplot(fig_vis)
    plt.close(fig_vis)

    # --- HÀNG 3: BIỂU ĐỒ BẰNG CHỨNG 10 LỚP & CHI TIẾT TRUY VẾT ---
    col_bar, col_info = st.columns([1.45, 1.0])
    with col_bar:
        fig_bar, ax_b = plt.subplots(figsize=(8.2, 3.8))
        y_pos = np.arange(len(CIFAR10_CLASSES))
        h_bar = 0.38
        ax_b.barh(y_pos + h_bar / 2, trace_adv["raw_global"], height=h_bar, color="#ef5350", alpha=0.88, label="Trước Masking (BagNet thường)")
        ax_b.barh(y_pos - h_bar / 2, trace_adv["masked_global"], height=h_bar, color="#2e7d32", alpha=0.92, label="Sau ROBUSTMASKING (PatchGuard)")
        ax_b.set_yticks(y_pos)
        ax_b.set_yticklabels(
            [
                f"[ĐÚNG] {c}" if idx == true_label else (f"[MỤC TIÊU] {c}" if idx == atk_cls else c)
                for idx, c in enumerate(CIFAR10_CLASSES)
            ],
            fontsize=9.5,
        )
        ax_b.invert_yaxis()
        ax_b.set_xlabel("Tổng bằng chứng (Clipped Local Logits)")
        ax_b.set_title("So sánh Bằng chứng 10 lớp trước & sau Robust Masking", fontsize=11, fontweight="bold")
        ax_b.legend(loc="lower right", fontsize=8.5)
        ax_b.grid(axis="x", linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig_bar)
        plt.close(fig_bar)

    with col_info:
        st.subheader("🔎 Chi tiết Truy vết Thuật toán")
        raw_g = trace_adv["raw_global"]
        msk_g = trace_adv["masked_global"]
        true_after = float(msk_g[true_label])
        runner_after = float(max(msk_g[k] for k in range(len(CIFAR10_CLASSES)) if k != true_label))
        margin_after = true_after - runner_after

        df_trace = pd.DataFrame(
            [
                {"Thông số": "Nhãn thật", "Giá trị": f"{CIFAR10_CLASSES[true_label]} (id={true_label})"},
                {"Thông số": "Vùng feature map bị patch chạm", "Giá trị": f"hàng {result['feat_box'][0]}..{result['feat_box'][0]+result['feat_box'][2]-1}, cột {result['feat_box'][1]}..{result['feat_box'][1]+result['feat_box'][3]-1}" if result["feat_box"] else "Chế độ PyTorch thật"},
                {"Thông số": f"Cửa sổ DETECT trên '{atk_name}'", "Giá trị": f"tọa độ ({wr}, {wc}), cỡ {mask_w}×{mask_w}"},
                {"Thông số": f"Bằng chứng '{atk_name}' trước → sau", "Giá trị": f"{raw_g[atk_cls]:.1f} → {msk_g[atk_cls]:.1f}"},
                {"Thông số": f"Bằng chứng lớp đúng trước → sau", "Giá trị": f"{raw_g[true_label]:.1f} → {msk_g[true_label]:.1f}"},
                {"Thông số": "Biên độ lớp đúng còn lại sau Mask", "Giá trị": f"{margin_after:+.1f}"},
            ]
        )
        st.dataframe(df_trace, use_container_width=True, hide_index=True)

    # --- EXPANDER: DEMO MỞ RỘNG E1 & E2 NGAY TRÊN ẢNH ĐANG CHỌN ---
    with st.expander("🔬 Chạy nhanh Minh họa Mở rộng E1 (Stress Test cỡ Patch) & E2 (Mặt nạ quá thận trọng) trên ảnh này"):
        c_e1, c_e2 = st.columns(2)
        with c_e1:
            st.markdown("**E1: Điểm gãy chứng nhận Algorithm 2 khi tăng cỡ Patch**")
            e1_rows = []
            for p_pct, (p_px, w_sz) in PATCH_PRESETS.items():
                st_e1 = provable_masking_large_mask_fixed(
                    result["clean_local"], label=true_label, thres=thres, window_shape=(w_sz, w_sz), mask_shape=(w_sz, w_sz)
                )
                e1_rows.append(
                    {
                        "Cỡ Patch": f"{p_pct}% ({p_px}×{p_px} px)",
                        "Cửa sổ w": f"{w_sz}×{w_sz}",
                        "Trạng thái Alg. 2": "Case 2 (Bền vững)" if st_e1 == 2 else ("Case 1 (Gãy)" if st_e1 == 1 else "Case 0 (Sai sạch)"),
                    }
                )
            st.dataframe(pd.DataFrame(e1_rows), use_container_width=True, hide_index=True)

        with c_e2:
            st.markdown(f"**E2: Tăng cỡ mặt nạ phòng thủ m×m (giữ nguyên patch w={window_w})**")
            e2_rows = []
            for m_sz in [w for w in (4, 6, 8, 10, 12, 14) if w >= window_w]:
                st_e2 = provable_masking_large_mask_fixed(
                    result["clean_local"], label=true_label, thres=thres, window_shape=(window_w, window_w), mask_shape=(m_sz, m_sz)
                )
                e2_rows.append(
                    {
                        "Mặt nạ m×m": f"{m_sz}×{m_sz}",
                        "Trạng thái Lemma 2": "Case 2 (Bền vững)" if st_e2 == 2 else ("Case 1 (Gãy)" if st_e2 == 1 else "Case 0 (Sai sạch)"),
                    }
                )
            st.dataframe(pd.DataFrame(e2_rows), use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: KẾT QUẢ THỰC NGHIỆM NHÓM 6
# ==============================================================================
with tab_results:
    st.subheader("Tổng hợp 40 lượt Thực nghiệm Chính thức trên Google Colab (Tesla T4)")
    st.caption("Nguồn dữ liệu: `report/tables/*.csv` và `report/figures/*.png` trích xuất từ `notebooks/04_analyze_and_plot.ipynb`.")

    section = st.selectbox(
        "Chọn nhóm kết quả cần xem:",
        [
            "1. Tái lập Gốc (Table 4 & Table 5 — CIFAR-10)",
            "2. Mở rộng E1 — Stress Test theo cỡ Patch (0.4% → 25.0%)",
            "3. Mở rộng E2 — Mặt nạ quá thận trọng (Lemma 2)",
            "4. Mở rộng E3 — Độ trễ suy luận thực tế (ms/ảnh trên Tesla T4)",
        ],
    )

    cfg_map = {
        "1. Tái lập Gốc (Table 4 & Table 5 — CIFAR-10)": (
            "table1_original_vs_reproduced.csv",
            "fig1",
            "So sánh độ chính xác sạch & độ chính xác bền vững chứng minh được (PRA) giữa bài báo gốc và kết quả tái lập.",
        ),
        "2. Mở rộng E1 — Stress Test theo cỡ Patch (0.4% → 25.0%)": (
            "table2_e1_patch_stress_test.csv",
            "fig2",
            "Mask-BN suy giảm mạnh khi kích thước miếng dán vượt quá 4.8% (PRA: 63.81% -> 47.32% -> 26.75% -> 8.86% -> 0.18%).",
        ),
        "3. Mở rộng E2 — Mặt nạ quá thận trọng (Lemma 2)": (
            "table3_e2_overconservative_mask.csv",
            "fig3",
            "Đánh đổi giữa cỡ mặt nạ phòng thủ m×m trên feature map 22×22 và độ chính xác sạch / PRA (vá 2 lỗi NameError & 0/0 trong repo gốc).",
        ),
        "4. Mở rộng E3 — Độ trễ suy luận thực tế (ms/ảnh trên Tesla T4)": (
            "table4_e3_inference_latency.csv",
            "fig4",
            "Mask-BN-17 chỉ mất 11.26 ms/ảnh (nhanh gấp ~9.1× so với Mask-DS 102.10 ms/ảnh do Mask-DS phải chạy 32 dải cắt).",
        ),
    }

    csv_name, fig_prefix, desc = cfg_map[section]
    st.info(desc)

    csv_path = os.path.join(TABLES_DIR, csv_name)
    if os.path.isfile(csv_path):
        st.markdown(f"**Bảng số liệu:** `{csv_name}`")
        st.dataframe(pd.read_csv(csv_path), use_container_width=True, hide_index=True)
    else:
        st.warning(f"Không tìm thấy bảng `{csv_path}`.")

    fig_path = _find_figure_by_prefix(fig_prefix)
    if fig_path is not None and os.path.isfile(fig_path):
        st.markdown(f"**Biểu đồ 300 DPI:** `{os.path.basename(fig_path)}`")
        st.image(fig_path, use_container_width=True)
    else:
        st.warning(f"Không tìm thấy biểu đồ `{fig_prefix}*.png` trong `report/figures/`.")

# ==============================================================================
# TAB 3: NGUYÊN LÝ & THUẬT TOÁN
# ==============================================================================
with tab_theory:
    st.subheader("Tóm tắt Phương pháp & Phát hiện Kỹ thuật của Nhóm 6")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            #### 1. Giới hạn Vùng tiếp nhận (Small Receptive Field)
            - CNN thông thường (**ResNet-50**) có receptive field lớn bao phủ gần như toàn bộ ảnh → chỉ cần 1 miếng dán nhỏ `30×30` (2,4% diện tích) có thể làm nhiễu toàn bộ bản đồ đặc trưng.
            - **BagNet-17** trong PatchGuard giới hạn vùng tiếp nhận mỗi ô đặc trưng ở `17×17` pixel (`stride = 8`). Với ảnh CIFAR-10 nâng cỡ `192×192`, bản đồ local logits có kích thước **`22×22×10`**.
            - Một miếng dán `30×30` chỉ có thể ảnh hưởng tối đa **`6×6 = 36/484` ô** (~7,4% số ô đặc trưng).

            #### 2. Thuật toán 1 — `ROBUSTMASKING`
            1. **Clipping `[0, +∞)`**: Cắt bỏ giá trị âm để kẻ tấn công không thể triệt tiêu bằng chứng lớp đúng bằng số âm lớn.
            2. **DETECT**: Với mỗi lớp `c`, trượt cửa sổ `w×w` trên lưới `22×22` để tìm vùng có tổng bằng chứng lớn nhất.
            3. **MASK**: Nếu tỷ lệ đóng góp của cửa sổ đó vượt ngưỡng `T` (`max_win / raw_sum > T`), đặt toàn bộ vùng `w×w` đó về `0`.
            4. **Aggregate**: Cộng tổng bằng chứng còn lại và chọn lớp lớn nhất.
            """
        )

    with col_b:
        st.markdown(
            """
            #### 3. Thuật toán 2 & Lemma 2 — Chứng nhận Bền vững
            - Thuật toán 2 duyệt qua **mọi vị trí đặt patch có thể** trên bản đồ `22×22` để kiểm tra kịch bản xấu nhất:
              - **Case 0**: Ảnh sạch vốn bị đoán sai.
              - **Case 1**: Tồn tại ít nhất 1 vị trí đặt patch có thể đảo ngược nhãn dự đoán.
              - **Case 2 (Provably Robust)**: Không tồn tại vị trí nào phá vỡ được nhãn đúng.
            - **Phát hiện & Vá lỗi mã nguồn gốc (Mở rộng E2)**:
              Hàm `provable_masking_large_mask()` trong `utils/defense_utils.py` của tác giả chứa 2 lỗi `NameError` (`in_mask_pred`, `overlap_max`) và lỗi chia `0/0`. Nhóm 6 đã vá sạch lỗi này (`provable_masking_large_mask_fixed`) để chạy hoàn chỉnh thực nghiệm E2.

            #### 4. Thông tin Nhóm 6 & Mã nguồn
            - **Thành viên:** Đặng Nguyễn Thái Nhân (M5125008) · Nguyễn Thị Minh Trí (M5125026) · Hồ Khải Minh (M5125017)
            - **GitHub:** `https://github.com/thainhan07103/NHOM-6-PatchGuard2`
            """
        )
