"""Giao diện Demo Tương tác PatchGuard (Streamlit) — Nhóm 6 (CTC003).

Chạy cục bộ:
    python demo/setup_models.py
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
    DEFAULT_CKPT_DIR,
    DEFAULT_PATCHGUARD_DIR,
    DEFAULT_SAMPLES_DIR,
    DS_IMG_SIZE,
    FEAT_H,
    FEAT_W,
    IMG_SIZE,
    PATCH_PRESETS,
    REL_CKPT_DIR,
    REL_PATCHGUARD_DIR,
    apply_static_patch,
    ensure_patchguard_source,
    export_real_cifar10_samples,
    generate_pgd_patch,
    get_tab1_paper_comparison,
    load_pytorch_models,
    load_sample_images,
    resolve_demo_path,
    run_live_e1_stress_test,
    run_live_e2_overmask,
    run_live_e3_latency,
    run_live_rf_ablation,
    run_single_image_defense,
)

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(DEMO_DIR, ".."))
TABLES_DIR = os.path.join(REPO_ROOT, "report", "tables")
FIGURES_DIR = os.path.join(REPO_ROOT, "report", "figures")

st.set_page_config(
    page_title="PatchGuard Demo — Nhóm 6 (CTC003)",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 1.5rem; }
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
        color: #f8fafc;
        padding: 1.05rem 1.35rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        border: 1px solid #334155;
    }
    .hero-title { font-size: 1.4rem; font-weight: 700; margin: 0 0 0.25rem 0; }
    .hero-sub { font-size: 0.9rem; color: #cbd5e1; margin: 0; }
    .verdict-ok {
        background: #dcfce7; color: #166534; border: 1px solid #86efac;
        padding: 0.75rem 1rem; border-radius: 10px; font-weight: 700; font-size: 1.02rem;
    }
    .verdict-warn {
        background: #fef9c3; color: #854d0e; border: 1px solid #fde047;
        padding: 0.75rem 1rem; border-radius: 10px; font-weight: 700; font-size: 1.02rem;
    }
    .verdict-err {
        background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5;
        padding: 0.75rem 1rem; border-radius: 10px; font-weight: 700; font-size: 1.02rem;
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
            &nbsp;|&nbsp; <b>40 lượt Colab Tesla T4</b> (14 tái lập + 26 mở rộng E1–E3)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Đang kiểm tra mã nguồn PatchGuard & nạp checkpoint PyTorch...")
def cached_load_models(pg_dir: str, ckpt_dir: str):
    pg_abs = resolve_demo_path(pg_dir)
    ckpt_abs = resolve_demo_path(ckpt_dir)
    if not os.path.isdir(os.path.join(pg_abs, "nets")):
        ok_pg, msg_pg = ensure_patchguard_source(pg_abs)
        if not ok_pg:
            return False, msg_pg, None
    return load_pytorch_models(pg_abs, ckpt_abs)


def _status_badge(label: str, is_ok: bool) -> str:
    if is_ok:
        return f"<span style='color:#15803d;font-weight:700;'>{label} [ĐÚNG]</span>"
    return f"<span style='color:#b91c1c;font-weight:700;'>{label} [SAI]</span>"


def _cert_badge(code: int) -> tuple[str, str]:
    if code == 2:
        return "Case 2: BỀN VỮNG CHỨNG MINH ĐƯỢC", "verdict-ok"
    if code == 1:
        return "Case 1: CÓ THỂ BỊ TẤN CÔNG (Gãy chứng nhận)", "verdict-warn"
    return "Case 0: DỰ ĐOÁN SẠCH ĐÃ SAI", "verdict-err"


def _find_figure_by_prefix(prefix: str) -> Optional[str]:
    if not os.path.isdir(FIGURES_DIR):
        return None
    matches = sorted(glob.glob(os.path.join(FIGURES_DIR, f"{prefix}*.png")))
    return matches[0] if matches else None


# ==============================================================================
# SIDEBAR: NẠP MODEL & CHỌN ẢNH / THÔNG SỐ TẤN CÔNG
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Cấu hình Demo")

    pg_dir = st.text_input("Thư mục mã nguồn PatchGuard:", value=REL_PATCHGUARD_DIR)
    ckpt_dir = st.text_input("Thư mục checkpoints (.pth):", value=REL_CKPT_DIR)

    ok_models, msg_models, models_bundle = cached_load_models(pg_dir, ckpt_dir)
    is_cuda = models_bundle is not None and models_bundle["device"].type == "cuda"
    if ok_models:
        st.success(msg_models)
    else:
        st.error(msg_models)

    st.divider()
    st.subheader("1. Chọn Ảnh CIFAR-10 Thật")

    samples = load_sample_images(DEFAULT_SAMPLES_DIR)
    if not samples:
        with st.spinner("Đang tự động tải 10 ảnh CIFAR-10 test thật vào demo/samples/..."):
            ok_exp, msg_exp = export_real_cifar10_samples(DEFAULT_SAMPLES_DIR)
            if ok_exp:
                samples = load_sample_images(DEFAULT_SAMPLES_DIR)
            else:
                st.warning(msg_exp)

    if st.button("🔄 Tải lại mã PatchGuard & 10 ảnh CIFAR-10 thật"):
        with st.spinner("Đang đồng bộ mã PatchGuard & 10 ảnh CIFAR-10 thật..."):
            ok_pg, msg_pg = ensure_patchguard_source(pg_dir)
            ok_exp, msg_exp = export_real_cifar10_samples(DEFAULT_SAMPLES_DIR, force=True)
            st.cache_resource.clear()
            if ok_pg and ok_exp:
                st.success(f"{msg_pg} | {msg_exp}")
                st.rerun()
            else:
                st.error(f"{msg_pg} | {msg_exp}")

    source_mode = st.radio("Nguồn ảnh:", ["Ảnh CIFAR-10 có sẵn", "Tải ảnh lên (Upload)"], horizontal=True)
    img_clean_192: Optional[np.ndarray] = None
    img_clean_32: Optional[np.ndarray] = None
    default_label = 8

    if source_mode == "Ảnh CIFAR-10 có sẵn":
        if samples:
            chosen_idx = st.selectbox(
                "Chọn ảnh mẫu:",
                range(len(samples)),
                format_func=lambda i: samples[i]["name"],
            )
            chosen = samples[chosen_idx]
            img_clean_192 = chosen["image_192"]
            img_clean_32 = chosen["image_32"]
            default_label = int(chosen["label"])
    else:
        uploaded = st.file_uploader("Chọn ảnh (.png, .jpg):", type=["png", "jpg", "jpeg", "bmp", "webp"])
        if uploaded is not None:
            pil_raw = Image.open(uploaded).convert("RGB")
            img_clean_192 = np.asarray(pil_raw.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC), dtype=np.uint8)
            img_clean_32 = np.asarray(pil_raw.resize((DS_IMG_SIZE, DS_IMG_SIZE), Image.Resampling.BICUBIC), dtype=np.uint8)

    true_label = st.selectbox(
        "Nhãn thật (Ground Truth):",
        range(len(CIFAR10_CLASSES)),
        index=default_label,
        format_func=lambda i: f"{i} — {CIFAR10_CLASSES[i]}",
    )

    st.divider()
    st.subheader("2. Tấn công Miếng dán & Phòng thủ")

    patch_pct = st.select_slider(
        "Cỡ miếng dán (% diện tích ảnh):",
        options=[0.4, 2.4, 4.8, 9.8, 25.0],
        value=2.4,
        format_func=lambda p: f"{p}% ({PATCH_PRESETS[p][0]}×{PATCH_PRESETS[p][0]} px → w={PATCH_PRESETS[p][1]})",
    )
    patch_px_192, window_w_bn, patch_px_32, window_w_ds = PATCH_PRESETS[patch_pct]
    max_pos = IMG_SIZE - patch_px_192

    c_p1, c_p2 = st.columns(2)
    with c_p1:
        patch_row = st.slider("Vị trí Y (Hàng):", 0, max_pos, min(80, max_pos), step=4)
    with c_p2:
        patch_col = st.slider("Vị trí X (Cột):", 0, max_pos, min(80, max_pos), step=4)

    attack_mode = st.selectbox(
        "Kiểu tấn công miếng dán:",
        [
            "PGD có mục tiêu (Gradient thật)",
            "PGD không mục tiêu (Gradient thật)",
            "Bàn cờ tương phản (Tĩnh)",
            "Nhiễu ngẫu nhiên (Tĩnh)",
            "Đỏ đặc (Tĩnh)",
        ],
    )
    pgd_steps = 8 if not is_cuda else 25
    target_class = (true_label + 2) % len(CIFAR10_CLASSES)
    if "PGD" in attack_mode:
        pgd_steps = st.slider(
            "Số bước lặp PGD:",
            min_value=5 if not is_cuda else 10,
            max_value=30 if not is_cuda else 60,
            value=8 if not is_cuda else 25,
            step=1 if not is_cuda else 5,
        )
        if "có mục tiêu" in attack_mode:
            target_candidates = [i for i in range(len(CIFAR10_CLASSES)) if i != true_label]
            target_class = st.selectbox(
                "Lớp mục tiêu tấn công:",
                target_candidates,
                index=target_candidates.index((true_label + 2) % len(CIFAR10_CLASSES)),
                format_func=lambda i: f"{i} — {CIFAR10_CLASSES[i]}",
            )

    mask_w = st.slider(
        "Kích thước khung che m×m:",
        min_value=window_w_bn,
        max_value=14,
        value=window_w_bn,
    )
    thres = st.slider("Ngưỡng phát hiện T (Threshold):", 0.0, 0.50, 0.0, step=0.05)
    run_ds_tab1 = st.checkbox(
        "Chạy kèm đối chiếu DS / Mask-DS ở Tab 1",
        value=is_cuda,
    )


# ==============================================================================
# 4 TABS CHÍNH
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🛡️ 1. Demo Bắt Miếng dán Trực tiếp",
        "🔬 2. Chạy Trực tiếp Các Thử nghiệm Mở rộng",
        "📊 3. Tổng hợp 40 Lượt Colab T4",
        "👥 4. Phân công Nhóm 6 & Nguyên lý",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: DEMO BẮT MIẾNG DÁN TRỰC TIẾP
# ------------------------------------------------------------------------------
with tab1:
    if img_clean_192 is None or img_clean_32 is None:
        st.info("Vui lòng nhấn nút **Xuất 10 ảnh CIFAR-10 test thật** ở thanh bên trái hoặc tải lên 1 ảnh để bắt đầu.")
    elif not ok_models or models_bundle is None:
        st.error("Chưa nạp được checkpoint `bagnet17_192_cifar.pth`. Hãy kiểm tra lại thư mục `demo/checkpoints/` hoặc chạy `python demo/setup_models.py`.")
    else:
        run_clicked = st.button("🚀 Chạy Tấn công & Bắt Miếng dán", type="primary")

        if run_clicked:
            with st.spinner("Đang chạy tấn công & suy luận PatchGuard..."):
                if attack_mode == "PGD có mục tiêu (Gradient thật)":
                    img_adv_192 = generate_pgd_patch(
                        img_clean_192,
                        true_label=true_label,
                        models_bundle=models_bundle,
                        row=patch_row,
                        col=patch_col,
                        patch_px=patch_px_192,
                        steps=pgd_steps,
                        targeted=True,
                        target_class=target_class,
                    )
                elif attack_mode == "PGD không mục tiêu (Gradient thật)":
                    img_adv_192 = generate_pgd_patch(
                        img_clean_192,
                        true_label=true_label,
                        models_bundle=models_bundle,
                        row=patch_row,
                        col=patch_col,
                        patch_px=patch_px_192,
                        steps=pgd_steps,
                        targeted=False,
                    )
                else:
                    pat_key = (
                        "checkerboard"
                        if "Bàn cờ" in attack_mode
                        else ("random_noise" if "Nhiễu" in attack_mode else "solid_red")
                    )
                    img_adv_192 = apply_static_patch(
                        img_clean_192, row=patch_row, col=patch_col, patch_px=patch_px_192, pattern=pat_key
                    )

                # Thu nhỏ ảnh đã dán patch về 32x32 để chạy song song Mask-DS (nếu có ds_cifar.pth)
                img_adv_32 = np.asarray(
                    Image.fromarray(img_adv_192).resize((DS_IMG_SIZE, DS_IMG_SIZE), Image.Resampling.BICUBIC),
                    dtype=np.uint8,
                )

                res = run_single_image_defense(
                    models_bundle=models_bundle,
                    img_clean_192=img_clean_192,
                    img_adv_192=img_adv_192,
                    img_clean_32=img_clean_32,
                    img_adv_32=img_adv_32,
                    true_label=true_label,
                    window_w_bn=window_w_bn,
                    mask_w_bn=mask_w,
                    window_w_ds=window_w_ds,
                    thres=thres,
                    run_ds=run_ds_tab1,
                )
                st.session_state["last_tab1_res"] = {
                    "img_clean_192": img_clean_192,
                    "img_adv_192": img_adv_192,
                    "res": res,
                    "true_label": true_label,
                    "patch_px_192": patch_px_192,
                    "patch_pct": patch_pct,
                    "patch_row": patch_row,
                    "patch_col": patch_col,
                    "window_w_bn": window_w_bn,
                    "mask_w": mask_w,
                    "window_w_ds": window_w_ds,
                }

        if "last_tab1_res" not in st.session_state:
            fig_prev, ax_p = plt.subplots(figsize=(3.8, 3.8))
            ax_p.imshow(img_clean_192)
            ax_p.add_patch(
                patches.Rectangle(
                    (patch_col, patch_row),
                    patch_px_192,
                    patch_px_192,
                    lw=2.2,
                    ec="#ff1744",
                    fc="none",
                    ls="--",
                )
            )
            ax_p.set_title(f"Ảnh xem trước ({patch_px_192}×{patch_px_192}, {patch_pct}%)", fontsize=10, fontweight="bold")
            ax_p.axis("off")
            plt.tight_layout()
            st.pyplot(fig_prev)
            plt.close(fig_prev)
        else:
            state = st.session_state["last_tab1_res"]
            res = state["res"]
            t_lbl = state["true_label"]
            pg_ok = res["pred_pg_adv"] == t_lbl
            bn_ok = res["pred_bn_adv"] == t_lbl
            rn_ok = (res["pred_rn_adv"] == t_lbl) if res["pred_rn_adv"] is not None else None

            # Banner kết luận bắt patch rõ ràng
            if pg_ok and not bn_ok:
                st.markdown(
                    f"<div class='verdict-ok'>✅ PATCHGUARD ĐÃ BẮT TRÚNG MIẾNG DÁN! BagNet-17 thường bị lừa sang <b>{CIFAR10_CLASSES[res['pred_bn_adv']]}</b>, nhưng Mask-BN giữ vững nhãn đúng <b>{CIFAR10_CLASSES[res['pred_pg_adv']]}</b>.</div>",
                    unsafe_allow_html=True,
                )
            elif pg_ok:
                st.markdown(
                    f"<div class='verdict-ok'>✅ PATCHGUARD DỰ ĐOÁN ĐÚNG NHÃN <b>{CIFAR10_CLASSES[res['pred_pg_adv']]}</b> (cửa sổ DETECT đã khoanh vùng đỉnh đặc trưng lớn nhất).</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<div class='verdict-err'>❌ PATCHGUARD DỰ ĐOÁN SAI ({CIFAR10_CLASSES[res['pred_pg_adv']]} ≠ {CIFAR10_CLASSES[t_lbl]}). Hãy thử giảm cỡ patch hoặc kiểm tra ảnh sạch.</div>",
                    unsafe_allow_html=True,
                )

            st.write("")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown("**ResNet-50 (Không phòng thủ)**")
                if res["pred_rn_adv"] is not None:
                    st.markdown(f"<div style='font-size:1.25rem;'>{_status_badge(CIFAR10_CLASSES[res['pred_rn_adv']], bool(rn_ok))}</div>", unsafe_allow_html=True)
                    st.caption(f"Ảnh sạch: {CIFAR10_CLASSES[res['pred_rn_clean']]}")
                else:
                    st.caption("Chưa nạp `resnet50_192_cifar.pth`")
            with c2:
                st.markdown("**BagNet-17 (Không phòng thủ)**")
                st.markdown(f"<div style='font-size:1.25rem;'>{_status_badge(CIFAR10_CLASSES[res['pred_bn_adv']], bn_ok)}</div>", unsafe_allow_html=True)
                st.caption(f"Ảnh sạch: {CIFAR10_CLASSES[res['pred_bn_clean']]}")
            with c3:
                st.markdown("**PatchGuard (Mask-BN)**")
                st.markdown(f"<div style='font-size:1.25rem;'>{_status_badge(CIFAR10_CLASSES[res['pred_pg_adv']], pg_ok)}</div>", unsafe_allow_html=True)
                st.caption(f"Mặt nạ: {state['mask_w']}×{state['mask_w']} trên 22×22")
            with c4:
                cert_txt, cert_cls = _cert_badge(int(res["cert_lemma2"]))
                st.markdown("**Chứng nhận Bền vững (Alg. 2)**")
                st.markdown(f"<div class='{cert_cls}' style='font-size:0.88rem;padding:0.45rem 0.7rem;'>{cert_txt}</div>", unsafe_allow_html=True)
                st.caption(f"Alg.2 (w={state['window_w_bn']}): Case {res['cert_alg2']} | Lemma 2 (m={state['mask_w']}): Case {res['cert_lemma2']}")

            # Nếu có Mask-DS thì hiển thị thêm 1 dòng đối chiếu DS vs Mask-DS
            if res["ds_result"] is not None:
                dsr = res["ds_result"]
                st.info(
                    f"**Đối chiếu nhánh De-randomized Smoothing (`ds_cifar.pth`, w={state['window_w_ds']}/32 dải):** "
                    f"DS thường = **{CIFAR10_CLASSES[dsr['pred_ds_adv']]}** ({'ĐÚNG' if dsr['pred_ds_adv'] == t_lbl else 'SAI'}) | "
                    f"Mask-DS = **{CIFAR10_CLASSES[dsr['pred_mask_ds_adv']]}** ({'ĐÚNG' if dsr['pred_mask_ds_adv'] == t_lbl else 'SAI'}) | "
                    f"Chứng nhận Alg. 2 = **Case {dsr['cert_ds']}**"
                )

            # Đối chiếu nhanh với Bài báo gốc (USENIX Security '21)
            st.markdown("**📑 Đối chiếu nhanh với Bài báo gốc (USENIX Security '21)**")
            df_cmp = pd.DataFrame(
                get_tab1_paper_comparison(
                    patch_pct=state["patch_pct"],
                    mask_w=state["mask_w"],
                    res=res,
                    true_label=t_lbl,
                )
            )
            st.dataframe(df_cmp, use_container_width=True, hide_index=True)

            st.divider()

            # 4 khung hình trực quan
            trace_adv = res["trace_adv"]
            atk_cls = int(res["attacked_cls"])
            atk_name = CIFAR10_CLASSES[atk_cls]
            wr, wc = trace_adv["best_coords"][atk_cls]
            m_w = state["mask_w"]

            hm_before = trace_adv["clipped"][:, :, atk_cls].copy()
            hm_after = hm_before.copy()
            if trace_adv["is_masked"][atk_cls]:
                hm_after[wr : min(FEAT_H, wr + m_w), wc : min(FEAT_W, wc + m_w)] = 0.0
            vmax = max(float(hm_before.max()), 1e-6)

            fig_vis, axes = plt.subplots(1, 4, figsize=(17, 4.1))
            axes[0].imshow(state["img_clean_192"])
            axes[0].set_title(f"1. Ảnh CIFAR-10 thật\nNhãn thật: {CIFAR10_CLASSES[t_lbl]}", fontsize=10.5, fontweight="bold", color="#166534")
            axes[0].axis("off")

            axes[1].imshow(state["img_adv_192"])
            axes[1].add_patch(
                patches.Rectangle(
                    (state["patch_col"], state["patch_row"]),
                    state["patch_px_192"],
                    state["patch_px_192"],
                    lw=2.3,
                    ec="#ff1744",
                    fc="none",
                    ls="--",
                )
            )
            axes[1].set_title(
                f"2. Dán Patch {state['patch_px_192']}×{state['patch_px_192']} ({state['patch_pct']}%)\nBagNet: {CIFAR10_CLASSES[res['pred_bn_adv']]} {'[ĐÚNG]' if bn_ok else '[SAI]'}",
                fontsize=10,
                fontweight="bold",
                color="#991b1b" if not bn_ok else "#166534",
            )
            axes[1].axis("off")

            im_b = axes[2].imshow(hm_before, cmap="inferno", vmin=0.0, vmax=vmax)
            axes[2].add_patch(patches.Rectangle((wc - 0.5, wr - 0.5), m_w, m_w, lw=2.3, ec="#00e5ff", fc="none"))
            axes[2].set_title(f"3. Local Logits ({FEAT_H}×{FEAT_W}) — '{atk_name}'\nDETECT cửa sổ {m_w}×{m_w} tại ({wr}, {wc})", fontsize=10, fontweight="bold")
            axes[2].set_xlabel("Cột feature map")
            axes[2].set_ylabel("Hàng feature map")
            fig_vis.colorbar(im_b, ax=axes[2], fraction=0.046, pad=0.04)

            im_a = axes[3].imshow(hm_after, cmap="inferno", vmin=0.0, vmax=vmax)
            axes[3].add_patch(patches.Rectangle((wc - 0.5, wr - 0.5), m_w, m_w, lw=2.0, ec="#76ff03", fc="none", ls="--"))
            axes[3].set_title(
                f"4. Sau ROBUSTMASKING\nXóa đỉnh (-{trace_adv['max_win_vals'][atk_cls]:.1f}) → {CIFAR10_CLASSES[res['pred_pg_adv']].upper()} {'[ĐÚNG]' if pg_ok else '[SAI]'}",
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

            # Biểu đồ 10 lớp trước & sau che mặt nạ
            fig_bar, ax_b = plt.subplots(figsize=(10, 3.6))
            y_pos = np.arange(len(CIFAR10_CLASSES))
            h_bar = 0.38
            ax_b.barh(y_pos + h_bar / 2, trace_adv["raw_global"], height=h_bar, color="#ef5350", alpha=0.88, label="Trước Masking (BagNet-17)")
            ax_b.barh(y_pos - h_bar / 2, trace_adv["masked_global"], height=h_bar, color="#2e7d32", alpha=0.92, label="Sau ROBUSTMASKING (PatchGuard)")
            ax_b.set_yticks(y_pos)
            ax_b.set_yticklabels(
                [
                    f"[ĐÚNG] {c}" if idx == t_lbl else (f"[ĐỈNH NHIỄU] {c}" if idx == atk_cls else c)
                    for idx, c in enumerate(CIFAR10_CLASSES)
                ],
                fontsize=9.5,
            )
            ax_b.invert_yaxis()
            ax_b.set_xlabel("Tổng bằng chứng (Clipped Local Logits)")
            ax_b.set_title("So sánh Bằng chứng 10 lớp CIFAR-10 trước & sau khi che mặt nạ", fontsize=11, fontweight="bold")
            ax_b.legend(loc="lower right", fontsize=9)
            ax_b.grid(axis="x", linestyle=":", alpha=0.5)
            plt.tight_layout()
            st.pyplot(fig_bar)
            plt.close(fig_bar)


# ------------------------------------------------------------------------------
# TAB 2: CHẠY TRỰC TIẾP BỘ THỰC NGHIỆM MỞ RỘNG (E1, E2, E3 & RF ABLATION)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Chạy Trực tiếp Các Thử nghiệm Mở rộng trên Ảnh Đang Chọn")

    if img_clean_192 is None or img_clean_32 is None or not ok_models or models_bundle is None:
        st.warning("Chưa có ảnh đầu vào hoặc thiếu `bagnet17_192_cifar.pth` trong `demo/checkpoints/`.")
    else:
        if st.button("▶ Chạy tất cả 4 thử nghiệm (E1 → E2 → E3 → BagNet-9/17/33)", type="primary", key="btn_run_all"):
            prog = st.progress(0, text="Đang chạy E1: Phóng to miếng dán (1/4)...")
            st.session_state["live_e1"] = run_live_e1_stress_test(
                models_bundle, img_clean_192, img_clean_32, true_label, thres=thres
            )
            prog.progress(25, text="Đang chạy E2: Dùng khung che lớn hơn miếng dán thật (2/4)...")
            st.session_state["live_e2"] = run_live_e2_overmask(
                models_bundle, img_clean_192, true_label, thres=thres
            )
            prog.progress(50, text="Đang chạy E3: Đo thời gian chạy thực tế (3/4)...")
            st.session_state["live_e3"] = run_live_e3_latency(
                models_bundle, img_clean_192, img_clean_32
            )
            prog.progress(75, text="Đang chạy so sánh tầm nhìn BagNet-9/17/33 (4/4)...")
            st.session_state["live_rf"] = run_live_rf_ablation(
                models_bundle, img_clean_192, true_label, thres=thres
            )
            prog.progress(100, text="Hoàn tất cả 4 thử nghiệm!")

        st.divider()

        # Hàng 1: E1
        st.markdown("#### 1. Thử nghiệm E1 — Phóng to miếng dán tấn công từ 0,4% đến 25,0% *(Khải Minh)*")
        if st.button("▶ Chạy E1", key="btn_e1"):
            with st.spinner("Đang chạy E1..."):
                st.session_state["live_e1"] = run_live_e1_stress_test(
                    models_bundle, img_clean_192, img_clean_32, true_label, thres=thres
                )
        if "live_e1" in st.session_state:
            st.dataframe(pd.DataFrame(st.session_state["live_e1"]), use_container_width=True, hide_index=True)
            st.caption("Chênh lệch so với bài gốc (0,4% & 2,4%): ≤ ±0,05 điểm % | Các mốc 4,8%, 9,8%, 25,0% là mở rộng mới.")

        st.divider()

        # Hàng 2: E2
        st.markdown("#### 2. Thử nghiệm E2 — Dùng khung che lớn hơn miếng dán thật (6×6 → 14×14) *(Khải Minh)*")
        if st.button("▶ Chạy E2", key="btn_e2"):
            with st.spinner("Đang chạy E2..."):
                st.session_state["live_e2"] = run_live_e2_overmask(
                    models_bundle, img_clean_192, true_label, thres=thres
                )
        if "live_e2" in st.session_state:
            st.dataframe(pd.DataFrame(st.session_state["live_e2"]), use_container_width=True, hide_index=True)
            st.caption("Chênh lệch so với arXiv gốc: m=6 (Clean -0,04% | PRA +0,02%), m=8 (Clean +0,05% | PRA -0,03%) | m=10–14 là mở rộng mới.")

        st.divider()

        # Hàng 3: E3
        st.markdown("#### 3. Thử nghiệm E3 — Đo thời gian chạy thực tế của từng mô hình (ms/ảnh) *(Khải Minh)*")
        if st.button("▶ Chạy E3", key="btn_e3"):
            with st.spinner("Đang đo độ trễ E3..."):
                st.session_state["live_e3"] = run_live_e3_latency(
                    models_bundle, img_clean_192, img_clean_32
                )
        if "live_e3" in st.session_state:
            st.dataframe(pd.DataFrame(st.session_state["live_e3"]), use_container_width=True, hide_index=True)
            st.caption("Chênh lệch Colab T4 (CIFAR-10) vs Table 13 (ImageNette): Mask-BN -5,34 ms (-32,2%) | Mask-DS -302,30 ms (-74,8%).")

        st.divider()

        # Hàng 4: RF Ablation
        st.markdown("#### 4. Khảo sát tầm nhìn mô hình — So sánh BagNet-9, BagNet-17 và BagNet-33 *(Thái Nhân)*")
        if st.button("▶ Chạy so sánh BagNet-9/17/33", key="btn_rf"):
            with st.spinner("Đang chạy BagNet-9/17/33..."):
                st.session_state["live_rf"] = run_live_rf_ablation(
                    models_bundle, img_clean_192, true_label, thres=thres
                )
        if "live_rf" in st.session_state:
            st.dataframe(pd.DataFrame(st.session_state["live_rf"]), use_container_width=True, hide_index=True)
            st.caption("Chênh lệch so với bài gốc: BagNet-9 (-0,04% / -0,04%) | BagNet-17 (-0,04% / +0,02%) | BagNet-33 (-0,01% / +0,05%).")


# ------------------------------------------------------------------------------
# TAB 3: TỔNG HỢP 40 LƯỢT THỰC NGHIỆM COLAB T4
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Tổng hợp Kết quả 40 Lượt Chạy trên Google Colab (NVIDIA Tesla T4)")

    section = st.selectbox(
        "Chọn bảng kết quả & biểu đồ 300 DPI:",
        [
            "1. Tái lập Bài báo gốc & So sánh BagNet-9/17/33 (14 lượt — Thái Nhân)",
            "2. Thử nghiệm E1 — Phóng to miếng dán tấn công 0,4% → 25,0% (6 lượt — Khải Minh)",
            "3. Thử nghiệm E2 — Dùng khung che lớn hơn miếng dán thật (5 lượt — Khải Minh)",
            "4. Thử nghiệm E3 — Đo thời gian chạy thực tế từng mô hình (15 lượt — Khải Minh)",
        ],
    )

    cfg_map = {
        "1. Tái lập Bài báo gốc & So sánh BagNet-9/17/33 (14 lượt — Thái Nhân)": (
            "table1_original_vs_reproduced.csv",
            "fig1",
            "Đối chiếu Clean Accuracy và PRA giữa bài báo gốc USENIX '21 và kết quả tái lập trên 10.000 ảnh CIFAR-10 (sai lệch ≤ 0,05 điểm % cho Mask-BN, Mask-DS, DS).",
        ),
        "2. Thử nghiệm E1 — Phóng to miếng dán tấn công 0,4% → 25,0% (6 lượt — Khải Minh)": (
            "table2_e1_patch_stress_test.csv",
            "fig2",
            "Mask-DS duy trì ưu thế qua 9,8% (27,96% vs 8,86% PRA); tại 25,0% cả hai cơ chế đều chạm ngưỡng gãy chứng nhận (0,00% và 0,18%).",
        ),
        "3. Thử nghiệm E2 — Dùng khung che lớn hơn miếng dán thật (5 lượt — Khải Minh)": (
            "table3_e2_overconservative_mask.csv",
            "fig3",
            "Khung che m=8×8 đạt 83,35% / 41,67% (khớp phụ lục arXiv 83,3% / 41,7%); khi nới lên 14×14, PRA giảm -29,45 điểm % trên CIFAR-10.",
        ),
        "4. Thử nghiệm E3 — Đo thời gian chạy thực tế từng mô hình (15 lượt — Khải Minh)": (
            "table4_e3_inference_latency.csv",
            "fig4",
            "Mask-BN-17 suy luận chỉ mất 11,26 ms/ảnh (nhanh gấp 9,1× so với Mask-DS 102,10 ms/ảnh), trái ngược với vòng lặp chứng nhận Algorithm 2 trên CPU.",
        ),
    }

    csv_name, fig_prefix, desc = cfg_map[section]
    st.info(desc)

    csv_path = os.path.join(TABLES_DIR, csv_name)
    if os.path.isfile(csv_path):
        df = pd.read_csv(csv_path)
        if "Repro Clean JSON (%)" in df.columns:
            df = df.drop(columns=["Repro Clean JSON (%)"])
        st.markdown(f"**Bảng số liệu:** `{csv_name}`")
        st.dataframe(df, use_container_width=True, hide_index=True)
        if csv_name == "table1_original_vs_reproduced.csv":
            with st.expander("📌 Mốc đối chiếu tham khảo thêm từ Bài báo gốc (IBP & C3 Conventional)"):
                df_ref_extra = pd.DataFrame([
                    {"Mục": "IBP (Table 4 — 0,4%)", "Bài báo gốc (Clean / PRA)": "65,8% / 51,9%", "Nhóm 6": "Ngoài repo gốc (—)"},
                    {"Mục": "IBP (Table 4 — 2,4%)", "Bài báo gốc (Clean / PRA)": "47,8% / 30,8%", "Nhóm 6": "Ngoài repo gốc (—)"},
                    {"Mục": "C3 Mask-BN-17 Conventional (Table 14 — 2,4%)", "Bài báo gốc (Clean / PRA)": "82,6% / 31,7%", "Nhóm 6": "Chưa có checkpoint (—)"},
                    {"Mục": "C3 Mask-BN-17 Provable (Table 14 — 2,4%)", "Bài báo gốc (Clean / PRA)": "83,9% / 47,3%", "Nhóm 6": "83,86% / 47,32% (Clean -0,04% | PRA +0,02%)"},
                ])
                st.dataframe(df_ref_extra, use_container_width=True, hide_index=True)
    else:
        st.warning(f"Không tìm thấy `{csv_path}`.")

    fig_path = _find_figure_by_prefix(fig_prefix)
    if fig_path is not None and os.path.isfile(fig_path):
        st.markdown(f"**Biểu đồ 300 DPI:** `{os.path.basename(fig_path)}`")
        st.image(fig_path, use_container_width=True)
    else:
        st.warning(f"Không tìm thấy biểu đồ `{fig_prefix}*.png` trong `report/figures/`.")


# ------------------------------------------------------------------------------
# TAB 4: PHÂN CÔNG THỰC NGHIỆM NHÓM 6 & NGUYÊN LÝ PATCHGUARD
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("Phân công Thực nghiệm của 3 Thành viên Nhóm 6 & Nguyên lý Kỹ thuật")

    df_team = pd.DataFrame(
        [
            {
                "Thành viên": "Đặng Nguyễn Thái Nhân (M5125008)",
                "Notebook phụ trách": "01_setup_and_check.ipynb, 02_reproduce_cifar10.ipynb",
                "Thực nghiệm & Kết quả chính": "14 lượt tái lập gốc trên 10.000 ảnh CIFAR-10 (ResNet-50, BagNet-17, Mask-BN, Mask-DS, DS, CBN, 3 seeds 42/123/456) + RF Ablation (BagNet-9/17/33).",
            },
            {
                "Thành viên": "Nguyễn Thị Minh Trí (M5125026)",
                "Notebook phụ trách": "05_demo_patchguard.ipynb, demo/ (Streamlit)",
                "Thực nghiệm & Kết quả chính": "Cơ sở lý thuyết (Threat Model, Algorithm 1 & 2), demo PGD 30×30 trên 3 ảnh CIFAR-10 Case 2, ứng dụng Streamlit PyTorch thật, Excel Nhật ký & Slides.",
            },
            {
                "Thành viên": "Hồ Khải Minh (M5125017)",
                "Notebook phụ trách": "03_extension_cifar10.ipynb, 04_analyze_and_plot.ipynb",
                "Thực nghiệm & Kết quả chính": "26 lượt mở rộng: E1 (Stress-test 0,4%→25,0% trên Mask-BN & Mask-DS), E2 (Lemma 2 + vá 2 lỗi NameError & 0/0), E3 (Latency 5 mô hình × 3 seeds) & 4 biểu đồ 300 DPI.",
            },
        ]
    )
    st.dataframe(df_team, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            #### 1. Cơ chế Hai tầng của PatchGuard
            - **Trường tiếp nhận nhỏ (Small Receptive Field):** `BagNet-17` (`192×192`, lưới `22×22×10`, stride `8`) hoặc `DS-4-ResNet-18` (`32×32`, `32` dải rộng `4`, stride `1`) giam hãm tác động miếng dán `p×p` trong cửa sổ `w = ⌈(p + r − 1)/s⌉`.
            - **Thuật toán 1 (`ROBUSTMASKING`):** Cắt âm `[0, +∞)`, trượt cửa sổ `w×w` (`DETECT`) tìm vùng bằng chứng cực đại mỗi lớp và xóa về `0` nếu tỷ lệ vượt ngưỡng `T`.
            - **Thuật toán 2 (`PROVABLE ANALYSIS`):** Duyệt vét cạn mọi vị trí đặt patch khả dĩ để cấp bảo chứng toán học (`Case 0/1/2`).
            """
        )
    with col_b:
        st.markdown(
            """
            #### 2. Minh bạch Tái lập & Vá lỗi Mã nguồn Gốc
            - **Vá lỗi Lemma 2 (`utils/defense_utils.py`):** Phát hiện và sửa 2 lỗi `NameError` (`in_window_sum_pred_masked` dòng 318, `global_feature_masked` dòng 325) cùng điều kiện chia `0/0` thành `provable_masking_large_mask_fixed()`.
            - **Các phần không tái lập trọn vẹn:**
              1. `CBN` & `Mask-BN (Conventional)` trong C3: Google Drive tác giả chỉ phát hành `bagnet17_192_cifar.pth` bản *provable adversarial training*.
              2. `IBP` (Chiang et al.): Không nằm trong kho mã PatchGuard.
              3. `ImageNette` & `ImageNet`: Ngoài phạm vi tài nguyên Colab Free T4 và trọng tâm CIFAR-10 của đề tài.
            """
        )

    # Nút tải/mở nhanh PDF bài báo gốc nếu có trong DeBai/
    debai_dir = os.path.join(REPO_ROOT, "DeBai")
    pdf_files = sorted(glob.glob(os.path.join(debai_dir, "*.pdf"))) if os.path.isdir(debai_dir) else []
    if pdf_files:
        st.divider()
        st.markdown("#### 📄 Tài liệu Bài báo gốc trong `DeBai/`")
        for pdf_p in pdf_files:
            with open(pdf_p, "rb") as f_pdf:
                st.download_button(
                    label=f"⬇️ Tải {os.path.basename(pdf_p)}",
                    data=f_pdf.read(),
                    file_name=os.path.basename(pdf_p),
                    mime="application/pdf",
                )
