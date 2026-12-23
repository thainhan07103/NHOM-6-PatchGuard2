"""
Giao diện Demo Trực tiếp PatchGuard (Streamlit) — Nhóm 6 (CTC003).

Luồng trình chiếu trước Giảng viên:
1. Tự động nạp BagNet-17 & ResNet-50 từ `demo/checkpoints/`.
2. Chọn ảnh CIFAR-10 (hoặc tải ảnh bất kỳ lên).
3. Chọn kích thước & vị trí vùng tấn công trên khung xem trước.
4. Bấm "🚀 CHẠY TẤN CÔNG & ĐỂ PATCHGUARD BẮT" -> hiển thị rõ ràng PatchGuard BẮT ĐƯỢC hay KHÔNG.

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
    BAGNET_RF_MAP,
    CIFAR10_CLASSES,
    FEAT_H,
    FEAT_W,
    IMG_SIZE,
    PATCH_PRESETS,
    apply_patch_to_image,
    calc_bagnet_window,
    generate_adversarial_patch_pgd_real,
    list_custom_samples,
    run_extension_suite_on_image,
    run_real_pytorch_inference,
    try_load_pytorch_models,
)
from setup_models import (
    check_checkpoints,
    ensure_patchguard_nets,
    export_cifar10_samples,
)

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(DEMO_DIR, ".."))
DEMO_CKPT_DIR = os.path.join(DEMO_DIR, "checkpoints")
ROOT_CKPT_DIR = os.path.join(REPO_ROOT, "checkpoints")
SAMPLES_DIR = os.path.join(DEMO_DIR, "samples")
DATA_DIR = os.path.join(REPO_ROOT, "data")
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
    .block-container { padding-top: 1.1rem; padding-bottom: 1.5rem; }
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
        color: #f8fafc;
        padding: 0.95rem 1.3rem;
        border-radius: 12px;
        margin-bottom: 0.9rem;
        border: 1px solid #334155;
    }
    .hero-title { font-size: 1.38rem; font-weight: 700; margin: 0 0 0.2rem 0; }
    .hero-sub { font-size: 0.90rem; color: #cbd5e1; margin: 0; }
    .verdict-box {
        padding: 1rem 1.25rem;
        border-radius: 10px;
        margin: 0.5rem 0 0.9rem 0;
    }
    .verdict-title { font-size: 1.25rem; font-weight: 800; margin: 0 0 0.25rem 0; }
    .verdict-desc { font-size: 0.96rem; margin: 0; }
    .model-card {
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        background: #ffffff;
    }
    .pill-ok {
        display: inline-block; padding: 0.18rem 0.55rem; border-radius: 999px;
        background: #dcfce7; color: #166534; font-weight: 700; font-size: 0.82rem;
    }
    .pill-fail {
        display: inline-block; padding: 0.18rem 0.55rem; border-radius: 999px;
        background: #fee2e2; color: #991b1b; font-weight: 700; font-size: 0.82rem;
    }
    .pill-warn {
        display: inline-block; padding: 0.18rem 0.55rem; border-radius: 999px;
        background: #fef9c3; color: #854d0e; font-weight: 700; font-size: 0.82rem;
    }
    .kpi-strip {
        border: 1px solid #cbd5e1; border-radius: 8px; padding: 0.55rem 0.75rem;
        background: #f8fafc; margin-bottom: 0.65rem;
    }
    .kpi-title { font-size: 0.80rem; font-weight: 700; color: #334155; margin-bottom: 0.12rem; }
    .kpi-val { font-size: 0.88rem; font-weight: 700; color: #0f172a; }
    button[data-baseweb="tab"] {
        font-size: 1.02rem !important;
        font-weight: 700 !important;
        padding: 0.55rem 1.05rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">🛡️ PatchGuard Demo: Tấn công Miếng dán Đối kháng &amp; Phòng thủ Mask-BN (CIFAR-10)</div>
        <div class="hero-sub">
            <b>Nhóm 6 — CTC003:</b> Đặng Nguyễn Thái Nhân · Nguyễn Thị Minh Trí · Hồ Khải Minh
            &nbsp;|&nbsp; USENIX Security '21 (BagNet-17 + Robust Masking)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown("<div class='kpi-strip'><div class='kpi-title'>📌 Tái lập bài báo gốc</div><div class='kpi-val'>Mask-BN: 47,32% · Mask-DS: 57,71%</div></div>", unsafe_allow_html=True)
with k2:
    st.markdown("<div class='kpi-strip'><div class='kpi-title'>📏 Thử nghiệm 1: Tăng cỡ miếng dán</div><div class='kpi-val'>0,4% → 25% (mất tác dụng ở 25%)</div></div>", unsafe_allow_html=True)
with k3:
    st.markdown("<div class='kpi-strip'><div class='kpi-title'>🎭 Thử nghiệm 2: Mặt nạ che quá lớn</div><div class='kpi-val'>Khung che 6×6 → 14×14 (PRA -29,45%)</div></div>", unsafe_allow_html=True)
with k4:
    st.markdown("<div class='kpi-strip'><div class='kpi-title'>⏱️ Thử nghiệm 3: Tốc độ xử lý</div><div class='kpi-val'>Mask-BN 11,26 ms (nhanh gấp 9,1× Mask-DS)</div></div>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Đang nạp BagNet-17 & ResNet-50 từ demo/checkpoints/...")
def cached_load_models(repo_root: str, ckpt_dir: str):
    ensure_patchguard_nets(repo_root)
    return try_load_pytorch_models(os.path.join(repo_root, "PatchGuard"), ckpt_dir)


@st.cache_resource(show_spinner="Đang tải / nạp tập test CIFAR-10 (10.000 ảnh)...")
def cached_load_cifar10_testset(data_dir: str):
    import torchvision

    os.makedirs(data_dir, exist_ok=True)
    has_local = os.path.isdir(os.path.join(data_dir, "cifar-10-batches-py"))
    return torchvision.datasets.CIFAR10(root=data_dir, train=False, download=not has_local)


def _find_figure_by_prefix(prefix: str) -> Optional[str]:
    if not os.path.isdir(FIGURES_DIR):
        return None
    matches = sorted(glob.glob(os.path.join(FIGURES_DIR, f"{prefix}*.png")))
    return matches[0] if matches else None


tab_demo, tab_ext, tab_results = st.tabs(
    [
        "🛡️ 1. Demo Bắt Miếng dán",
        "🔬 2. Thử nghiệm Mở rộng (Mục 1–4)",
        "📊 3. Bảng & Biểu đồ Kết quả (40 lượt)",
    ]
)

# ==============================================================================
# TAB 1: DEMO TRỰC TIẾP
# ==============================================================================
with tab_demo:
    found_ckpt_dir, missing_ckpts = check_checkpoints(DEMO_CKPT_DIR, ROOT_CKPT_DIR)

    if found_ckpt_dir is None:
        st.error(
            f"Chưa tìm thấy đủ file trọng số (`{', '.join(missing_ckpts)}`) trong `demo/checkpoints/`.\n\n"
            f"Vui lòng chép thư mục `checkpoints` từ Drive vào: **`{DEMO_CKPT_DIR}`** rồi bấm tải lại."
        )
        if st.button("🔄 Kiểm tra lại demo/checkpoints/"):
            cached_load_models.clear()
            st.rerun()
        st.stop()

    ok_torch, msg_torch, models_bundle = cached_load_models(REPO_ROOT, found_ckpt_dir)
    if not ok_torch or models_bundle is None:
        st.error(f"Không thể nạp model PyTorch: {msg_torch}")
        st.stop()

    has_gpu = str(models_bundle["device"]).startswith("cuda")

    # Tự động xuất 10 ảnh CIFAR-10 test thật vào demo/samples/ nếu thư mục đang trống
    custom_samples = list_custom_samples(SAMPLES_DIR)
    if not custom_samples:
        with st.spinner("Lần đầu chạy: đang tải & xuất 10 ảnh CIFAR-10 test thật (đạt chuẩn Case 2) vào demo/samples/..."):
            ok_exp, msg_exp = export_cifar10_samples(DATA_DIR, SAMPLES_DIR, models_bundle=models_bundle)
        if ok_exp:
            custom_samples = list_custom_samples(SAMPLES_DIR)
        else:
            st.error(f"Không thể xuất ảnh CIFAR-10 thật: {msg_exp}")
            st.stop()

    # --------------------------------------------------------------------------
    # SIDEBAR GỌN NHẸ (3 NHÓM)
    # --------------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Điều khiển Demo")

        # 1. Ảnh đầu vào (100% ảnh CIFAR-10 thật hoặc upload)
        st.subheader("1. Ảnh đầu vào (CIFAR-10 thật)")
        source_mode = st.radio(
            "Nguồn ảnh:",
            ["10 ảnh CIFAR-10 mẫu", "Chọn theo chỉ số (0–9999)", "Tải ảnh lên"],
        )

        if source_mode == "10 ảnh CIFAR-10 mẫu":
            sample_names = [s["name"].replace("File mẫu: ", "") for s in custom_samples]
            chosen_idx = st.selectbox(
                "Chọn ảnh CIFAR-10:",
                range(len(sample_names)),
                format_func=lambda idx: sample_names[idx],
            )
            chosen = custom_samples[chosen_idx]
            img_clean_rgb = chosen["image"]
            default_label = int(chosen["label"])
            sample_title = sample_names[chosen_idx]
        elif source_mode == "Chọn theo chỉ số (0–9999)":
            testset_c10 = cached_load_cifar10_testset(DATA_DIR)
            test_idx = st.number_input("Chỉ số ảnh CIFAR-10 test:", min_value=0, max_value=len(testset_c10) - 1, value=1, step=1)
            pil_c10, real_lbl = testset_c10[int(test_idx)]
            img_clean_rgb = np.asarray(pil_c10.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC), dtype=np.uint8)
            default_label = int(real_lbl)
            sample_title = f"CIFAR-10 test[{int(test_idx)}]"
        else:
            uploaded = st.file_uploader("Upload ảnh (.png, .jpg):", type=["png", "jpg", "jpeg", "bmp", "webp"])
            st.caption("Lưu ý: model được huấn luyện trên 10 lớp CIFAR-10.")
            if uploaded is not None:
                pil_up = Image.open(uploaded).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC)
                img_clean_rgb = np.asarray(pil_up, dtype=np.uint8)
                default_label = 0
                sample_title = uploaded.name
            else:
                img_clean_rgb = custom_samples[0]["image"]
                default_label = int(custom_samples[0]["label"])
                sample_title = custom_samples[0]["name"].replace("File mẫu: ", "")

        true_label = st.selectbox(
            "Nhãn thật (CIFAR-10):",
            range(len(CIFAR10_CLASSES)),
            index=default_label,
            format_func=lambda i: f"{i} — {CIFAR10_CLASSES[i]}",
        )

        st.divider()

        # 2. Vùng tấn công
        st.subheader("2. Vùng tấn công (Patch)")
        patch_pct = st.select_slider(
            "Cỡ miếng dán:",
            options=[0.4, 2.4, 4.8, 9.8, 25.0],
            value=2.4,
            format_func=lambda p: f"{p}% ({PATCH_PRESETS[p][0]}×{PATCH_PRESETS[p][0]} px · w={PATCH_PRESETS[p][1]})",
        )
        patch_px, window_w = PATCH_PRESETS[patch_pct]
        max_pos = IMG_SIZE - patch_px

        preset_pos = st.selectbox(
            "Vị trí nhanh:",
            ["Chính giữa", "Góc trên trái", "Góc trên phải", "Góc dưới trái", "Góc dưới phải"],
        )
        preset_coords = {
            "Chính giữa": (min(80, max_pos), min(80, max_pos)),
            "Góc trên trái": (12, 12),
            "Góc trên phải": (12, max(0, max_pos - 12)),
            "Góc dưới trái": (max(0, max_pos - 12), 12),
            "Góc dưới phải": (max(0, max_pos - 12), max(0, max_pos - 12)),
        }
        def_r, def_c = preset_coords[preset_pos]

        c_y, c_x = st.columns(2)
        with c_y:
            patch_row = st.slider("Hàng (Y):", 0, max_pos, def_r, step=2)
        with c_x:
            patch_col = st.slider("Cột (X):", 0, max_pos, def_c, step=2)

        st.divider()

        # 3. Tấn công & Mặt nạ
        st.subheader("3. Tấn công & Mặt nạ")
        avail_bagnets = list(models_bundle.get("bagnets", {"BagNet-17": None}).keys())
        default_bn_idx = avail_bagnets.index("BagNet-17") if "BagNet-17" in avail_bagnets else 0
        bagnet_name = st.selectbox("Mô hình BagNet:", avail_bagnets, index=default_bn_idx)
        window_w = calc_bagnet_window(patch_px, rf_size=BAGNET_RF_MAP[bagnet_name], stride=8)

        atk_mode = st.radio(
            "Kiểu tấn công:",
            [
                "PGD thật (Không mục tiêu)",
                "PGD thật (Có mục tiêu)",
                "Dán họa tiết tĩnh",
            ],
        )

        target_candidates = [i for i in range(len(CIFAR10_CLASSES)) if i != true_label]
        target_class = (true_label + 2) % len(CIFAR10_CLASSES)
        if "Có mục tiêu" in atk_mode:
            target_class = st.selectbox(
                "Ép model đoán thành:",
                target_candidates,
                index=target_candidates.index(target_class),
                format_func=lambda i: f"{i} — {CIFAR10_CLASSES[i]}",
            )

        if "PGD" in atk_mode:
            pgd_steps = st.slider("Số bước PGD:", 5, 50, 30 if has_gpu else 15, step=5)
            pgd_step_size = 0.05
            patch_pattern = "adversarial"
        else:
            pattern_map = {
                "Nhiễu cao tần": "adversarial",
                "Bàn cờ tương phản": "checkerboard",
                "Sọc màu": "target_stripes",
                "Đỏ đặc": "solid_red",
            }
            patch_pattern = pattern_map[st.selectbox("Họa tiết:", list(pattern_map.keys()))]
            pgd_steps = 0
            pgd_step_size = 0.05

        mask_w = st.slider("Cỡ mặt nạ m×m (E2):", window_w, 14, window_w)
        thres = st.slider("Ngưỡng phát hiện T:", 0.0, 0.50, 0.0, step=0.05)

    # --------------------------------------------------------------------------
    # KHUNG XEM TRƯỚC VÙNG TẤN CÔNG + NÚT BẤM CHẠY
    # --------------------------------------------------------------------------
    prev_col, ctrl_col = st.columns([1.0, 1.45])
    with prev_col:
        fig_prev, ax_p = plt.subplots(figsize=(4.0, 4.0))
        ax_p.imshow(img_clean_rgb)
        ax_p.add_patch(
            patches.Rectangle(
                (patch_col, patch_row),
                patch_px,
                patch_px,
                lw=2.5,
                ec="#ff1744",
                fc=(1.0, 0.09, 0.27, 0.22),
                ls="--",
            )
        )
        ax_p.set_title(
            f"Vùng tấn công: ({patch_row}, {patch_col}) · {patch_px}×{patch_px} px ({patch_pct}%)",
            fontsize=9.8,
            fontweight="bold",
            color="#b91c1c",
        )
        ax_p.axis("off")
        plt.tight_layout()
        st.pyplot(fig_prev)
        plt.close(fig_prev)

    with ctrl_col:
        st.success(f"✅ {msg_torch} (`{os.path.relpath(found_ckpt_dir, REPO_ROOT)}`)")
        st.markdown(
            f"""
            - **Ảnh đang chọn:** `{sample_title}` — Nhãn thật: **`{CIFAR10_CLASSES[true_label]}`**
            - **Miếng dán:** `{patch_px}×{patch_px}` px (`{patch_pct}%`) tại `(Y={patch_row}, X={patch_col})` → tối đa `{window_w}×{window_w}` ô (`{bagnet_name}`)
            - **Chiến lược:** `{atk_mode}` {f'({pgd_steps} bước)' if 'PGD' in atk_mode else ''}
            - **Phòng thủ:** `PatchGuard Mask-BN` (`{bagnet_name}`, mặt nạ `{mask_w}×{mask_w}`, `T={thres:.2f}`)
            """
        )

        run_clicked = st.button(
            "🚀 CHẠY TẤN CÔNG & ĐỂ PATCHGUARD BẮT",
            type="primary",
            use_container_width=True,
        )

    # --------------------------------------------------------------------------
    # CHẠY TẤN CÔNG & PHÒNG THỦ
    # --------------------------------------------------------------------------
    if run_clicked:
        pgd_elapsed = 0.0
        if "PGD" in atk_mode:
            prog = st.progress(0, text="Đang tối ưu miếng dán PGD trên BagNet-17 & ResNet-50...")
            def _on_step(cur: int, total: int, prn: int, pbn: int):
                prog.progress(
                    cur / total,
                    text=f"PGD bước {cur}/{total} — ResNet-50: {CIFAR10_CLASSES[prn]} | BagNet-17: {CIFAR10_CLASSES[pbn]}",
                )

            img_adv_rgb, _, pgd_elapsed = generate_adversarial_patch_pgd_real(
                models_bundle=models_bundle,
                img_clean_rgb=img_clean_rgb,
                true_label=true_label,
                patch_row=patch_row,
                patch_col=patch_col,
                patch_px=patch_px,
                steps=pgd_steps,
                step_size=pgd_step_size,
                targeted=("Có mục tiêu" in atk_mode),
                target_class=target_class,
                seed=42,
                progress_cb=_on_step,
                bagnet_name=bagnet_name,
            )
            prog.empty()
        else:
            img_adv_rgb = apply_patch_to_image(
                img_clean_rgb, patch_row, patch_col, patch_px, pattern=patch_pattern, seed=42
            )

        res = run_real_pytorch_inference(
            models_bundle=models_bundle,
            img_clean_rgb=img_clean_rgb,
            img_adv_rgb=img_adv_rgb,
            true_label=true_label,
            window_w=window_w,
            mask_w=mask_w,
            thres=thres,
            patch_row=patch_row,
            patch_col=patch_col,
            patch_px=patch_px,
            bagnet_name=bagnet_name,
        )
        res["pgd_elapsed"] = pgd_elapsed

        st.session_state["last_run"] = {
            "img_clean_rgb": img_clean_rgb,
            "img_adv_rgb": img_adv_rgb,
            "true_label": true_label,
            "patch_row": patch_row,
            "patch_col": patch_col,
            "patch_px": patch_px,
            "patch_pct": patch_pct,
            "window_w": window_w,
            "mask_w": mask_w,
            "thres": thres,
            "res": res,
        }

    # --------------------------------------------------------------------------
    # HIỂN THỊ KẾT QUẢ BẮT ĐƯỢC HAY KHÔNG
    # --------------------------------------------------------------------------
    if "last_run" in st.session_state:
        run_data = st.session_state["last_run"]
        r_clean = run_data["img_clean_rgb"]
        r_adv = run_data["img_adv_rgb"]
        r_y = int(run_data["true_label"])
        r_row = int(run_data["patch_row"])
        r_col = int(run_data["patch_col"])
        r_px = int(run_data["patch_px"])
        r_pct = run_data["patch_pct"]
        r_win = int(run_data["window_w"])
        r_mask = int(run_data["mask_w"])
        result = run_data["res"]

        rn_ok = result["pred_rn_adv"] == r_y
        bn_ok = result["pred_bn_adv"] == r_y
        pg_ok = result["pred_pg_adv"] == r_y
        any_undef_fooled = (not rn_ok) or (not bn_ok)

        # 1. BANNER KẾT LUẬN LỚN: BẮT ĐƯỢC HAY KHÔNG
        if pg_ok and any_undef_fooled:
            v_bg, v_bd, v_txt = "#dcfce7", "#16a34a", "#14532d"
            v_title = "✅ PATCHGUARD BẮT THÀNH CÔNG — ĐÃ CHẶN ĐỨNG MIẾNG DÁN ĐỐI KHÁNG!"
            v_desc = (
                f"Mô hình không phòng thủ đã bị đánh lừa, nhưng PatchGuard khoanh vùng cửa sổ {r_mask}×{r_mask} "
                f"và giữ vững nhãn đúng <b>{CIFAR10_CLASSES[r_y].upper()}</b> "
                f"(PGD {result['pgd_elapsed']:.2f}s · Suy luận {result['infer_ms']:.1f} ms)."
            )
        elif pg_ok:
            v_bg, v_bd, v_txt = "#e0f2fe", "#0284c7", "#0c4a6e"
            v_title = "✅ PATCHGUARD GIỮ VỮNG NHÃN ĐÚNG (MIẾNG DÁN CHƯA ĐÁNH LỪA ĐƯỢC MODEL)"
            v_desc = (
                f"PatchGuard vẫn giữ đúng nhãn <b>{CIFAR10_CLASSES[r_y].upper()}</b>. "
                f"Mẹo: tăng số bước PGD hoặc thử ảnh CIFAR-10 test thật để thấy ResNet-50 / BagNet-17 bị đánh lừa rõ hơn."
            )
        else:
            v_bg, v_bd, v_txt = "#fee2e2", "#dc2626", "#7f1d1d"
            v_title = "❌ PATCHGUARD KHÔNG BẮT ĐƯỢC — DỰ ĐOÁN BỊ ĐÁNH LỪA!"
            v_desc = (
                f"PatchGuard đoán nhầm thành <b>{CIFAR10_CLASSES[result['pred_pg_adv']].upper()}</b> "
                f"(thay vì <b>{CIFAR10_CLASSES[r_y].upper()}</b>). Nguyên nhân: cỡ patch {r_pct}% quá lớn hoặc mặt nạ {r_mask}×{r_mask} đã xóa mất đặc trưng lớp đúng (Case {result['cert_lemma2']})."
            )

        st.markdown(
            f"""
            <div class="verdict-box" style="background:{v_bg}; border-left: 8px solid {v_bd}; color:{v_txt};">
                <div class="verdict-title">{v_title}</div>
                <div class="verdict-desc">{v_desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 2. 3 THẺ SO SÁNH TRỰC DIỆN
        c1, c2, c3 = st.columns(3)
        with c1:
            pill = "<span class='pill-ok'>✅ ĐÚNG</span>" if rn_ok else "<span class='pill-fail'>❌ BỊ LỪA</span>"
            st.markdown(
                f"""
                <div class="model-card">
                    <div style="font-size:0.88rem;color:#475569;font-weight:600;">ResNet-50 (Không phòng thủ)</div>
                    <div style="font-size:1.35rem;font-weight:800;margin:0.2rem 0;">
                        {CIFAR10_CLASSES[result['pred_rn_adv']]} &nbsp;{pill}
                    </div>
                    <div style="font-size:0.83rem;color:#64748b;">
                        Độ tự tin: {result['conf_rn_adv']:.1f}% &nbsp;|&nbsp; Sạch: {CIFAR10_CLASSES[result['pred_rn_clean']]} ({result['conf_rn_clean']:.1f}%)
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with c2:
            pill = "<span class='pill-ok'>✅ ĐÚNG</span>" if bn_ok else "<span class='pill-fail'>❌ BỊ LỪA</span>"
            st.markdown(
                f"""
                <div class="model-card">
                    <div style="font-size:0.88rem;color:#475569;font-weight:600;">BagNet-17 (Không phòng thủ)</div>
                    <div style="font-size:1.35rem;font-weight:800;margin:0.2rem 0;">
                        {CIFAR10_CLASSES[result['pred_bn_adv']]} &nbsp;{pill}
                    </div>
                    <div style="font-size:0.83rem;color:#64748b;">
                        Độ tự tin: {result['conf_bn_adv']:.1f}% &nbsp;|&nbsp; Sạch: {CIFAR10_CLASSES[result['pred_bn_clean']]} ({result['conf_bn_clean']:.1f}%)
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with c3:
            if pg_ok:
                pill = "<span class='pill-ok'>🛡️ BẮT ĐƯỢC &amp; GIỮ ĐÚNG</span>"
            else:
                pill = "<span class='pill-fail'>❌ THẤT BẠI</span>"

            cert_code = int(result["cert_lemma2"])
            cert_pill = (
                "<span class='pill-ok'>Alg.2: Case 2 (Bền vững)</span>"
                if cert_code == 2
                else (
                    "<span class='pill-warn'>Alg.2: Case 1 (Nhạy cảm)</span>"
                    if cert_code == 1
                    else "<span class='pill-fail'>Alg.2: Case 0 (Sai sạch)</span>"
                )
            )
            st.markdown(
                f"""
                <div class="model-card" style="border-color:{'#16a34a' if pg_ok else '#dc2626'}; border-width:2px;">
                    <div style="font-size:0.88rem;color:#475569;font-weight:600;">PatchGuard (Mask-BN {r_mask}×{r_mask})</div>
                    <div style="font-size:1.35rem;font-weight:800;margin:0.2rem 0;">
                        {CIFAR10_CLASSES[result['pred_pg_adv']]} &nbsp;{pill}
                    </div>
                    <div style="font-size:0.83rem;color:#64748b;">{cert_pill}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")

        # 3. 4 KHUNG HÌNH TRỰC QUAN QUÁ TRÌNH BẮT PATCH
        trace_adv = result["trace_adv"]
        atk_cls = int(result["attacked_cls"])
        atk_name = CIFAR10_CLASSES[atk_cls]
        wr, wc = trace_adv["best_coords"][atk_cls]

        hm_before = trace_adv["clipped"][:, :, atk_cls].copy()
        hm_after = hm_before.copy()
        if trace_adv["is_masked"][atk_cls]:
            hm_after[wr : min(FEAT_H, wr + r_mask), wc : min(FEAT_W, wc + r_mask)] = 0.0
        vmax = max(float(hm_before.max()), 1e-6)

        fig_vis, axes = plt.subplots(1, 4, figsize=(17, 4.1))

        axes[0].imshow(r_clean)
        axes[0].set_title(f"1. Ảnh gốc (192×192)\nNhãn thật: {CIFAR10_CLASSES[r_y]}", fontsize=10.5, fontweight="bold", color="#166534")
        axes[0].axis("off")

        axes[1].imshow(r_adv)
        axes[1].add_patch(patches.Rectangle((r_col, r_row), r_px, r_px, lw=2.3, ec="#ff1744", fc="none", ls="--"))
        rn_t = "[ĐÚNG]" if rn_ok else "[SAI]"
        bn_t = "[ĐÚNG]" if bn_ok else "[SAI]"
        axes[1].set_title(
            f"2. Ảnh bị gắn Patch {r_px}×{r_px}\nResNet: {CIFAR10_CLASSES[result['pred_rn_adv']]} {rn_t} | BagNet: {CIFAR10_CLASSES[result['pred_bn_adv']]} {bn_t}",
            fontsize=10,
            fontweight="bold",
            color="#991b1b" if any_undef_fooled else "#166534",
        )
        axes[1].axis("off")

        im_b = axes[2].imshow(hm_before, cmap="inferno", vmin=0.0, vmax=vmax)
        axes[2].add_patch(patches.Rectangle((wc - 0.5, wr - 0.5), r_mask, r_mask, lw=2.3, ec="#00e5ff", fc="none"))
        axes[2].set_title(f"3. Bản đồ 22×22 — Lớp '{atk_name}'\nDETECT {r_mask}×{r_mask} tại ({wr}, {wc})", fontsize=10, fontweight="bold")
        axes[2].set_xlabel("Cột feature map")
        axes[2].set_ylabel("Hàng feature map")
        fig_vis.colorbar(im_b, ax=axes[2], fraction=0.046, pad=0.04)

        im_a = axes[3].imshow(hm_after, cmap="inferno", vmin=0.0, vmax=vmax)
        axes[3].add_patch(patches.Rectangle((wc - 0.5, wr - 0.5), r_mask, r_mask, lw=2.0, ec="#76ff03", fc="none", ls="--"))
        pg_t = "[ĐÚNG]" if pg_ok else "[SAI]"
        axes[3].set_title(
            f"4. Sau ROBUSTMASKING\nXóa đỉnh nhiễu (-{trace_adv['max_win_vals'][atk_cls]:.1f}) -> {CIFAR10_CLASSES[result['pred_pg_adv']].upper()} {pg_t}",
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

        # 4. CHI TIẾT PHỤ (GỌN TRONG 1 EXPANDER)
        with st.expander("📈 Xem biểu đồ bằng chứng 10 lớp & thông số truy vết chi tiết"):
            col_bar, col_info = st.columns([1.45, 1.0])
            with col_bar:
                fig_bar, ax_b = plt.subplots(figsize=(8.0, 3.6))
                y_pos = np.arange(len(CIFAR10_CLASSES))
                h_bar = 0.38
                ax_b.barh(y_pos + h_bar / 2, trace_adv["raw_global"], height=h_bar, color="#ef5350", alpha=0.88, label="Trước Masking")
                ax_b.barh(y_pos - h_bar / 2, trace_adv["masked_global"], height=h_bar, color="#2e7d32", alpha=0.92, label="Sau ROBUSTMASKING")
                ax_b.set_yticks(y_pos)
                ax_b.set_yticklabels(
                    [
                        f"[ĐÚNG] {c}" if idx == r_y else (f"[NHIỄU] {c}" if idx == atk_cls else c)
                        for idx, c in enumerate(CIFAR10_CLASSES)
                    ],
                    fontsize=9.2,
                )
                ax_b.invert_yaxis()
                ax_b.set_xlabel("Tổng bằng chứng (Clipped Local Logits)")
                ax_b.legend(loc="lower right", fontsize=8.5)
                ax_b.grid(axis="x", linestyle=":", alpha=0.5)
                plt.tight_layout()
                st.pyplot(fig_bar)
                plt.close(fig_bar)

            with col_info:
                raw_g = trace_adv["raw_global"]
                msk_g = trace_adv["masked_global"]
                true_after = float(msk_g[r_y])
                runner_after = float(max(msk_g[k] for k in range(len(CIFAR10_CLASSES)) if k != r_y))
                df_trace = pd.DataFrame(
                    [
                        {"Thông số": "Nhãn thật", "Giá trị": f"{CIFAR10_CLASSES[r_y]} (id={r_y})"},
                        {"Thông số": f"Cửa sổ DETECT trên '{atk_name}'", "Giá trị": f"({wr}, {wc}), cỡ {r_mask}×{r_mask}"},
                        {"Thông số": f"Bằng chứng '{atk_name}' trước → sau", "Giá trị": f"{raw_g[atk_cls]:.1f} → {msk_g[atk_cls]:.1f}"},
                        {"Thông số": "Bằng chứng lớp đúng trước → sau", "Giá trị": f"{raw_g[r_y]:.1f} → {msk_g[r_y]:.1f}"},
                        {"Thông số": "Biên độ lớp đúng còn lại", "Giá trị": f"{true_after - runner_after:+.1f}"},
                        {"Thông số": "Alg.2 (w chuẩn) / Lemma 2 (m)", "Giá trị": f"Case {result['cert_alg2']} / Case {result['cert_lemma2']}"},
                    ]
                )
                st.dataframe(df_trace, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: THỬ NGHIỆM MỞ RỘNG TRỰC TIẾP TRÊN ẢNH ĐANG CHỌN
# ==============================================================================
with tab_ext:
    st.subheader("🔬 Thử nghiệm Mở rộng trực tiếp trên ảnh đang chọn")
    st.caption(
        f"Ảnh hiện tại: `{sample_title}` · Nhãn thật: **{CIFAR10_CLASSES[true_label]}** · Thiết bị: `{models_bundle['device']}`"
    )

    ext_cache_key = (sample_title, int(true_label), float(thres))
    re_run_ext = st.button("🔄 Chạy lại 4 thử nghiệm mở rộng", type="primary", use_container_width=True)

    if re_run_ext or st.session_state.get("ext_cache_key") != ext_cache_key or "ext_run" not in st.session_state:
        with st.spinner("Đang chạy 4 thử nghiệm mở rộng trên ảnh hiện tại..."):
            st.session_state["ext_run"] = {
                "sample_title": sample_title,
                "true_label": true_label,
                "ext": run_extension_suite_on_image(
                    models_bundle=models_bundle,
                    img_clean_rgb=img_clean_rgb,
                    true_label=true_label,
                    thres=thres,
                    n_bench_runs=5,
                ),
            }
            st.session_state["ext_cache_key"] = ext_cache_key

    ext_bundle = st.session_state["ext_run"]
    ext = ext_bundle["ext"]
    ext_y = int(ext_bundle["true_label"])

    def _fmt_case(code: Optional[int]) -> str:
        if code is None:
            return "Chưa có ds_cifar.pth"
        if code == 2:
            return "✅ Case 2 (Bền vững)"
        if code == 1:
            return "⚠️ Case 1 (Bị phá)"
        return "❌ Case 0 (Sai sẵn)"

    col_e1, col_e2 = st.columns(2)
    with col_e1:
        st.markdown("#### 1. Tăng kích thước miếng dán (0,4% → 25%)")
        st.caption("Kiểm tra miếng dán lớn tới mức nào thì PatchGuard bị vỡ phòng thủ. (Toàn tập 10.000 ảnh: Mask-BN tụt 63,81% → 0,18%; Mask-DS tụt 69,15% → 0,00% tại 25%).")
        e1_df = pd.DataFrame(
            [
                {
                    "Cỡ Patch": f"{r['patch_pct']}% ({r['patch_px']}×{r['patch_px']})",
                    "Cửa sổ w": f"{r['w_bn']}×{r['w_bn']}",
                    "Mask-BN-17": _fmt_case(r["status_bn"]),
                    "Mask-DS (32 bands)": _fmt_case(r["status_ds"]),
                }
                for r in ext["e1_rows"]
            ]
        )
        st.dataframe(e1_df, use_container_width=True, hide_index=True)

        e1_vals = [[(r["status_bn"] if r["status_bn"] is not None else 0) for r in ext["e1_rows"]]]
        e1_lbls = ["Mask-BN-17"]
        if ext["has_ds"]:
            e1_vals.append([(r["status_ds"] if r["status_ds"] is not None else 0) for r in ext["e1_rows"]])
            e1_lbls.append("Mask-DS")
        fig_e1, ax_e1 = plt.subplots(figsize=(6.4, 2.2))
        ax_e1.imshow(np.array(e1_vals), cmap="RdYlGn", vmin=0, vmax=2, aspect="auto")
        ax_e1.set_xticks(range(len(ext["e1_rows"])))
        ax_e1.set_xticklabels([f"{r['patch_pct']}%" for r in ext["e1_rows"]], fontsize=9)
        ax_e1.set_yticks(range(len(e1_lbls)))
        ax_e1.set_yticklabels(e1_lbls, fontsize=9.5, fontweight="bold")
        for ri, row_v in enumerate(e1_vals):
            for ci, val_c in enumerate(row_v):
                txt_c = "Bền vững" if val_c == 2 else ("Bị phá" if val_c == 1 else "Sai sẵn")
                ax_e1.text(ci, ri, txt_c, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#111111")
        ax_e1.set_title("Khả năng phòng thủ khi tăng kích thước miếng dán", fontsize=10, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig_e1)
        plt.close(fig_e1)

    with col_e2:
        st.markdown("#### 2. Dùng mặt nạ che lớn hơn miếng dán thật (6×6 → 14×14)")
        st.caption("Khi người phòng thủ đặt khung che quá rộng (patch thật chỉ 6×6), phần đặc trưng đúng của ảnh bị xóa theo. (Toàn tập 10.000 ảnh: Clean 83,86% → 76,20%; PRA 47,32% → 17,87%).")
        e2_df = pd.DataFrame(
            [
                {
                    "Mặt nạ m×m": f"{r['mask_size']}×{r['mask_size']}",
                    "Kết quả": _fmt_case(r["status"]),
                    "Biên độ lớp đúng": f"{r['margin']:+.1f}",
                    "Dự đoán": CIFAR10_CLASSES[r["pred_clean"]],
                }
                for r in ext["e2_rows"]
            ]
        )
        st.dataframe(e2_df, use_container_width=True, hide_index=True)

        hm_true = np.clip(ext["clean_local_bn17"][:, :, ext_y], 0.0, np.inf)
        fig_e2, ax_e2 = plt.subplots(figsize=(5.4, 3.3))
        ax_e2.imshow(hm_true, cmap="viridis")
        status_map_e2 = {r["mask_size"]: r["status"] for r in ext["e2_rows"]}
        for m_sz, col_m, ls_m in [(6, "#00e5ff", "-"), (10, "#ffea00", "--"), (14, "#ff1744", ":")]:
            mr, mc = ext["e2_coords"][m_sz]
            ax_e2.add_patch(
                patches.Rectangle(
                    (mc - 0.5, mr - 0.5),
                    m_sz,
                    m_sz,
                    lw=2.2,
                    ec=col_m,
                    fc="none",
                    ls=ls_m,
                    label=f"Khung che {m_sz}×{m_sz} (Case {status_map_e2[m_sz]})",
                )
            )
        ax_e2.set_title(f"Khung che càng lớn càng xóa nhiều đặc trưng '{CIFAR10_CLASSES[ext_y]}'", fontsize=9.8, fontweight="bold")
        ax_e2.legend(loc="lower right", fontsize=8, framealpha=0.9)
        plt.tight_layout()
        st.pyplot(fig_e2)
        plt.close(fig_e2)

    st.divider()
    col_e3, col_rf = st.columns(2)

    with col_e3:
        st.markdown(f"#### 3. So sánh tốc độ xử lý 1 ảnh (`ms/ảnh` trên `{ext['device']}`)")
        lat_dict = ext["latency"]
        m_names = list(lat_dict.keys())
        m_vals = list(lat_dict.values())
        bar_cols = ["#475569", "#2563eb", "#16a34a", "#dc2626"][: len(m_names)]
        fig_e3, ax_e3 = plt.subplots(figsize=(6.0, 3.3))
        bars = ax_e3.bar(m_names, m_vals, color=bar_cols, width=0.55)
        for b, v in zip(bars, m_vals):
            ax_e3.text(b.get_x() + b.get_width() / 2, v + max(m_vals) * 0.02, f"{v:.2f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax_e3.set_ylabel("ms / ảnh")
        ax_e3.set_ylim(0, max(m_vals) * 1.2)
        ax_e3.grid(axis="y", linestyle=":", alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig_e3)
        plt.close(fig_e3)
        st.caption("Đo trực tiếp thời gian xử lý 1 ảnh trên máy hiện tại. (Trên Colab Tesla T4 chuẩn: Mask-BN chỉ mất **11,26 ms/ảnh**, nhanh gấp ~9,1× so với Mask-DS **102,10 ms/ảnh**).")

    with col_rf:
        st.markdown("#### 4. So sánh cỡ vùng nhìn (`BagNet-9` / `BagNet-17` / `BagNet-33`)")
        st.caption("Vùng nhìn (Receptive Field) càng nhỏ thì chống miếng dán càng tốt, nhưng độ chính xác ảnh sạch giảm. (Toàn tập 10.000 ảnh: BagNet-9 75,56%/51,66% · BagNet-17 83,86%/47,32% · BagNet-33 88,99%/42,75%).")
        rf_df = pd.DataFrame(
            [
                {
                    "Mô hình": r["model"],
                    "Vùng nhìn": r["rf_size"],
                    "Cửa sổ w": r["window_w"],
                    "Dự đoán sạch": f"{r['clean_pred']} ({r['clean_conf']:.1f}%)",
                    "Kết quả (2,4%)": _fmt_case(r["status_24pct"]),
                }
                for r in ext["rf_rows"]
            ]
        )
        st.dataframe(rf_df, use_container_width=True, hide_index=True)
        if len(ext["rf_rows"]) < 3:
            st.caption("💡 Chép thêm `bagnet9_192_cifar.pth`, `bagnet33_192_cifar.pth` và `ds_cifar.pth` vào `demo/checkpoints/` để bật đủ 3 mô hình.")

# ==============================================================================
# TAB 3: KẾT QUẢ THỰC NGHIỆM NHÓM 6
# ==============================================================================
with tab_results:
    st.subheader("Tổng hợp 40 lượt Thực nghiệm Chính thức trên Google Colab (Tesla T4)")
    section = st.selectbox(
        "Chọn bảng & biểu đồ cần xem:",
        [
            "1. Đối chiếu bài báo gốc vs Tái lập",
            "2. Mở rộng 1 — Tăng kích thước miếng dán (0,4% → 25%)",
            "3. Mở rộng 2 — Dùng mặt nạ che quá lớn (6×6 → 14×14)",
            "4. Mở rộng 3 — So sánh tốc độ xử lý (ms/ảnh trên Tesla T4)",
        ],
    )

    cfg_map = {
        "1. Đối chiếu bài báo gốc vs Tái lập": ("table1_original_vs_reproduced.csv", "fig1"),
        "2. Mở rộng 1 — Tăng kích thước miếng dán (0,4% → 25%)": ("table2_e1_patch_stress_test.csv", "fig2"),
        "3. Mở rộng 2 — Dùng mặt nạ che quá lớn (6×6 → 14×14)": ("table3_e2_overconservative_mask.csv", "fig3"),
        "4. Mở rộng 3 — So sánh tốc độ xử lý (ms/ảnh trên Tesla T4)": ("table4_e3_inference_latency.csv", "fig4"),
    }

    csv_name, fig_prefix = cfg_map[section]
    csv_path = os.path.join(TABLES_DIR, csv_name)
    if os.path.isfile(csv_path):
        st.dataframe(pd.read_csv(csv_path), use_container_width=True, hide_index=True)
    else:
        st.warning(f"Không tìm thấy bảng `{csv_path}`.")

    fig_path = _find_figure_by_prefix(fig_prefix)
    if fig_path is not None and os.path.isfile(fig_path):
        st.image(fig_path, use_container_width=True)
    else:
        st.warning(f"Không tìm thấy biểu đồ `{fig_prefix}*.png` trong `report/figures/`.")
