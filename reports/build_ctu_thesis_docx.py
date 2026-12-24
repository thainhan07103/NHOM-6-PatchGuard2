"""Build CTU Thesis-format Word report (.docx) from Markdown chapters.

Run locally from project root:
    pip install python-docx
    python reports/build_ctu_thesis_docx.py
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

REPORTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = REPORTS_DIR.parent
SECTIONS_DIR = REPORTS_DIR / "sections"
FIGURES_DIR = PROJECT_ROOT / "report" / "figures"
OUTPUT_DOCX = REPORTS_DIR / "Nhom6_PatchGuard_BaoCao_CTU.docx"

CHAPTER_FILES = [
    SECTIONS_DIR / "ch1_gioi_thieu.md",
    SECTIONS_DIR / "ch2_phuong_phap.md",
    SECTIONS_DIR / "ch3_tai_lap.md",
    SECTIONS_DIR / "ch4_mo_rong_demo.md",
    SECTIONS_DIR / "ch5_ket_luan.md",
]

INLINE_TOKEN_RE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
FIGURE_RE = re.compile(r"^\[FIGURE:([^|\]]+)\|([^\]]+)\]$")
ORDERED_LIST_RE = re.compile(r"^(\d+)\.\s+(.*)$")


def set_page_margins(section, left_cm=3.5, right_cm=2.0, top_cm=2.5, bottom_cm=2.5) -> None:
    """Configure A4 page dimensions and CTU thesis margins."""
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(left_cm)
    section.right_margin = Cm(right_cm)
    section.top_margin = Cm(top_cm)
    section.bottom_margin = Cm(bottom_cm)
    section.header_distance = Cm(1.25)
    section.footer_distance = Cm(1.25)


def add_page_border(section) -> None:
    """Add a clean double-line academic border on the cover page."""
    sect_pr = section._sectPr
    pg_borders = parse_xml(
        f'<w:pgBorders {nsdecls("w")} w:offsetFrom="page">'
        '  <w:top w:val="double" w:sz="12" w:space="24" w:color="1B365D"/>'
        '  <w:left w:val="double" w:sz="12" w:space="24" w:color="1B365D"/>'
        '  <w:bottom w:val="double" w:sz="12" w:space="24" w:color="1B365D"/>'
        '  <w:right w:val="double" w:sz="12" w:space="24" w:color="1B365D"/>'
        "</w:pgBorders>"
    )
    sect_pr.append(pg_borders)


def remove_page_border(section) -> None:
    """Remove any inherited page borders from non-cover sections."""
    sect_pr = section._sectPr
    for existing in sect_pr.findall(qn("w:pgBorders")):
        sect_pr.remove(existing)


def configure_page_number_format(section, fmt: str = "decimal", start: int = 1) -> None:
    """Set section page numbering format ('lowerRoman' or 'decimal') and start number."""
    sect_pr = section._sectPr
    for existing in sect_pr.findall(qn("w:pgNumType")):
        sect_pr.remove(existing)
    pg_num = OxmlElement("w:pgNumType")
    pg_num.set(qn("w:fmt"), fmt)
    pg_num.set(qn("w:start"), str(start))
    sect_pr.append(pg_num)


def add_centered_page_number_footer(section) -> None:
    """Insert dynamic PAGE field in the centered footer."""
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)

    run_begin = p.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    run_begin._r.append(fld_begin)

    run_instr = p.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    run_instr._r.append(instr)
    run_instr.font.name = "Times New Roman"
    run_instr.font.size = Pt(11)

    run_sep = p.add_run()
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    run_sep._r.append(fld_sep)

    run_val = p.add_run("1")
    run_val.font.name = "Times New Roman"
    run_val.font.size = Pt(11)

    run_end = p.add_run()
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run_end._r.append(fld_end)


def enable_update_fields_on_open(doc: Document) -> None:
    """Instruct Word to update TOC and page fields automatically when opened."""
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        update_fields = OxmlElement("w:updateFields")
        update_fields.set(qn("w:val"), "true")
        settings.append(update_fields)


def configure_base_styles(doc: Document) -> None:
    """Configure Times New Roman 13 pt and CTU heading hierarchy."""
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(13)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for level, size, bold, italic, space_before, space_after in [
        ("Heading 1", 15, True, False, 6, 12),
        ("Heading 2", 13.5, True, False, 10, 6),
        ("Heading 3", 13, True, True, 8, 4),
    ]:
        st = doc.styles[level]
        st.font.name = "Times New Roman"
        st.font.size = Pt(size)
        st.font.bold = bold
        st.font.italic = italic
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.paragraph_format.line_spacing = 1.25
        st.paragraph_format.space_before = Pt(space_before)
        st.paragraph_format.space_after = Pt(space_after)
        st.paragraph_format.keep_with_next = True


def add_inline_runs(paragraph, text: str, base_size_pt: float = 13.0, base_bold: bool = False) -> None:
    """Render **bold**, *italic*, and `code` spans cleanly into a paragraph."""
    pos = 0
    for match in INLINE_TOKEN_RE.finditer(text):
        if match.start() > pos:
            r = paragraph.add_run(text[pos : match.start()])
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size_pt)
            r.bold = base_bold
        token = match.group(0)
        if token.startswith("**") and token.endswith("**"):
            r = paragraph.add_run(token[2:-2])
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size_pt)
            r.bold = True
        elif token.startswith("*") and token.endswith("*"):
            r = paragraph.add_run(token[1:-1])
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size_pt)
            r.bold = base_bold
            r.italic = True
        elif token.startswith("`") and token.endswith("`"):
            r = paragraph.add_run(token[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(max(base_size_pt - 1.5, 9.5))
            r.bold = base_bold
        pos = match.end()

    if pos < len(text):
        r = paragraph.add_run(text[pos:])
        r.font.name = "Times New Roman"
        r.font.size = Pt(base_size_pt)
        r.bold = base_bold


def add_cover_page(doc: Document) -> None:
    """Build Section 0: CTU Thesis Cover Page."""
    sec0 = doc.sections[0]
    set_page_margins(sec0, left_cm=3.0, right_cm=2.0, top_cm=2.5, bottom_cm=2.5)
    add_page_border(sec0)

    def centered_line(text: str, size: float, bold: bool = False, italic: bool = False, space_after: float = 4, color=(0, 0, 0)):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.25
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)
        r.bold = bold
        r.italic = italic
        r.font.color.rgb = RGBColor(*color)
        return p

    centered_line("ĐẠI HỌC CẦN THƠ", 14, bold=True, space_after=2)
    centered_line("TRƯỜNG CÔNG NGHỆ THÔNG TIN VÀ TRUYỀN THÔNG", 14, bold=True, space_after=36)

    centered_line("BÁO CÁO BÀI TẬP NHÓM", 16, bold=True, space_after=6, color=(27, 54, 93))
    centered_line("CHUYÊN ĐỀ CHÍNH SÁCH VÀ QUẢN TRỊ AN NINH MẠNG (CTC003)", 13, bold=True, space_after=48)

    centered_line(
        "TÁI LẬP VÀ MỞ RỘNG CƠ CHẾ PHÒNG THỦ PATCHGUARD\nCHỐNG TẤN CÔNG ADVERSARIAL PATCH TRÊN CIFAR-10",
        17,
        bold=True,
        space_after=48,
        color=(27, 54, 93),
    )

    centered_line("NHÓM THỰC HIỆN: NHÓM 6", 13, bold=True, space_after=10)

    tbl = doc.add_table(rows=3, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    members = [
        ("1. Đặng Nguyễn Thái Nhân", "MSHV: M5125008"),
        ("2. Nguyễn Thị Minh Trí", "MSHV: M5125026"),
        ("3. Hồ Khải Minh", "MSHV: M5125017"),
    ]
    col_widths = [Cm(7.5), Cm(4.5)]
    for row_idx, (name, mshv) in enumerate(members):
        row = tbl.rows[row_idx]
        for col_idx, val in enumerate((name, mshv)):
            cell = row.cells[col_idx]
            cell.width = col_widths[col_idx]
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if col_idx == 0 else WD_ALIGN_PARAGRAPH.RIGHT
            r = p.add_run(val)
            r.font.name = "Times New Roman"
            r.font.size = Pt(13)

    # Remove borders on member table
    tbl_pr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '  <w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(borders)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(120)

    centered_line("Cần Thơ, năm 2026", 13, bold=True, space_after=0)


def add_front_heading(doc: Document, title: str, page_break: bool = True) -> None:
    """Add centered uppercase front-matter heading without numbering."""
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(12)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.font.name = "Times New Roman"
    r.font.size = Pt(15)
    r.bold = True


def add_toc_field(doc: Document) -> None:
    """Insert a Word TOC field spanning Heading 1–3."""
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    run._r.append(fld_begin)

    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = ' TOC \\o "1-3" \\h \\z \\u '
    run._r.append(instr)

    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    run._r.append(fld_sep)

    hint = p.add_run("(Nhấn chuột phải → Update Field hoặc mở bằng Microsoft Word để cập nhật số trang tự động)")
    hint.font.name = "Times New Roman"
    hint.font.size = Pt(11)
    hint.italic = True

    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_end)


def add_styled_table(doc: Document, headers: List[str], rows: List[List[str]], alignments: List[str]) -> None:
    """Render a clean academic table with shaded header and repeating header row."""
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"

    align_map = {
        "left": WD_ALIGN_PARAGRAPH.LEFT,
        "center": WD_ALIGN_PARAGRAPH.CENTER,
        "right": WD_ALIGN_PARAGRAPH.RIGHT,
    }

    # Header row
    hdr_row = tbl.rows[0]
    tr_pr = hdr_row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))
    tr_pr.append(OxmlElement("w:cantSplit"))

    for col_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[col_idx]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="E8EEF5"/>'))
        p = cell.paragraphs[0]
        p.alignment = align_map.get(alignments[col_idx], WD_ALIGN_PARAGRAPH.CENTER)
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.15
        add_inline_runs(p, h_text, base_size_pt=11.0, base_bold=True)

    # Data rows
    for row_idx, r_data in enumerate(rows):
        row = tbl.rows[row_idx + 1]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for col_idx, val in enumerate(r_data):
            cell = row.cells[col_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = align_map.get(alignments[col_idx], WD_ALIGN_PARAGRAPH.LEFT)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15
            add_inline_runs(p, val, base_size_pt=10.5, base_bold=False)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)


def add_front_matter(doc: Document) -> None:
    """Build Section 1: Roman-numbered Front Matter."""
    sec1 = doc.add_section()
    set_page_margins(sec1)
    remove_page_border(sec1)
    configure_page_number_format(sec1, fmt="lowerRoman", start=1)
    add_centered_page_number_footer(sec1)

    # 1. Lời cam đoan
    add_front_heading(doc, "LỜI CAM ĐOAN", page_break=False)
    p = doc.add_paragraph()
    add_inline_runs(
        p,
        "Nhóm 6 cam đoan báo cáo này là kết quả thực hiện nghiêm túc, trung thực của các thành viên trong khuôn khổ học phần Chuyên đề Chính sách và Quản trị An ninh mạng (CTC003) tại Đại học Cần Thơ. Toàn bộ số liệu thực nghiệm trên 40 lượt chạy tại Google Colab (NVIDIA Tesla T4), mã nguồn đối chiếu và bản vá lỗi hàm kiểm chứng đều được lưu vết minh bạch trong nhật ký và kho lưu trữ của nhóm; mọi tham khảo từ bài báo gốc PatchGuard (Xiang et al., 2021) và các công trình liên quan đều được trích dẫn đầy đủ.",
    )

    # 2. Tóm tắt Việt - Anh
    add_front_heading(doc, "TÓM TẮT")
    p = doc.add_paragraph()
    add_inline_runs(
        p,
        "Tấn công miếng dán đối kháng (*adversarial patch*) cho phép kẻ tấn công thay đổi tùy ý một vùng ảnh cục bộ nhỏ để đánh lừa mạng nơ-ron tích chập mà không cần can thiệp toàn ảnh. Báo cáo này trình bày kết quả tái lập độc lập và mở rộng có đối chứng cơ chế phòng thủ có chứng minh toán học **PatchGuard** trên trọn bộ 10.000 ảnh kiểm thử của tập dữ liệu CIFAR-10 (Python 3.13.16, PyTorch 2.14.1+cu130, GPU Tesla T4). Kết quả tái lập xác nhận chính xác các cấu hình trọng tâm `Mask-BN` (84,50% Clean / 63,81% PRA tại patch 0,4%; 83,86 ± 0,00% / 47,32 ± 0,00% tại patch 2,4%) và `Mask-DS` (84,71% / 69,15% và 84,59% / 57,71%) với sai lệch tuyệt đối ≤ 0,05 điểm phần trăm so với công bố gốc, đồng thời làm rõ nguyên nhân sai lệch ở `CBN` do kho lưu trữ công khai chỉ cung cấp *checkpoint* huấn luyện đối kháng. Qua 26 lượt mở rộng E1–E3 và khảo sát vùng tiếp nhận (*BagNet-9/17/33*), nhóm phát hiện và vá hai lỗi `NameError` cùng phép chia 0/0 tại `utils/defense_utils.py` (dòng 318, 325), xác định ngưỡng gãy chứng minh tại patch 25,0% và chỉ ra nghịch lý tốc độ: `Mask-BN-17` suy luận đơn ảnh nhanh gấp 9,1 lần `Mask-DS` (11,26 ms so với 102,10 ms) nhưng kiểm chứng ngoại tuyến chậm hơn gần 4 lần (597 s so với 151 s). Ngoài ra, nhóm đã hoàn thiện hệ thống demo trực quan trên Colab và Streamlit.",
    )
    pk = doc.add_paragraph()
    add_inline_runs(pk, "**Từ khóa:** Adversarial Patch, PatchGuard, Provable Robustness, Small Receptive Field, CIFAR-10.")

    add_front_heading(doc, "ABSTRACT", page_break=False)
    pa = doc.add_paragraph()
    add_inline_runs(
        pa,
        "Adversarial patch attacks enable an adversary to arbitrarily corrupt a localized image region and mislead convolutional neural networks. This report presents an independent reproduction and controlled extension of **PatchGuard**, a provably robust defense framework, across all 10,000 CIFAR-10 test images (Python 3.13.16, PyTorch 2.14.1+cu130, NVIDIA Tesla T4). Our reproduction matches the original paper within ≤ 0.05 percentage points for `Mask-BN` (84.50% Clean / 63.81% PRA at 0.4% patch; 83.86 ± 0.00% / 47.32 ± 0.00% at 2.4% patch) and `Mask-DS` (84.71% / 69.15% and 84.59% / 57.71%), while explaining the `CBN` discrepancy via the absence of a conventionally trained public checkpoint. Across 26 extension runs (E1–E3) and receptive-field ablation (`BagNet-9/17/33`), we fix two `NameError` and `0/0` division bugs in `utils/defense_utils.py` (lines 318, 325), establish certification breakdown at 25.0% patch area, and uncover a speed paradox: `Mask-BN-17` is 9.1× faster in single-image inference (11.26 ms vs. 102.10 ms) yet ~4× slower in offline certification (597 s vs. 151 s). An interactive Colab and Streamlit demo completes the deliverable.",
    )
    pka = doc.add_paragraph()
    add_inline_runs(pka, "**Keywords:** Adversarial Patch, PatchGuard, Provable Robustness, Small Receptive Field, CIFAR-10.")

    # 3. Mục lục
    add_front_heading(doc, "MỤC LỤC")
    add_toc_field(doc)

    # 4. Danh mục Bảng & Hình ảnh
    add_front_heading(doc, "DANH MỤC BẢNG VÀ HÌNH ẢNH")
    p_tbl_hdr = doc.add_paragraph()
    add_inline_runs(p_tbl_hdr, "**Danh mục bảng**")
    tables_list = [
        ("Bảng 1.1", "Phân công thực hiện của Nhóm 6", "Chương 1"),
        ("Bảng 2.1", "Thông số cấu hình thực nghiệm PatchGuard trên CIFAR-10", "Chương 2"),
        ("Bảng 3.1", "So sánh kết quả bài báo gốc và tái lập trên CIFAR-10", "Chương 3"),
        ("Bảng 3.2", "Ảnh hưởng của kích thước trường tiếp nhận trên CIFAR-10 (patch 2,4%, seed 42)", "Chương 3"),
        ("Bảng 4.1", "Kết quả thực nghiệm mở rộng E1 trên CIFAR-10", "Chương 4"),
        ("Bảng 4.2", "Ảnh hưởng của mặt nạ quá bảo thủ trên Mask-BN (w=6)", "Chương 4"),
        ("Bảng 4.3", "Độ trễ suy luận đơn ảnh của các mô hình trên Tesla T4", "Chương 4"),
    ]
    add_styled_table(doc, ["Ký hiệu", "Tên bảng", "Vị trí"], [list(x) for x in tables_list], ["center", "left", "center"])

    p_fig_hdr = doc.add_paragraph()
    add_inline_runs(p_fig_hdr, "**Danh mục hình ảnh**")
    figs_list = [
        ("Hình 3.1", "So sánh Clean Accuracy và PRA giữa bài báo gốc và kết quả tái lập trên CIFAR-10", "Chương 3"),
        ("Hình 4.1", "Suy giảm PRA theo kích thước patch (E1) và đánh đổi trường tiếp nhận (RF Ablation)", "Chương 4"),
        ("Hình 4.2", "Ảnh hưởng của mặt nạ quá bảo thủ lên Clean Accuracy và PRA (E2)", "Chương 4"),
        ("Hình 4.3", "So sánh độ trễ suy luận đơn ảnh (GPU và CPU) giữa các phương pháp phòng thủ (E3)", "Chương 4"),
    ]
    add_styled_table(doc, ["Ký hiệu", "Tên hình", "Vị trí"], [list(x) for x in figs_list], ["center", "left", "center"])

    # 5. Danh mục Từ viết tắt
    add_front_heading(doc, "DANH MỤC TỪ VIẾT TẮT")
    abbr_rows = [
        ["CBN", "Clipped BagNet (Mạng BagNet cắt ngưỡng đặc trưng)"],
        ["CNN", "Convolutional Neural Network (Mạng nơ-ron tích chập)"],
        ["DS", "De-randomized Smoothing (Làm trơn phi ngẫu nhiên)"],
        ["IBP", "Interval Bound Propagation (Lan truyền cận khoảng)"],
        ["Mask-BN", "PatchGuard kết hợp kiến trúc BagNet và Robust Masking"],
        ["Mask-DS", "PatchGuard kết hợp De-randomized Smoothing và Robust Masking"],
        ["PGD", "Projected Gradient Descent (Thuật toán tấn công lặp theo gradient)"],
        ["PRA", "Provable Robust Accuracy (Độ chính xác bền vững chứng minh được)"],
        ["RF", "Receptive Field (Trường tiếp nhận / Vùng cảm nhận)"],
    ]
    add_styled_table(doc, ["Từ viết tắt", "Giải thích đầy đủ"], abbr_rows, ["center", "left"])


def parse_markdown_table(lines: List[str], start_idx: int) -> Tuple[List[str], List[List[str]], List[str], int]:
    """Parse a GitHub-style Markdown table starting at start_idx."""
    def split_row(line: str) -> List[str]:
        return [c.strip() for c in line.strip().strip("|").split("|")]

    headers = split_row(lines[start_idx])
    sep_cells = split_row(lines[start_idx + 1])
    alignments: List[str] = []
    for cell in sep_cells:
        if cell.startswith(":") and cell.endswith(":"):
            alignments.append("center")
        elif cell.endswith(":"):
            alignments.append("right")
        else:
            alignments.append("left")
    while len(alignments) < len(headers):
        alignments.append("left")

    rows: List[List[str]] = []
    idx = start_idx + 2
    while idx < len(lines) and lines[idx].strip().startswith("|"):
        row_cells = split_row(lines[idx])
        while len(row_cells) < len(headers):
            row_cells.append("")
        rows.append(row_cells[: len(headers)])
        idx += 1
    return headers, rows, alignments, idx


def render_chapter_markdown(doc: Document, md_path: Path, is_first_chapter: bool) -> None:
    """Parse a chapter Markdown file and append formatted Word elements."""
    lines = md_path.read_text(encoding="utf-8").splitlines()
    idx = 0
    in_references = False

    while idx < len(lines):
        raw = lines[idx]
        line = raw.strip()

        if not line:
            idx += 1
            continue

        # Heading 1 (# CHƯƠNG X: ... or # TÀI LIỆU THAM KHẢO)
        if line.startswith("# "):
            title = line[2:].strip()
            in_references = "TÀI LIỆU THAM KHẢO" in title.upper()
            if not is_first_chapter or in_references:
                doc.add_page_break()
            is_first_chapter = False
            p = doc.add_paragraph(style="Heading 1")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(title)
            r.font.name = "Times New Roman"
            r.font.size = Pt(15)
            r.bold = True
            idx += 1
            continue

        # Heading 2
        if line.startswith("## "):
            p = doc.add_paragraph(style="Heading 2")
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            add_inline_runs(p, line[3:].strip(), base_size_pt=13.5, base_bold=True)
            idx += 1
            continue

        # Heading 3
        if line.startswith("### "):
            p = doc.add_paragraph(style="Heading 3")
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            add_inline_runs(p, line[4:].strip(), base_size_pt=13.0, base_bold=True)
            idx += 1
            continue

        # Figure marker
        fig_match = FIGURE_RE.match(line)
        if fig_match:
            img_name, caption = fig_match.group(1).strip(), fig_match.group(2).strip()
            img_path = FIGURES_DIR / img_name
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.space_before = Pt(6)
            p_img.paragraph_format.space_after = Pt(4)
            p_img.paragraph_format.keep_with_next = True
            if img_path.is_file():
                p_img.add_run().add_picture(str(img_path), width=Cm(15.0))
            else:
                r_err = p_img.add_run(f"[Thiếu hình: {img_path}]")
                r_err.italic = True

            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_cap.paragraph_format.space_before = Pt(0)
            p_cap.paragraph_format.space_after = Pt(8)
            add_inline_runs(p_cap, f"*{caption}*", base_size_pt=11.5)
            idx += 1
            continue

        # Markdown table
        if line.startswith("|") and idx + 1 < len(lines) and "---" in lines[idx + 1]:
            headers, rows, alignments, next_idx = parse_markdown_table(lines, idx)
            add_styled_table(doc, headers, rows, alignments)
            idx = next_idx
            continue

        # Table caption (**Bảng X.Y:** ...)
        if line.startswith("**Bảng "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            add_inline_runs(p, line, base_size_pt=12.0)
            idx += 1
            continue

        # Bullet list
        if line.startswith("- "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.75)
            p.paragraph_format.first_line_indent = Cm(-0.35)
            p.paragraph_format.space_after = Pt(4)
            add_inline_runs(p, "•  " + line[2:].strip(), base_size_pt=13.0)
            idx += 1
            continue

        # Ordered list
        ord_match = ORDERED_LIST_RE.match(line)
        if ord_match:
            num, content = ord_match.group(1), ord_match.group(2)
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.85)
            p.paragraph_format.first_line_indent = Cm(-0.45)
            p.paragraph_format.space_after = Pt(4)
            add_inline_runs(p, f"{num}. {content}", base_size_pt=13.0)
            idx += 1
            continue

        # Normal paragraph (or APA hanging indent in References)
        p = doc.add_paragraph()
        if in_references:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.left_indent = Cm(1.27)
            p.paragraph_format.first_line_indent = Cm(-1.27)
            p.paragraph_format.space_after = Pt(6)
            add_inline_runs(p, line, base_size_pt=12.0)
        else:
            add_inline_runs(p, line, base_size_pt=13.0)
        idx += 1


def build_docx() -> Path:
    """Assemble the complete CTU Thesis Word document."""
    doc = Document()
    configure_base_styles(doc)
    enable_update_fields_on_open(doc)

    # Section 0: Cover page (no page number)
    add_cover_page(doc)

    # Section 1: Front matter (Roman numerals i, ii, ...)
    add_front_matter(doc)

    # Section 2: Body chapters (Arabic numerals 1, 2, ...)
    sec2 = doc.add_section()
    set_page_margins(sec2)
    remove_page_border(sec2)
    configure_page_number_format(sec2, fmt="decimal", start=1)
    add_centered_page_number_footer(sec2)

    for i, ch_path in enumerate(CHAPTER_FILES):
        if not ch_path.is_file():
            raise FileNotFoundError(f"Missing chapter file: {ch_path}")
        render_chapter_markdown(doc, ch_path, is_first_chapter=(i == 0))

    OUTPUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUTPUT_DOCX))
    print(f"[OK] Saved CTU Thesis report to: {OUTPUT_DOCX}")
    return OUTPUT_DOCX


if __name__ == "__main__":
    build_docx()
