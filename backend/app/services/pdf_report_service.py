"""
Offline Academic PDF Report Generator for SignalML.

Produces publication-grade A4 PDF documents using pure Python + ReportLab
(100% offline, no external network calls, no WeasyPrint) with:
  - Full Unicode support (DejaVu Sans / Serif / Mono TTF) for Turkish
    characters (ğ, Ğ, ş, Ş, ı, İ, ö, Ö, ü, Ü, ç, Ç) and math/typographic
    symbols (×, ·, —, ±, ≥, ≤).
  - Running academic headers and footers with total page count (Page X / Y
    or Sayfa X / Y).
  - Embedded vector Lineage DAG diagrams and Training History loss curves.
  - Methods & Provenance PDF (`render_methods_pdf`) and 11-section
    Experiment Record PDF (`render_experiment_record_pdf`).
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape as _xml_escape

try:
    from reportlab.graphics.shapes import (
        Circle,
        Drawing,
        Line,
        Polygon,
        PolyLine,
        Rect,
        String,
    )
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.platypus import (
        HRFlowable,
        KeepTogether,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False
    A4 = (595.27, 841.89)
    Circle = Drawing = Line = Polygon = PolyLine = Rect = String = Any  # type: ignore
    colors = None  # type: ignore
    TA_CENTER = TA_LEFT = TA_RIGHT = 0
    ParagraphStyle = getSampleStyleSheet = None  # type: ignore
    pdfmetrics = TTFont = rl_canvas = None  # type: ignore
    HRFlowable = KeepTogether = Paragraph = SimpleDocTemplate = Spacer = Table = TableStyle = Any  # type: ignore

# ---------------------------------------------------------------------------
# Page geometry & Palette
# ---------------------------------------------------------------------------

PAGE_WIDTH, PAGE_HEIGHT = A4  # 595.27 x 841.89 pt
MARGIN_LEFT = 40.0
MARGIN_RIGHT = 40.0
MARGIN_TOP = 52.0
MARGIN_BOTTOM = 52.0
CONTENT_WIDTH = PAGE_WIDTH - MARGIN_LEFT - MARGIN_RIGHT  # ~515.27 pt

if REPORTLAB_AVAILABLE:
    COLOR_SLATE_900 = colors.HexColor("#0f172a")
    COLOR_SLATE_800 = colors.HexColor("#1e293b")
    COLOR_SLATE_700 = colors.HexColor("#334155")
    COLOR_SLATE_600 = colors.HexColor("#475569")
    COLOR_SLATE_500 = colors.HexColor("#64748b")
    COLOR_SLATE_400 = colors.HexColor("#94a3b8")
    COLOR_SLATE_300 = colors.HexColor("#cbd5e1")
    COLOR_SLATE_200 = colors.HexColor("#e2e8f0")
    COLOR_SLATE_100 = colors.HexColor("#f1f5f9")
    COLOR_SLATE_50 = colors.HexColor("#f8fafc")
    COLOR_ACCENT = colors.HexColor("#0090ff")
    COLOR_ACCENT_SOFT = colors.HexColor("#eff6ff")
    COLOR_GREEN = colors.HexColor("#30a46c")
    COLOR_RED = colors.HexColor("#e5484d")
    COLOR_WHITE = colors.white
else:
    COLOR_SLATE_900 = COLOR_SLATE_800 = COLOR_SLATE_700 = COLOR_SLATE_600 = None
    COLOR_SLATE_500 = COLOR_SLATE_400 = COLOR_SLATE_300 = COLOR_SLATE_200 = None
    COLOR_SLATE_100 = COLOR_SLATE_50 = COLOR_ACCENT = COLOR_ACCENT_SOFT = None
    COLOR_GREEN = COLOR_RED = COLOR_WHITE = None

NODE_KIND_COLORS: Dict[str, str] = {
    "raw_file": "#80838d",
    "raw_dataset": "#0090ff",
    "signal_processing": "#00b8d9",
    "signal_processed": "#00b8d9",
    "split": "#f76b15",
    "balance": "#ffc53d",
    "balanced": "#ffc53d",
    "shuffle": "#12a594",
    "shuffled": "#12a594",
    "workflow_dataset": "#0ea5e9",
    "model": "#8e4ec6",
    "training_run": "#b066ff",
    "feature_extraction": "#30a46c",
    "feature_dataset": "#218358",
    "clustering": "#e5484d",
    "subclustering": "#ff6369",
    "merged_clustering": "#d6409f",
}

# ---------------------------------------------------------------------------
# Unicode Font Registration
# ---------------------------------------------------------------------------

_DEJAVU_DIR = Path("/usr/share/fonts/truetype/dejavu")
_FONTS_REGISTERED = False

FONT_SANS = "Helvetica"
FONT_SANS_BOLD = "Helvetica-Bold"
FONT_SERIF = "Times-Roman"
FONT_SERIF_BOLD = "Times-Bold"
FONT_MONO = "Courier"
FONT_MONO_BOLD = "Courier-Bold"


def _register_unicode_fonts() -> None:
    """Register DejaVu TTF fonts when present, with graceful fallback."""
    global _FONTS_REGISTERED
    global FONT_SANS, FONT_SANS_BOLD, FONT_SERIF, FONT_SERIF_BOLD, FONT_MONO, FONT_MONO_BOLD

    if _FONTS_REGISTERED:
        return

    candidates = [
        ("DejaVuSans", "DejaVuSans.ttf"),
        ("DejaVuSans-Bold", "DejaVuSans-Bold.ttf"),
        ("DejaVuSerif", "DejaVuSerif.ttf"),
        ("DejaVuSerif-Bold", "DejaVuSerif-Bold.ttf"),
        ("DejaVuSansMono", "DejaVuSansMono.ttf"),
        ("DejaVuSansMono-Bold", "DejaVuSansMono-Bold.ttf"),
    ]

    registered: set = set()
    for font_name, filename in candidates:
        fpath = _DEJAVU_DIR / filename
        if fpath.is_file():
            try:
                pdfmetrics.registerFont(TTFont(font_name, str(fpath)))
                registered.add(font_name)
            except Exception:
                pass

    if "DejaVuSans" in registered:
        FONT_SANS = "DejaVuSans"
        FONT_SANS_BOLD = "DejaVuSans-Bold" if "DejaVuSans-Bold" in registered else "DejaVuSans"
        try:
            pdfmetrics.registerFontFamily(
                "DejaVuSans",
                normal=FONT_SANS,
                bold=FONT_SANS_BOLD,
                italic=FONT_SANS,
                boldItalic=FONT_SANS_BOLD,
            )
        except Exception:
            pass

    if "DejaVuSerif" in registered:
        FONT_SERIF = "DejaVuSerif"
        FONT_SERIF_BOLD = "DejaVuSerif-Bold" if "DejaVuSerif-Bold" in registered else "DejaVuSerif"
        try:
            pdfmetrics.registerFontFamily(
                "DejaVuSerif",
                normal=FONT_SERIF,
                bold=FONT_SERIF_BOLD,
                italic=FONT_SERIF,
                boldItalic=FONT_SERIF_BOLD,
            )
        except Exception:
            pass

    if "DejaVuSansMono" in registered:
        FONT_MONO = "DejaVuSansMono"
        FONT_MONO_BOLD = "DejaVuSansMono-Bold" if "DejaVuSansMono-Bold" in registered else "DejaVuSansMono"
        try:
            pdfmetrics.registerFontFamily(
                "DejaVuSansMono",
                normal=FONT_MONO,
                bold=FONT_MONO_BOLD,
                italic=FONT_MONO,
                boldItalic=FONT_MONO_BOLD,
            )
        except Exception:
            pass

    _FONTS_REGISTERED = True


# ---------------------------------------------------------------------------
# Localization & Helpers
# ---------------------------------------------------------------------------

_STAGE_LABELS_EN: Dict[str, str] = {
    "raw_file": "Raw Source File",
    "raw_dataset": "Raw Dataset",
    "signal_processing": "Signal Processing",
    "signal_processed": "Signal Processing",
    "split": "Dataset Split",
    "balance": "Dataset Balancing",
    "balanced": "Dataset Balancing",
    "shuffle": "Dataset Shuffle",
    "shuffled": "Dataset Shuffle",
    "workflow_dataset": "Workflow Dataset",
    "model": "Model Architecture",
    "training_run": "Model Training",
    "feature_extraction": "Feature Extraction",
    "feature_dataset": "Feature Dataset",
    "clustering": "Clustering",
    "subclustering": "Sub-Clustering",
    "merged_clustering": "Merged Clustering",
}

_STAGE_LABELS_TR: Dict[str, str] = {
    "raw_file": "Ham Kaynak Dosya",
    "raw_dataset": "Ham Veri Seti",
    "signal_processing": "Sinyal İşleme",
    "signal_processed": "Sinyal İşleme",
    "split": "Veri Seti Bölme",
    "balance": "Veri Seti Dengeleme",
    "balanced": "Veri Seti Dengeleme",
    "shuffle": "Veri Seti Karıştırma",
    "shuffled": "Veri Seti Karıştırma",
    "workflow_dataset": "İş Akışı Veri Seti",
    "model": "Model Mimarisi",
    "training_run": "Model Eğitimi",
    "feature_extraction": "Özellik Çıkarımı",
    "feature_dataset": "Özellik Veri Seti",
    "clustering": "Kümeleme",
    "subclustering": "Alt Kümeleme",
    "merged_clustering": "Birleştirilmiş Kümeleme",
}

_STAGE_SHORT_EN: Dict[int, str] = {
    0: "Raw File",
    1: "Raw Data",
    2: "Preproc",
    3: "Model",
    4: "Training",
    5: "Features",
    6: "Clustering",
    7: "Sub-Clust",
    8: "Merged",
}

_STAGE_SHORT_TR: Dict[int, str] = {
    0: "Ham Dosya",
    1: "Ham Veri",
    2: "Ön İşleme",
    3: "Model",
    4: "Eğitim",
    5: "Özellikler",
    6: "Kümeleme",
    7: "Alt Küme",
    8: "Birleşik",
}

_EXPERIMENT_SECTIONS: List[Tuple[str, str, str]] = [
    ("dataset_provenance", "1. Dataset Provenance", "1. Veri Seti Kökeni (Dataset Provenance)"),
    ("preprocessing_configuration", "2. Preprocessing Configuration", "2. Ön İşleme Yapılandırması (Preprocessing Configuration)"),
    ("model_architecture", "3. Model Architecture", "3. Model Mimarisi (Model Architecture)"),
    ("training_configuration", "4. Training Configuration", "4. Eğitim Yapılandırması (Training Configuration)"),
    ("training_history", "5. Training History", "5. Eğitim Geçmişi (Training History)"),
    ("model_artifact", "6. Model Artifact", "6. Model Artefaktı (Model Artifact)"),
    ("feature_extraction", "7. Feature Extraction", "7. Özellik Çıkarımı (Feature Extraction)"),
    ("dimensionality_reduction", "8. Dimensionality Reduction", "8. Boyut İndirgeme (Dimensionality Reduction)"),
    ("clustering_configuration", "9. Clustering Configuration", "9. Kümeleme Yapılandırması (Clustering Configuration)"),
    ("evaluation", "10. Evaluation", "10. Değerlendirme (Evaluation)"),
    ("execution_environment", "11. Execution Environment", "11. Çalışma Ortamı (Execution Environment)"),
]


def _normalize_lang(lang: Optional[str]) -> str:
    return "tr" if str(lang or "en").strip().lower().startswith("tr") else "en"


def _stage_label(kind: str, lang: str = "en") -> str:
    tbl = _STAGE_LABELS_TR if _normalize_lang(lang) == "tr" else _STAGE_LABELS_EN
    return tbl.get(kind, str(kind or "").replace("_", " ").title() or "—")


def _stage_short_label(stage_num: int, lang: str = "en") -> str:
    tbl = _STAGE_SHORT_TR if _normalize_lang(lang) == "tr" else _STAGE_SHORT_EN
    if stage_num in tbl:
        return tbl[stage_num]
    return f"Aşama {stage_num}" if _normalize_lang(lang) == "tr" else f"Stage {stage_num}"


_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _esc(val: Any) -> str:
    """Safely XML-escape any dynamic value for ReportLab Paragraph."""
    if val is None:
        return "—"
    s = _CTRL_RE.sub("", str(val))
    return _xml_escape(s)


def _truncate(text: Any, max_chars: int) -> str:
    s = _CTRL_RE.sub("", str(text or "")).strip()
    if max_chars <= 1:
        return s[:max_chars]
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 1].rstrip() + "…"


def _format_value(val: Any, max_len: int = 220) -> str:
    """Format scalars, lists, and dicts into clean human-readable strings."""
    if val is None:
        return "—"
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        if not math.isfinite(val):
            return str(val)
        if val == 0.0:
            return "0"
        if abs(val) < 1e-4 or abs(val) >= 1e6:
            return f"{val:.4e}"
        return f"{val:.6g}"
    if isinstance(val, (list, tuple)):
        if not val:
            return "[]"
        if all(not isinstance(x, (dict, list, tuple)) for x in val):
            joined = ", ".join(_format_value(x, max_len=60) for x in val[:16])
            if len(val) > 16:
                joined += f", … (+{len(val) - 16})"
            return _truncate(joined, max_len)
        try:
            return _truncate(json.dumps(val, ensure_ascii=False), max_len)
        except Exception:
            return _truncate(str(val), max_len)
    if isinstance(val, dict):
        if not val:
            return "{}"
        parts = [f"{k}={_format_value(v, max_len=60)}" for k, v in list(val.items())[:10]]
        if len(val) > 10:
            parts.append(f"… (+{len(val) - 10})")
        return _truncate(", ".join(parts), max_len)
    return _truncate(str(val), max_len)


def _humanize_key(key: str) -> str:
    return str(key or "").replace("_", " ").strip().title()


def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# ---------------------------------------------------------------------------
# Styles & Numbered Canvas
# ---------------------------------------------------------------------------

def _build_styles() -> Dict[str, ParagraphStyle]:
    _register_unicode_fonts()
    base = getSampleStyleSheet()
    return {
        "doc_title": ParagraphStyle(
            "DocTitle",
            parent=base["Normal"],
            fontName=FONT_SERIF_BOLD,
            fontSize=17,
            leading=21,
            textColor=COLOR_SLATE_900,
            spaceAfter=3,
        ),
        "doc_subtitle": ParagraphStyle(
            "DocSubtitle",
            parent=base["Normal"],
            fontName=FONT_SANS,
            fontSize=10,
            leading=13.5,
            textColor=COLOR_SLATE_600,
            spaceAfter=6,
        ),
        "h1": ParagraphStyle(
            "Heading1Academic",
            parent=base["Normal"],
            fontName=FONT_SERIF_BOLD,
            fontSize=12.5,
            leading=16,
            textColor=COLOR_SLATE_900,
            spaceBefore=12,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "Heading2Academic",
            parent=base["Normal"],
            fontName=FONT_SANS_BOLD,
            fontSize=9.8,
            leading=13,
            textColor=COLOR_SLATE_800,
            spaceBefore=8,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "Heading3Academic",
            parent=base["Normal"],
            fontName=FONT_SANS_BOLD,
            fontSize=8.6,
            leading=11.5,
            textColor=COLOR_SLATE_700,
            spaceBefore=5,
            spaceAfter=2,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "BodyAcademic",
            parent=base["Normal"],
            fontName=FONT_SANS,
            fontSize=8.4,
            leading=11.8,
            textColor=COLOR_SLATE_800,
            spaceAfter=4,
        ),
        "muted": ParagraphStyle(
            "MutedAcademic",
            parent=base["Normal"],
            fontName=FONT_SANS,
            fontSize=8.0,
            leading=11,
            textColor=COLOR_SLATE_500,
            spaceAfter=3,
        ),
        "th": ParagraphStyle(
            "TableHeader",
            parent=base["Normal"],
            fontName=FONT_SANS_BOLD,
            fontSize=7.4,
            leading=9.6,
            textColor=COLOR_WHITE,
            alignment=TA_LEFT,
        ),
        "th_right": ParagraphStyle(
            "TableHeaderRight",
            parent=base["Normal"],
            fontName=FONT_SANS_BOLD,
            fontSize=7.4,
            leading=9.6,
            textColor=COLOR_WHITE,
            alignment=TA_RIGHT,
        ),
        "td": ParagraphStyle(
            "TableCell",
            parent=base["Normal"],
            fontName=FONT_SANS,
            fontSize=7.3,
            leading=9.6,
            textColor=COLOR_SLATE_800,
            alignment=TA_LEFT,
        ),
        "td_bold": ParagraphStyle(
            "TableCellBold",
            parent=base["Normal"],
            fontName=FONT_SANS_BOLD,
            fontSize=7.3,
            leading=9.6,
            textColor=COLOR_SLATE_900,
            alignment=TA_LEFT,
        ),
        "td_right": ParagraphStyle(
            "TableCellRight",
            parent=base["Normal"],
            fontName=FONT_SANS,
            fontSize=7.3,
            leading=9.6,
            textColor=COLOR_SLATE_800,
            alignment=TA_RIGHT,
        ),
        "td_mono": ParagraphStyle(
            "TableCellMono",
            parent=base["Normal"],
            fontName=FONT_MONO,
            fontSize=6.9,
            leading=9.2,
            textColor=COLOR_SLATE_800,
            alignment=TA_LEFT,
        ),
        "kpi_label": ParagraphStyle(
            "KpiLabel",
            parent=base["Normal"],
            fontName=FONT_SANS_BOLD,
            fontSize=6.8,
            leading=8.8,
            textColor=COLOR_SLATE_500,
            alignment=TA_LEFT,
        ),
        "kpi_value": ParagraphStyle(
            "KpiValue",
            parent=base["Normal"],
            fontName=FONT_SANS_BOLD,
            fontSize=10.0,
            leading=12.5,
            textColor=COLOR_SLATE_900,
            alignment=TA_LEFT,
        ),
    }


_CanvasBase = rl_canvas.Canvas if REPORTLAB_AVAILABLE else object


class NumberedCanvas(_CanvasBase):
    """Canvas with running academic header, footer, and Page X / Y counter."""

    doc_title: str = "SignalML Report"
    entity_name: str = ""
    timestamp_utc: str = ""
    lang: str = "en"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: List[Dict[str, Any]] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(num_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, page_count: int) -> None:
        _register_unicode_fonts()
        self.saveState()

        # Running Header
        header_y = PAGE_HEIGHT - 30.0
        self.setFont(FONT_SANS_BOLD, 7.8)
        self.setFillColor(COLOR_SLATE_700)
        self.drawString(MARGIN_LEFT, header_y, _truncate(self.doc_title, 58))

        if self.entity_name:
            self.setFont(FONT_SANS, 7.5)
            self.setFillColor(COLOR_SLATE_500)
            self.drawRightString(PAGE_WIDTH - MARGIN_RIGHT, header_y, _truncate(self.entity_name, 48))

        # Thin accent line under header
        line_y = PAGE_HEIGHT - 36.0
        self.setStrokeColor(COLOR_ACCENT)
        self.setLineWidth(1.2)
        self.line(MARGIN_LEFT, line_y, MARGIN_LEFT + 64.0, line_y)
        self.setStrokeColor(COLOR_SLATE_300)
        self.setLineWidth(0.5)
        self.line(MARGIN_LEFT + 64.0, line_y, PAGE_WIDTH - MARGIN_RIGHT, line_y)

        # Running Footer
        footer_line_y = 36.0
        self.setStrokeColor(COLOR_SLATE_300)
        self.setLineWidth(0.5)
        self.line(MARGIN_LEFT, footer_line_y, PAGE_WIDTH - MARGIN_RIGHT, footer_line_y)

        footer_y = 24.0
        ts = self.timestamp_utc or _utc_now_str()
        self.setFont(FONT_SANS, 7.2)
        self.setFillColor(COLOR_SLATE_500)
        self.drawString(MARGIN_LEFT, footer_y, f"SignalML Academic Report · {ts}")

        is_tr = _normalize_lang(self.lang) == "tr"
        page_label = f"Sayfa {self._pageNumber} / {page_count}" if is_tr else f"Page {self._pageNumber} / {page_count}"
        self.setFont(FONT_SANS_BOLD, 7.2)
        self.setFillColor(COLOR_SLATE_700)
        self.drawRightString(PAGE_WIDTH - MARGIN_RIGHT, footer_y, page_label)

        self.restoreState()


def _make_canvas_class(
    doc_title: str,
    entity_name: str,
    timestamp_utc: str,
    lang: str,
) -> type:
    class _BoundNumberedCanvas(NumberedCanvas):
        pass

    _BoundNumberedCanvas.doc_title = doc_title
    _BoundNumberedCanvas.entity_name = entity_name
    _BoundNumberedCanvas.timestamp_utc = timestamp_utc
    _BoundNumberedCanvas.lang = _normalize_lang(lang)
    return _BoundNumberedCanvas


# ---------------------------------------------------------------------------
# Reusable Table & Callout Helpers
# ---------------------------------------------------------------------------

def _make_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    col_widths: Sequence[float],
    styles: Optional[Dict[str, ParagraphStyle]] = None,
    right_align_cols: Optional[Sequence[int]] = None,
    mono_cols: Optional[Sequence[int]] = None,
    bold_first_col: bool = False,
) -> Table:
    """Build a styled academic table with wrapped Paragraph cells and repeatRows=1."""
    st = styles or _build_styles()
    r_cols = set(right_align_cols or [])
    m_cols = set(mono_cols or [])

    # Normalize col_widths to fit CONTENT_WIDTH
    widths = [float(w) for w in col_widths]
    total_w = sum(widths)
    if total_w > CONTENT_WIDTH and total_w > 0:
        scale = CONTENT_WIDTH / total_w
        widths = [w * scale for w in widths]

    table_data: List[List[Any]] = []
    header_row = [
        Paragraph(_esc(h), st["th_right"] if idx in r_cols else st["th"])
        for idx, h in enumerate(headers)
    ]
    table_data.append(header_row)

    for row in rows:
        cells: List[Any] = []
        for idx in range(len(headers)):
            val = row[idx] if idx < len(row) else "—"
            if isinstance(val, Paragraph):
                cells.append(val)
            else:
                if idx in r_cols:
                    cell_style = st["td_right"]
                elif idx in m_cols:
                    cell_style = st["td_mono"]
                elif bold_first_col and idx == 0:
                    cell_style = st["td_bold"]
                else:
                    cell_style = st["td"]
                cells.append(Paragraph(_esc(val), cell_style))
        table_data.append(cells)

    tbl = Table(table_data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    ts_cmds: List[Tuple[Any, ...]] = [
        ("BACKGROUND", (0, 0), (-1, 0), COLOR_SLATE_800),
        ("TEXTCOLOR", (0, 0), (-1, 0), COLOR_WHITE),
        ("GRID", (0, 0), (-1, -1), 0.45, COLOR_SLATE_300),
        ("LINEBELOW", (0, 0), (-1, 0), 0.9, COLOR_SLATE_900),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, 0), 5),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 5),
        ("TOPPADDING", (0, 1), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    for r_idx in range(1, len(table_data)):
        bg = COLOR_SLATE_50 if (r_idx % 2 == 0) else COLOR_WHITE
        ts_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), bg))

    tbl.setStyle(TableStyle(ts_cmds))
    return tbl


def _make_kv_table(
    items: Sequence[Tuple[str, Any]],
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
    key_col_ratio: float = 0.34,
) -> Table:
    is_tr = _normalize_lang(lang) == "tr"
    headers = ["Alan", "Değer"] if is_tr else ["Field", "Value"]
    rows = [(k, _format_value(v)) for k, v in items]
    w1 = CONTENT_WIDTH * key_col_ratio
    w2 = CONTENT_WIDTH - w1
    return _make_table(headers, rows, [w1, w2], styles=styles, bold_first_col=True)


def _make_na_callout(
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
    reason: Optional[str] = None,
) -> Table:
    is_tr = _normalize_lang(lang) == "tr"
    base_msg = (
        "Bu bölüm bu varlık için geçerli değildir (N/A)."
        if is_tr
        else "Not applicable for this entity (N/A)."
    )
    msg = f"{base_msg} — {reason}" if reason else base_msg
    p = Paragraph(_esc(msg), styles["muted"])
    tbl = Table([[p]], colWidths=[CONTENT_WIDTH], hAlign="LEFT")
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), COLOR_SLATE_50),
                ("LINEBEFORE", (0, 0), (0, -1), 2.5, COLOR_SLATE_400),
                ("BOX", (0, 0), (-1, -1), 0.4, COLOR_SLATE_200),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return tbl


def _make_section_header(title: str, styles: Dict[str, ParagraphStyle]) -> List[Any]:
    return [
        Paragraph(_esc(title), styles["h1"]),
        HRFlowable(width="100%", thickness=0.7, color=COLOR_SLATE_300, spaceBefore=0, spaceAfter=6),
    ]


# ---------------------------------------------------------------------------
# Vector Diagram 1: Lineage DAG Drawing
# ---------------------------------------------------------------------------

def _build_lineage_dag_drawing(
    subgraph: Dict[str, Any],
    max_width: float = CONTENT_WIDTH,
    lang: str = "en",
) -> Optional[Drawing]:
    """
    Build a vector Lineage DAG diagram grouped left-to-right by `stage`.
    Auto-scales to `max_width` and bounds height to <= 220pt.
    """
    _register_unicode_fonts()
    if not isinstance(subgraph, dict):
        return None
    nodes = [n for n in (subgraph.get("nodes") or []) if isinstance(n, dict) and n.get("id")]
    edges = [e for e in (subgraph.get("edges") or []) if isinstance(e, dict)]
    if not nodes:
        return None

    # Group nodes by stage
    stage_groups: Dict[int, List[Dict[str, Any]]] = {}
    for nd in nodes:
        try:
            st_num = int(nd.get("stage", 0))
        except Exception:
            st_num = 0
        stage_groups.setdefault(st_num, []).append(nd)

    stage_keys = sorted(stage_groups.keys())
    n_cols = len(stage_keys)
    max_rows = max(len(stage_groups[k]) for k in stage_keys)

    max_height = 220.0
    pad_x = 10.0
    pad_y = 10.0
    pill_h = 15.0
    pill_gap = 8.0

    avail_w = max(120.0, float(max_width) - 2 * pad_x)
    col_gap = 18.0 if n_cols <= 5 else (12.0 if n_cols <= 7 else 8.0)
    card_w = (avail_w - max(0, n_cols - 1) * col_gap) / max(1, n_cols)
    card_w = min(132.0, max(44.0, card_w))

    # Re-center columns horizontally if total width < avail_w
    total_cols_w = n_cols * card_w + max(0, n_cols - 1) * col_gap
    start_x = pad_x + max(0.0, (avail_w - total_cols_w) / 2.0)

    avail_h = max_height - 2 * pad_y - pill_h - pill_gap
    row_gap = 8.0 if max_rows <= 3 else (5.0 if max_rows <= 5 else 3.5)
    card_h = min(40.0, (avail_h - max(0, max_rows - 1) * row_gap) / max(1, max_rows))
    card_h = max(22.0, card_h)

    content_h = max_rows * card_h + max(0, max_rows - 1) * row_gap
    draw_h = min(max_height, 2 * pad_y + pill_h + pill_gap + content_h)
    draw_w = float(max_width)

    d = Drawing(draw_w, draw_h)

    # Outer container
    d.add(
        Rect(
            0,
            0,
            draw_w,
            draw_h,
            rx=5,
            ry=5,
            fillColor=COLOR_SLATE_50,
            strokeColor=COLOR_SLATE_200,
            strokeWidth=0.75,
        )
    )

    # Compute node rectangles (y=0 at bottom)
    cards_top_y = draw_h - pad_y - pill_h - pill_gap
    cards_area_h = max(content_h, cards_top_y - pad_y)
    node_pos: Dict[str, Tuple[float, float, float, float, int]] = {}  # id -> (x, y, w, h, col_idx)

    for col_idx, st_num in enumerate(stage_keys):
        col_x = start_x + col_idx * (card_w + col_gap)
        col_nodes = stage_groups[st_num]
        col_total_h = len(col_nodes) * card_h + max(0, len(col_nodes) - 1) * row_gap
        col_top_y = cards_top_y - max(0.0, (cards_area_h - col_total_h) / 2.0)

        # Stage header pill
        pill_y = draw_h - pad_y - pill_h
        d.add(
            Rect(
                col_x,
                pill_y,
                card_w,
                pill_h,
                rx=pill_h / 2.0,
                ry=pill_h / 2.0,
                fillColor=COLOR_SLATE_800,
                strokeColor=None,
            )
        )
        pill_font_size = 6.5 if card_w >= 65 else 5.5
        pill_max_chars = max(4, int((card_w - 8) / (pill_font_size * 0.58)))
        pill_txt = _truncate(_stage_short_label(st_num, lang), pill_max_chars)
        d.add(
            String(
                col_x + card_w / 2.0,
                pill_y + (pill_h - pill_font_size) / 2.0 + 1.0,
                pill_txt,
                fontName=FONT_SANS_BOLD,
                fontSize=pill_font_size,
                fillColor=COLOR_WHITE,
                textAnchor="middle",
            )
        )

        for r_idx, nd in enumerate(col_nodes):
            ny = col_top_y - (r_idx + 1) * card_h - r_idx * row_gap
            node_pos[str(nd["id"])] = (col_x, ny, card_w, card_h, col_idx)

    # Draw edges (behind cards)
    arrow_len = 4.2
    arrow_half_w = 2.2
    for edge in edges:
        src_id = str(edge.get("source") or "")
        tgt_id = str(edge.get("target") or "")
        if src_id not in node_pos or tgt_id not in node_pos or src_id == tgt_id:
            continue
        sx, sy, sw, sh, scol = node_pos[src_id]
        tx, ty, tw, th, tcol = node_pos[tgt_id]

        if tcol > scol:
            x1, y1 = sx + sw, sy + sh / 2.0
            x2, y2 = tx, ty + th / 2.0
            if tcol - scol == 1:
                mid_x = (x1 + x2) / 2.0
                pts = [x1, y1, mid_x, y1, mid_x, y2, x2 - arrow_len, y2]
            else:
                # Slight vertical offset to avoid cutting through intermediate cards
                mid_x1 = x1 + col_gap * 0.45
                mid_x2 = x2 - col_gap * 0.45
                lift_y = min(cards_top_y + 3.0, max(y1, y2) + card_h * 0.48)
                pts = [x1, y1, mid_x1, y1, mid_x1, lift_y, mid_x2, lift_y, mid_x2, y2, x2 - arrow_len, y2]
            d.add(PolyLine(pts, strokeColor=COLOR_SLATE_400, strokeWidth=0.75))
            d.add(
                Polygon(
                    [x2, y2, x2 - arrow_len, y2 + arrow_half_w, x2 - arrow_len, y2 - arrow_half_w],
                    fillColor=COLOR_SLATE_500,
                    strokeColor=None,
                )
            )
        elif tcol == scol:
            # Same-stage vertical connection
            x1 = sx + sw / 2.0
            if sy > ty:
                y1, y2 = sy, ty + th
                d.add(Line(x1, y1, x1, y2 + arrow_len, strokeColor=COLOR_SLATE_400, strokeWidth=0.75))
                d.add(
                    Polygon(
                        [x1, y2, x1 - arrow_half_w, y2 + arrow_len, x1 + arrow_half_w, y2 + arrow_len],
                        fillColor=COLOR_SLATE_500,
                        strokeColor=None,
                    )
                )
            else:
                y1, y2 = sy + sh, ty
                d.add(Line(x1, y1, x1, y2 - arrow_len, strokeColor=COLOR_SLATE_400, strokeWidth=0.75))
                d.add(
                    Polygon(
                        [x1, y2, x1 - arrow_half_w, y2 - arrow_len, x1 + arrow_half_w, y2 - arrow_len],
                        fillColor=COLOR_SLATE_500,
                        strokeColor=None,
                    )
                )
        else:
            # Backward edge (rare)
            x1, y1 = sx, sy + sh / 2.0
            x2, y2 = tx + tw, ty + th / 2.0
            d.add(Line(x1, y1, x2 + arrow_len, y2, strokeColor=COLOR_SLATE_400, strokeWidth=0.7))
            d.add(
                Polygon(
                    [x2, y2, x2 + arrow_len, y2 + arrow_half_w, x2 + arrow_len, y2 - arrow_half_w],
                    fillColor=COLOR_SLATE_500,
                    strokeColor=None,
                )
            )

    # Draw node cards
    title_fs = 6.8 if card_w >= 80 else (6.0 if card_w >= 58 else 5.2)
    sub_fs = 5.6 if card_w >= 80 else (5.0 if card_w >= 58 else 4.5)
    stripe_w = 3.5

    for nd in nodes:
        nid = str(nd["id"])
        if nid not in node_pos:
            continue
        nx, ny, nw, nh, _ = node_pos[nid]
        nk = str(nd.get("node_kind") or "")
        accent_hex = NODE_KIND_COLORS.get(nk, "#64748b")
        accent_col = colors.HexColor(accent_hex)

        # Card body
        d.add(
            Rect(
                nx,
                ny,
                nw,
                nh,
                rx=3.5,
                ry=3.5,
                fillColor=COLOR_WHITE,
                strokeColor=COLOR_SLATE_300,
                strokeWidth=0.65,
            )
        )
        # Left colored accent stripe
        d.add(
            Rect(
                nx,
                ny,
                stripe_w,
                nh,
                rx=1.5,
                ry=1.5,
                fillColor=accent_col,
                strokeColor=None,
            )
        )

        text_x = nx + stripe_w + 4.0
        text_avail_w = max(14.0, nw - stripe_w - 7.0)
        title_max_c = max(4, int(text_avail_w / (title_fs * 0.56)))
        sub_max_c = max(4, int(text_avail_w / (sub_fs * 0.54)))

        title_str = _truncate(nd.get("label") or nd.get("entity_id") or nid, title_max_c)
        sub_str = _truncate(nd.get("subtitle") or nd.get("shape") or _stage_label(nk, lang), sub_max_c)

        if nh >= 28.0:
            d.add(
                String(
                    text_x,
                    ny + nh * 0.58,
                    title_str,
                    fontName=FONT_SANS_BOLD,
                    fontSize=title_fs,
                    fillColor=COLOR_SLATE_900,
                )
            )
            d.add(
                String(
                    text_x,
                    ny + nh * 0.24,
                    sub_str,
                    fontName=FONT_SANS,
                    fontSize=sub_fs,
                    fillColor=COLOR_SLATE_600,
                )
            )
        else:
            d.add(
                String(
                    text_x,
                    ny + (nh - title_fs) / 2.0 + 1.0,
                    title_str,
                    fontName=FONT_SANS_BOLD,
                    fontSize=title_fs,
                    fillColor=COLOR_SLATE_900,
                )
            )

    return d


# ---------------------------------------------------------------------------
# Vector Diagram 2: Training History Chart
# ---------------------------------------------------------------------------

def _to_finite_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def _build_training_history_chart(
    history_entry: Dict[str, Any],
    max_width: float = CONTENT_WIDTH,
    lang: str = "en",
) -> Optional[Drawing]:
    """
    Build a clean vector training loss curve Drawing (width=max_width, height=175).
    Safely handles 1 epoch, flat constant loss, missing val_loss, and NaN/None values.
    """
    _register_unicode_fonts()
    if not isinstance(history_entry, dict):
        return None

    epochs_table = history_entry.get("epochs_table")
    loss_pts: List[Tuple[int, float]] = []
    val_loss_pts: List[Tuple[int, float]] = []

    if isinstance(epochs_table, list) and epochs_table:
        for idx, row in enumerate(epochs_table, 1):
            if not isinstance(row, dict):
                continue
            ep_raw = row.get("epoch", idx)
            try:
                ep = int(ep_raw)
            except Exception:
                ep = idx
            lv = _to_finite_float(row.get("loss"))
            if lv is not None:
                loss_pts.append((ep, lv))
            vlv = _to_finite_float(row.get("val_loss"))
            if vlv is not None:
                val_loss_pts.append((ep, vlv))
    else:
        # Fallback if raw arrays exist
        raw_loss = history_entry.get("loss")
        if isinstance(raw_loss, list):
            for idx, v in enumerate(raw_loss, 1):
                fv = _to_finite_float(v)
                if fv is not None:
                    loss_pts.append((idx, fv))
        raw_vloss = history_entry.get("val_loss")
        if isinstance(raw_vloss, list):
            for idx, v in enumerate(raw_vloss, 1):
                fv = _to_finite_float(v)
                if fv is not None:
                    val_loss_pts.append((idx, fv))

    if not loss_pts and not val_loss_pts:
        return None

    draw_w = float(max_width)
    draw_h = 175.0
    pad_l = 48.0
    pad_r = 18.0
    pad_t = 28.0
    pad_b = 28.0
    plot_w = max(80.0, draw_w - pad_l - pad_r)
    plot_h = max(60.0, draw_h - pad_t - pad_b)

    all_epochs = [ep for ep, _ in loss_pts] + [ep for ep, _ in val_loss_pts]
    all_vals = [v for _, v in loss_pts] + [v for _, v in val_loss_pts]

    x_min_raw = min(all_epochs)
    x_max_raw = max(all_epochs)
    if x_max_raw == x_min_raw:
        x_min = float(x_min_raw) - 0.5
        x_max = float(x_max_raw) + 0.5
    else:
        x_min = float(x_min_raw)
        x_max = float(x_max_raw)
    x_span = max(1e-9, x_max - x_min)

    y_min_raw = min(all_vals)
    y_max_raw = max(all_vals)
    if abs(y_max_raw - y_min_raw) < 1e-12:
        pad_val = max(abs(y_min_raw) * 0.15, 0.05)
        y_min = y_min_raw - pad_val
        y_max = y_max_raw + pad_val
    else:
        margin_y = (y_max_raw - y_min_raw) * 0.08
        y_min = y_min_raw - margin_y
        y_max = y_max_raw + margin_y
    y_span = max(1e-12, y_max - y_min)

    def _map_x(ep_val: float) -> float:
        return pad_l + ((float(ep_val) - x_min) / x_span) * plot_w

    def _map_y(v: float) -> float:
        return pad_b + ((float(v) - y_min) / y_span) * plot_h

    d = Drawing(draw_w, draw_h)

    # Background card
    d.add(
        Rect(
            0,
            0,
            draw_w,
            draw_h,
            rx=4,
            ry=4,
            fillColor=COLOR_WHITE,
            strokeColor=COLOR_SLATE_200,
            strokeWidth=0.75,
        )
    )

    # Chart title (top-left)
    is_tr = _normalize_lang(lang) == "tr"
    chart_title = "Eğitim Kayıp Eğrisi (Loss)" if is_tr else "Training Loss Curve"
    d.add(
        String(
            pad_l,
            draw_h - 15.0,
            chart_title,
            fontName=FONT_SANS_BOLD,
            fontSize=8.0,
            fillColor=COLOR_SLATE_900,
        )
    )

    # Horizontal gridlines & Y ticks (5 ticks)
    n_y_ticks = 5
    for i in range(n_y_ticks):
        frac = i / float(n_y_ticks - 1)
        yv = y_min + frac * y_span
        py = pad_b + frac * plot_h
        d.add(Line(pad_l, py, pad_l + plot_w, py, strokeColor=COLOR_SLATE_200, strokeWidth=0.5))
        lbl = f"{yv:.2e}" if (abs(yv) > 0 and (abs(yv) < 1e-3 or abs(yv) >= 1e4)) else f"{yv:.4g}"
        d.add(
            String(
                pad_l - 5.0,
                py - 2.2,
                lbl,
                fontName=FONT_MONO,
                fontSize=6.2,
                fillColor=COLOR_SLATE_600,
                textAnchor="end",
            )
        )

    # Vertical gridlines & X ticks
    unique_epochs = sorted(set(all_epochs))
    if len(unique_epochs) <= 6:
        x_ticks = unique_epochs
    else:
        step = max(1, int(math.ceil((x_max_raw - x_min_raw) / 5.0)))
        x_ticks = list(range(x_min_raw, x_max_raw + 1, step))
        if x_ticks[-1] != x_max_raw:
            x_ticks.append(x_max_raw)

    for ep_t in x_ticks:
        px = _map_x(ep_t)
        d.add(Line(px, pad_b, px, pad_b + plot_h, strokeColor=COLOR_SLATE_100, strokeWidth=0.5))
        d.add(
            String(
                px,
                pad_b - 10.5,
                str(ep_t),
                fontName=FONT_MONO,
                fontSize=6.2,
                fillColor=COLOR_SLATE_600,
                textAnchor="middle",
            )
        )

    # Axes
    d.add(Line(pad_l, pad_b, pad_l + plot_w, pad_b, strokeColor=COLOR_SLATE_500, strokeWidth=0.8))
    d.add(Line(pad_l, pad_b, pad_l, pad_b + plot_h, strokeColor=COLOR_SLATE_500, strokeWidth=0.8))

    # X axis label
    x_axis_lbl = "Epok (Epoch)" if is_tr else "Epoch"
    d.add(
        String(
            pad_l + plot_w / 2.0,
            6.5,
            x_axis_lbl,
            fontName=FONT_SANS_BOLD,
            fontSize=6.8,
            fillColor=COLOR_SLATE_600,
            textAnchor="middle",
        )
    )

    # Best epoch vertical dashed green marker
    best_ep = history_entry.get("best_epoch")
    best_ep_int: Optional[int] = None
    if best_ep is not None:
        try:
            best_ep_int = int(best_ep)
        except Exception:
            best_ep_int = None

    if best_ep_int is not None and x_min <= best_ep_int <= x_max:
        bx = _map_x(best_ep_int)
        d.add(
            Line(
                bx,
                pad_b,
                bx,
                pad_b + plot_h,
                strokeColor=COLOR_GREEN,
                strokeWidth=1.0,
                strokeDashArray=[3, 2],
            )
        )
        best_lbl = f"Best ep {best_ep_int}"
        anchor = "end" if bx > (pad_l + plot_w * 0.78) else "start"
        lbl_x = bx - 3.5 if anchor == "end" else bx + 3.5
        d.add(
            String(
                lbl_x,
                pad_b + plot_h - 9.0,
                best_lbl,
                fontName=FONT_SANS_BOLD,
                fontSize=6.4,
                fillColor=COLOR_GREEN,
                textAnchor=anchor,
            )
        )

    # Plot curves
    if len(loss_pts) >= 2:
        pts: List[float] = []
        for ep, v in loss_pts:
            pts.extend([_map_x(ep), _map_y(v)])
        d.add(PolyLine(pts, strokeColor=COLOR_ACCENT, strokeWidth=1.5))
    if len(loss_pts) <= 20:
        for ep, v in loss_pts:
            d.add(Circle(_map_x(ep), _map_y(v), 2.1, fillColor=COLOR_ACCENT, strokeColor=COLOR_WHITE, strokeWidth=0.4))

    if len(val_loss_pts) >= 2:
        vpts: List[float] = []
        for ep, v in val_loss_pts:
            vpts.extend([_map_x(ep), _map_y(v)])
        d.add(PolyLine(vpts, strokeColor=COLOR_RED, strokeWidth=1.5))
    if len(val_loss_pts) <= 20:
        for ep, v in val_loss_pts:
            d.add(Circle(_map_x(ep), _map_y(v), 2.1, fillColor=COLOR_RED, strokeColor=COLOR_WHITE, strokeWidth=0.4))

    # Legend (top-right)
    legend_x = draw_w - pad_r
    legend_y = draw_h - 13.5
    if val_loss_pts:
        lbl_v = "val_loss"
        legend_x -= 44.0
        d.add(Line(legend_x, legend_y + 2.5, legend_x + 11.0, legend_y + 2.5, strokeColor=COLOR_RED, strokeWidth=1.6))
        d.add(String(legend_x + 14.0, legend_y, lbl_v, fontName=FONT_SANS, fontSize=6.6, fillColor=COLOR_SLATE_700))
        legend_x -= 10.0

    if loss_pts:
        lbl_l = "loss"
        legend_x -= 30.0
        d.add(Line(legend_x, legend_y + 2.5, legend_x + 11.0, legend_y + 2.5, strokeColor=COLOR_ACCENT, strokeWidth=1.6))
        d.add(String(legend_x + 14.0, legend_y, lbl_l, fontName=FONT_SANS, fontSize=6.6, fillColor=COLOR_SLATE_700))

    return d


# ---------------------------------------------------------------------------
# Specialized Section Table Renderers
# ---------------------------------------------------------------------------

def _render_architecture_layers_table(
    layers: Sequence[Dict[str, Any]],
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
) -> Table:
    is_tr = _normalize_lang(lang) == "tr"
    headers = (
        ["#", "Katman", "Tip", "Giriş Şekli", "Çıkış Şekli", "Aktivasyon", "Parametre", "Eğitilebilir", "Yapılandırma"]
        if is_tr
        else ["#", "Layer", "Type", "Input Shape", "Output Shape", "Activation", "Params", "Trainable", "Config"]
    )
    rows: List[List[str]] = []
    for idx, layer in enumerate(layers, 1):
        if not isinstance(layer, dict):
            continue
        cfg = layer.get("config") or {}
        if isinstance(cfg, dict) and cfg:
            cfg_str = ", ".join(f"{k}={_format_value(v, 30)}" for k, v in list(cfg.items())[:5])
        else:
            cfg_str = "—"
        trainable = layer.get("trainable", True)
        tr_txt = ("Evet" if trainable else "Hayır") if is_tr else ("Yes" if trainable else "No")
        params_val = int(layer.get("params") or 0)
        rows.append([
            str(layer.get("index", idx)),
            str(layer.get("name") or f"layer_{idx}"),
            str(layer.get("layer_type") or layer.get("type") or "Layer"),
            str(layer.get("input_shape") or "—"),
            str(layer.get("output_shape") or "—"),
            str(layer.get("activation") or "—"),
            f"{params_val:,}",
            tr_txt,
            cfg_str,
        ])

    # Total width = 515.27
    col_widths = [20, 68, 54, 62, 62, 46, 48, 42, 113.27]
    return _make_table(
        headers,
        rows,
        col_widths,
        styles=styles,
        right_align_cols=[0, 6],
        mono_cols=[3, 4],
    )


def _render_pipeline_steps_table(
    pipeline_steps: Sequence[Dict[str, Any]],
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
) -> Table:
    is_tr = _normalize_lang(lang) == "tr"
    headers = ["#", "İşlem (Operation)", "Parametreler"] if is_tr else ["#", "Operation", "Parameters"]
    rows: List[List[str]] = []
    for idx, step in enumerate(pipeline_steps, 1):
        if not isinstance(step, dict):
            rows.append([str(idx), str(step), "—"])
            continue
        op_name = str(step.get("op") or step.get("type") or step.get("name") or f"op_{idx}")
        raw_params = step.get("params") if isinstance(step.get("params"), dict) else {
            k: v for k, v in step.items() if k not in ("op", "type", "name", "id", "enabled")
        }
        p_str = _format_value(raw_params, max_len=240) if raw_params else "—"
        rows.append([str(idx), op_name, p_str])

    return _make_table(
        headers,
        rows,
        [26, 130, CONTENT_WIDTH - 156],
        styles=styles,
        right_align_cols=[0],
        bold_first_col=False,
    )


def _render_dataset_lineage_table(
    datasets: Sequence[Dict[str, Any]],
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
) -> Table:
    is_tr = _normalize_lang(lang) == "tr"
    headers = (
        ["#", "Veri Seti Adı", "Aşama", "Boyut", "Rol", "Kaynak / ID"]
        if is_tr
        else ["#", "Dataset Name", "Stage", "Shape", "Role", "Source / ID"]
    )
    rows: List[List[str]] = []
    for idx, ds in enumerate(datasets, 1):
        if not isinstance(ds, dict):
            continue
        tags: List[str] = []
        if ds.get("is_root_raw"):
            tags.append("Kök Ham" if is_tr else "Root Raw")
        if ds.get("is_active_source"):
            tags.append("Aktif Kaynak" if is_tr else "Active Source")
        role_str = ", ".join(tags) if tags else "—"
        rc = ds.get("row_count")
        cc = ds.get("col_count")
        if rc is not None and cc is not None and int(cc) > 0:
            shape_str = f"{int(rc):,} × {int(cc):,}"
        elif rc is not None:
            shape_str = f"{int(rc):,}"
        else:
            shape_str = str(ds.get("shape") or "—")

        src_str = str(ds.get("original_filename") or ds.get("dataset_id") or ds.get("id") or "—")
        rows.append([
            str(idx),
            str(ds.get("name") or ds.get("dataset_id") or "—"),
            _stage_label(str(ds.get("kind") or "raw_dataset"), lang),
            shape_str,
            role_str,
            src_str,
        ])

    col_widths = [22, 128, 86, 68, 72, CONTENT_WIDTH - 376]
    return _make_table(
        headers,
        rows,
        col_widths,
        styles=styles,
        right_align_cols=[0, 3],
        mono_cols=[5],
    )


def _select_epoch_rows(
    epochs_table: Sequence[Dict[str, Any]],
    best_epoch: Optional[int],
    lang: str = "en",
) -> List[Tuple[bool, Any]]:
    """
    Return a list of `(is_ellipsis, row_or_message)` items.
    If len(epochs_table) > 50, keep first 15, best_epoch ± 5, and last 15
    with an ellipsis summary row between gaps.
    """
    n = len(epochs_table)
    if n <= 50:
        return [(False, r) for r in epochs_table]

    keep_indices: set = set(range(0, min(15, n))) | set(range(max(0, n - 15), n))
    if best_epoch is not None:
        best_idx: Optional[int] = None
        for idx, row in enumerate(epochs_table):
            if isinstance(row, dict):
                try:
                    if int(row.get("epoch", idx + 1)) == int(best_epoch):
                        best_idx = idx
                        break
                except Exception:
                    pass
        if best_idx is None and 1 <= int(best_epoch) <= n:
            best_idx = int(best_epoch) - 1
        if best_idx is not None:
            for k in range(max(0, best_idx - 5), min(n, best_idx + 6)):
                keep_indices.add(k)

    sorted_indices = sorted(keep_indices)
    is_tr = _normalize_lang(lang) == "tr"
    result: List[Tuple[bool, Any]] = []
    prev_idx = -1
    for idx in sorted_indices:
        if prev_idx >= 0 and idx > prev_idx + 1:
            skipped = idx - prev_idx - 1
            msg = f"… ({skipped} epok atlandı)" if is_tr else f"… ({skipped} epochs omitted)"
            result.append((True, msg))
        result.append((False, epochs_table[idx]))
        prev_idx = idx
    return result


def _render_epochs_table(
    epochs_table: Sequence[Dict[str, Any]],
    best_epoch: Optional[int],
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
) -> Optional[Table]:
    valid_rows = [r for r in epochs_table if isinstance(r, dict)]
    if not valid_rows:
        return None

    # Determine metric columns (ordered: epoch, loss, val_loss, then up to 4 others)
    preferred = ["epoch", "loss", "val_loss"]
    other_keys: List[str] = []
    for r in valid_rows[:10]:
        for k in r.keys():
            if k not in preferred and k not in other_keys:
                other_keys.append(k)
    cols = [c for c in preferred if any(c in r for r in valid_rows)]
    if "epoch" not in cols:
        cols.insert(0, "epoch")
    cols.extend(other_keys[:4])

    selected = _select_epoch_rows(valid_rows, best_epoch, lang=lang)
    headers = [_humanize_key(c) for c in cols]
    rows: List[List[str]] = []
    for is_ellipsis, item in selected:
        if is_ellipsis:
            row_vals = ["…"] + [str(item)] + [""] * max(0, len(cols) - 2)
            rows.append(row_vals[: len(cols)])
        else:
            row_vals = []
            for c in cols:
                v = item.get(c)
                if c == "epoch":
                    ep_str = str(v) if v is not None else "—"
                    if best_epoch is not None and str(v) == str(best_epoch):
                        ep_str = f"{ep_str} ★"
                    row_vals.append(ep_str)
                else:
                    row_vals.append(_format_value(v, max_len=24))
            rows.append(row_vals)

    n_cols = len(cols)
    ep_w = 56.0
    other_w = (CONTENT_WIDTH - ep_w) / max(1, n_cols - 1)
    col_widths = [ep_w] + [other_w] * (n_cols - 1)
    return _make_table(
        headers,
        rows,
        col_widths,
        styles=styles,
        right_align_cols=list(range(n_cols)),
    )


def _render_generic_dict_list_table(
    items: Sequence[Dict[str, Any]],
    styles: Dict[str, ParagraphStyle],
    max_cols: int = 6,
) -> Optional[Table]:
    valid = [x for x in items if isinstance(x, dict)]
    if not valid:
        return None
    keys: List[str] = []
    for x in valid[:10]:
        for k in x.keys():
            if k not in keys:
                keys.append(k)
    cols = keys[:max_cols]
    if not cols:
        return None
    headers = [_humanize_key(c) for c in cols]
    rows = [[_format_value(x.get(c), max_len=120) for c in cols] for x in valid]
    col_w = CONTENT_WIDTH / len(cols)
    return _make_table(headers, rows, [col_w] * len(cols), styles=styles)


# ---------------------------------------------------------------------------
# Public API 1: Methods & Provenance PDF
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Zero-Dependency Pure-Python PDF 1.4 Fallback (used only if reportlab is absent)
# ---------------------------------------------------------------------------

_TR_ASCII_MAP = str.maketrans({
    "ğ": "g", "Ğ": "G", "ş": "s", "Ş": "S", "ı": "i", "İ": "I",
    "ö": "o", "Ö": "O", "ü": "u", "Ü": "U", "ç": "c", "Ç": "C",
    "×": "x", "·": "-", "—": "-", "–": "-", "±": "+/-", "≥": ">=", "≤": "<=",
    "“": '"', "”": '"', "‘": "'", "’": "'", "…": "...",
})


def _pdf_escape_ascii(text: str) -> str:
    clean = str(text or "").translate(_TR_ASCII_MAP).encode("ascii", errors="replace").decode("ascii")
    return clean.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _render_plain_text_pdf_fallback(title: str, markdown_text: str, lang: str = "en") -> bytes:
    """
    Minimal pure-Python PDF 1.4 generator used when `reportlab` is not installed
    (e.g., an older Docker container image running bind-mounted code before rebuild).
    Produces a valid multi-page A4 PDF with header, wrapped text, and page numbers.
    """
    is_tr = _normalize_lang(lang) == "tr"
    ts_utc = _utc_now_str()
    wrapped: List[Tuple[str, bool]] = []  # (line_text, is_heading)
    for raw_line in (markdown_text or title).splitlines():
        s = raw_line.rstrip()
        if not s:
            wrapped.append(("", False))
            continue
        is_h = s.startswith("#")
        clean_s = s.lstrip("#").strip() if is_h else s
        width = 76 if is_h else 92
        parts = textwrap.wrap(clean_s, width=width, replace_whitespace=False, drop_whitespace=False) or [""]
        for p in parts:
            wrapped.append((p, is_h))

    lines_per_page = 56
    pages_lines: List[List[Tuple[str, bool]]] = [
        wrapped[i : i + lines_per_page] for i in range(0, max(1, len(wrapped)), lines_per_page)
    ] or [[(title, True)]]
    total_pages = len(pages_lines)

    # PDF objects: 1=Catalog, 2=Pages, 3=Helvetica, 4=Helvetica-Bold, then per-page (Page, Contents)
    objects: List[bytes] = []
    page_obj_ids: List[int] = []
    next_id = 5
    page_objs: List[Tuple[int, bytes, int, bytes]] = []

    for p_idx, plines in enumerate(pages_lines, 1):
        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        page_obj_ids.append(page_id)

        stream_cmds: List[str] = [
            "BT",
            "/F2 10 Tf",
            "40 808 Td",
            f"({_pdf_escape_ascii(title[:90])}) Tj",
            "ET",
            "0.75 w 40 800 m 555 800 l S",
        ]
        y = 782.0
        for line_txt, is_h in plines:
            if line_txt:
                font = "/F2 10 Tf" if is_h else "/F1 8.5 Tf"
                stream_cmds.append(f"BT {font} 40 {y:.1f} Td ({_pdf_escape_ascii(line_txt)}) Tj ET")
            y -= 13.0 if is_h else 12.2
        footer_left = f"SignalML Academic Report - {ts_utc} (Fallback PDF: rebuild image for vector ReportLab)"
        footer_right = f"{'Sayfa' if is_tr else 'Page'} {p_idx} / {total_pages}"
        stream_cmds.extend([
            "0.5 w 40 42 m 555 42 l S",
            f"BT /F1 7.5 Tf 40 30 Td ({_pdf_escape_ascii(footer_left)}) Tj ET",
            f"BT /F1 7.5 Tf 500 30 Td ({_pdf_escape_ascii(footer_right)}) Tj ET",
        ])
        stream_bytes = ("\n".join(stream_cmds) + "\n").encode("ascii")
        content_obj = (
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"endstream"
        )
        page_obj = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.27 841.89] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")
        page_objs.append((page_id, page_obj, content_id, content_obj))

    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_ids)} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
    for _, p_obj, _, c_obj in page_objs:
        objects.append(p_obj)
        objects.append(c_obj)

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: List[int] = [0]
    for obj_idx, obj_body in enumerate(objects, 1):
        offsets.append(out.tell())
        out.write(f"{obj_idx} 0 obj\n".encode("ascii"))
        out.write(obj_body)
        out.write(b"\nendobj\n")

    xref_pos = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.write(f"{off:010d} 00000 n \n".encode("ascii"))
    out.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return out.getvalue()


def render_methods_pdf(lineage: Dict[str, Any], lang: str = "en") -> bytes:
    """
    Render an academic Methods & Provenance PDF from `LineageService.get_entity_lineage(...)`.
    Returns raw PDF bytes.
    """
    norm_lang = _normalize_lang(lang)
    is_tr = norm_lang == "tr"
    lineage = lineage if isinstance(lineage, dict) else {}
    target_node = lineage.get("target_node") if isinstance(lineage.get("target_node"), dict) else {}
    entity_label = str(target_node.get("label") or lineage.get("entity_id") or "Entity")
    doc_title = "Yöntemler ve Köken Raporu" if is_tr else "Methods & Provenance Report"

    if not REPORTLAB_AVAILABLE:
        md_text = str(lineage.get("methods_markdown") or f"# {doc_title}: {entity_label}\n")
        return _render_plain_text_pdf_fallback(f"{doc_title} - {entity_label}", md_text, lang=norm_lang)

    _register_unicode_fonts()
    styles = _build_styles()
    ts_utc = _utc_now_str()

    entity_type = str(lineage.get("entity_type") or target_node.get("entity_type") or "entity")
    entity_id = str(lineage.get("entity_id") or target_node.get("entity_id") or "—")
    project_id = str(lineage.get("project_id") or "—")
    node_kind = str(target_node.get("node_kind") or entity_type)
    steps = [s for s in (lineage.get("steps") or []) if isinstance(s, dict)]
    ancestor_datasets = [d for d in (lineage.get("ancestor_datasets") or []) if isinstance(d, dict)]
    subgraph = lineage.get("subgraph") if isinstance(lineage.get("subgraph"), dict) else {}

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=MARGIN_LEFT,
        rightMargin=MARGIN_RIGHT,
        topMargin=MARGIN_TOP,
        bottomMargin=MARGIN_BOTTOM,
        title=f"{doc_title} — {entity_label}",
        author="SignalML",
    )

    story: List[Any] = []

    # 1. Title Block & Metadata Table
    story.append(Paragraph(_esc(doc_title), styles["doc_title"]))
    story.append(Paragraph(_esc(entity_label), styles["doc_subtitle"]))

    meta_items = [
        ("Proje ID" if is_tr else "Project ID", project_id),
        ("Hedef Varlık" if is_tr else "Target Entity", f"{entity_type} ({entity_id})"),
        ("Aşama" if is_tr else "Stage", _stage_label(node_kind, norm_lang)),
        ("Boyut (Shape)" if is_tr else "Shape", target_node.get("shape") or "—"),
        ("Toplam Süreç Adımı" if is_tr else "Total Pipeline Steps", len(steps)),
        ("Oluşturulma (UTC)" if is_tr else "Generated (UTC)", ts_utc),
    ]
    story.append(_make_kv_table(meta_items, styles=styles, lang=norm_lang))
    story.append(Spacer(1, 8))

    # 2. Vector Lineage DAG Diagram
    dag_heading = "Köken Akış Diyagramı (Lineage DAG)" if is_tr else "Provenance Lineage Graph (DAG)"
    story.extend(_make_section_header(dag_heading, styles))
    dag_drawing = _build_lineage_dag_drawing(subgraph, max_width=CONTENT_WIDTH, lang=norm_lang)
    if dag_drawing is not None:
        story.append(dag_drawing)
    else:
        story.append(_make_na_callout(styles, lang=norm_lang))
    story.append(Spacer(1, 8))

    # 3. Signal Dataset Lineage Table
    ds_heading = "Sinyal Veri Seti Kökeni" if is_tr else "Signal Dataset Lineage"
    story.extend(_make_section_header(ds_heading, styles))
    if ancestor_datasets:
        story.append(_render_dataset_lineage_table(ancestor_datasets, styles=styles, lang=norm_lang))
    else:
        story.append(_make_na_callout(styles, lang=norm_lang))
    story.append(Spacer(1, 8))

    # 4. Chronological Pipeline Steps
    steps_heading = "Kronolojik Süreç Adımları" if is_tr else "Chronological Pipeline Steps"
    story.extend(_make_section_header(steps_heading, styles))

    if not steps:
        story.append(_make_na_callout(styles, lang=norm_lang))
    else:
        lbl_step = "Adım" if is_tr else "Step"
        lbl_shape = "Boyut" if is_tr else "Shape"
        lbl_created = "Oluşturulma" if is_tr else "Created"
        lbl_arch = "Model Mimarisi (Katman Detayları)" if is_tr else "Model Architecture (Layer-by-Layer)"
        lbl_pipe = "Sinyal İşleme Adımları" if is_tr else "Signal Processing Pipeline"
        lbl_params = "Parametreler" if is_tr else "Parameters"
        lbl_metrics = "Metrikler" if is_tr else "Metrics"

        for st in steps:
            st_num = st.get("step_number", "")
            st_kind = str(st.get("node_kind") or "")
            st_stage = _stage_label(st_kind, norm_lang)
            st_title = str(st.get("title") or st.get("entity_id") or "")
            accent_hex = NODE_KIND_COLORS.get(st_kind, "#334155")

            # Step banner row
            banner_p = Paragraph(
                f"<b>{_esc(lbl_step)} {_esc(st_num)}: {_esc(st_stage)}</b> — {_esc(st_title)}",
                styles["h2"],
            )
            banner_tbl = Table([[banner_p]], colWidths=[CONTENT_WIDTH], hAlign="LEFT")
            banner_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), COLOR_SLATE_100),
                        ("LINEBEFORE", (0, 0), (0, -1), 3.0, colors.HexColor(accent_hex)),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                        ("LEFTPADDING", (0, 0), (-1, -1), 8),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )

            step_head_block: List[Any] = [banner_tbl, Spacer(1, 3)]
            summary_txt = str(st.get("summary_text") or "").strip()
            if summary_txt:
                step_head_block.append(Paragraph(_esc(summary_txt), styles["body"]))

            meta_bits: List[str] = []
            if st.get("shape"):
                meta_bits.append(f"{lbl_shape}: {st['shape']}")
            if st.get("created_at"):
                meta_bits.append(f"{lbl_created}: {st['created_at']}")
            if meta_bits:
                step_head_block.append(Paragraph(_esc(" · ".join(meta_bits)), styles["muted"]))

            story.append(KeepTogether(step_head_block))

            params = dict(st.get("parameters") or {}) if isinstance(st.get("parameters"), dict) else {}
            arch_layers = params.pop("architecture_layers", None) if st_kind == "model" else None
            if st_kind == "model":
                params.pop("connections", None)
            pipeline_steps = params.pop("pipeline_steps", None) if st_kind == "signal_processing" else None

            if isinstance(arch_layers, list) and arch_layers:
                story.append(Paragraph(_esc(lbl_arch), styles["h3"]))
                story.append(_render_architecture_layers_table(arch_layers, styles=styles, lang=norm_lang))
                story.append(Spacer(1, 4))

            if isinstance(pipeline_steps, list) and pipeline_steps:
                story.append(Paragraph(_esc(lbl_pipe), styles["h3"]))
                story.append(_render_pipeline_steps_table(pipeline_steps, styles=styles, lang=norm_lang))
                story.append(Spacer(1, 4))

            if params:
                story.append(Paragraph(_esc(lbl_params), styles["h3"]))
                kv_items = [(_humanize_key(k), v) for k, v in params.items()]
                story.append(_make_kv_table(kv_items, styles=styles, lang=norm_lang))
                story.append(Spacer(1, 4))

            metrics = st.get("metrics") if isinstance(st.get("metrics"), dict) else {}
            if metrics:
                story.append(Paragraph(_esc(lbl_metrics), styles["h3"]))
                m_items = [(_humanize_key(k), v) for k, v in metrics.items()]
                story.append(_make_kv_table(m_items, styles=styles, lang=norm_lang))
                story.append(Spacer(1, 4))

            story.append(Spacer(1, 6))

    canvas_cls = _make_canvas_class(doc_title, entity_label, ts_utc, norm_lang)
    doc.build(story, canvasmaker=canvas_cls)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Public API 2: 11-Section Experiment Record PDF
# ---------------------------------------------------------------------------

def _is_section_empty(sec: Any) -> Tuple[bool, Optional[str]]:
    if sec is None:
        return True, None
    if isinstance(sec, dict):
        if sec.get("applicable") is False:
            reason = sec.get("reason") or sec.get("note") or sec.get("message")
            return True, str(reason) if reason else None
        meaningful = {k: v for k, v in sec.items() if k not in ("applicable", "section", "title") and v not in (None, "", [], {})}
        return (len(meaningful) == 0), None
    if isinstance(sec, list):
        return (len(sec) == 0), None
    return False, None


def _render_experiment_section_body(
    sec_key: str,
    sec_data: Any,
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
) -> List[Any]:
    """Render the body flowables for one of the 11 experiment record sections."""
    is_tr = _normalize_lang(lang) == "tr"
    is_empty, reason = _is_section_empty(sec_data)
    if is_empty:
        return [_make_na_callout(styles, lang=lang, reason=reason)]

    flowables: List[Any] = []

    if not isinstance(sec_data, dict):
        if isinstance(sec_data, list):
            tbl = _render_generic_dict_list_table(sec_data, styles=styles)
            if tbl is not None:
                flowables.append(tbl)
            else:
                flowables.append(Paragraph(_esc(_format_value(sec_data, 800)), styles["body"]))
        else:
            flowables.append(Paragraph(_esc(_format_value(sec_data, 800)), styles["body"]))
        return flowables

    # Section 5: Training History (supports single history dict or list of runs/histories)
    if sec_key == "training_history":
        entries: List[Dict[str, Any]] = []
        for list_key in ("runs", "histories", "training_runs"):
            if isinstance(sec_data.get(list_key), list) and sec_data[list_key]:
                entries = [e for e in sec_data[list_key] if isinstance(e, dict)]
                break
        if not entries:
            entries = [sec_data]

        # Top-level summary fields if entries came from a sub-list
        if entries and entries[0] is not sec_data:
            top_scalars = [
                (_humanize_key(k), v)
                for k, v in sec_data.items()
                if k not in ("applicable", "runs", "histories", "training_runs") and not isinstance(v, (dict, list)) and v is not None
            ]
            if top_scalars:
                flowables.append(_make_kv_table(top_scalars, styles=styles, lang=lang))
                flowables.append(Spacer(1, 5))

        for idx, entry in enumerate(entries, 1):
            if len(entries) > 1:
                run_lbl = str(entry.get("model_name") or entry.get("run_id") or f"Run {idx}")
                flowables.append(Paragraph(_esc(f"{'Eğitim Koşusu' if is_tr else 'Training Run'} {idx}: {run_lbl}"), styles["h2"]))

            summary_items = [
                (_humanize_key(k), v)
                for k, v in entry.items()
                if k not in ("applicable", "epochs_table", "loss", "val_loss", "history")
                and v not in (None, "", [], {})
            ]
            if summary_items:
                flowables.append(_make_kv_table(summary_items, styles=styles, lang=lang))
                flowables.append(Spacer(1, 5))

            chart = _build_training_history_chart(entry, max_width=CONTENT_WIDTH, lang=lang)
            if chart is not None:
                flowables.append(chart)
                flowables.append(Spacer(1, 6))

            ep_table = entry.get("epochs_table")
            if isinstance(ep_table, list) and ep_table:
                best_ep = entry.get("best_epoch")
                best_ep_int: Optional[int] = None
                if best_ep is not None:
                    try:
                        best_ep_int = int(best_ep)
                    except Exception:
                        best_ep_int = None
                tbl_title = (
                    f"Epok Tablosu ({len(ep_table)} epok)"
                    if is_tr
                    else f"Epoch History Table ({len(ep_table)} epochs)"
                )
                flowables.append(Paragraph(_esc(tbl_title), styles["h3"]))
                ep_tbl = _render_epochs_table(ep_table, best_ep_int, styles=styles, lang=lang)
                if ep_tbl is not None:
                    flowables.append(ep_tbl)
                    flowables.append(Spacer(1, 5))
        return flowables or [_make_na_callout(styles, lang=lang)]

    # Generic + specialized rendering for all other sections
    data = {k: v for k, v in sec_data.items() if k not in ("applicable", "section", "title") and v not in (None, "", [], {})}
    if not data:
        return [_make_na_callout(styles, lang=lang)]

    scalar_items: List[Tuple[str, Any]] = []
    nested_items: List[Tuple[str, Any]] = []

    for k, v in data.items():
        if isinstance(v, (dict, list)):
            nested_items.append((k, v))
        else:
            scalar_items.append((_humanize_key(k), v))

    if scalar_items:
        flowables.append(_make_kv_table(scalar_items, styles=styles, lang=lang))
        flowables.append(Spacer(1, 5))

    for k, v in nested_items:
        if k in ("connections",):
            continue

        # Specialized: architecture_layers / layers
        if k in ("architecture_layers", "layers") and isinstance(v, list) and v and isinstance(v[0], dict):
            flowables.append(Paragraph(_esc("Katman Mimarisi" if is_tr else "Layer-by-Layer Architecture"), styles["h3"]))
            flowables.append(_render_architecture_layers_table(v, styles=styles, lang=lang))
            flowables.append(Spacer(1, 5))
            continue

        # Specialized: pipeline_steps / steps (preprocessing)
        if sec_key == "preprocessing_configuration" and k in ("pipeline_steps", "steps", "operations") and isinstance(v, list) and v:
            flowables.append(Paragraph(_esc("Ön İşleme Adımları" if is_tr else "Preprocessing Steps"), styles["h3"]))
            flowables.append(_render_pipeline_steps_table(v, styles=styles, lang=lang))
            flowables.append(Spacer(1, 5))
            continue

        # Specialized: dataset lineage chain
        if k in ("ancestor_datasets", "datasets", "chain", "lineage") and isinstance(v, list) and v and isinstance(v[0], dict) and (
            "dataset_id" in v[0] or "row_count" in v[0]
        ):
            flowables.append(Paragraph(_esc(_humanize_key(k)), styles["h3"]))
            flowables.append(_render_dataset_lineage_table(v, styles=styles, lang=lang))
            flowables.append(Spacer(1, 5))
            continue

        # Specialized: models list inside model_architecture
        if sec_key == "model_architecture" and k == "models" and isinstance(v, list):
            for idx, m_entry in enumerate(v, 1):
                if not isinstance(m_entry, dict):
                    continue
                m_title = str(m_entry.get("name") or m_entry.get("model_id") or f"Model {idx}")
                flowables.append(Paragraph(_esc(f"Model {idx}: {m_title}"), styles["h2"]))
                flowables.extend(_render_experiment_section_body("model_architecture", m_entry, styles=styles, lang=lang))
            continue

        # Specialized: preprocessing pipelines list (multiple datasets)
        if sec_key == "preprocessing_configuration" and k == "pipelines" and isinstance(v, list):
            for idx, p_entry in enumerate(v, 1):
                if not isinstance(p_entry, dict):
                    continue
                p_title = str(p_entry.get("dataset_name") or p_entry.get("name") or f"Pipeline {idx}")
                flowables.append(Paragraph(_esc(p_title), styles["h3"]))
                p_steps = p_entry.get("pipeline_steps") or p_entry.get("steps") or []
                if isinstance(p_steps, list) and p_steps:
                    flowables.append(_render_pipeline_steps_table(p_steps, styles=styles, lang=lang))
                    flowables.append(Spacer(1, 4))
                else:
                    p_kv = [(_humanize_key(pk), pv) for pk, pv in p_entry.items() if pv not in (None, "", [], {})]
                    if p_kv:
                        flowables.append(_make_kv_table(p_kv, styles=styles, lang=lang))
                        flowables.append(Spacer(1, 4))
            continue

        # Generic dict
        if isinstance(v, dict):
            sub_items = [(_humanize_key(sk), sv) for sk, sv in v.items() if sv not in (None, "", [], {})]
            if sub_items:
                flowables.append(Paragraph(_esc(_humanize_key(k)), styles["h3"]))
                flowables.append(_make_kv_table(sub_items, styles=styles, lang=lang))
                flowables.append(Spacer(1, 4))
            continue

        # Generic list
        if isinstance(v, list):
            if v and all(isinstance(x, dict) for x in v):
                flowables.append(Paragraph(_esc(_humanize_key(k)), styles["h3"]))
                tbl = _render_generic_dict_list_table(v, styles=styles)
                if tbl is not None:
                    flowables.append(tbl)
                    flowables.append(Spacer(1, 4))
            else:
                flowables.append(Paragraph(_esc(_humanize_key(k)), styles["h3"]))
                flowables.append(Paragraph(_esc(_format_value(v, max_len=500)), styles["body"]))

    return flowables or [_make_na_callout(styles, lang=lang)]


def _build_kpi_strip(
    record: Dict[str, Any],
    lineage: Dict[str, Any],
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
) -> Table:
    is_tr = _normalize_lang(lang) == "tr"
    sections = record.get("sections") if isinstance(record.get("sections"), dict) else {}
    target_node = lineage.get("target_node") if isinstance(lineage.get("target_node"), dict) else {}
    steps = lineage.get("steps") if isinstance(lineage.get("steps"), list) else []

    # Extract concise KPI values safely
    stage_val = _stage_label(str(target_node.get("node_kind") or record.get("entity_type") or ""), lang)
    steps_val = str(len(steps))

    # Model params
    m_sec = sections.get("model_architecture") if isinstance(sections.get("model_architecture"), dict) else {}
    total_params = m_sec.get("total_params")
    if total_params is None and isinstance(m_sec.get("models"), list) and m_sec["models"]:
        first_m = m_sec["models"][0]
        if isinstance(first_m, dict):
            total_params = first_m.get("total_params")
    params_val = f"{int(total_params):,}" if isinstance(total_params, (int, float)) else "N/A"

    # Best loss or silhouette
    eval_sec = sections.get("evaluation") if isinstance(sections.get("evaluation"), dict) else {}
    hist_sec = sections.get("training_history") if isinstance(sections.get("training_history"), dict) else {}
    sil = eval_sec.get("silhouette_score")
    if sil is None and isinstance(eval_sec.get("clustering_metrics"), dict):
        sil = eval_sec["clustering_metrics"].get("silhouette_score")
    if sil is None and isinstance(target_node.get("metrics"), dict):
        sil = target_node["metrics"].get("silhouette_score")

    best_loss = hist_sec.get("best_val_loss") if hist_sec.get("best_val_loss") is not None else hist_sec.get("best_loss")
    if isinstance(sil, (int, float)) and math.isfinite(sil):
        perf_lbl = "SILHOUETTE"
        perf_val = f"{sil:.4f}"
    elif isinstance(best_loss, (int, float)) and math.isfinite(best_loss):
        perf_lbl = "EN İYİ KAYIP" if is_tr else "BEST LOSS"
        perf_val = _format_value(best_loss, 16)
    else:
        perf_lbl = "BOYUT" if is_tr else "SHAPE"
        perf_val = str(target_node.get("shape") or "—")

    kpis = [
        ("AŞAMA" if is_tr else "STAGE", stage_val),
        ("SÜREÇ ADIMLARI" if is_tr else "PIPELINE STEPS", steps_val),
        ("MODEL PARAMETRE" if is_tr else "MODEL PARAMS", params_val),
        (perf_lbl, perf_val),
    ]

    cells = [
        [
            Paragraph(_esc(lbl), styles["kpi_label"]),
            Paragraph(_esc(_truncate(val, 24)), styles["kpi_value"]),
        ]
        for lbl, val in kpis
    ]
    col_w = CONTENT_WIDTH / len(kpis)
    tbl = Table([cells], colWidths=[col_w] * len(kpis), hAlign="LEFT")
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), COLOR_ACCENT_SOFT),
                ("BOX", (0, 0), (-1, -1), 0.6, COLOR_SLATE_300),
                ("INNERGRID", (0, 0), (-1, -1), 0.6, COLOR_SLATE_300),
                ("LINEABOVE", (0, 0), (-1, 0), 2.0, COLOR_ACCENT),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return tbl


def render_experiment_record_pdf(
    record: Dict[str, Any],
    lineage: Dict[str, Any],
    lang: str = "en",
) -> bytes:
    """
    Render the 11-section academic Experiment Record PDF from
    `ExperimentRecordService.build_experiment_record(...)` and `lineage`.
    Returns raw PDF bytes.
    """
    norm_lang = _normalize_lang(lang)
    is_tr = norm_lang == "tr"
    record = record if isinstance(record, dict) else {}
    lineage = lineage if isinstance(lineage, dict) else {}
    target_node = lineage.get("target_node") if isinstance(lineage.get("target_node"), dict) else {}
    entity_label = str(
        record.get("entity_name")
        or record.get("target_label")
        or target_node.get("label")
        or record.get("entity_id")
        or lineage.get("entity_id")
        or "Experiment"
    )
    doc_title = "Deney Kaydı (Experiment Record)" if is_tr else "Experiment Record"

    if not REPORTLAB_AVAILABLE:
        md_text = str(record.get("markdown") or json.dumps(record, indent=2, ensure_ascii=False))
        return _render_plain_text_pdf_fallback(f"{doc_title} - {entity_label}", md_text, lang=norm_lang)

    _register_unicode_fonts()
    styles = _build_styles()
    ts_utc = _utc_now_str()

    sections = record.get("sections") if isinstance(record.get("sections"), dict) else {}
    subgraph = lineage.get("subgraph") if isinstance(lineage.get("subgraph"), dict) else {}

    entity_type = str(record.get("entity_type") or lineage.get("entity_type") or target_node.get("entity_type") or "entity")
    entity_id = str(record.get("entity_id") or lineage.get("entity_id") or target_node.get("entity_id") or "—")
    project_id = str(record.get("project_id") or lineage.get("project_id") or "—")

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=MARGIN_LEFT,
        rightMargin=MARGIN_RIGHT,
        topMargin=MARGIN_TOP,
        bottomMargin=MARGIN_BOTTOM,
        title=f"{doc_title} — {entity_label}",
        author="SignalML",
    )

    story: List[Any] = []

    # 1. Academic Cover / Header Block + KPI Strip
    story.append(Paragraph(_esc(doc_title), styles["doc_title"]))
    story.append(Paragraph(_esc(entity_label), styles["doc_subtitle"]))

    header_meta = [
        ("Proje ID" if is_tr else "Project ID", project_id),
        ("Hedef Varlık" if is_tr else "Target Entity", f"{entity_type} ({entity_id})"),
        ("Oluşturulma (UTC)" if is_tr else "Generated (UTC)", str(record.get("generated_at") or ts_utc)),
    ]
    story.append(_make_kv_table(header_meta, styles=styles, lang=norm_lang))
    story.append(Spacer(1, 6))
    story.append(_build_kpi_strip(record, lineage, styles=styles, lang=norm_lang))
    story.append(Spacer(1, 8))

    # 2. Vector Lineage DAG Diagram
    dag_heading = "Köken Akış Diyagramı (Lineage DAG)" if is_tr else "Provenance Lineage Graph (DAG)"
    story.extend(_make_section_header(dag_heading, styles))
    dag_drawing = _build_lineage_dag_drawing(subgraph, max_width=CONTENT_WIDTH, lang=norm_lang)
    if dag_drawing is not None:
        story.append(dag_drawing)
    else:
        story.append(_make_na_callout(styles, lang=norm_lang))
    story.append(Spacer(1, 8))

    # 3. All 11 Numbered Sections in Exact Order
    for sec_key, title_en, title_tr in _EXPERIMENT_SECTIONS:
        sec_title = title_tr if is_tr else title_en
        sec_data = sections.get(sec_key)
        header_flowables = _make_section_header(sec_title, styles)
        body_flowables = _render_experiment_section_body(sec_key, sec_data, styles=styles, lang=norm_lang)
        if body_flowables:
            # Keep section heading attached to its first block
            story.append(KeepTogether(header_flowables + [body_flowables[0]]))
            story.extend(body_flowables[1:])
        else:
            story.extend(header_flowables)
        story.append(Spacer(1, 6))

    canvas_cls = _make_canvas_class(doc_title, entity_label, ts_utc, norm_lang)
    doc.build(story, canvasmaker=canvas_cls)
    return buf.getvalue()
