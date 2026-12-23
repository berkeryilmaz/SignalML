"""
Offline Academic PDF Report Generator for SignalML.

Produces publication-grade A4 PDF documents in classic academic manuscript /
LaTeX `booktabs` style using pure Python + ReportLab (100% offline, no external
network calls, no WeasyPrint) with:
  - Full Unicode support (DejaVu Serif / Sans / Mono TTF) for Turkish
    characters (ğ, Ğ, ş, Ş, ı, İ, ö, Ö, ü, Ü, ç, Ç) and typographic/math
    symbols (×, ·, —, ±, ≥, ≤, Σ, ★).
  - Centered manuscript title block, double horizontal rules, justified
    academic Abstract box, and suppressed page-1 running header.
  - Classic LaTeX `booktabs` tables (1.2pt top/bottom rules, 0.7pt midrule,
    zero vertical gridlines) with sequential numbered captions (Table N. /
    Tablo N.) and vector figures with captions (Figure N. / Şekil N.).
  - Embedded publication-grade vector Lineage DAG diagrams and grayscale-safe
    Training History loss curves.
  - Dedicated academic renderers for all 11 ML Experiment Record sections.
"""

from __future__ import annotations

import io
import json
import math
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
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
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
    TA_CENTER = TA_JUSTIFY = TA_LEFT = TA_RIGHT = 0
    ParagraphStyle = getSampleStyleSheet = None  # type: ignore
    pdfmetrics = TTFont = rl_canvas = None  # type: ignore
    HRFlowable = KeepTogether = Paragraph = SimpleDocTemplate = Spacer = Table = TableStyle = Any  # type: ignore

# ---------------------------------------------------------------------------
# Page Geometry & Scholarly Palette (Print & Grayscale Friendly)
# ---------------------------------------------------------------------------

PAGE_WIDTH, PAGE_HEIGHT = A4  # 595.27 x 841.89 pt
MARGIN_LEFT = 50.0
MARGIN_RIGHT = 50.0
MARGIN_TOP = 56.0
MARGIN_BOTTOM = 54.0
CONTENT_WIDTH = PAGE_WIDTH - MARGIN_LEFT - MARGIN_RIGHT  # ~495.27 pt

if REPORTLAB_AVAILABLE:
    COLOR_INK = colors.HexColor("#111827")
    COLOR_CHARCOAL = colors.HexColor("#1f2937")
    COLOR_BODY = colors.HexColor("#262626")
    COLOR_MUTED = colors.HexColor("#52525b")
    COLOR_RULE = colors.HexColor("#9ca3af")
    COLOR_RULE_LIGHT = colors.HexColor("#e5e7eb")
    COLOR_TINT = colors.HexColor("#f6f7f9")
    COLOR_ABSTRACT_BG = colors.HexColor("#fafbfc")
    COLOR_NAVY = colors.HexColor("#1e3a5f")
    COLOR_NAVY_SOFT = colors.HexColor("#f4f6f9")
    COLOR_OXFORD_BLUE = colors.HexColor("#1e40af")
    COLOR_VERMILION = colors.HexColor("#b91c1c")
    COLOR_FOREST = colors.HexColor("#15803d")
    COLOR_WHITE = colors.white
else:
    COLOR_INK = COLOR_CHARCOAL = COLOR_BODY = COLOR_MUTED = None
    COLOR_RULE = COLOR_RULE_LIGHT = COLOR_TINT = COLOR_ABSTRACT_BG = None
    COLOR_NAVY = COLOR_NAVY_SOFT = COLOR_OXFORD_BLUE = COLOR_VERMILION = COLOR_FOREST = COLOR_WHITE = None

# Desaturated scholarly accent tones for DAG nodes
NODE_KIND_COLORS: Dict[str, str] = {
    "raw_file": "#64748b",
    "raw_dataset": "#1e3a5f",
    "signal_processing": "#0f766e",
    "signal_processed": "#0f766e",
    "split": "#b45309",
    "balance": "#a16207",
    "balanced": "#a16207",
    "shuffle": "#115e59",
    "shuffled": "#115e59",
    "workflow_dataset": "#1d4ed8",
    "model": "#5b21b6",
    "training_run": "#6d28d9",
    "feature_extraction": "#166534",
    "feature_dataset": "#14532d",
    "clustering": "#991b1b",
    "subclustering": "#b91c1c",
    "merged_clustering": "#86198f",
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
FONT_SERIF_ITALIC = "Times-Italic"
FONT_MONO = "Courier"
FONT_MONO_BOLD = "Courier-Bold"


def _register_unicode_fonts() -> None:
    """Register DejaVu TTF fonts when present, with graceful fallback."""
    global _FONTS_REGISTERED
    global FONT_SANS, FONT_SANS_BOLD, FONT_SERIF, FONT_SERIF_BOLD, FONT_SERIF_ITALIC, FONT_MONO, FONT_MONO_BOLD

    if _FONTS_REGISTERED:
        return

    candidates = [
        ("DejaVuSans", "DejaVuSans.ttf"),
        ("DejaVuSans-Bold", "DejaVuSans-Bold.ttf"),
        ("DejaVuSans-Oblique", "DejaVuSans-Oblique.ttf"),
        ("DejaVuSerif", "DejaVuSerif.ttf"),
        ("DejaVuSerif-Bold", "DejaVuSerif-Bold.ttf"),
        ("DejaVuSerif-Italic", "DejaVuSerif-Italic.ttf"),
        ("DejaVuSerif-BoldItalic", "DejaVuSerif-BoldItalic.ttf"),
        ("DejaVuSansMono", "DejaVuSansMono.ttf"),
        ("DejaVuSansMono-Bold", "DejaVuSansMono-Bold.ttf"),
        ("DejaVuSansMono-Oblique", "DejaVuSansMono-Oblique.ttf"),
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
        sans_it = "DejaVuSans-Oblique" if "DejaVuSans-Oblique" in registered else FONT_SANS
        try:
            pdfmetrics.registerFontFamily(
                "DejaVuSans",
                normal=FONT_SANS,
                bold=FONT_SANS_BOLD,
                italic=sans_it,
                boldItalic=FONT_SANS_BOLD,
            )
        except Exception:
            pass

    if "DejaVuSerif" in registered:
        FONT_SERIF = "DejaVuSerif"
        FONT_SERIF_BOLD = "DejaVuSerif-Bold" if "DejaVuSerif-Bold" in registered else "DejaVuSerif"
        FONT_SERIF_ITALIC = "DejaVuSerif-Italic" if "DejaVuSerif-Italic" in registered else FONT_SERIF
        serif_bi = "DejaVuSerif-BoldItalic" if "DejaVuSerif-BoldItalic" in registered else FONT_SERIF_BOLD
        try:
            pdfmetrics.registerFontFamily(
                "DejaVuSerif",
                normal=FONT_SERIF,
                bold=FONT_SERIF_BOLD,
                italic=FONT_SERIF_ITALIC,
                boldItalic=serif_bi,
            )
        except Exception:
            pass

    if "DejaVuSansMono" in registered:
        FONT_MONO = "DejaVuSansMono"
        FONT_MONO_BOLD = "DejaVuSansMono-Bold" if "DejaVuSansMono-Bold" in registered else "DejaVuSansMono"
        mono_it = "DejaVuSansMono-Oblique" if "DejaVuSansMono-Oblique" in registered else FONT_MONO
        try:
            pdfmetrics.registerFontFamily(
                "DejaVuSansMono",
                normal=FONT_MONO,
                bold=FONT_MONO_BOLD,
                italic=mono_it,
                boldItalic=FONT_MONO_BOLD,
            )
        except Exception:
            pass

    _FONTS_REGISTERED = True


# ---------------------------------------------------------------------------
# Localization & Formatting Helpers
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


def _format_size_bytes(n: Any) -> str:
    if n is None:
        return "—"
    try:
        v = float(n)
    except Exception:
        return "—"
    if v < 1024:
        return f"{int(v)} B"
    if v < 1024 ** 2:
        return f"{v / 1024:.1f} KB"
    if v < 1024 ** 3:
        return f"{v / (1024 ** 2):.2f} MB"
    return f"{v / (1024 ** 3):.2f} GB"


def _format_value(val: Any, max_len: int = 240) -> str:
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
            return "—"
        if all(not isinstance(x, (dict, list, tuple)) for x in val):
            joined = ", ".join(_format_value(x, max_len=60) for x in val[:16])
            if len(val) > 16:
                joined += f", … (+{len(val) - 16})"
            return _truncate(joined, max_len)
        parts = [_format_value(x, max_len=80) for x in val[:10]]
        if len(val) > 10:
            parts.append(f"… (+{len(val) - 10})")
        return _truncate("; ".join(parts), max_len)
    if isinstance(val, dict):
        if not val:
            return "—"
        parts = [
            f"{k}={_format_value(v, max_len=60)}"
            for k, v in list(val.items())[:12]
            if v not in (None, "", [], {})
        ]
        if len(val) > 12:
            parts.append(f"… (+{len(val) - 12})")
        return _truncate("; ".join(parts) if parts else "—", max_len)
    return _truncate(str(val), max_len)


def _humanize_key(key: str) -> str:
    return str(key or "").replace("_", " ").strip().title()


def _is_batch_placeholder(dim: Any) -> bool:
    """Return True if a leading tensor dimension is a batch placeholder."""
    if dim is None:
        return True
    if isinstance(dim, bool):
        return False
    if isinstance(dim, int):
        return dim == -1
    if isinstance(dim, float):
        return dim == -1.0
    s = str(dim).strip().strip("'\"").lower()
    return s in ("none", "null", "-1", "?")


def _format_single_shape_dims(dims: Sequence[Any]) -> str:
    cleaned = list(dims)
    if len(cleaned) >= 2 and _is_batch_placeholder(cleaned[0]):
        cleaned = cleaned[1:]
    elif len(cleaned) == 1 and _is_batch_placeholder(cleaned[0]):
        return "()"
    parts: List[str] = []
    for d in cleaned:
        if d is None:
            parts.append("None")
        elif isinstance(d, bool):
            parts.append(str(d))
        elif isinstance(d, int):
            parts.append(str(d))
        elif isinstance(d, float) and d.is_integer():
            parts.append(str(int(d)))
        else:
            parts.append(str(d).strip().strip("'\""))
    if not parts:
        return "—"
    if len(parts) == 1:
        return f"({parts[0]},)"
    return f"({', '.join(parts)})"


_TENSOR_SHAPE_STR_RE = re.compile(r"[\(\[]\s*([^\(\)\[\]]+)\s*[\)\]]")


def _format_tensor_shapes(val: Any) -> str:
    """Format Keras/model tensor shapes as clean per-sample tuples (leading batch dim stripped)."""
    if val is None:
        return "—"
    if isinstance(val, (list, tuple)):
        if not val:
            return "—"
        if any(isinstance(x, (list, tuple)) for x in val):
            formatted = [
                _format_tensor_shapes(x)
                for x in val
                if x not in (None, "", [], ())
            ]
            formatted = [f for f in formatted if f and f != "—"]
            return ", ".join(formatted) if formatted else "—"
        return _format_single_shape_dims(val)
    if isinstance(val, dict):
        if not val:
            return "—"
        parts = []
        for k, v in val.items():
            fv = _format_tensor_shapes(v)
            if fv != "—":
                parts.append(f"{k}: {fv}")
        return ", ".join(parts) if parts else "—"
    s = str(val).strip()
    if not s or s.lower() in ("—", "-", "none", "null", "n/a"):
        return "—"
    matches = _TENSOR_SHAPE_STR_RE.findall(s)
    if matches:
        formatted = []
        for grp in matches:
            toks = [t.strip() for t in grp.split(",") if t.strip() != ""]
            if not toks:
                continue
            formatted.append(_format_single_shape_dims(toks))
        if formatted:
            return ", ".join(formatted)
    return s


def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# ---------------------------------------------------------------------------
# Academic Styles & Numbered Canvas
# ---------------------------------------------------------------------------

def _build_styles() -> Dict[str, ParagraphStyle]:
    _register_unicode_fonts()
    base = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle(
            "ManuscriptKicker",
            parent=base["Normal"],
            fontName=FONT_SANS_BOLD,
            fontSize=7.2,
            leading=10,
            textColor=COLOR_NAVY,
            alignment=TA_CENTER,
            spaceAfter=4,
        ),
        "doc_title": ParagraphStyle(
            "DocTitle",
            parent=base["Normal"],
            fontName=FONT_SERIF_BOLD,
            fontSize=16.0,
            leading=20.5,
            textColor=COLOR_INK,
            alignment=TA_CENTER,
            spaceAfter=4,
        ),
        "doc_subtitle": ParagraphStyle(
            "DocSubtitle",
            parent=base["Normal"],
            fontName=FONT_SERIF,
            fontSize=10.0,
            leading=13.5,
            textColor=COLOR_CHARCOAL,
            alignment=TA_CENTER,
            spaceAfter=8,
        ),
        "meta_line": ParagraphStyle(
            "MetaLine",
            parent=base["Normal"],
            fontName=FONT_SANS,
            fontSize=7.6,
            leading=11.0,
            textColor=COLOR_MUTED,
            alignment=TA_CENTER,
            spaceAfter=2,
        ),
        "abstract": ParagraphStyle(
            "AbstractAcademic",
            parent=base["Normal"],
            fontName=FONT_SERIF,
            fontSize=8.5,
            leading=12.6,
            textColor=COLOR_BODY,
            alignment=TA_JUSTIFY,
            spaceAfter=0,
        ),
        "h1": ParagraphStyle(
            "Heading1Academic",
            parent=base["Normal"],
            fontName=FONT_SERIF_BOLD,
            fontSize=11.8,
            leading=15.2,
            textColor=COLOR_INK,
            spaceBefore=12,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "Heading2Academic",
            parent=base["Normal"],
            fontName=FONT_SERIF_BOLD,
            fontSize=9.6,
            leading=13.0,
            textColor=COLOR_CHARCOAL,
            spaceBefore=8,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "Heading3Academic",
            parent=base["Normal"],
            fontName=FONT_SANS_BOLD,
            fontSize=8.3,
            leading=11.2,
            textColor=COLOR_NAVY,
            spaceBefore=6,
            spaceAfter=2,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "BodyAcademic",
            parent=base["Normal"],
            fontName=FONT_SERIF,
            fontSize=8.7,
            leading=12.8,
            textColor=COLOR_BODY,
            alignment=TA_JUSTIFY,
            spaceAfter=4,
        ),
        "muted": ParagraphStyle(
            "MutedAcademic",
            parent=base["Normal"],
            fontName=FONT_SERIF,
            fontSize=7.9,
            leading=11.0,
            textColor=COLOR_MUTED,
            spaceAfter=3,
        ),
        "caption": ParagraphStyle(
            "TableCaption",
            parent=base["Normal"],
            fontName=FONT_SERIF,
            fontSize=7.9,
            leading=11.0,
            textColor=COLOR_CHARCOAL,
            spaceBefore=5,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "fig_caption": ParagraphStyle(
            "FigureCaption",
            parent=base["Normal"],
            fontName=FONT_SERIF,
            fontSize=7.9,
            leading=11.0,
            textColor=COLOR_CHARCOAL,
            alignment=TA_CENTER,
            spaceBefore=2,
            spaceAfter=6,
        ),
        "th": ParagraphStyle(
            "TableHeader",
            parent=base["Normal"],
            fontName=FONT_SANS_BOLD,
            fontSize=7.2,
            leading=9.4,
            textColor=COLOR_INK,
            alignment=TA_LEFT,
        ),
        "th_right": ParagraphStyle(
            "TableHeaderRight",
            parent=base["Normal"],
            fontName=FONT_SANS_BOLD,
            fontSize=7.2,
            leading=9.4,
            textColor=COLOR_INK,
            alignment=TA_RIGHT,
        ),
        "td": ParagraphStyle(
            "TableCell",
            parent=base["Normal"],
            fontName=FONT_SANS,
            fontSize=7.1,
            leading=9.5,
            textColor=COLOR_BODY,
            alignment=TA_LEFT,
        ),
        "td_bold": ParagraphStyle(
            "TableCellBold",
            parent=base["Normal"],
            fontName=FONT_SANS_BOLD,
            fontSize=7.1,
            leading=9.5,
            textColor=COLOR_INK,
            alignment=TA_LEFT,
        ),
        "td_right": ParagraphStyle(
            "TableCellRight",
            parent=base["Normal"],
            fontName=FONT_SANS,
            fontSize=7.1,
            leading=9.5,
            textColor=COLOR_BODY,
            alignment=TA_RIGHT,
        ),
        "td_mono": ParagraphStyle(
            "TableCellMono",
            parent=base["Normal"],
            fontName=FONT_MONO,
            fontSize=6.5,
            leading=8.8,
            textColor=COLOR_CHARCOAL,
            alignment=TA_LEFT,
        ),
        "kpi_label": ParagraphStyle(
            "KpiLabel",
            parent=base["Normal"],
            fontName=FONT_SANS_BOLD,
            fontSize=6.6,
            leading=8.5,
            textColor=COLOR_MUTED,
            alignment=TA_CENTER,
        ),
        "kpi_value": ParagraphStyle(
            "KpiValue",
            parent=base["Normal"],
            fontName=FONT_SERIF_BOLD,
            fontSize=9.6,
            leading=12.2,
            textColor=COLOR_INK,
            alignment=TA_CENTER,
        ),
    }


_CanvasBase = rl_canvas.Canvas if REPORTLAB_AVAILABLE else object


class NumberedCanvas(_CanvasBase):
    """Academic canvas: suppressed running header on page 1, clean scholarly header on pages 2+, footer on all pages."""

    doc_title: str = "SignalML Academic Report"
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

        # Running Header (pages 2+ only — classic journal convention)
        if self._pageNumber > 1:
            header_y = PAGE_HEIGHT - 33.0
            self.setFont(FONT_SERIF_BOLD, 7.6)
            self.setFillColor(COLOR_CHARCOAL)
            self.drawString(MARGIN_LEFT, header_y, _truncate(self.doc_title, 56))

            if self.entity_name:
                self.setFont(FONT_SERIF, 7.4)
                self.setFillColor(COLOR_MUTED)
                self.drawRightString(PAGE_WIDTH - MARGIN_RIGHT, header_y, _truncate(self.entity_name, 46))

            line_y = PAGE_HEIGHT - 39.0
            self.setStrokeColor(COLOR_RULE)
            self.setLineWidth(0.5)
            self.line(MARGIN_LEFT, line_y, PAGE_WIDTH - MARGIN_RIGHT, line_y)

        # Running Footer (all pages)
        footer_line_y = 38.0
        self.setStrokeColor(COLOR_RULE_LIGHT)
        self.setLineWidth(0.6)
        self.line(MARGIN_LEFT, footer_line_y, PAGE_WIDTH - MARGIN_RIGHT, footer_line_y)

        footer_y = 26.0
        ts = self.timestamp_utc or _utc_now_str()
        self.setFont(FONT_SERIF, 7.2)
        self.setFillColor(COLOR_MUTED)
        self.drawString(MARGIN_LEFT, footer_y, f"SignalML Reproducible Research Record · {ts}")

        is_tr = _normalize_lang(self.lang) == "tr"
        page_label = f"Sayfa {self._pageNumber} / {page_count}" if is_tr else f"Page {self._pageNumber} / {page_count}"
        self.setFont(FONT_SERIF_BOLD, 7.2)
        self.setFillColor(COLOR_CHARCOAL)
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
# Academic Booktabs Tables, Captions, Manuscript Header & Callouts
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
    """Build a LaTeX `booktabs`-style academic table (top/mid/bottom rules, zero vertical lines)."""
    st = styles or _build_styles()
    r_cols = set(right_align_cols or [])
    m_cols = set(mono_cols or [])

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
        # Booktabs toprule, tinted header, midrule, bottomrule
        ("LINEABOVE", (0, 0), (-1, 0), 1.2, COLOR_INK),
        ("BACKGROUND", (0, 0), (-1, 0), COLOR_TINT),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, COLOR_INK),
        ("LINEBELOW", (0, -1), (-1, -1), 1.2, COLOR_INK),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, 0), 4.8),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 4.8),
        ("TOPPADDING", (0, 1), (-1, -1), 3.4),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 3.4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
    ]
    # Subtle horizontal hairlines between data rows (no vertical borders)
    if len(table_data) > 2:
        ts_cmds.append(("LINEBELOW", (0, 1), (-1, -2), 0.35, COLOR_RULE_LIGHT))

    tbl.setStyle(TableStyle(ts_cmds))
    return tbl


def _make_table_caption(
    counters: Dict[str, int],
    caption_text: str,
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
) -> Paragraph:
    counters["table"] = counters.get("table", 0) + 1
    lbl = "Tablo" if _normalize_lang(lang) == "tr" else "Table"
    return Paragraph(f"<b>{lbl} {counters['table']}.</b> {_esc(caption_text)}", styles["caption"])


def _make_figure_block(
    counters: Dict[str, int],
    caption_text: str,
    drawing: Drawing,
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
) -> KeepTogether:
    counters["figure"] = counters.get("figure", 0) + 1
    lbl = "Şekil" if _normalize_lang(lang) == "tr" else "Figure"
    cap_p = Paragraph(f"<b>{lbl} {counters['figure']}.</b> {_esc(caption_text)}", styles["fig_caption"])
    return KeepTogether([drawing, Spacer(1, 4), cap_p])


def _make_kv_table(
    items: Sequence[Tuple[str, Any]],
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
    key_col_ratio: float = 0.32,
    headers: Optional[Sequence[str]] = None,
) -> Table:
    is_tr = _normalize_lang(lang) == "tr"
    hdrs = list(headers) if headers else (["Alan", "Değer"] if is_tr else ["Parameter", "Value"])
    rows = [(k, _format_value(v)) for k, v in items]
    w1 = CONTENT_WIDTH * key_col_ratio
    w2 = CONTENT_WIDTH - w1
    return _make_table(hdrs, rows, [w1, w2], styles=styles, bold_first_col=True)


def _make_na_callout(
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
    reason: Optional[str] = None,
) -> Table:
    is_tr = _normalize_lang(lang) == "tr"
    base_msg = (
        "Bu bölüm bu varlık aşaması için uygulanabilir değildir (N/A)."
        if is_tr
        else "Not applicable for this entity stage — no upstream records in lineage (N/A)."
    )
    msg = f"{base_msg} — {reason}" if reason else base_msg
    p = Paragraph(_esc(msg), styles["muted"])
    tbl = Table([[p]], colWidths=[CONTENT_WIDTH], hAlign="LEFT")
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), COLOR_ABSTRACT_BG),
                ("LINEABOVE", (0, 0), (-1, 0), 0.4, COLOR_RULE_LIGHT),
                ("LINEBELOW", (0, -1), (-1, -1), 0.4, COLOR_RULE_LIGHT),
                ("LINEBEFORE", (0, 0), (0, -1), 2.0, COLOR_RULE),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return tbl


def _make_section_header(title: str, styles: Dict[str, ParagraphStyle]) -> List[Any]:
    return [
        Paragraph(_esc(title), styles["h1"]),
        HRFlowable(width="100%", thickness=0.65, color=COLOR_INK, spaceBefore=0, spaceAfter=5),
    ]


def _build_manuscript_header(
    kicker: str,
    title: str,
    subtitle: str,
    meta_pairs: Sequence[Tuple[str, Any]],
    abstract_text: Optional[str],
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
) -> List[Any]:
    """Build a centered academic journal title block with double rules, metadata, and Abstract box."""
    is_tr = _normalize_lang(lang) == "tr"
    blocks: List[Any] = [
        Paragraph(_esc(kicker.upper()), styles["kicker"]),
        Paragraph(_esc(title), styles["doc_title"]),
        Paragraph(_esc(subtitle), styles["doc_subtitle"]),
        HRFlowable(width="100%", thickness=1.2, color=COLOR_INK, spaceBefore=2, spaceAfter=1.5),
        HRFlowable(width="100%", thickness=0.4, color=COLOR_INK, spaceBefore=0, spaceAfter=6),
    ]

    # Compact centered metadata lines (grouped 2-3 per line)
    if meta_pairs:
        formatted_bits = [f"<b>{_esc(k)}:</b> {_esc(_format_value(v, 90))}" for k, v in meta_pairs]
        mid = (len(formatted_bits) + 1) // 2
        line1 = "  ·  ".join(formatted_bits[:mid])
        line2 = "  ·  ".join(formatted_bits[mid:]) if mid < len(formatted_bits) else ""
        if line1:
            blocks.append(Paragraph(line1, styles["meta_line"]))
        if line2:
            blocks.append(Paragraph(line2, styles["meta_line"]))
        blocks.append(Spacer(1, 6))

    # Academic Abstract box
    if abstract_text and str(abstract_text).strip():
        abs_lead = "Özet." if is_tr else "Abstract."
        abs_p = Paragraph(f"<b>{abs_lead}</b> {_esc(str(abstract_text).strip())}", styles["abstract"])
        abs_tbl = Table([[abs_p]], colWidths=[CONTENT_WIDTH], hAlign="LEFT")
        abs_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), COLOR_ABSTRACT_BG),
                    ("LINEABOVE", (0, 0), (-1, 0), 0.65, COLOR_INK),
                    ("LINEBELOW", (0, -1), (-1, -1), 0.65, COLOR_INK),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ]
            )
        )
        blocks.append(abs_tbl)
        blocks.append(Spacer(1, 8))

    return blocks


# ---------------------------------------------------------------------------
# Vector Figure 1: Academic Lineage DAG Drawing (Balanced Multi-Row TikZ Style)
# ---------------------------------------------------------------------------

def _measure_text(text: str, font_name: str, font_size: float) -> float:
    if not text:
        return 0.0
    try:
        return float(pdfmetrics.stringWidth(text, font_name, font_size))
    except Exception:
        return len(text) * font_size * 0.6


def _fit_text_to_width(text: Any, font_name: str, font_size: float, max_w: float) -> str:
    """Truncate text with ellipsis so its exact measured width is <= max_w."""
    s = _CTRL_RE.sub("", str(text or "")).strip()
    if not s or max_w <= 6.0:
        return ""
    if _measure_text(s, font_name, font_size) <= max_w:
        return s
    ell = "…"
    ell_w = _measure_text(ell, font_name, font_size)
    lo, hi = 0, len(s)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _measure_text(s[:mid], font_name, font_size) + ell_w <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return (s[:lo].rstrip() + ell) if lo > 0 else ell


def _wrap_text_to_width(
    text: Any,
    font_name: str,
    font_size: float,
    max_w: float,
    max_lines: int = 2,
) -> List[str]:
    """
    Wrap text into up to `max_lines` lines using exact pdfmetrics.stringWidth,
    preferring natural boundaries (space, _, -, /, .) and never overflowing max_w.
    """
    s = _CTRL_RE.sub("", str(text or "")).strip()
    if not s or max_w <= 6.0:
        return []
    if max_lines <= 1 or _measure_text(s, font_name, font_size) <= max_w:
        return [_fit_text_to_width(s, font_name, font_size, max_w)]

    # Split into tokens preserving separators like _, -, /, .
    tokens = [tok for tok in re.split(r"(\s+|[_/\-.])", s) if tok]
    lines: List[str] = []
    curr = ""

    idx = 0
    while idx < len(tokens) and len(lines) < max_lines:
        tok = tokens[idx]
        if not curr and tok.isspace():
            idx += 1
            continue
        cand = (curr + tok) if curr else tok.lstrip()
        if _measure_text(cand.rstrip(), font_name, font_size) <= max_w:
            curr = cand
            idx += 1
        else:
            if curr:
                lines.append(curr.rstrip())
                curr = ""
            else:
                # Single token longer than max_w: hard-split at exact width
                lo, hi = 1, len(tok)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if _measure_text(tok[:mid], font_name, font_size) <= max_w:
                        lo = mid
                    else:
                        hi = mid - 1
                lines.append(tok[:lo])
                tokens[idx] = tok[lo:]
                if not tokens[idx]:
                    idx += 1

    if curr and len(lines) < max_lines:
        lines.append(curr.rstrip())
    elif idx < len(tokens) and lines:
        # Remaining text didn't fit in max_lines: re-fit last line with ellipsis
        rem = (lines[-1] + "".join(tokens[idx:])).strip()
        lines[-1] = _fit_text_to_width(rem, font_name, font_size, max_w)

    return [ln for ln in lines[:max_lines] if ln]


def _draw_arrowhead(d: Drawing, x: float, y: float, direction: str, size: float = 3.8) -> None:
    """Draw a crisp filled arrowhead pointing right, left, down, or up at tip (x, y)."""
    hw = size * 0.52
    if direction == "right":
        pts = [x, y, x - size, y + hw, x - size, y - hw]
    elif direction == "left":
        pts = [x, y, x + size, y + hw, x + size, y - hw]
    elif direction == "down":
        pts = [x, y, x - hw, y + size, x + hw, y + size]
    else:  # up
        pts = [x, y, x - hw, y - size, x + hw, y - size]
    d.add(Polygon(pts, fillColor=COLOR_CHARCOAL, strokeColor=None))


def _build_lineage_dag_drawing(
    subgraph: Dict[str, Any],
    max_width: float = CONTENT_WIDTH,
    lang: str = "en",
    target_node_id: Optional[str] = None,
) -> Optional[Drawing]:
    """
    Build a publication-grade vector Lineage DAG diagram (LaTeX/TikZ style):
      - Balanced multi-row grid (max 4 stages per row) so cards stay wide & readable.
      - Integrated top stage header strip per card + pixel-exact 2-line wrapped titles.
      - Collision-free orthogonal routing with dedicated inter-row and under-row corridors.
    """
    _register_unicode_fonts()
    if not isinstance(subgraph, dict):
        return None
    nodes = [n for n in (subgraph.get("nodes") or []) if isinstance(n, dict) and n.get("id")]
    edges = [e for e in (subgraph.get("edges") or []) if isinstance(e, dict)]
    if not nodes:
        return None

    stage_groups: Dict[int, List[Dict[str, Any]]] = {}
    for nd in nodes:
        try:
            st_num = int(nd.get("stage", 0))
        except Exception:
            st_num = 0
        stage_groups.setdefault(st_num, []).append(nd)

    stage_keys = sorted(stage_groups.keys())
    n_stages = len(stage_keys)

    # Partition stages into balanced horizontal rows (max 4 per row)
    if n_stages <= 4:
        stage_rows: List[List[int]] = [stage_keys]
    else:
        n_rows_grid = int(math.ceil(n_stages / 4.0))
        base_per_row, extra = divmod(n_stages, n_rows_grid)
        stage_rows = []
        cursor = 0
        for r in range(n_rows_grid):
            cnt = base_per_row + (1 if r < extra else 0)
            stage_rows.append(stage_keys[cursor : cursor + cnt])
            cursor += cnt

    stage_to_grid: Dict[int, Tuple[int, int]] = {}
    for r_idx, row_stages in enumerate(stage_rows):
        for c_idx, st_num in enumerate(row_stages):
            stage_to_grid[st_num] = (r_idx, c_idx)

    # Pre-classify edges to size routing corridors accurately
    node_stage: Dict[str, int] = {}
    for st_num, nds in stage_groups.items():
        for nd in nds:
            node_stage[str(nd["id"])] = st_num

    valid_edges: List[Tuple[str, str]] = []
    for edge in edges:
        s_id = str(edge.get("source") or "")
        t_id = str(edge.get("target") or "")
        if s_id in node_stage and t_id in node_stage and s_id != t_id:
            valid_edges.append((s_id, t_id))

    cross_edges_between: Dict[int, List[Tuple[str, str]]] = {}  # row_idx -> edges leaving row_idx to row_idx+1..
    same_row_skip_edges: Dict[int, List[Tuple[str, str]]] = {}  # row_idx -> same-row edges skipping >= 1 col
    for s_id, t_id in valid_edges:
        sr, sc = stage_to_grid[node_stage[s_id]]
        tr, tc = stage_to_grid[node_stage[t_id]]
        if tr > sr:
            cross_edges_between.setdefault(sr, []).append((s_id, t_id))
        elif tr == sr and abs(tc - sc) >= 2:
            same_row_skip_edges.setdefault(sr, []).append((s_id, t_id))

    # Geometry parameters
    draw_w = float(max_width)
    pad_x = 12.0
    pad_y = 12.0
    col_gap = 20.0
    avail_w = max(160.0, draw_w - 2 * pad_x)
    max_cols_in_any_row = max(len(r) for r in stage_rows)
    card_w = min(145.0, max(78.0, (avail_w - max(0, max_cols_in_any_row - 1) * col_gap) / max(1, max_cols_in_any_row)))

    max_stack_overall = max(len(nds) for nds in stage_groups.values())
    card_h = 44.0 if max_stack_overall <= 3 else 36.0
    v_gap = 12.0 if max_stack_overall <= 3 else 9.0
    track_step = 5.5

    def _compute_vertical_layout(ch: float, vg: float) -> Tuple[float, List[float], List[float], List[float]]:
        row_heights: List[float] = []
        corridor_heights: List[float] = []
        skip_heights: List[float] = []
        for r_idx, row_stages in enumerate(stage_rows):
            max_stack = max(len(stage_groups[st]) for st in row_stages)
            rh = max_stack * ch + max(0, max_stack - 1) * vg
            row_heights.append(rh)

            n_skip = len(same_row_skip_edges.get(r_idx, []))
            sh = (10.0 + n_skip * track_step) if n_skip > 0 else 0.0
            skip_heights.append(sh)

            if r_idx < len(stage_rows) - 1:
                n_cross = len(cross_edges_between.get(r_idx, []))
                corr_h = max(26.0, 14.0 + max(1, n_cross) * track_step)
                corridor_heights.append(corr_h)
            else:
                corridor_heights.append(0.0)

        total_h = 2 * pad_y + sum(row_heights) + sum(skip_heights) + sum(corridor_heights)
        return total_h, row_heights, skip_heights, corridor_heights

    draw_h, row_heights, skip_heights, corridor_heights = _compute_vertical_layout(card_h, v_gap)
    # Safely cap height to <= 410pt so KeepTogether never overflows an A4 page
    if draw_h > 410.0:
        scale_v = max(0.68, (410.0 - 2 * pad_y) / max(1.0, draw_h - 2 * pad_y))
        card_h = max(30.0, card_h * scale_v)
        v_gap = max(7.0, v_gap * scale_v)
        draw_h, row_heights, skip_heights, corridor_heights = _compute_vertical_layout(card_h, v_gap)

    d = Drawing(draw_w, draw_h)
    # Crisp white academic figure frame
    d.add(
        Rect(
            0,
            0,
            draw_w,
            draw_h,
            rx=2.5,
            ry=2.5,
            fillColor=COLOR_WHITE,
            strokeColor=COLOR_RULE_LIGHT,
            strokeWidth=0.75,
        )
    )

    # Compute node rectangles (ReportLab y=0 is at bottom)
    # node_pos[id] = (x, y, w, h, row_idx, col_idx, stack_idx)
    node_pos: Dict[str, Tuple[float, float, float, float, int, int, int]] = {}
    row_bottom_y: List[float] = []
    corridor_top_y: List[float] = []
    corridor_bot_y: List[float] = []

    curr_top_y = draw_h - pad_y
    for r_idx, row_stages in enumerate(stage_rows):
        rh = row_heights[r_idx]
        n_rcols = len(row_stages)
        row_total_w = n_rcols * card_w + max(0, n_rcols - 1) * col_gap
        row_start_x = pad_x + max(0.0, (avail_w - row_total_w) / 2.0)

        for c_idx, st_num in enumerate(row_stages):
            col_x = row_start_x + c_idx * (card_w + col_gap)
            col_nodes = stage_groups[st_num]
            col_h = len(col_nodes) * card_h + max(0, len(col_nodes) - 1) * v_gap
            col_top = curr_top_y - max(0.0, (rh - col_h) / 2.0)
            for s_idx, nd in enumerate(col_nodes):
                ny = col_top - (s_idx + 1) * card_h - s_idx * v_gap
                node_pos[str(nd["id"])] = (col_x, ny, card_w, card_h, r_idx, c_idx, s_idx)

        r_bot = curr_top_y - rh
        row_bottom_y.append(r_bot)
        after_skip_y = r_bot - skip_heights[r_idx]
        corridor_top_y.append(after_skip_y)
        next_top_y = after_skip_y - corridor_heights[r_idx]
        corridor_bot_y.append(next_top_y)
        curr_top_y = next_top_y

    # Pre-compute horizontal port fan-outs for cross-row edges sharing a source or target
    cross_out_by_src: Dict[str, List[Tuple[str, str]]] = {}
    cross_in_by_tgt: Dict[str, List[Tuple[str, str]]] = {}
    for r_idx, elist in cross_edges_between.items():
        # Deterministic ordering left-to-right by (src_col, tgt_col)
        elist.sort(key=lambda pair: (node_pos[pair[0]][5], node_pos[pair[1]][5], pair[0], pair[1]))
        for pair in elist:
            cross_out_by_src.setdefault(pair[0], []).append(pair)
            cross_in_by_tgt.setdefault(pair[1], []).append(pair)

    def _port_x(nx: float, nw: float, idx: int, count: int) -> float:
        if count <= 1:
            return nx + nw / 2.0
        span = min(nw * 0.56, (count - 1) * 14.0)
        start = nx + (nw - span) / 2.0
        return start + (idx / float(count - 1)) * span

    arrow_sz = 3.8
    edge_stroke = COLOR_MUTED
    edge_w = 0.75

    # Draw edges (behind cards)
    skip_counter_by_row: Dict[int, int] = {}
    cross_counter_by_row: Dict[int, int] = {}

    for s_id, t_id in valid_edges:
        sx, sy, sw, sh, sr, sc, s_stack = node_pos[s_id]
        tx, ty, tw, th, tr, tc, t_stack = node_pos[t_id]

        # Case 1: Same row, same column (vertical chain inside a stage, e.g. Stage 2)
        if sr == tr and sc == tc:
            cx = sx + sw / 2.0
            if sy > ty:
                # Downward
                if abs(t_stack - s_stack) == 1:
                    d.add(Line(cx, sy, cx, ty + th + arrow_sz, strokeColor=edge_stroke, strokeWidth=edge_w))
                    _draw_arrowhead(d, cx, ty + th, "down", arrow_sz)
                else:
                    # Skip an intermediate node in the same column via a narrow right offset
                    ox = sx + sw + min(8.0, col_gap * 0.4)
                    pts = [sx + sw, sy + sh * 0.45, ox, sy + sh * 0.45, ox, ty + th * 0.55, tx + tw + arrow_sz, ty + th * 0.55]
                    d.add(PolyLine(pts, strokeColor=edge_stroke, strokeWidth=edge_w))
                    _draw_arrowhead(d, tx + tw, ty + th * 0.55, "left", arrow_sz)
            else:
                d.add(Line(cx, sy + sh, cx, ty - arrow_sz, strokeColor=edge_stroke, strokeWidth=edge_w))
                _draw_arrowhead(d, cx, ty, "up", arrow_sz)
            continue

        # Case 2: Same row, adjacent column (sc + 1 == tc)
        if sr == tr and tc == sc + 1:
            x1, y1 = sx + sw, sy + sh / 2.0
            x2, y2 = tx, ty + th / 2.0
            if abs(y1 - y2) < 0.5:
                d.add(Line(x1, y1, x2 - arrow_sz, y2, strokeColor=edge_stroke, strokeWidth=edge_w))
            else:
                mid_x = (x1 + x2) / 2.0
                pts = [x1, y1, mid_x, y1, mid_x, y2, x2 - arrow_sz, y2]
                d.add(PolyLine(pts, strokeColor=edge_stroke, strokeWidth=edge_w))
            _draw_arrowhead(d, x2, y2, "right", arrow_sz)
            continue

        # Case 3: Same row, skip column (|tc - sc| >= 2) -> dedicated under-row bypass lane
        if sr == tr and abs(tc - sc) >= 2:
            k_idx = skip_counter_by_row.get(sr, 0)
            skip_counter_by_row[sr] = k_idx + 1
            lane_y = row_bottom_y[sr] - 6.5 - k_idx * track_step
            x1 = sx + sw / 2.0
            x2 = tx + tw / 2.0
            pts = [x1, sy, x1, lane_y, x2, lane_y, x2, ty - arrow_sz]
            d.add(PolyLine(pts, strokeColor=edge_stroke, strokeWidth=edge_w))
            _draw_arrowhead(d, x2, ty, "up", arrow_sz)
            continue

        # Case 4: Cross-row forward (tr > sr) -> dedicated inter-row corridor
        if tr > sr:
            out_list = cross_out_by_src.get(s_id, [(s_id, t_id)])
            in_list = cross_in_by_tgt.get(t_id, [(s_id, t_id)])
            out_i = out_list.index((s_id, t_id)) if (s_id, t_id) in out_list else 0
            in_i = in_list.index((s_id, t_id)) if (s_id, t_id) in in_list else 0

            sx_p = _port_x(sx, sw, out_i, len(out_list))
            tx_p = _port_x(tx, tw, in_i, len(in_list))

            track_i = cross_counter_by_row.get(sr, 0)
            cross_counter_by_row[sr] = track_i + 1
            corr_t = corridor_top_y[sr]
            corr_b = corridor_bot_y[sr]
            n_c = max(1, len(cross_edges_between.get(sr, [])))
            lane_y = corr_t - ((track_i + 1.0) / float(n_c + 1.0)) * max(10.0, corr_t - corr_b)

            if tr == sr + 1:
                pts = [sx_p, sy, sx_p, lane_y, tx_p, lane_y, tx_p, ty + th + arrow_sz]
                d.add(PolyLine(pts, strokeColor=edge_stroke, strokeWidth=edge_w))
                _draw_arrowhead(d, tx_p, ty + th, "down", arrow_sz)
            else:
                # Spans >= 2 rows: route via right margin into target row's top corridor
                margin_x = draw_w - pad_x * 0.45 - (track_i % 3) * 3.0
                tgt_corr_y = (corridor_top_y[tr - 1] + corridor_bot_y[tr - 1]) / 2.0
                pts = [sx_p, sy, sx_p, lane_y, margin_x, lane_y, margin_x, tgt_corr_y, tx_p, tgt_corr_y, tx_p, ty + th + arrow_sz]
                d.add(PolyLine(pts, strokeColor=edge_stroke, strokeWidth=edge_w))
                _draw_arrowhead(d, tx_p, ty + th, "down", arrow_sz)
            continue

        # Fallback: backward edge (rare)
        x1, y1 = sx, sy + sh / 2.0
        x2, y2 = tx + tw, ty + th / 2.0
        d.add(Line(x1, y1, x2 + arrow_sz, y2, strokeColor=edge_stroke, strokeWidth=edge_w))
        _draw_arrowhead(d, x2, y2, "left", arrow_sz)

    # Draw scholarly node cards (top accent bar + integrated stage header strip + wrapped title + subtitle)
    hdr_strip_h = 11.2 if card_h >= 38.0 else 9.6
    accent_bar_h = 2.2
    stage_fs = 5.3 if card_h >= 38.0 else 4.8
    title_fs = 6.7 if card_w >= 98.0 else 6.1
    sub_fs = 5.5 if card_w >= 98.0 else 5.0
    inner_pad_x = 5.0

    for nd in nodes:
        nid = str(nd["id"])
        if nid not in node_pos:
            continue
        nx, ny, nw, nh, _, _, _ = node_pos[nid]
        nk = str(nd.get("node_kind") or "")
        st_num = node_stage[nid]
        accent_col = colors.HexColor(NODE_KIND_COLORS.get(nk, "#475569"))
        is_target = bool(target_node_id and nid == target_node_id)

        # Card container
        d.add(
            Rect(
                nx,
                ny,
                nw,
                nh,
                rx=2.4,
                ry=2.4,
                fillColor=COLOR_NAVY_SOFT if is_target else COLOR_WHITE,
                strokeColor=COLOR_INK if is_target else COLOR_RULE,
                strokeWidth=1.15 if is_target else 0.65,
            )
        )
        # Integrated stage header tint strip
        hdr_y = ny + nh - hdr_strip_h
        d.add(
            Rect(
                nx + 0.4,
                hdr_y,
                nw - 0.8,
                hdr_strip_h - 0.4,
                rx=1.5,
                ry=1.5,
                fillColor=COLOR_TINT,
                strokeColor=None,
            )
        )
        # Top colored accent bar
        d.add(
            Rect(
                nx + 0.4,
                ny + nh - accent_bar_h,
                nw - 0.8,
                accent_bar_h,
                rx=1.0,
                ry=1.0,
                fillColor=accent_col,
                strokeColor=None,
            )
        )
        # Hairline divider under stage header strip
        d.add(Line(nx + 0.4, hdr_y, nx + nw - 0.4, hdr_y, strokeColor=COLOR_RULE_LIGHT, strokeWidth=0.5))

        text_avail_w = max(20.0, nw - 2 * inner_pad_x)
        stage_tag = f"S{st_num} · {_stage_short_label(st_num, lang).upper()}"
        stage_tag_fit = _fit_text_to_width(stage_tag, FONT_SANS_BOLD, stage_fs, text_avail_w)
        d.add(
            String(
                nx + inner_pad_x,
                hdr_y + (hdr_strip_h - accent_bar_h - stage_fs) / 2.0 + 0.6,
                stage_tag_fit,
                fontName=FONT_SANS_BOLD,
                fontSize=stage_fs,
                fillColor=accent_col,
            )
        )

        # Card body: 1- or 2-line exact-width wrapped title + subtitle/shape
        body_h = nh - hdr_strip_h
        raw_title = nd.get("label") or nd.get("entity_id") or nid
        raw_sub = nd.get("shape") or nd.get("subtitle") or _stage_label(nk, lang)
        if nd.get("subtitle") and nd.get("shape") and str(nd["subtitle"]) != str(nd["shape"]):
            cand_sub = f"{nd['subtitle']} · {nd['shape']}"
            raw_sub = cand_sub if _measure_text(cand_sub, FONT_SANS, sub_fs) <= text_avail_w else nd["shape"]

        title_lines = _wrap_text_to_width(raw_title, FONT_SANS_BOLD, title_fs, text_avail_w, max_lines=2 if body_h >= 28.0 else 1)
        sub_fit = _fit_text_to_width(raw_sub, FONT_SANS, sub_fs, text_avail_w)

        if len(title_lines) >= 2:
            line_lead = title_fs + 1.5
            y_line1 = ny + body_h - title_fs - 3.2
            y_line2 = y_line1 - line_lead
            d.add(String(nx + inner_pad_x, y_line1, title_lines[0], fontName=FONT_SANS_BOLD, fontSize=title_fs, fillColor=COLOR_INK))
            d.add(String(nx + inner_pad_x, y_line2, title_lines[1], fontName=FONT_SANS_BOLD, fontSize=title_fs, fillColor=COLOR_INK))
            if sub_fit and (y_line2 - sub_fs - 2.5) >= ny + 2.0:
                d.add(String(nx + inner_pad_x, ny + 3.2, sub_fit, fontName=FONT_SANS, fontSize=sub_fs, fillColor=COLOR_MUTED))
        else:
            t_str = title_lines[0] if title_lines else _fit_text_to_width(raw_title, FONT_SANS_BOLD, title_fs, text_avail_w)
            if sub_fit and body_h >= 22.0:
                d.add(String(nx + inner_pad_x, ny + body_h * 0.56, t_str, fontName=FONT_SANS_BOLD, fontSize=title_fs, fillColor=COLOR_INK))
                d.add(String(nx + inner_pad_x, ny + body_h * 0.20, sub_fit, fontName=FONT_SANS, fontSize=sub_fs, fillColor=COLOR_MUTED))
            else:
                d.add(String(nx + inner_pad_x, ny + (body_h - title_fs) / 2.0 + 0.8, t_str, fontName=FONT_SANS_BOLD, fontSize=title_fs, fillColor=COLOR_INK))

    return d


# ---------------------------------------------------------------------------
# Vector Figure 2: Publication-Grade Training Loss Curve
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
    Build a publication-grade vector training loss curve (grayscale-safe:
    solid Oxford Blue train loss, dashed Vermilion val loss, dotted Forest Green best epoch).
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
            try:
                ep = int(row.get("epoch", idx))
            except Exception:
                ep = idx
            lv = _to_finite_float(row.get("loss"))
            if lv is not None:
                loss_pts.append((ep, lv))
            vlv = _to_finite_float(row.get("val_loss"))
            if vlv is not None:
                val_loss_pts.append((ep, vlv))
    else:
        for key_name, bucket in (("loss", loss_pts), ("val_loss", val_loss_pts)):
            raw_arr = history_entry.get(key_name)
            if isinstance(raw_arr, list):
                for idx, v in enumerate(raw_arr, 1):
                    fv = _to_finite_float(v)
                    if fv is not None:
                        bucket.append((idx, fv))

    if not loss_pts and not val_loss_pts:
        return None

    draw_w = float(max_width)
    draw_h = 175.0
    pad_l = 52.0
    pad_r = 18.0
    pad_t = 24.0
    pad_b = 30.0
    plot_w = max(80.0, draw_w - pad_l - pad_r)
    plot_h = max(60.0, draw_h - pad_t - pad_b)

    all_epochs = [ep for ep, _ in loss_pts] + [ep for ep, _ in val_loss_pts]
    all_vals = [v for _, v in loss_pts] + [v for _, v in val_loss_pts]

    x_min_raw = min(all_epochs)
    x_max_raw = max(all_epochs)
    if x_max_raw == x_min_raw:
        x_min, x_max = float(x_min_raw) - 0.5, float(x_max_raw) + 0.5
    else:
        x_min, x_max = float(x_min_raw), float(x_max_raw)
    x_span = max(1e-9, x_max - x_min)

    y_min_raw = min(all_vals)
    y_max_raw = max(all_vals)
    if abs(y_max_raw - y_min_raw) < 1e-12:
        pad_val = max(abs(y_min_raw) * 0.15, 0.05)
        y_min, y_max = y_min_raw - pad_val, y_max_raw + pad_val
    else:
        margin_y = (y_max_raw - y_min_raw) * 0.08
        y_min, y_max = y_min_raw - margin_y, y_max_raw + margin_y
    y_span = max(1e-12, y_max - y_min)

    def _map_x(ep_val: float) -> float:
        return pad_l + ((float(ep_val) - x_min) / x_span) * plot_w

    def _map_y(v: float) -> float:
        return pad_b + ((float(v) - y_min) / y_span) * plot_h

    d = Drawing(draw_w, draw_h)
    d.add(Rect(0, 0, draw_w, draw_h, rx=2, ry=2, fillColor=COLOR_WHITE, strokeColor=COLOR_RULE_LIGHT, strokeWidth=0.65))

    is_tr = _normalize_lang(lang) == "tr"
    y_axis_lbl = "Kayıp (Loss)" if is_tr else "Loss"
    d.add(String(pad_l, draw_h - 14.0, y_axis_lbl, fontName=FONT_SERIF_BOLD, fontSize=7.4, fillColor=COLOR_INK))

    # Dashed horizontal gridlines & Y ticks
    n_y_ticks = 5
    for i in range(n_y_ticks):
        frac = i / float(n_y_ticks - 1)
        yv = y_min + frac * y_span
        py = pad_b + frac * plot_h
        if i > 0:
            d.add(Line(pad_l, py, pad_l + plot_w, py, strokeColor=COLOR_RULE_LIGHT, strokeWidth=0.5, strokeDashArray=[2, 2]))
        d.add(Line(pad_l - 3.0, py, pad_l, py, strokeColor=COLOR_INK, strokeWidth=0.6))
        lbl = f"{yv:.2e}" if (abs(yv) > 0 and (abs(yv) < 1e-3 or abs(yv) >= 1e4)) else f"{yv:.4g}"
        d.add(String(pad_l - 5.5, py - 2.2, lbl, fontName=FONT_MONO, fontSize=6.2, fillColor=COLOR_CHARCOAL, textAnchor="end"))

    # X ticks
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
        d.add(Line(px, pad_b - 3.0, px, pad_b, strokeColor=COLOR_INK, strokeWidth=0.6))
        d.add(String(px, pad_b - 11.5, str(ep_t), fontName=FONT_MONO, fontSize=6.2, fillColor=COLOR_CHARCOAL, textAnchor="middle"))

    # Clean left & bottom spines (publication style)
    d.add(Line(pad_l, pad_b, pad_l + plot_w, pad_b, strokeColor=COLOR_INK, strokeWidth=0.85))
    d.add(Line(pad_l, pad_b, pad_l, pad_b + plot_h, strokeColor=COLOR_INK, strokeWidth=0.85))

    x_axis_lbl = "Epok (Epoch)" if is_tr else "Epoch"
    d.add(String(pad_l + plot_w / 2.0, 6.5, x_axis_lbl, fontName=FONT_SERIF_BOLD, fontSize=7.4, fillColor=COLOR_INK, textAnchor="middle"))

    # Best epoch vertical dotted Forest Green marker
    best_ep = history_entry.get("best_epoch")
    best_ep_int: Optional[int] = None
    if best_ep is not None:
        try:
            best_ep_int = int(best_ep)
        except Exception:
            best_ep_int = None

    if best_ep_int is not None and x_min <= best_ep_int <= x_max:
        bx = _map_x(best_ep_int)
        d.add(Line(bx, pad_b, bx, pad_b + plot_h, strokeColor=COLOR_FOREST, strokeWidth=0.95, strokeDashArray=[2, 2]))
        best_lbl = f"Best ep {best_ep_int}"
        anchor = "end" if bx > (pad_l + plot_w * 0.78) else "start"
        lbl_x = bx - 3.5 if anchor == "end" else bx + 3.5
        d.add(String(lbl_x, pad_b + plot_h - 9.0, best_lbl, fontName=FONT_SANS_BOLD, fontSize=6.2, fillColor=COLOR_FOREST, textAnchor=anchor))

    # Training loss (solid Oxford Blue)
    if len(loss_pts) >= 2:
        pts: List[float] = []
        for ep, v in loss_pts:
            pts.extend([_map_x(ep), _map_y(v)])
        d.add(PolyLine(pts, strokeColor=COLOR_OXFORD_BLUE, strokeWidth=1.55))
    if len(loss_pts) <= 20:
        for ep, v in loss_pts:
            d.add(Circle(_map_x(ep), _map_y(v), 2.0, fillColor=COLOR_OXFORD_BLUE, strokeColor=COLOR_WHITE, strokeWidth=0.4))

    # Validation loss (dashed Vermilion — grayscale distinguishable)
    if len(val_loss_pts) >= 2:
        vpts: List[float] = []
        for ep, v in val_loss_pts:
            vpts.extend([_map_x(ep), _map_y(v)])
        d.add(PolyLine(vpts, strokeColor=COLOR_VERMILION, strokeWidth=1.45, strokeDashArray=[4, 2]))
    if len(val_loss_pts) <= 20:
        for ep, v in val_loss_pts:
            d.add(Circle(_map_x(ep), _map_y(v), 2.0, fillColor=COLOR_VERMILION, strokeColor=COLOR_WHITE, strokeWidth=0.4))

    # Framed legend (top-right)
    leg_entries: List[Tuple[str, Any, Optional[List[int]]]] = []
    if loss_pts:
        leg_entries.append(("train loss" if not is_tr else "eğitim kaybı", COLOR_OXFORD_BLUE, None))
    if val_loss_pts:
        leg_entries.append(("val loss" if not is_tr else "doğrulama kaybı", COLOR_VERMILION, [4, 2]))
    if leg_entries:
        leg_w = sum(64.0 for _ in leg_entries) + 10.0
        leg_h = 14.0
        leg_x = draw_w - pad_r - leg_w
        leg_y = draw_h - 19.0
        d.add(Rect(leg_x, leg_y, leg_w, leg_h, rx=1.5, ry=1.5, fillColor=COLOR_WHITE, strokeColor=COLOR_RULE_LIGHT, strokeWidth=0.6))
        cx = leg_x + 6.0
        for lbl_txt, col, dash in leg_entries:
            line_kwargs: Dict[str, Any] = {"strokeColor": col, "strokeWidth": 1.5}
            if dash:
                line_kwargs["strokeDashArray"] = dash
            d.add(Line(cx, leg_y + 7.0, cx + 11.0, leg_y + 7.0, **line_kwargs))
            d.add(String(cx + 14.0, leg_y + 4.5, lbl_txt, fontName=FONT_SANS, fontSize=6.2, fillColor=COLOR_CHARCOAL))
            cx += 64.0

    return d


# ---------------------------------------------------------------------------
# Vector Figure 3: Publication-Grade Cluster Mean Waveforms Chart
# ---------------------------------------------------------------------------

_CLUSTER_WAVEFORM_COLORS: Tuple[str, ...] = (
    "#1e40af",
    "#b91c1c",
    "#15803d",
    "#b45309",
    "#6d28d9",
    "#0f766e",
    "#be185d",
    "#374151",
    "#0369a1",
    "#4d7c0f",
)

_CLUSTER_WAVEFORM_DASHES: Tuple[Optional[List[float]], ...] = (
    None,
    None,
    None,
    None,
    None,
    [5, 2],
    [2, 2],
    [6, 2, 1.5, 2],
    [4, 2],
    [3, 1.5],
)


def _fmt_profile_stat(val: Any) -> str:
    fv = _to_finite_float(val)
    if fv is None:
        return "—"
    if fv == 0.0:
        return "0"
    if abs(fv) < 1e-3 or abs(fv) >= 1e5:
        return f"{fv:.2e}"
    return f"{fv:.4g}"


def _build_cluster_mean_waveforms_chart(
    profiles_info: Dict[str, Any],
    max_width: float = CONTENT_WIDTH,
    lang: str = "en",
) -> Optional[Drawing]:
    """
    Build a publication-grade ReportLab vector chart showing mean signal waveforms
    per cluster (up to 10 clusters, colorblind-safe palette + dash patterns for
    clusters 5+ for grayscale print readability).
    """
    _register_unicode_fonts()
    if not isinstance(profiles_info, dict) or not profiles_info.get("available"):
        return None
    raw_profiles = profiles_info.get("profiles")
    if not isinstance(raw_profiles, list) or not raw_profiles:
        return None

    raw_x = profiles_info.get("x_axis_indices")
    sig_len_val = _to_finite_float(profiles_info.get("signal_length"))
    sig_len = int(sig_len_val) if (sig_len_val is not None and sig_len_val > 1) else None

    series: List[Tuple[str, List[Tuple[float, float]]]] = []
    for p in raw_profiles:
        if len(series) >= 10:
            break
        if not isinstance(p, dict):
            continue
        wf = p.get("mean_waveform")
        if not isinstance(wf, list) or not wf:
            continue

        pts: List[Tuple[float, float]] = []
        use_raw_x = isinstance(raw_x, list) and len(raw_x) == len(wf)
        for i, y_raw in enumerate(wf):
            yv = _to_finite_float(y_raw)
            if yv is None:
                continue
            if use_raw_x:
                xv = _to_finite_float(raw_x[i])
                if xv is None:
                    xv = float(i)
            elif sig_len is not None and len(wf) > 1 and len(wf) != sig_len:
                xv = i * (float(sig_len - 1) / float(len(wf) - 1))
            else:
                xv = float(i)
            pts.append((xv, yv))

        if not pts:
            continue
        lbl = str(p.get("label") or f"Cluster {p.get('cluster_id', len(series))}").strip()
        series.append((lbl, pts))

    if not series:
        return None

    draw_w = float(max_width)
    draw_h = 188.0
    pad_l = 52.0
    pad_r = 16.0
    pad_b = 30.0
    plot_w = max(80.0, draw_w - pad_l - pad_r)

    # Pre-wrap legend items above the plot area (max 4 per row so curves never get obscured)
    leg_fs = 6.0
    swatch_w = 13.0
    swatch_gap = 3.0
    item_gap = 9.0
    max_lbl_w = 88.0
    leg_rows: List[List[Tuple[str, int, float]]] = []
    curr_row: List[Tuple[str, int, float]] = []
    curr_row_w = 0.0
    leg_inner_max_w = max(120.0, plot_w - 10.0)

    for s_idx, (lbl, _) in enumerate(series):
        fit_lbl = _fit_text_to_width(lbl, FONT_SANS, leg_fs, max_lbl_w)
        item_w = swatch_w + swatch_gap + _measure_text(fit_lbl, FONT_SANS, leg_fs)
        needed = item_w if not curr_row else (item_gap + item_w)
        if curr_row and (len(curr_row) >= 4 or curr_row_w + needed > leg_inner_max_w):
            leg_rows.append(curr_row)
            curr_row = [(fit_lbl, s_idx, item_w)]
            curr_row_w = item_w
        else:
            curr_row.append((fit_lbl, s_idx, item_w))
            curr_row_w += needed
    if curr_row:
        leg_rows.append(curr_row)

    leg_row_h = 10.0
    leg_box_h = len(leg_rows) * leg_row_h + 4.5
    top_margin = 6.0
    y_lbl_h = 11.5
    pad_t = top_margin + leg_box_h + 3.5 + y_lbl_h + 2.5
    plot_h = max(60.0, draw_h - pad_t - pad_b)

    all_x = [x for _, pts in series for x, _ in pts]
    all_y = [y for _, pts in series for _, y in pts]

    x_min_raw, x_max_raw = min(all_x), max(all_x)
    if abs(x_max_raw - x_min_raw) < 1e-12:
        x_min, x_max = x_min_raw - 0.5, x_max_raw + 0.5
    else:
        x_min, x_max = x_min_raw, x_max_raw
    x_span = max(1e-12, x_max - x_min)

    y_min_raw, y_max_raw = min(all_y), max(all_y)
    if abs(y_max_raw - y_min_raw) < 1e-12:
        pad_val = max(abs(y_min_raw) * 0.15, 0.05)
        y_min, y_max = y_min_raw - pad_val, y_max_raw + pad_val
    else:
        margin_y = (y_max_raw - y_min_raw) * 0.08
        y_min, y_max = y_min_raw - margin_y, y_max_raw + margin_y
    y_span = max(1e-12, y_max - y_min)

    def _map_x(xv: float) -> float:
        return pad_l + ((xv - x_min) / x_span) * plot_w

    def _map_y(yv: float) -> float:
        return pad_b + ((yv - y_min) / y_span) * plot_h

    d = Drawing(draw_w, draw_h)
    d.add(Rect(0, 0, draw_w, draw_h, rx=2, ry=2, fillColor=COLOR_WHITE, strokeColor=COLOR_RULE_LIGHT, strokeWidth=0.65))

    is_tr = _normalize_lang(lang) == "tr"
    y_axis_lbl = "Genlik" if is_tr else "Amplitude"
    x_axis_lbl = "Sinyal İndeksi" if is_tr else "Signal Index"

    # Legend box cleanly above the Y-axis label and plot area
    leg_box_y = draw_h - top_margin - leg_box_h
    d.add(
        Rect(
            pad_l,
            leg_box_y,
            plot_w,
            leg_box_h,
            rx=1.5,
            ry=1.5,
            fillColor=COLOR_ABSTRACT_BG,
            strokeColor=COLOR_RULE_LIGHT,
            strokeWidth=0.55,
        )
    )
    for r_idx, row_items in enumerate(leg_rows):
        row_total_w = sum(w for _, _, w in row_items) + item_gap * max(0, len(row_items) - 1)
        cx = pad_l + max(5.0, (plot_w - row_total_w) / 2.0)
        ry_mid = leg_box_y + leg_box_h - 2.25 - (r_idx + 0.5) * leg_row_h
        for fit_lbl, s_idx, item_w in row_items:
            col = colors.HexColor(_CLUSTER_WAVEFORM_COLORS[s_idx % len(_CLUSTER_WAVEFORM_COLORS)])
            dash = _CLUSTER_WAVEFORM_DASHES[s_idx % len(_CLUSTER_WAVEFORM_DASHES)]
            line_kwargs: Dict[str, Any] = {"strokeColor": col, "strokeWidth": 1.35}
            if dash:
                line_kwargs["strokeDashArray"] = dash
            d.add(Line(cx, ry_mid, cx + swatch_w, ry_mid, **line_kwargs))
            d.add(
                String(
                    cx + swatch_w + swatch_gap,
                    ry_mid - 2.0,
                    fit_lbl,
                    fontName=FONT_SANS,
                    fontSize=leg_fs,
                    fillColor=COLOR_CHARCOAL,
                )
            )
            cx += item_w + item_gap

    # Y-axis label placed cleanly between legend and plot area
    d.add(String(pad_l, pad_b + plot_h + 3.8, y_axis_lbl, fontName=FONT_SERIF_BOLD, fontSize=7.2, fillColor=COLOR_INK))

    # Dashed horizontal gridlines & 5 Y ticks
    n_y_ticks = 5
    for i in range(n_y_ticks):
        frac = i / float(n_y_ticks - 1)
        yv = y_min + frac * y_span
        py = pad_b + frac * plot_h
        if i > 0:
            d.add(Line(pad_l, py, pad_l + plot_w, py, strokeColor=COLOR_RULE_LIGHT, strokeWidth=0.5, strokeDashArray=[2, 2]))
        d.add(Line(pad_l - 3.0, py, pad_l, py, strokeColor=COLOR_INK, strokeWidth=0.6))
        lbl = f"{yv:.2e}" if (abs(yv) > 0 and (abs(yv) < 1e-3 or abs(yv) >= 1e4)) else f"{yv:.4g}"
        d.add(String(pad_l - 5.5, py - 2.2, lbl, fontName=FONT_MONO, fontSize=6.1, fillColor=COLOR_CHARCOAL, textAnchor="end"))

    # 5-6 X ticks
    if abs(x_max_raw - x_min_raw) < 1e-12:
        x_tick_vals = [x_min_raw]
    else:
        n_x_ticks = 6
        x_tick_vals = [x_min_raw + (i / float(n_x_ticks - 1)) * (x_max_raw - x_min_raw) for i in range(n_x_ticks)]

    seen_x_labels: set = set()
    for xt in x_tick_vals:
        if abs(xt - round(xt)) < 1e-6 or (x_max_raw - x_min_raw) >= 10:
            xt_lbl = str(int(round(xt)))
        else:
            xt_lbl = f"{xt:.3g}"
        if xt_lbl in seen_x_labels:
            continue
        seen_x_labels.add(xt_lbl)
        px = _map_x(xt)
        d.add(Line(px, pad_b - 3.0, px, pad_b, strokeColor=COLOR_INK, strokeWidth=0.6))
        d.add(String(px, pad_b - 11.5, xt_lbl, fontName=FONT_MONO, fontSize=6.1, fillColor=COLOR_CHARCOAL, textAnchor="middle"))

    # Left & bottom publication spines
    d.add(Line(pad_l, pad_b, pad_l + plot_w, pad_b, strokeColor=COLOR_INK, strokeWidth=0.85))
    d.add(Line(pad_l, pad_b, pad_l, pad_b + plot_h, strokeColor=COLOR_INK, strokeWidth=0.85))
    d.add(String(pad_l + plot_w / 2.0, 6.5, x_axis_lbl, fontName=FONT_SERIF_BOLD, fontSize=7.2, fillColor=COLOR_INK, textAnchor="middle"))

    # Plot cluster mean waveforms
    for s_idx, (_, pts) in enumerate(series):
        col = colors.HexColor(_CLUSTER_WAVEFORM_COLORS[s_idx % len(_CLUSTER_WAVEFORM_COLORS)])
        dash = _CLUSTER_WAVEFORM_DASHES[s_idx % len(_CLUSTER_WAVEFORM_DASHES)]
        if len(pts) >= 2:
            flat_pts: List[float] = []
            for xv, yv in pts:
                flat_pts.extend([_map_x(xv), _map_y(yv)])
            pl_kwargs: Dict[str, Any] = {"strokeColor": col, "strokeWidth": 1.25}
            if dash:
                pl_kwargs["strokeDashArray"] = dash
            d.add(PolyLine(flat_pts, **pl_kwargs))
        else:
            xv, yv = pts[0]
            d.add(Circle(_map_x(xv), _map_y(yv), 2.0, fillColor=col, strokeColor=COLOR_WHITE, strokeWidth=0.4))

    return d


# ---------------------------------------------------------------------------
# Specialized Academic Booktabs Table Renderers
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
        cfg_str = ", ".join(f"{k}={_format_value(v, 30)}" for k, v in list(cfg.items())[:5]) if isinstance(cfg, dict) and cfg else "—"
        trainable = layer.get("trainable", True)
        tr_txt = ("Evet" if trainable else "Hayır") if is_tr else ("Yes" if trainable else "No")
        params_val = int(layer.get("params") or 0)
        rows.append([
            str(layer.get("index", idx)),
            str(layer.get("name") or f"layer_{idx}"),
            str(layer.get("layer_type") or layer.get("type") or "Layer"),
            _format_tensor_shapes(layer.get("input_shape")),
            _format_tensor_shapes(layer.get("output_shape")),
            str(layer.get("activation") or "—"),
            f"{params_val:,}",
            tr_txt,
            cfg_str,
        ])

    col_widths = [18, 66, 52, 58, 58, 44, 46, 40, CONTENT_WIDTH - 382]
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
        op_name = str(step.get("operation") or step.get("op") or step.get("type") or step.get("name") or f"op_{idx}")
        raw_params = step.get("params") if isinstance(step.get("params"), dict) else {
            k: v for k, v in step.items() if k not in ("operation", "op", "type", "name", "id", "enabled", "order")
        }
        p_str = _format_value(raw_params, max_len=240) if raw_params else "—"
        rows.append([str(step.get("order", idx)), op_name, p_str])

    return _make_table(
        headers,
        rows,
        [24, 128, CONTENT_WIDTH - 152],
        styles=styles,
        right_align_cols=[0],
        mono_cols=[1],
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
            _stage_label(str(ds.get("kind") or ds.get("node_kind") or "raw_dataset"), lang),
            shape_str,
            role_str,
            src_str,
        ])

    col_widths = [20, 120, 82, 66, 68, CONTENT_WIDTH - 356]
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
    ep_w = 52.0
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
# Zero-Dependency Pure-Python PDF 1.4 Fallback (used only if reportlab is absent)
# ---------------------------------------------------------------------------

_TR_ASCII_MAP = str.maketrans({
    "ğ": "g", "Ğ": "G", "ş": "s", "Ş": "S", "ı": "i", "İ": "I",
    "ö": "o", "Ö": "O", "ü": "u", "Ü": "U", "ç": "c", "Ç": "C",
    "×": "x", "·": "-", "—": "-", "–": "-", "±": "+/-", "≥": ">=", "≤": "<=",
    "“": '"', "”": '"', "‘": "'", "’": "'", "…": "...", "★": "*", "Σ": "Sum",
})


def _pdf_escape_ascii(text: str) -> str:
    clean = str(text or "").translate(_TR_ASCII_MAP).encode("ascii", errors="replace").decode("ascii")
    return clean.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _render_plain_text_pdf_fallback(title: str, markdown_text: str, lang: str = "en") -> bytes:
    """
    Minimal pure-Python PDF 1.4 generator used when `reportlab` is not installed.
    """
    is_tr = _normalize_lang(lang) == "tr"
    ts_utc = _utc_now_str()
    wrapped: List[Tuple[str, bool]] = []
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


# ---------------------------------------------------------------------------
# Public API 1: Academic Methods & Provenance PDF
# ---------------------------------------------------------------------------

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
    doc_title = "Hesaplamalı Yöntemler ve Köken Raporu" if is_tr else "Computational Methods & Provenance Report"

    if not REPORTLAB_AVAILABLE:
        md_text = str(lineage.get("methods_markdown") or f"# {doc_title}: {entity_label}\n")
        return _render_plain_text_pdf_fallback(f"{doc_title} - {entity_label}", md_text, lang=norm_lang)

    _register_unicode_fonts()
    styles = _build_styles()
    ts_utc = _utc_now_str()
    counters: Dict[str, int] = {"table": 0, "figure": 0}

    entity_type = str(lineage.get("entity_type") or target_node.get("entity_type") or "entity")
    entity_id = str(lineage.get("entity_id") or target_node.get("entity_id") or "—")
    project_id = str(lineage.get("project_id") or "—")
    node_kind = str(target_node.get("node_kind") or entity_type)
    steps = [s for s in (lineage.get("steps") or []) if isinstance(s, dict)]
    ancestor_datasets = [d for d in (lineage.get("ancestor_datasets") or []) if isinstance(d, dict)]
    subgraph = lineage.get("subgraph") if isinstance(lineage.get("subgraph"), dict) else {}
    narrative = str(lineage.get("methods_narrative") or "").strip()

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

    # 1. Centered Academic Manuscript Header & Abstract
    kicker = (
        "SIGNALML HESAPLAMALI YÖNTEMLER VE KÖKEN RAPORU"
        if is_tr
        else "SIGNALML COMPUTATIONAL METHODS & PROVENANCE REPORT"
    )
    meta_pairs = [
        ("Proje ID" if is_tr else "Project ID", project_id),
        ("Hedef Varlık" if is_tr else "Target Entity", f"{entity_type} ({entity_id[:16]})"),
        ("Aşama" if is_tr else "Stage", _stage_label(node_kind, norm_lang)),
        ("Boyut" if is_tr else "Shape", target_node.get("shape") or "—"),
        ("Adım Sayısı" if is_tr else "Pipeline Steps", len(steps)),
        ("UTC", ts_utc),
    ]
    story.extend(
        _build_manuscript_header(
            kicker=kicker,
            title=doc_title,
            subtitle=entity_label,
            meta_pairs=meta_pairs,
            abstract_text=narrative,
            styles=styles,
            lang=norm_lang,
        )
    )

    # 2. Vector Lineage DAG Figure
    dag_heading = "1. Köken Akış Diyagramı (Lineage DAG)" if is_tr else "1. Provenance Lineage Graph (DAG)"
    story.extend(_make_section_header(dag_heading, styles))
    target_nid = str(target_node.get("id") or f"{entity_type}:{entity_id}")
    dag_drawing = _build_lineage_dag_drawing(subgraph, max_width=CONTENT_WIDTH, lang=norm_lang, target_node_id=target_nid)
    if dag_drawing is not None:
        n_count = len(steps) if steps else len(subgraph.get("nodes") or [])
        fig_cap = (
            f"'{entity_label}' varlığına ulaşan üst akış hesaplama köken grafiği ({n_count} düğüm)."
            if is_tr
            else f"Upstream computational provenance DAG leading to '{entity_label}' ({n_count} nodes)."
        )
        story.append(_make_figure_block(counters, fig_cap, dag_drawing, styles=styles, lang=norm_lang))
    else:
        story.append(_make_na_callout(styles, lang=norm_lang))
    story.append(Spacer(1, 6))

    # 3. Signal Dataset Lineage Table
    ds_heading = "2. Sinyal Veri Seti Kökeni" if is_tr else "2. Signal Dataset Lineage"
    story.extend(_make_section_header(ds_heading, styles))
    if ancestor_datasets:
        cap = (
            "Sinyal veri seti türetme zinciri, aşamalar ve boyut özeti."
            if is_tr
            else "Signal dataset derivation lineage, stages, and dimensional summary."
        )
        story.append(_make_table_caption(counters, cap, styles=styles, lang=norm_lang))
        story.append(_render_dataset_lineage_table(ancestor_datasets, styles=styles, lang=norm_lang))
    else:
        story.append(_make_na_callout(styles, lang=norm_lang))
    story.append(Spacer(1, 8))

    # 4. Chronological Experimental Protocol
    steps_heading = "3. Kronolojik Deney Protokolü" if is_tr else "3. Chronological Experimental Protocol"
    story.extend(_make_section_header(steps_heading, styles))

    if not steps:
        story.append(_make_na_callout(styles, lang=norm_lang))
    else:
        lbl_step = "Adım" if is_tr else "Step"
        lbl_shape = "Boyut" if is_tr else "Shape"
        lbl_created = "Oluşturulma" if is_tr else "Created"

        for st in steps:
            st_num = st.get("step_number", "")
            st_kind = str(st.get("node_kind") or "")
            st_stage = _stage_label(st_kind, norm_lang)
            st_title = str(st.get("title") or st.get("entity_id") or "")

            step_head = Paragraph(
                f"3.{_esc(st_num)}  {_esc(lbl_step)} {_esc(st_num)}: {_esc(st_stage)} — {_esc(st_title)}",
                styles["h2"],
            )
            step_block: List[Any] = [step_head]
            summary_txt = str(st.get("summary_text") or "").strip()
            if summary_txt:
                step_block.append(Paragraph(_esc(summary_txt), styles["body"]))

            meta_bits: List[str] = []
            if st.get("shape"):
                meta_bits.append(f"{lbl_shape}: {st['shape']}")
            if st.get("created_at"):
                meta_bits.append(f"{lbl_created}: {st['created_at']}")
            if meta_bits:
                step_block.append(Paragraph(_esc(" · ".join(meta_bits)), styles["muted"]))

            story.append(KeepTogether(step_block))

            params = dict(st.get("parameters") or {}) if isinstance(st.get("parameters"), dict) else {}
            arch_layers = params.pop("architecture_layers", None) if st_kind == "model" else None
            if st_kind == "model":
                params.pop("connections", None)
            pipeline_steps = params.pop("pipeline_steps", None) if st_kind == "signal_processing" else None

            if isinstance(arch_layers, list) and arch_layers:
                cap = (
                    f"{st_title} katman bazlı model mimarisi (yığın boyutu hariç örnek bazlı tensör şekilleri)."
                    if is_tr
                    else f"Layer-by-layer neural architecture of {st_title} (per-sample tensor shapes excluding batch dimension)."
                )
                story.append(_make_table_caption(counters, cap, styles=styles, lang=norm_lang))
                story.append(_render_architecture_layers_table(arch_layers, styles=styles, lang=norm_lang))
                story.append(Spacer(1, 4))

            if isinstance(pipeline_steps, list) and pipeline_steps:
                cap = (
                    f"{st_title} sinyal ön işleme adımları."
                    if is_tr
                    else f"Signal preprocessing operations applied in {st_title}."
                )
                story.append(_make_table_caption(counters, cap, styles=styles, lang=norm_lang))
                story.append(_render_pipeline_steps_table(pipeline_steps, styles=styles, lang=norm_lang))
                story.append(Spacer(1, 4))

            clean_params = {k: v for k, v in params.items() if v not in (None, "", [], {})}
            if clean_params:
                cap = (
                    f"Adım {st_num} yapılandırma parametreleri."
                    if is_tr
                    else f"Configuration parameters for Step {st_num}."
                )
                story.append(_make_table_caption(counters, cap, styles=styles, lang=norm_lang))
                kv_items = [(_humanize_key(k), v) for k, v in clean_params.items()]
                story.append(_make_kv_table(kv_items, styles=styles, lang=norm_lang))
                story.append(Spacer(1, 4))

            metrics = {k: v for k, v in (st.get("metrics") or {}).items() if v not in (None, "", [], {})} if isinstance(st.get("metrics"), dict) else {}
            if metrics:
                cap = (
                    f"Adım {st_num} nicel değerlendirme metrikleri."
                    if is_tr
                    else f"Quantitative evaluation metrics for Step {st_num}."
                )
                story.append(_make_table_caption(counters, cap, styles=styles, lang=norm_lang))
                m_items = [(_humanize_key(k), v) for k, v in metrics.items()]
                m_hdrs = ["Metrik", "Değer"] if is_tr else ["Metric", "Value"]
                story.append(_make_kv_table(m_items, styles=styles, lang=norm_lang, headers=m_hdrs))
                story.append(Spacer(1, 4))

            story.append(Spacer(1, 4))

    # 5. Reproducibility Statement
    repro_heading = "4. Tekrarlanabilirlik Beyanı" if is_tr else "4. Reproducibility Statement"
    repro_body = (
        "Bu hesaplamalı yöntemler raporu, SignalML köken grafiğinden (DAG) deterministik olarak derlenmiştir. "
        "Tüm veri seti sürümleri, ön işleme sıralamaları, rastgele tohum değerleri, katman hiperparametreleri ve "
        "değerlendirme metrikleri bağımsız bilimsel doğrulama için eksiksiz biçimde kayıt altına alınmıştır."
        if is_tr
        else "This computational methods report was deterministically compiled from the SignalML provenance DAG. "
        "All dataset revisions, preprocessing sequences, random seeds, architectural hyperparameters, and "
        "quantitative evaluation metrics are preserved verbatim to support independent scientific verification."
    )
    story.append(KeepTogether(_make_section_header(repro_heading, styles) + [Paragraph(_esc(repro_body), styles["body"])]))

    canvas_cls = _make_canvas_class(doc_title, entity_label, ts_utc, norm_lang)
    doc.build(story, canvasmaker=canvas_cls)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Public API 2: 11-Section Academic Experiment Record PDF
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
    counters: Dict[str, int],
    lang: str = "en",
    section_num: Optional[int] = None,
) -> List[Any]:
    """Dedicated academic booktabs renderers for all ML Experiment Record sections."""
    is_tr = _normalize_lang(lang) == "tr"
    default_sec_nums = {k: i for i, (k, _, _) in enumerate(_EXPERIMENT_SECTIONS, 1)}
    sec_n = section_num if section_num is not None else default_sec_nums.get(sec_key, 0)
    is_empty, reason = _is_section_empty(sec_data)
    if is_empty:
        return [_make_na_callout(styles, lang=lang, reason=reason)]

    if not isinstance(sec_data, dict):
        if isinstance(sec_data, list):
            tbl = _render_generic_dict_list_table(sec_data, styles=styles)
            if tbl is not None:
                return [tbl]
        return [Paragraph(_esc(_format_value(sec_data, 800)), styles["body"])]

    flowables: List[Any] = []

    # ------------------------------------------------------------------
    # Section 1: Dataset Provenance
    # ------------------------------------------------------------------
    if sec_key == "dataset_provenance":
        datasets = [d for d in (sec_data.get("datasets") or []) if isinstance(d, dict)]
        if not datasets:
            return [_make_na_callout(styles, lang=lang)]

        cap1 = (
            "Veri seti köken zinciri, boyut, veri tipi ve eksik değer analizi."
            if is_tr
            else "Dataset provenance chain, array dimensions, data types, and missing-value audit."
        )
        flowables.append(_make_table_caption(counters, cap1, styles=styles, lang=lang))
        hdr1 = (
            ["Veri Seti", "Aşama", "Boyut", "Dtype", "Eksik Değerler", "Boyut (Bayt)"]
            if is_tr
            else ["Dataset", "Stage", "Shape", "Dtype", "Missing Values", "File Size"]
        )
        rows1: List[List[str]] = []
        for ds in datasets:
            mv = ds.get("missing_values") or {}
            mv_str = (
                f"NaN={mv.get('nan_count')}, Inf={mv.get('inf_count')} ({mv.get('missing_ratio')})"
                if mv.get("nan_count") is not None
                else "—"
            )
            rows1.append([
                str(ds.get("name") or ds.get("dataset_id") or "—"),
                str(ds.get("stage_label") or _stage_label(str(ds.get("node_kind") or "raw_dataset"), lang)),
                str(ds.get("shape") or "—"),
                str(ds.get("dtype") or "—"),
                mv_str,
                _format_size_bytes(ds.get("file_size_bytes")),
            ])
        flowables.append(
            _make_table(
                hdr1,
                rows1,
                [108, 76, 62, 46, 145, CONTENT_WIDTH - 437],
                styles=styles,
                right_align_cols=[5],
                mono_cols=[2, 3],
                bold_first_col=True,
            )
        )
        flowables.append(Spacer(1, 5))

        cap2 = (
            "Veri seti şeması ve SHA-256 kriptografik bütünlük doğrulaması."
            if is_tr
            else "Dataset schema metadata and SHA-256 cryptographic integrity checksums."
        )
        flowables.append(_make_table_caption(counters, cap2, styles=styles, lang=lang))
        hdr2 = (
            ["Veri Seti", "Kaynak Dosya", "Kolonlar / Etiket", "SHA-256 Checksum"]
            if is_tr
            else ["Dataset", "Source File", "Columns / Label", "SHA-256 Checksum"]
        )
        rows2: List[List[str]] = []
        for ds in datasets:
            cols = ds.get("columns") or {}
            col_str = f"{cols.get('count', ds.get('col_count', 0))} (label={cols.get('label_col') or 'None'})"
            src_str = str(ds.get("original_filename") or ds.get("file_path") or "—")
            rows2.append([
                str(ds.get("name") or ds.get("dataset_id") or "—"),
                _truncate(src_str, 55),
                col_str,
                str(ds.get("sha256_checksum") or "N/A"),
            ])
        flowables.append(
            _make_table(
                hdr2,
                rows2,
                [86, 98, 86, CONTENT_WIDTH - 270],
                styles=styles,
                mono_cols=[1, 3],
                bold_first_col=True,
            )
        )
        return flowables

    # ------------------------------------------------------------------
    # Section 2: Preprocessing Configuration (supports `stages` and `pipelines`)
    # ------------------------------------------------------------------
    if sec_key == "preprocessing_configuration":
        stages = sec_data.get("stages") or sec_data.get("pipelines") or []
        stages = [s for s in stages if isinstance(s, dict)]
        if not stages:
            return [_make_na_callout(styles, lang=lang)]

        for idx, st in enumerate(stages, 1):
            order_no = st.get("order", idx)
            st_label = str(st.get("stage_label") or _stage_label(str(st.get("node_kind") or ""), lang))
            st_name = str(st.get("name") or st.get("dataset_name") or st.get("output_dataset_id") or f"Stage {order_no}")
            flowables.append(Paragraph(_esc(f"{sec_n}.{order_no}  {st_label}: {st_name}"), styles["h2"]))

            meta_bits = [
                f"{'Giriş -> Çıkış' if is_tr else 'Input -> Output'}: {st.get('input_dataset_id') or 'root'} -> {st.get('output_dataset_id') or '—'}"
            ]
            if st.get("output_checksum"):
                meta_bits.append(f"SHA-256: {st['output_checksum']}")
            flowables.append(Paragraph(_esc(" · ".join(meta_bits)), styles["muted"]))

            steps_list = st.get("steps") or st.get("pipeline_steps") or []
            if isinstance(steps_list, list) and steps_list:
                cap = (
                    f"{st_name} sinyal ön işleme dönüşümleri."
                    if is_tr
                    else f"Signal preprocessing operations for {st_name}."
                )
                flowables.append(_make_table_caption(counters, cap, styles=styles, lang=lang))
                flowables.append(_render_pipeline_steps_table(steps_list, styles=styles, lang=lang))
                flowables.append(Spacer(1, 4))
            elif isinstance(st.get("parameters"), dict) and st["parameters"]:
                p_items = [(_humanize_key(pk), pv) for pk, pv in st["parameters"].items() if pv not in (None, "", [], {})]
                if p_items:
                    cap = (
                        f"{st_name} yapılandırma parametreleri."
                        if is_tr
                        else f"Configuration parameters for {st_name}."
                    )
                    flowables.append(_make_table_caption(counters, cap, styles=styles, lang=lang))
                    flowables.append(_make_kv_table(p_items, styles=styles, lang=lang))
                    flowables.append(Spacer(1, 4))
        return flowables

    # ------------------------------------------------------------------
    # Section 3: Model Architecture
    # ------------------------------------------------------------------
    if sec_key == "model_architecture":
        models = [m for m in (sec_data.get("models") or []) if isinstance(m, dict)]
        if not models and (sec_data.get("layers") or sec_data.get("architecture_layers")):
            models = [sec_data]
        if not models:
            return [_make_na_callout(styles, lang=lang)]

        for idx, mdl in enumerate(models, 1):
            m_name = str(mdl.get("name") or mdl.get("model_id") or f"Model {idx}")
            flowables.append(Paragraph(_esc(f"{sec_n}.{idx}  {m_name}"), styles["h2"]))

            summary_items = [
                ("Model ID", mdl.get("model_id") or "—"),
                ("Görev Türü" if is_tr else "Task Type", mdl.get("task_type") or "—"),
                ("Katman Sayısı" if is_tr else "Layer Count", mdl.get("layer_count") or len(mdl.get("layers") or [])),
                ("Toplam Parametre" if is_tr else "Total Parameters", mdl.get("total_params") or 0),
                ("Eğitilebilir Parametre" if is_tr else "Trainable Parameters", mdl.get("trainable_params") or 0),
                ("Eğitilemez Parametre" if is_tr else "Non-Trainable Parameters", mdl.get("non_trainable_params") or 0),
                (
                    "Giriş / Çıkış Şekli" if is_tr else "Input / Output Shapes",
                    f"{_format_tensor_shapes(mdl.get('input_shapes'))} -> {_format_tensor_shapes(mdl.get('output_shapes'))}",
                ),
            ]
            cap_s = f"{m_name} mimari özeti." if is_tr else f"Architectural summary of {m_name}."
            flowables.append(_make_table_caption(counters, cap_s, styles=styles, lang=lang))
            flowables.append(_make_kv_table(summary_items, styles=styles, lang=lang, headers=["Özellik", "Değer"] if is_tr else ["Property", "Value"]))
            flowables.append(Spacer(1, 4))

            layers = mdl.get("layers") or mdl.get("architecture_layers") or []
            if isinstance(layers, list) and layers:
                cap_l = (
                    f"{m_name} katman bazlı mimari tablosu (yığın boyutu hariç örnek bazlı tensör şekilleri)."
                    if is_tr
                    else f"Layer-by-layer specification of {m_name} (per-sample tensor shapes excluding batch dimension)."
                )
                flowables.append(_make_table_caption(counters, cap_l, styles=styles, lang=lang))
                flowables.append(_render_architecture_layers_table(layers, styles=styles, lang=lang))
                flowables.append(Spacer(1, 5))
        return flowables

    # ------------------------------------------------------------------
    # Section 4: Training Configuration
    # ------------------------------------------------------------------
    if sec_key == "training_configuration":
        runs = [r for r in (sec_data.get("runs") or []) if isinstance(r, dict)]
        if not runs:
            return [_make_na_callout(styles, lang=lang)]

        for idx, run in enumerate(runs, 1):
            rid = str(run.get("training_run_id") or f"run_{idx}")
            flowables.append(Paragraph(_esc(f"{sec_n}.{idx}  {'Eğitim Koşusu' if is_tr else 'Training Run'}: {rid}"), styles["h2"]))

            sp = run.get("split_configuration") if isinstance(run.get("split_configuration"), dict) else {}
            sp_info = sp.get("split_info") if isinstance(sp.get("split_info"), dict) else {}
            sp_idx = sp.get("split_indices") or sp_info.get("split_indices") or {}
            cb_list = run.get("callbacks") if isinstance(run.get("callbacks"), list) else []
            cb_str = (
                "; ".join(
                    f"{c.get('name', 'Callback')}({_format_value({k: v for k, v in c.items() if k != 'name'}, 80)})"
                    for c in cb_list
                    if isinstance(c, dict)
                )
                if cb_list
                else ("Yok" if is_tr else "None")
            )
            split_parts: List[str] = []
            if sp.get("val_split") is not None:
                split_parts.append(f"val_split={sp['val_split']}")
            if sp.get("test_split") is not None:
                split_parts.append(f"test_split={sp['test_split']}")
            for cnt_k in ("train_count", "val_count", "test_count"):
                if sp_info.get(cnt_k) is not None:
                    split_parts.append(f"{cnt_k.replace('_count', '')}={sp_info[cnt_k]}")
            if isinstance(sp_idx, dict):
                for part_k in ("train", "val", "test"):
                    sub = sp_idx.get(part_k)
                    if isinstance(sub, dict) and sub.get("sha256"):
                        split_parts.append(f"{part_k}_sha256={str(sub['sha256'])[:16]}…")

            kv_items = [
                ("Dataset ID", run.get("dataset_id") or "—"),
                ("Optimizer", run.get("optimizer") or "—"),
                ("Öğrenme Oranı" if is_tr else "Learning Rate", run.get("learning_rate")),
                ("Kayıp Fonksiyonu" if is_tr else "Loss Function", run.get("loss") or "—"),
                ("Yığın Boyutu" if is_tr else "Batch Size", run.get("batch_size")),
                ("Hedef Epok" if is_tr else "Configured Epochs", run.get("epochs")),
                ("Rastgele Tohum" if is_tr else "Random Seed", run.get("seed")),
                ("Karıştırma" if is_tr else "Shuffle", run.get("shuffle")),
                ("Callbacks", cb_str),
                ("Veri Bölme" if is_tr else "Data Split & Indices", " · ".join(split_parts) if split_parts else "—"),
            ]
            cap = f"Eğitim hiperparametreleri ({rid})." if is_tr else f"Training hyperparameters and split configuration ({rid})."
            flowables.append(_make_table_caption(counters, cap, styles=styles, lang=lang))
            flowables.append(_make_kv_table(kv_items, styles=styles, lang=lang, headers=["Hiperparametre", "Değer"] if is_tr else ["Hyperparameter", "Value"]))
            flowables.append(Spacer(1, 5))
        return flowables

    # ------------------------------------------------------------------
    # Section 5: Training History
    # ------------------------------------------------------------------
    if sec_key == "training_history":
        entries: List[Dict[str, Any]] = []
        for list_key in ("runs", "histories", "training_runs"):
            if isinstance(sec_data.get(list_key), list) and sec_data[list_key]:
                entries = [e for e in sec_data[list_key] if isinstance(e, dict)]
                break
        if not entries:
            entries = [sec_data]

        for idx, entry in enumerate(entries, 1):
            rid = str(entry.get("training_run_id") or entry.get("model_name") or f"Run {idx}")
            if len(entries) > 1:
                flowables.append(Paragraph(_esc(f"{sec_n}.{idx}  {'Eğitim Koşusu' if is_tr else 'Training Run'}: {rid}"), styles["h2"]))

            best_ep = entry.get("best_epoch")
            best_ep_int: Optional[int] = None
            if best_ep is not None:
                try:
                    best_ep_int = int(best_ep)
                except Exception:
                    best_ep_int = None

            best_str = (
                f"Epoch {best_ep} ({entry.get('best_metric_name')}={_format_value(entry.get('best_metric_value'), 24)})"
                if best_ep is not None
                else "—"
            )
            summary_items = [
                ("Eğitim Koşusu ID" if is_tr else "Training Run ID", rid),
                ("Durum" if is_tr else "Status", entry.get("status") or "—"),
                ("Tamamlanan / Hedef Epok" if is_tr else "Completed / Configured Epochs", f"{entry.get('completed_epochs', 0)} / {_format_value(entry.get('configured_epochs'), 16)}"),
                ("Durma Nedeni" if is_tr else "Stop Reason", entry.get("stop_reason") or "—"),
                ("En İyi Epok" if is_tr else "Best Epoch", best_str),
                ("Geçen Süre" if is_tr else "Elapsed Time", f"{entry['elapsed_seconds']} s" if entry.get("elapsed_seconds") is not None else "—"),
            ]
            cap_s = f"Eğitim yakınsama özeti ({rid})." if is_tr else f"Training convergence summary ({rid})."
            flowables.append(_make_table_caption(counters, cap_s, styles=styles, lang=lang))
            flowables.append(_make_kv_table(summary_items, styles=styles, lang=lang))
            flowables.append(Spacer(1, 6))

            chart = _build_training_history_chart(entry, max_width=CONTENT_WIDTH, lang=lang)
            if chart is not None:
                fig_cap = (
                    f"Eğitim ve doğrulama kayıp eğrisi ({rid})."
                    if is_tr
                    else f"Training and validation loss trajectory across epochs ({rid})."
                )
                flowables.append(_make_figure_block(counters, fig_cap, chart, styles=styles, lang=lang))
                flowables.append(Spacer(1, 4))

            ep_table = entry.get("epochs_table")
            if isinstance(ep_table, list) and ep_table:
                cap_e = (
                    f"Epok bazlı optimizasyon metrikleri ({len(ep_table)} epok; ★ en iyi epok)."
                    if is_tr
                    else f"Epoch-by-epoch optimization metrics ({len(ep_table)} epochs; ★ denotes best epoch)."
                )
                flowables.append(_make_table_caption(counters, cap_e, styles=styles, lang=lang))
                ep_tbl = _render_epochs_table(ep_table, best_ep_int, styles=styles, lang=lang)
                if ep_tbl is not None:
                    flowables.append(ep_tbl)
                    flowables.append(Spacer(1, 5))
        return flowables or [_make_na_callout(styles, lang=lang)]

    # ------------------------------------------------------------------
    # Section 6: Model Artifact
    # ------------------------------------------------------------------
    if sec_key == "model_artifact":
        artifacts = [a for a in (sec_data.get("artifacts") or []) if isinstance(a, dict)]
        if not artifacts:
            return [_make_na_callout(styles, lang=lang)]

        cap = (
            "Model artefaktları ve kriptografik bütünlük özetleri (SHA-256)."
            if is_tr
            else "Serialized model artifacts and SHA-256 cryptographic integrity digests."
        )
        flowables.append(_make_table_caption(counters, cap, styles=styles, lang=lang))
        hdr = (
            ["Model / Sürüm", "Ağırlık Dosyası", "Boyut", "Ağırlık SHA-256", "Mimari SHA-256"]
            if is_tr
            else ["Model / Version", "Weights File", "Size", "Weights SHA-256", "Architecture SHA-256"]
        )
        rows: List[List[str]] = []
        for art in artifacts:
            rows.append([
                f"{art.get('name') or art.get('model_id')}\n({art.get('version') or '—'})",
                _truncate(art.get("weights_path") or "—", 48),
                _format_size_bytes(art.get("weights_size_bytes")),
                str(art.get("weights_sha256") or "N/A"),
                str(art.get("architecture_sha256") or "N/A"),
            ])
        flowables.append(
            _make_table(
                hdr,
                rows,
                [88, 92, 42, 136, CONTENT_WIDTH - 358],
                styles=styles,
                right_align_cols=[2],
                mono_cols=[1, 3, 4],
                bold_first_col=True,
            )
        )
        return flowables

    # ------------------------------------------------------------------
    # Section 7: Feature Extraction
    # ------------------------------------------------------------------
    if sec_key == "feature_extraction":
        exts = [f for f in (sec_data.get("extractions") or []) if isinstance(f, dict)]
        if not exts:
            return [_make_na_callout(styles, lang=lang)]

        cap = (
            "Gizli öznitelik çıkarımı kayıtları ve doğrulama özetleri."
            if is_tr
            else "Latent feature extraction records and integrity checksums."
        )
        flowables.append(_make_table_caption(counters, cap, styles=styles, lang=lang))
        hdr = (
            ["Kaynak Model", "Katman", "Örnek × Boyut", "Dosya Boyutu", "SHA-256 Checksum"]
            if is_tr
            else ["Source Model", "Layer", "Samples × Dim", "File Size", "SHA-256 Checksum"]
        )
        rows = []
        for fe in exts:
            shape_str = f"{int(fe.get('sample_count') or 0):,} × {int(fe.get('feature_dim') or 0):,}"
            rows.append([
                str(fe.get("source_model_name") or fe.get("source_model_id") or "—"),
                str(fe.get("layer_id") or "—"),
                shape_str,
                _format_size_bytes(fe.get("file_size_bytes")),
                str(fe.get("sha256_checksum") or "N/A"),
            ])
        flowables.append(
            _make_table(
                hdr,
                rows,
                [92, 68, 66, 48, CONTENT_WIDTH - 274],
                styles=styles,
                right_align_cols=[2, 3],
                mono_cols=[1, 4],
                bold_first_col=True,
            )
        )
        return flowables

    # ------------------------------------------------------------------
    # Section 8: Dimensionality Reduction
    # ------------------------------------------------------------------
    if sec_key == "dimensionality_reduction":
        reds = [r for r in (sec_data.get("reductions") or []) if isinstance(r, dict)]
        if not reds:
            return [_make_na_callout(styles, lang=lang)]

        note_txt = (
            "Not: 2B/3B boyut indirgeme yalnızca arayüzde görsel önizleme amacıyla hesaplanmıştır; kümeleme girdisi olarak kullanılmamıştır."
            if is_tr
            else "Note: 2D/3D projection is computed solely for visual preview in the UI and is not used as an input to clustering."
        )
        flowables.append(Paragraph(f"<i>{_esc(note_txt)}</i>", styles["muted"]))
        flowables.append(Spacer(1, 2))

        cap = (
            "Boyut indirgeme, özellik ölçekleme ve açıklanan varyans oranları."
            if is_tr
            else "Dimensionality reduction, feature scaling, and explained variance ratios."
        )
        flowables.append(_make_table_caption(counters, cap, styles=styles, lang=lang))
        hdr = (
            ["Yöntem", "Ölçekleyici", "Giriş -> Bileşen", "2D Varyans", "3D Varyans"]
            if is_tr
            else ["Method", "Scaler", "Input -> Comp.", "Explained Var. (2D)", "Explained Var. (3D)"]
        )
        rows = []
        for dr in reds:
            sc = dr.get("scaler") or {}
            sc_txt = str(sc.get("type") or "StandardScaler") if sc.get("applied") else ("Yok" if is_tr else "None")
            ev2 = dr.get("explained_variance_2d")
            ev2_txt = (
                ", ".join(f"{float(x) * 100:.2f}%" for x in ev2) + f" (Σ={float(dr.get('cumulative_variance_2d') or 0) * 100:.2f}%)"
                if isinstance(ev2, list) and ev2
                else "—"
            )
            ev3 = dr.get("explained_variance_3d")
            ev3_txt = (
                ", ".join(f"{float(x) * 100:.2f}%" for x in ev3) + f" (Σ={float(dr.get('cumulative_variance_3d') or 0) * 100:.2f}%)"
                if isinstance(ev3, list) and ev3
                else "—"
            )
            meth = str(dr.get("method") or "pca").upper()
            if dr.get("metric"):
                meth = f"{meth} ({dr['metric']})"
            rows.append([
                meth,
                sc_txt,
                f"{_format_value(dr.get('input_dim'), 10)} -> 2D({dr.get('n_components_2d')}) / 3D({dr.get('n_components_3d')})",
                ev2_txt,
                ev3_txt,
            ])
        flowables.append(
            _make_table(
                hdr,
                rows,
                [66, 72, 90, 128, CONTENT_WIDTH - 356],
                styles=styles,
                bold_first_col=True,
            )
        )
        return flowables

    # ------------------------------------------------------------------
    # Section 9: Clustering Configuration
    # ------------------------------------------------------------------
    if sec_key == "clustering_configuration":
        clusts = [c for c in (sec_data.get("clusterings") or []) if isinstance(c, dict)]
        if not clusts:
            return [_make_na_callout(styles, lang=lang)]

        for idx, cl in enumerate(clusts, 1):
            cname = str(cl.get("name") or cl.get("clustering_id") or f"Clustering {idx}")
            flowables.append(Paragraph(_esc(f"{sec_n}.{idx}  {cname}"), styles["h2"]))

            inp = cl.get("input_data_ref") or {}
            nr = cl.get("noise_records") or {}
            noise_preview = nr.get("noise_sample_ids_preview") or []
            noise_txt = f"{int(nr.get('noise_count') or 0):,} ({float(nr.get('noise_ratio') or 0) * 100:.2f}%)"
            if noise_preview:
                noise_txt += f" — {_truncate(', '.join(str(x) for x in noise_preview[:10]), 80)}"

            kv_items = [
                ("Algoritma" if is_tr else "Algorithm", str(cl.get("algorithm") or "—").upper()),
                ("Çalıştırma Türü" if is_tr else "Run Kind / Depth", f"{cl.get('run_kind', 'standard')} (depth={cl.get('hierarchy_depth', 0)})"),
                ("Giriş Verisi" if is_tr else "Input Data Reference", f"{inp.get('source_type')}:{inp.get('source_id')} (N={int(inp.get('num_samples') or 0):,}, D={_format_value(inp.get('input_dim'), 12)})"),
                ("Küme Sayısı" if is_tr else "Number of Clusters", cl.get("n_clusters")),
                ("Gürültü Kayıtları" if is_tr else "Noise Records", noise_txt),
                ("Hiperparametreler" if is_tr else "Hyperparameters", cl.get("parameters")),
            ]
            cap_c = f"Kümeleme yapılandırması ({cname})." if is_tr else f"Clustering configuration and noise summary ({cname})."
            flowables.append(_make_table_caption(counters, cap_c, styles=styles, lang=lang))
            flowables.append(_make_kv_table(kv_items, styles=styles, lang=lang))
            flowables.append(Spacer(1, 4))

            dist = cl.get("cluster_labels") or []
            if isinstance(dist, list) and dist:
                cap_d = f"Küme atama dağılımı ({cname})." if is_tr else f"Cluster assignment distribution ({cname})."
                flowables.append(_make_table_caption(counters, cap_d, styles=styles, lang=lang))
                d_hdr = ["Küme", "Örnek Sayısı", "Oran (%)"] if is_tr else ["Cluster", "Samples", "Proportion (%)"]
                d_rows = [
                    [str(item.get("label") or item.get("cluster_id")), f"{int(item.get('count') or 0):,}", f"{float(item.get('ratio') or 0) * 100:.2f}%"]
                    for item in dist
                    if isinstance(item, dict)
                ]
                flowables.append(
                    _make_table(
                        d_hdr,
                        d_rows,
                        [CONTENT_WIDTH * 0.48, CONTENT_WIDTH * 0.26, CONTENT_WIDTH * 0.26],
                        styles=styles,
                        right_align_cols=[1, 2],
                        bold_first_col=True,
                    )
                )
                flowables.append(Spacer(1, 5))

            profiles_info = cl.get("cluster_signal_profiles")
            if isinstance(profiles_info, dict) and profiles_info.get("available"):
                profiles = [p for p in (profiles_info.get("profiles") or []) if isinstance(p, dict)]
                if profiles:
                    src_name = str(profiles_info.get("signal_source_name") or ("Ham Sinyal" if is_tr else "Signal Source"))
                    is_raw = bool(profiles_info.get("is_root_raw"))
                    if is_tr:
                        src_kind = f"ham kaynak: {src_name}" if is_raw else f"aktif sinyal kaynağı: {src_name}"
                        prof_cap = f"Küme sinyal profilleri (Ort. ± SS; {cname}; {src_kind})."
                        p_hdr = ["Küme", "N", "Ort. ± SS", "RMS ± SS", "Tepe |x| ± SS", "Min / Maks", "Tepe İnd."]
                    else:
                        src_kind = f"raw source: {src_name}" if is_raw else f"active signal source: {src_name}"
                        prof_cap = f"Cluster signal profiles (Mean ± SD; {cname}; {src_kind})."
                        p_hdr = ["Cluster", "N", "Mean ± SD", "RMS ± SD", "Peak |x| ± SD", "Min / Max", "Peak Idx"]

                    def _fmt_mean_sd(mean_v: Any, sd_v: Any) -> str:
                        mv = _to_finite_float(mean_v)
                        sv = _to_finite_float(sd_v)
                        if mv is None:
                            return "—"
                        m_s = _fmt_profile_stat(mv)
                        if sv is None:
                            return m_s
                        return f"{m_s} ± {_fmt_profile_stat(sv)}"

                    p_rows: List[List[str]] = []
                    for prof in profiles:
                        sc_v = prof.get("sample_count")
                        sc_str = f"{int(sc_v):,}" if sc_v is not None else "—"
                        min_s = _fmt_profile_stat(prof.get("min_val"))
                        max_s = _fmt_profile_stat(prof.get("max_val"))
                        minmax_str = "—" if (min_s == "—" and max_s == "—") else f"{min_s} / {max_s}"
                        pi_v = prof.get("peak_index")
                        pi_str = f"{int(pi_v):,}" if pi_v is not None else "—"
                        p_rows.append([
                            str(prof.get("label") or f"Cluster {prof.get('cluster_id', '')}"),
                            sc_str,
                            _fmt_mean_sd(prof.get("mean_val"), prof.get("mean_val_std")),
                            _fmt_mean_sd(prof.get("rms_mean"), prof.get("rms_std")),
                            _fmt_mean_sd(prof.get("peak_abs_mean"), prof.get("peak_abs_std")),
                            minmax_str,
                            pi_str,
                        ])

                    flowables.append(_make_table_caption(counters, prof_cap, styles=styles, lang=lang))
                    flowables.append(
                        _make_table(
                            p_hdr,
                            p_rows,
                            [70, 35, 81, 81, 82, 96, CONTENT_WIDTH - 445],
                            styles=styles,
                            right_align_cols=[1, 2, 3, 4, 5, 6],
                            bold_first_col=True,
                        )
                    )
                    flowables.append(Spacer(1, 6))

                    wf_chart = _build_cluster_mean_waveforms_chart(profiles_info, max_width=CONTENT_WIDTH, lang=lang)
                    if wf_chart is not None:
                        trunc_note = ""
                        if len(profiles) > 10:
                            trunc_note = "; ilk 10 küme gösterilmiştir" if is_tr else "; first 10 clusters shown"
                        fig_cap = (
                            f"Küme bazlı ortalama sinyal dalga formları ({cname}; {src_kind}{trunc_note})."
                            if is_tr
                            else f"Mean cluster signal waveforms ({cname}; {src_kind}{trunc_note})."
                        )
                        flowables.append(_make_figure_block(counters, fig_cap, wf_chart, styles=styles, lang=lang))
                        flowables.append(Spacer(1, 5))
        return flowables

    # ------------------------------------------------------------------
    # Section 10: Evaluation
    # ------------------------------------------------------------------
    if sec_key == "evaluation":
        tr_evals = [e for e in (sec_data.get("training_evaluations") or []) if isinstance(e, dict)]
        cl_evals = [e for e in (sec_data.get("clustering_evaluations") or []) if isinstance(e, dict)]
        if not tr_evals and not cl_evals:
            return [_make_na_callout(styles, lang=lang)]

        hdr = ["Metrik", "Değer", "Hesaplama Yöntemi"] if is_tr else ["Metric", "Value", "Calculation Method"]
        for te in tr_evals:
            metrics = te.get("metrics") or {}
            methods = te.get("metric_methods") or {}
            if not metrics:
                continue
            cap = (
                f"Model değerlendirme metrikleri ({te.get('training_run_id')} · {te.get('evaluated_on')})."
                if is_tr
                else f"Model evaluation metrics ({te.get('training_run_id')} · {te.get('evaluated_on')})."
            )
            flowables.append(_make_table_caption(counters, cap, styles=styles, lang=lang))
            rows = [[str(k), _format_value(v, 24), str(methods.get(k) or k)] for k, v in metrics.items()]
            flowables.append(
                _make_table(
                    hdr,
                    rows,
                    [118, 66, CONTENT_WIDTH - 184],
                    styles=styles,
                    right_align_cols=[1],
                    mono_cols=[0],
                )
            )
            flowables.append(Spacer(1, 5))

        for ce in cl_evals:
            metrics = ce.get("metrics") or {}
            methods = ce.get("metric_methods") or {}
            if not metrics:
                continue
            dref = ce.get("evaluation_dataset_ref") or {}
            cap = (
                f"Kümeleme geçerlilik metrikleri ({str(ce.get('algorithm') or '').upper()}, N={int(dref.get('num_samples') or 0):,})."
                if is_tr
                else f"Clustering validity indices ({str(ce.get('algorithm') or '').upper()}, N={int(dref.get('num_samples') or 0):,})."
            )
            flowables.append(_make_table_caption(counters, cap, styles=styles, lang=lang))
            rows = [[str(k), _format_value(v, 24), str(methods.get(k) or k)] for k, v in metrics.items()]
            flowables.append(
                _make_table(
                    hdr,
                    rows,
                    [126, 64, CONTENT_WIDTH - 190],
                    styles=styles,
                    right_align_cols=[1],
                    mono_cols=[0],
                )
            )
            flowables.append(Spacer(1, 5))
        return flowables or [_make_na_callout(styles, lang=lang)]

    # ------------------------------------------------------------------
    # Section 11: Execution Environment
    # ------------------------------------------------------------------
    if sec_key == "execution_environment":
        env = sec_data.get("effective_environment") if isinstance(sec_data.get("effective_environment"), dict) else {}
        py = env.get("python") or {}
        os_i = env.get("os") or {}
        hw = env.get("hardware") or {}
        gpu = env.get("gpu_cuda") or {}
        libs = env.get("libraries") or {}

        gpu_str = (
            f"{gpu.get('gpu_count', 1)} GPU (CUDA={gpu.get('cuda_version')}, cuDNN={gpu.get('cudnn_version')})"
            if gpu.get("gpu_available")
            else ("CPU Only (GPU yok)" if is_tr else "CPU Only (No GPU)")
        )
        sys_items = [
            ("Kayıt Kaynağı" if is_tr else "Snapshot Source", sec_data.get("source") or "live_runtime"),
            ("Python", f"{py.get('version') or '—'} ({py.get('implementation') or 'CPython'})"),
            ("İşletim Sistemi" if is_tr else "Operating System", os_i.get("platform") or f"{os_i.get('system', '—')} {os_i.get('release', '')}"),
            ("CPU / RAM", f"{hw.get('cpu_model') or 'N/A'} ({hw.get('cpu_count')} cores) · {hw.get('ram_total_gb')} GB RAM"),
            ("GPU / CUDA", gpu_str),
        ]
        cap_sys = (
            "Sistem ve donanım çalışma ortamı özellikleri."
            if is_tr
            else "Computational hardware and runtime environment specifications."
        )
        flowables.append(_make_table_caption(counters, cap_sys, styles=styles, lang=lang))
        flowables.append(_make_kv_table(sys_items, styles=styles, lang=lang, headers=["Bileşen", "Özellik"] if is_tr else ["Component", "Specification"]))
        flowables.append(Spacer(1, 5))

        lib_pairs = [(str(k), str(v or "not installed")) for k, v in libs.items()]
        if lib_pairs:
            cap_lib = (
                "Yazılım kütüphane sürümleri."
                if is_tr
                else "Software library versions recorded for reproducibility."
            )
            flowables.append(_make_table_caption(counters, cap_lib, styles=styles, lang=lang))
            # Pack into compact 4-column (2 library/version pairs per row) academic table
            half = (len(lib_pairs) + 1) // 2
            left_col = lib_pairs[:half]
            right_col = lib_pairs[half:]
            paired_rows: List[List[str]] = []
            for i in range(half):
                lk, lv = left_col[i]
                rk, rv = right_col[i] if i < len(right_col) else ("", "")
                paired_rows.append([lk, lv, rk, rv])
            lib_hdr = (
                ["Kütüphane", "Sürüm", "Kütüphane", "Sürüm"]
                if is_tr
                else ["Library", "Version", "Library", "Version"]
            )
            flowables.append(
                _make_table(
                    lib_hdr,
                    paired_rows,
                    [CONTENT_WIDTH * 0.28, CONTENT_WIDTH * 0.22, CONTENT_WIDTH * 0.28, CONTENT_WIDTH * 0.22],
                    styles=styles,
                    mono_cols=[0, 1, 2, 3],
                )
            )
        return flowables

    # Fallback for any unrecognized section
    data = {k: v for k, v in sec_data.items() if k not in ("applicable", "section", "title") and v not in (None, "", [], {})}
    if not data:
        return [_make_na_callout(styles, lang=lang)]
    kv_items = [(_humanize_key(k), v) for k, v in data.items()]
    return [_make_kv_table(kv_items, styles=styles, lang=lang)]


def _build_kpi_strip(
    record: Dict[str, Any],
    lineage: Dict[str, Any],
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
) -> Table:
    """Clean booktabs-style 4-column summary strip (no loud SaaS boxes)."""
    is_tr = _normalize_lang(lang) == "tr"
    sections = record.get("sections") if isinstance(record.get("sections"), dict) else {}
    target_node = lineage.get("target_node") if isinstance(lineage.get("target_node"), dict) else {}
    steps = lineage.get("steps") if isinstance(lineage.get("steps"), list) else []

    stage_val = _stage_label(str(target_node.get("node_kind") or record.get("entity_type") or ""), lang)
    steps_val = str(len(steps))

    m_sec = sections.get("model_architecture") if isinstance(sections.get("model_architecture"), dict) else {}
    total_params = m_sec.get("total_params")
    if total_params is None and isinstance(m_sec.get("models"), list) and m_sec["models"]:
        first_m = m_sec["models"][0]
        if isinstance(first_m, dict):
            total_params = first_m.get("total_params")
    params_val = f"{int(total_params):,}" if isinstance(total_params, (int, float)) else "N/A"

    eval_sec = sections.get("evaluation") if isinstance(sections.get("evaluation"), dict) else {}
    hist_sec = sections.get("training_history") if isinstance(sections.get("training_history"), dict) else {}
    sil = None
    cl_evals = eval_sec.get("clustering_evaluations")
    if isinstance(cl_evals, list) and cl_evals and isinstance(cl_evals[-1], dict):
        sil = (cl_evals[-1].get("metrics") or {}).get("silhouette_score")
    if sil is None and isinstance(target_node.get("metrics"), dict):
        sil = target_node["metrics"].get("silhouette_score")

    best_loss = None
    th_runs = hist_sec.get("runs")
    if isinstance(th_runs, list) and th_runs and isinstance(th_runs[-1], dict):
        best_loss = th_runs[-1].get("best_metric_value")

    if isinstance(sil, (int, float)) and math.isfinite(sil):
        perf_lbl = "SILHOUETTE"
        perf_val = f"{sil:.4f}"
    elif isinstance(best_loss, (int, float)) and math.isfinite(best_loss):
        perf_lbl = "EN İYİ METRİK" if is_tr else "BEST METRIC"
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
                ("BACKGROUND", (0, 0), (-1, -1), COLOR_WHITE),
                ("LINEABOVE", (0, 0), (-1, 0), 1.0, COLOR_INK),
                ("LINEBELOW", (0, -1), (-1, -1), 1.0, COLOR_INK),
                ("LINEBEFORE", (1, 0), (-1, -1), 0.4, COLOR_RULE_LIGHT),
                ("TOPPADDING", (0, 0), (-1, -1), 5.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return tbl


def render_experiment_record_pdf(
    record: Dict[str, Any],
    lineage: Dict[str, Any],
    lang: str = "en",
    include_model_artifact: Optional[bool] = None,
    include_dim_reduction: Optional[bool] = None,
) -> bytes:
    """
    Render the academic Experiment Record PDF (up to 11 sections with dynamic
    sequential renumbering when optional sections are excluded) from
    `ExperimentRecordService.build_experiment_record(...)` and `lineage`.
    Returns raw PDF bytes.
    """
    norm_lang = _normalize_lang(lang)
    is_tr = norm_lang == "tr"
    record = record if isinstance(record, dict) else {}
    lineage = lineage if isinstance(lineage, dict) else {}
    opts = record.get("options") if isinstance(record.get("options"), dict) else {}
    inc_art = opts.get("include_model_artifact", True) if include_model_artifact is None else bool(include_model_artifact)
    inc_dr = opts.get("include_dim_reduction", True) if include_dim_reduction is None else bool(include_dim_reduction)
    visible_sections = [
        sec
        for sec in _EXPERIMENT_SECTIONS
        if (sec[0] != "model_artifact" or inc_art)
        and (sec[0] != "dimensionality_reduction" or inc_dr)
    ]
    target_node = lineage.get("target_node") if isinstance(lineage.get("target_node"), dict) else {}
    entity_label = str(
        record.get("entity_name")
        or record.get("target_label")
        or target_node.get("label")
        or record.get("entity_id")
        or lineage.get("entity_id")
        or "Experiment"
    )
    doc_title = "ML Deney Kaydı (Experiment Record)" if is_tr else "ML Experiment Record"

    if not REPORTLAB_AVAILABLE:
        md_text = str(record.get("markdown") or json.dumps(record, indent=2, ensure_ascii=False))
        return _render_plain_text_pdf_fallback(f"{doc_title} - {entity_label}", md_text, lang=norm_lang)

    _register_unicode_fonts()
    styles = _build_styles()
    ts_utc = _utc_now_str()
    counters: Dict[str, int] = {"table": 0, "figure": 0}

    sections = record.get("sections") if isinstance(record.get("sections"), dict) else {}
    subgraph = lineage.get("subgraph") if isinstance(lineage.get("subgraph"), dict) else {}

    entity_type = str(record.get("entity_type") or lineage.get("entity_type") or target_node.get("entity_type") or "entity")
    entity_id = str(record.get("entity_id") or lineage.get("entity_id") or target_node.get("entity_id") or "—")
    project_name = str(record.get("project_name") or record.get("project_id") or lineage.get("project_id") or "—")
    abstract_txt = str(record.get("abstract") or lineage.get("methods_narrative") or "").strip()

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

    # 1. Centered Academic Manuscript Title Block + Abstract + Summary Strip
    n_vis = len(visible_sections)
    kicker = (
        f"SIGNALML TEKRARLANABİLİR ML DENEY KAYDI ({n_vis} BÖLÜM)"
        if is_tr
        else f"SIGNALML REPRODUCIBLE ML EXPERIMENT RECORD ({n_vis}-SECTION)"
    )
    header_meta = [
        ("Proje" if is_tr else "Project", project_name),
        ("Hedef Varlık" if is_tr else "Target Entity", f"{entity_type} ({entity_id[:16]})"),
        ("Şema" if is_tr else "Schema", f"v{record.get('schema_version', '1.0')}"),
        ("UTC", str(record.get("generated_at_utc") or ts_utc)),
    ]
    story.extend(
        _build_manuscript_header(
            kicker=kicker,
            title=doc_title,
            subtitle=entity_label,
            meta_pairs=header_meta,
            abstract_text=abstract_txt,
            styles=styles,
            lang=norm_lang,
        )
    )
    story.append(_build_kpi_strip(record, lineage, styles=styles, lang=norm_lang))
    story.append(Spacer(1, 8))

    # 2. Vector Lineage DAG Figure
    dag_heading = "Köken Akış Diyagramı (Provenance DAG)" if is_tr else "Provenance Lineage Graph (DAG)"
    story.extend(_make_section_header(dag_heading, styles))
    target_nid = str(target_node.get("id") or f"{entity_type}:{entity_id}")
    dag_drawing = _build_lineage_dag_drawing(subgraph, max_width=CONTENT_WIDTH, lang=norm_lang, target_node_id=target_nid)
    if dag_drawing is not None:
        fig_cap = (
            f"'{entity_label}' deneyine ait uçtan uca hesaplamalı köken grafiği."
            if is_tr
            else f"End-to-end computational provenance DAG for experiment '{entity_label}'."
        )
        story.append(_make_figure_block(counters, fig_cap, dag_drawing, styles=styles, lang=norm_lang))
    else:
        story.append(_make_na_callout(styles, lang=norm_lang))
    story.append(Spacer(1, 6))

    # 3. Visible Numbered Academic Sections with Dynamic Sequential Renumbering
    # Note: Do NOT wrap multi-row tables in KeepTogether; rely on keepWithNext=True on headings/captions + repeatRows=1.
    for vis_idx, (sec_key, title_en, title_tr) in enumerate(visible_sections, 1):
        raw_title = title_tr if is_tr else title_en
        clean_title = re.sub(r"^\d+\.\s*", "", raw_title)
        sec_title = f"{vis_idx}. {clean_title}"
        sec_data = sections.get(sec_key)
        header_flowables = _make_section_header(sec_title, styles)
        body_flowables = _render_experiment_section_body(
            sec_key,
            sec_data,
            styles=styles,
            counters=counters,
            lang=norm_lang,
            section_num=vis_idx,
        )
        story.extend(header_flowables)
        story.extend(body_flowables)
        story.append(Spacer(1, 6))

    canvas_cls = _make_canvas_class(doc_title, entity_label, ts_utc, norm_lang)
    doc.build(story, canvasmaker=canvas_cls)
    return buf.getvalue()
