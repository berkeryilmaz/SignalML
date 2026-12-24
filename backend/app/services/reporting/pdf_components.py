"""
Unified corporate/scientific PDF design system for SignalML reports.

Shared by all offline ReportLab PDF templates (Computational Methods &
Provenance Report, Scientific Experiment Record Report, etc.) with:
  - Full Unicode support via DejaVu Serif / Sans / Mono TTF fonts (Turkish
    characters: ğ, Ğ, ş, Ş, ı, İ, ö, Ö, ü, Ü, ç, Ç and math symbols:
    ×, ·, —, ±, ≥, ≤, Σ, ★).
  - Scholarly print- and grayscale-friendly color palette.
  - Classic LaTeX `booktabs` tables, numbered captions/figures, manuscript
    title blocks, KPI summary strips, N/A and integrity-audit callouts.
  - Zero-dependency pure-Python PDF 1.4 fallback when ReportLab is absent.
"""

from __future__ import annotations

import io
import math
import re
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape as _xml_escape

try:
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
        Spacer,
        Table,
        TableStyle,
    )

    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False
    A4 = (595.27, 841.89)
    colors = None  # type: ignore
    TA_CENTER = TA_JUSTIFY = TA_LEFT = TA_RIGHT = 0
    ParagraphStyle = getSampleStyleSheet = None  # type: ignore
    pdfmetrics = TTFont = rl_canvas = None  # type: ignore
    HRFlowable = KeepTogether = Paragraph = Spacer = Table = TableStyle = Any  # type: ignore


# ---------------------------------------------------------------------------
# Page Geometry & Scholarly Color Palette (Print & Grayscale Friendly)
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
    COLOR_AMBER = colors.HexColor("#b45309")
    COLOR_AMBER_BG = colors.HexColor("#fffbeb")
    COLOR_RED_BG = colors.HexColor("#fef2f2")
    COLOR_WHITE = colors.white
else:
    COLOR_INK = COLOR_CHARCOAL = COLOR_BODY = COLOR_MUTED = None
    COLOR_RULE = COLOR_RULE_LIGHT = COLOR_TINT = COLOR_ABSTRACT_BG = None
    COLOR_NAVY = COLOR_NAVY_SOFT = COLOR_OXFORD_BLUE = COLOR_VERMILION = None
    COLOR_FOREST = COLOR_AMBER = COLOR_AMBER_BG = COLOR_RED_BG = COLOR_WHITE = None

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


def hex_color(hex_str: str) -> Any:
    """Return a ReportLab Color for a hex string when ReportLab is available."""
    if not REPORTLAB_AVAILABLE:
        return None
    return colors.HexColor(hex_str)


# ---------------------------------------------------------------------------
# Unicode DejaVu Font Registration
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


def register_unicode_fonts() -> None:
    """Register DejaVu TTF fonts when present, with graceful fallback."""
    global _FONTS_REGISTERED
    global FONT_SANS, FONT_SANS_BOLD
    global FONT_SERIF, FONT_SERIF_BOLD, FONT_SERIF_ITALIC
    global FONT_MONO, FONT_MONO_BOLD

    if _FONTS_REGISTERED or not REPORTLAB_AVAILABLE:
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


def get_font_names() -> Dict[str, str]:
    """Return active font names after ensuring Unicode font registration."""
    register_unicode_fonts()
    return {
        "sans": FONT_SANS,
        "sans_bold": FONT_SANS_BOLD,
        "serif": FONT_SERIF,
        "serif_bold": FONT_SERIF_BOLD,
        "serif_italic": FONT_SERIF_ITALIC,
        "mono": FONT_MONO,
        "mono_bold": FONT_MONO_BOLD,
    }


# Register eagerly when ReportLab is present so direct imports of FONT_* see DejaVu.
if REPORTLAB_AVAILABLE:
    register_unicode_fonts()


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

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TENSOR_SHAPE_STR_RE = re.compile(r"[\(\[]\s*([^\(\)\[\]]+)\s*[\)\]]")


def normalize_lang(lang: Optional[str]) -> str:
    """Normalize language code to 'tr' or 'en'."""
    return "tr" if str(lang or "en").strip().lower().startswith("tr") else "en"


def stage_label(kind: str, lang: str = "en") -> str:
    """Return localized human-readable label for a pipeline/lineage node kind."""
    tbl = _STAGE_LABELS_TR if normalize_lang(lang) == "tr" else _STAGE_LABELS_EN
    return tbl.get(kind, str(kind or "").replace("_", " ").title() or "—")


def stage_short_label(stage_num: int, lang: str = "en") -> str:
    """Return compact localized label for a numeric lineage stage (0..8+)."""
    tbl = _STAGE_SHORT_TR if normalize_lang(lang) == "tr" else _STAGE_SHORT_EN
    if stage_num in tbl:
        return tbl[stage_num]
    return f"Aşama {stage_num}" if normalize_lang(lang) == "tr" else f"Stage {stage_num}"


def utc_now_str() -> str:
    """Return formatted current UTC timestamp."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def esc(val: Any) -> str:
    """Safely XML-escape any dynamic value for ReportLab Paragraph."""
    if val is None:
        return "—"
    s = _CTRL_RE.sub("", str(val))
    return _xml_escape(s)


def truncate_text(text: Any, max_chars: int) -> str:
    """Clean control characters and truncate text with an ellipsis."""
    s = _CTRL_RE.sub("", str(text or "")).strip()
    if max_chars <= 1:
        return s[:max_chars]
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 1].rstrip() + "…"


def to_finite_float(val: Any) -> Optional[float]:
    """Convert value to a finite float, returning None for booleans/NaN/Inf/invalid."""
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def fmt_profile_stat(val: Any) -> str:
    """Format a signal profile statistic concisely for tables and annotations."""
    fv = to_finite_float(val)
    if fv is None:
        return "—"
    if fv == 0.0:
        return "0"
    if abs(fv) < 1e-3 or abs(fv) >= 1e5:
        return f"{fv:.2e}"
    return f"{fv:.4g}"


def format_size_bytes(n: Any) -> str:
    """Format byte counts into B / KB / MB / GB."""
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


def format_value(val: Any, max_len: int = 240) -> str:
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
            joined = ", ".join(format_value(x, max_len=60) for x in val[:16])
            if len(val) > 16:
                joined += f", … (+{len(val) - 16})"
            return truncate_text(joined, max_len)
        parts = [format_value(x, max_len=80) for x in val[:10]]
        if len(val) > 10:
            parts.append(f"… (+{len(val) - 10})")
        return truncate_text("; ".join(parts), max_len)
    if isinstance(val, dict):
        if not val:
            return "—"
        parts = [
            f"{k}={format_value(v, max_len=60)}"
            for k, v in list(val.items())[:12]
            if v not in (None, "", [], {})
        ]
        if len(val) > 12:
            parts.append(f"… (+{len(val) - 12})")
        return truncate_text("; ".join(parts) if parts else "—", max_len)
    return truncate_text(str(val), max_len)


def humanize_key(key: str) -> str:
    """Convert a snake_case key into a readable Title Case label."""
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


def format_tensor_shapes(val: Any) -> str:
    """Format Keras/model tensor shapes as clean per-sample tuples (leading batch dim stripped)."""
    if val is None:
        return "—"
    if isinstance(val, (list, tuple)):
        if not val:
            return "—"
        if any(isinstance(x, (list, tuple)) for x in val):
            formatted = [
                format_tensor_shapes(x)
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
            fv = format_tensor_shapes(v)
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


# ---------------------------------------------------------------------------
# Text Measurement & Wrapping Utilities (Pixel-Exact for Vector Graphics)
# ---------------------------------------------------------------------------

def measure_text(text: str, font_name: str, font_size: float) -> float:
    """Return exact rendered width in points using ReportLab font metrics."""
    if not text:
        return 0.0
    if REPORTLAB_AVAILABLE:
        try:
            return float(pdfmetrics.stringWidth(text, font_name, font_size))
        except Exception:
            pass
    return len(text) * font_size * 0.6


def fit_text_to_width(text: Any, font_name: str, font_size: float, max_w: float) -> str:
    """Truncate text with ellipsis so its exact measured width is <= max_w."""
    s = _CTRL_RE.sub("", str(text or "")).strip()
    if not s or max_w <= 6.0:
        return ""
    if measure_text(s, font_name, font_size) <= max_w:
        return s
    ell = "…"
    ell_w = measure_text(ell, font_name, font_size)
    lo, hi = 0, len(s)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if measure_text(s[:mid], font_name, font_size) + ell_w <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return (s[:lo].rstrip() + ell) if lo > 0 else ell


def wrap_text_to_width(
    text: Any,
    font_name: str,
    font_size: float,
    max_w: float,
    max_lines: int = 2,
) -> List[str]:
    """
    Wrap text into up to `max_lines` lines using exact `pdfmetrics.stringWidth`,
    preferring natural boundaries (space, _, -, /, .) and never overflowing max_w.
    """
    s = _CTRL_RE.sub("", str(text or "")).strip()
    if not s or max_w <= 6.0:
        return []
    if max_lines <= 1 or measure_text(s, font_name, font_size) <= max_w:
        return [fit_text_to_width(s, font_name, font_size, max_w)]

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
        if measure_text(cand.rstrip(), font_name, font_size) <= max_w:
            curr = cand
            idx += 1
        else:
            if curr:
                lines.append(curr.rstrip())
                curr = ""
            else:
                lo, hi = 1, len(tok)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if measure_text(tok[:mid], font_name, font_size) <= max_w:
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
        rem = (lines[-1] + "".join(tokens[idx:])).strip()
        lines[-1] = fit_text_to_width(rem, font_name, font_size, max_w)

    return [ln for ln in lines[:max_lines] if ln]


# ---------------------------------------------------------------------------
# Scholarly Paragraph Styles & Numbered Canvas
# ---------------------------------------------------------------------------

def build_styles() -> Dict[str, ParagraphStyle]:
    """Build the unified dictionary of academic ParagraphStyles."""
    register_unicode_fonts()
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
        "small_mono": ParagraphStyle(
            "SmallMono",
            parent=base["Normal"],
            fontName=FONT_MONO,
            fontSize=6.7,
            leading=9.2,
            textColor=COLOR_CHARCOAL,
            spaceAfter=2,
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
        "callout_title_amber": ParagraphStyle(
            "CalloutTitleAmber",
            parent=base["Normal"],
            fontName=FONT_SANS_BOLD,
            fontSize=7.6,
            leading=10.2,
            textColor=COLOR_AMBER,
            alignment=TA_LEFT,
            spaceAfter=1,
        ),
        "callout_title_red": ParagraphStyle(
            "CalloutTitleRed",
            parent=base["Normal"],
            fontName=FONT_SANS_BOLD,
            fontSize=7.6,
            leading=10.2,
            textColor=COLOR_VERMILION,
            alignment=TA_LEFT,
            spaceAfter=1,
        ),
        "callout_body": ParagraphStyle(
            "CalloutBody",
            parent=base["Normal"],
            fontName=FONT_SANS,
            fontSize=7.3,
            leading=10.2,
            textColor=COLOR_CHARCOAL,
            alignment=TA_LEFT,
            spaceAfter=0,
        ),
    }


_CanvasBase = rl_canvas.Canvas if REPORTLAB_AVAILABLE else object


class NumberedCanvas(_CanvasBase):
    """
    Academic canvas:
      - Page 1 suppresses the running header (manuscript convention).
      - Pages 2+ show a clean hairline running header with `doc_title` (left)
        and `entity_name` + `report_id` (right).
      - Footer on ALL pages shows
        `SignalML Scientific Report v{report_version} · {report_id} · {timestamp_utc}`
        (left) and `Page X / Y` / `Sayfa X / Y` (right).
    """

    doc_title: str = "SignalML Scientific Report"
    entity_name: str = ""
    timestamp_utc: str = ""
    lang: str = "en"
    report_id: str = ""
    report_version: str = "2.0"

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
        register_unicode_fonts()
        self.saveState()

        # Running Header (pages 2+ only — classic journal convention)
        if self._pageNumber > 1:
            header_y = PAGE_HEIGHT - 33.0
            rid = str(self.report_id or "").strip()
            ename = str(self.entity_name or "").strip()

            right_parts: List[str] = []
            if ename:
                right_parts.append(truncate_text(ename, 42))
            if rid:
                right_parts.append(rid)
            right_txt = " · ".join(right_parts)

            left_txt = truncate_text(self.doc_title, 56)
            if right_txt:
                left_w = measure_text(left_txt, FONT_SERIF_BOLD, 7.6)
                max_right_w = max(80.0, CONTENT_WIDTH - left_w - 16.0)
                if measure_text(right_txt, FONT_SERIF, 7.4) > max_right_w:
                    if ename and rid:
                        rid_w = measure_text(f" · {rid}", FONT_SERIF, 7.4)
                        fit_e = fit_text_to_width(ename, FONT_SERIF, 7.4, max(36.0, max_right_w - rid_w))
                        right_txt = f"{fit_e} · {rid}"
                    else:
                        right_txt = fit_text_to_width(right_txt, FONT_SERIF, 7.4, max_right_w)

            self.setFont(FONT_SERIF_BOLD, 7.6)
            self.setFillColor(COLOR_CHARCOAL)
            self.drawString(MARGIN_LEFT, header_y, left_txt)

            if right_txt:
                self.setFont(FONT_SERIF, 7.4)
                self.setFillColor(COLOR_MUTED)
                self.drawRightString(PAGE_WIDTH - MARGIN_RIGHT, header_y, right_txt)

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
        is_tr = normalize_lang(self.lang) == "tr"
        page_label = f"Sayfa {self._pageNumber} / {page_count}" if is_tr else f"Page {self._pageNumber} / {page_count}"
        page_w = measure_text(page_label, FONT_SERIF_BOLD, 7.2)

        ver = str(self.report_version or "2.0").strip().lstrip("vV")
        rid = str(self.report_id or "").strip()
        ts = self.timestamp_utc or utc_now_str()
        footer_parts = [f"SignalML Scientific Report v{ver}"]
        if rid:
            footer_parts.append(rid)
        footer_parts.append(ts)
        footer_left = fit_text_to_width(
            " · ".join(footer_parts),
            FONT_SERIF,
            7.2,
            max(120.0, CONTENT_WIDTH - page_w - 14.0),
        )

        self.setFont(FONT_SERIF, 7.2)
        self.setFillColor(COLOR_MUTED)
        self.drawString(MARGIN_LEFT, footer_y, footer_left)

        self.setFont(FONT_SERIF_BOLD, 7.2)
        self.setFillColor(COLOR_CHARCOAL)
        self.drawRightString(PAGE_WIDTH - MARGIN_RIGHT, footer_y, page_label)

        self.restoreState()


def make_canvas_class(
    doc_title: str,
    entity_name: str,
    timestamp_utc: str,
    lang: str,
    report_id: str = "",
    report_version: str = "2.0",
) -> type:
    """Create a NumberedCanvas subclass bound to report metadata."""
    class _BoundNumberedCanvas(NumberedCanvas):
        pass

    _BoundNumberedCanvas.doc_title = str(doc_title or "SignalML Scientific Report")
    _BoundNumberedCanvas.entity_name = str(entity_name or "")
    _BoundNumberedCanvas.timestamp_utc = str(timestamp_utc or "")
    _BoundNumberedCanvas.lang = normalize_lang(lang)
    _BoundNumberedCanvas.report_id = str(report_id or "")
    _BoundNumberedCanvas.report_version = str(report_version or "2.0")
    return _BoundNumberedCanvas


# ---------------------------------------------------------------------------
# Reusable Academic Flowable Builders
# ---------------------------------------------------------------------------

def make_booktabs_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    col_widths: Sequence[float],
    styles: Optional[Dict[str, ParagraphStyle]] = None,
    right_align_cols: Optional[Sequence[int]] = None,
    mono_cols: Optional[Sequence[int]] = None,
    bold_first_col: bool = False,
) -> Table:
    """Build a LaTeX `booktabs`-style table (1.2pt top/bottom rules, 0.7pt midrule, zero vertical lines)."""
    st = styles or build_styles()
    r_cols = set(right_align_cols or [])
    m_cols = set(mono_cols or [])

    widths = [float(w) for w in col_widths]
    total_w = sum(widths)
    if total_w > CONTENT_WIDTH and total_w > 0:
        scale = CONTENT_WIDTH / total_w
        widths = [w * scale for w in widths]

    table_data: List[List[Any]] = []
    header_row = [
        Paragraph(esc(h), st["th_right"] if idx in r_cols else st["th"])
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
                cells.append(Paragraph(esc(val), cell_style))
        table_data.append(cells)

    tbl = Table(table_data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    ts_cmds: List[Tuple[Any, ...]] = [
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
    if len(table_data) > 2:
        ts_cmds.append(("LINEBELOW", (0, 1), (-1, -2), 0.35, COLOR_RULE_LIGHT))

    tbl.setStyle(TableStyle(ts_cmds))
    return tbl


def make_table_caption(
    counters: Dict[str, int],
    caption_text: str,
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
) -> Paragraph:
    """Increment table counter and emit a `keepWithNext` academic table caption."""
    counters["table"] = counters.get("table", 0) + 1
    lbl = "Tablo" if normalize_lang(lang) == "tr" else "Table"
    return Paragraph(f"<b>{lbl} {counters['table']}.</b> {esc(caption_text)}", styles["caption"])


def make_figure_block(
    counters: Dict[str, int],
    caption_text: str,
    drawing: Any,
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
) -> KeepTogether:
    """Increment figure counter and wrap vector drawing + caption in `KeepTogether`."""
    counters["figure"] = counters.get("figure", 0) + 1
    lbl = "Şekil" if normalize_lang(lang) == "tr" else "Figure"
    cap_p = Paragraph(f"<b>{lbl} {counters['figure']}.</b> {esc(caption_text)}", styles["fig_caption"])
    return KeepTogether([drawing, Spacer(1, 4), cap_p])


def make_kv_table(
    items: Sequence[Tuple[str, Any]],
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
    key_col_ratio: float = 0.32,
    headers: Optional[Sequence[str]] = None,
) -> Table:
    """Build a two-column key/value booktabs parameter table."""
    is_tr = normalize_lang(lang) == "tr"
    hdrs = list(headers) if headers else (["Alan", "Değer"] if is_tr else ["Parameter", "Value"])
    rows = [(k, format_value(v)) for k, v in items]
    w1 = CONTENT_WIDTH * key_col_ratio
    w2 = CONTENT_WIDTH - w1
    return make_booktabs_table(hdrs, rows, [w1, w2], styles=styles, bold_first_col=True)


def make_section_header(title: str, styles: Dict[str, ParagraphStyle]) -> List[Any]:
    """Emit a numbered H1 section heading with a crisp hairline rule."""
    return [
        Paragraph(esc(title), styles["h1"]),
        HRFlowable(width="100%", thickness=0.65, color=COLOR_INK, spaceBefore=0, spaceAfter=5),
    ]


def make_na_callout(
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
    reason: Optional[str] = None,
) -> Table:
    """Emit a muted left-bordered callout when a section is not applicable."""
    is_tr = normalize_lang(lang) == "tr"
    base_msg = (
        "Bu bölüm bu varlık aşaması için uygulanabilir değildir (N/A)."
        if is_tr
        else "Not applicable for this entity stage — no upstream records in lineage (N/A)."
    )
    msg = f"{base_msg} — {reason}" if reason else base_msg
    p = Paragraph(esc(msg), styles["muted"])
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


_CRITICAL_SEVERITIES = {
    "error",
    "critical",
    "fatal",
    "high",
    "fail",
    "failed",
    "missing",
    "mismatch",
    "corrupt",
    "corrupted",
}


def make_discrepancy_callout(
    items: Sequence[Any],
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
) -> Any:
    """
    Build an academic left-bordered audit callout for integrity warnings,
    missing files, discrepancies, or limitations. Never suppresses items.
    Uses crimson accent if any item indicates error/critical/missing severity,
    otherwise amber.
    """
    clean_items = [it for it in (items or []) if it is not None and str(it).strip() != ""]
    if not clean_items:
        return Spacer(1, 0)

    is_tr = normalize_lang(lang) == "tr"
    has_error = False
    formatted_lines: List[str] = []

    for it in clean_items:
        if isinstance(it, dict):
            sev = str(it.get("severity") or it.get("level") or "").strip().lower()
            if sev in _CRITICAL_SEVERITIES:
                has_error = True
            head = str(
                it.get("title")
                or it.get("category")
                or it.get("code")
                or it.get("field")
                or ""
            ).strip()
            msg = str(
                (it.get("message_tr") if is_tr else it.get("message_en"))
                or it.get("text")
                or it.get("message")
                or it.get("message_en")
                or it.get("message_tr")
                or it.get("description")
                or it.get("issue")
                or it.get("detail")
                or it.get("reason")
                or ""
            ).strip()
            exp_act_bits: List[str] = []
            if it.get("expected") is not None:
                exp_act_bits.append(f"{'beklenen' if is_tr else 'expected'}={format_value(it.get('expected'), 60)}")
            if it.get("actual") is not None:
                exp_act_bits.append(f"{'bulunan' if is_tr else 'actual'}={format_value(it.get('actual'), 60)}")
            if it.get("note"):
                exp_act_bits.append(str(it.get("note")).strip())

            parts: List[str] = []
            if sev:
                parts.append(f"<b>[{esc(sev.upper())}]</b>")
            if head:
                parts.append(f"<b>{esc(head)}:</b>" if msg else f"<b>{esc(head)}</b>")
            if msg:
                parts.append(esc(msg))
            if exp_act_bits:
                parts.append(f"({esc('; '.join(exp_act_bits))})")
            formatted_lines.append("• " + (" ".join(parts) if parts else esc(format_value(it, 260))))
        else:
            raw_s = str(it).strip()
            if any(tok in raw_s.lower() for tok in ("error", "mismatch", "missing", "corrupt", "failed")):
                has_error = True
            formatted_lines.append(f"• {esc(raw_s)}")

    accent_color = COLOR_VERMILION if has_error else COLOR_AMBER
    bg_color = COLOR_RED_BG if has_error else COLOR_AMBER_BG
    title_style = styles.get("callout_title_red" if has_error else "callout_title_amber", styles["h3"])
    body_style = styles.get("callout_body", styles["muted"])

    n_items = len(formatted_lines)
    if has_error:
        heading = (
            f"Bütünlük ve Doğrulama Bulguları ({n_items})"
            if is_tr
            else f"Integrity & Verification Notices ({n_items})"
        )
    else:
        heading = (
            f"Denetim Uyarıları ve Kısıtlar ({n_items})"
            if is_tr
            else f"Audit Warnings & Limitations ({n_items})"
        )

    rows: List[List[Any]] = [[Paragraph(esc(heading), title_style)]]
    for line_html in formatted_lines:
        rows.append([Paragraph(line_html, body_style)])

    # Multi-row table splits cleanly across pages while preserving continuous left stripe.
    tbl = Table(rows, colWidths=[CONTENT_WIDTH], hAlign="LEFT", repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg_color),
                ("LINEABOVE", (0, 0), (-1, 0), 0.5, COLOR_RULE_LIGHT),
                ("LINEBELOW", (0, -1), (-1, -1), 0.5, COLOR_RULE_LIGHT),
                ("LINEBEFORE", (0, 0), (0, -1), 2.6, accent_color),
                ("TOPPADDING", (0, 0), (-1, 0), 5.5),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 2.5),
                ("TOPPADDING", (0, 1), (-1, -1), 1.6),
                ("BOTTOMPADDING", (0, 1), (-1, -1), 1.8),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 5.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return tbl


def build_manuscript_header(
    kicker: str,
    title: str,
    subtitle: str,
    meta_pairs: Sequence[Tuple[str, Any]],
    abstract_text: Optional[str],
    styles: Dict[str, ParagraphStyle],
    lang: str = "en",
) -> List[Any]:
    """Build a centered academic journal title block with double rules, metadata, and Abstract box."""
    is_tr = normalize_lang(lang) == "tr"
    blocks: List[Any] = [
        Paragraph(esc(str(kicker or "").upper()), styles["kicker"]),
        Paragraph(esc(title), styles["doc_title"]),
        Paragraph(esc(subtitle), styles["doc_subtitle"]),
        HRFlowable(width="100%", thickness=1.2, color=COLOR_INK, spaceBefore=2, spaceAfter=1.5),
        HRFlowable(width="100%", thickness=0.4, color=COLOR_INK, spaceBefore=0, spaceAfter=6),
    ]

    if meta_pairs:
        formatted_bits = [f"<b>{esc(k)}:</b> {esc(format_value(v, 90))}" for k, v in meta_pairs]
        mid = (len(formatted_bits) + 1) // 2
        line1 = "  ·  ".join(formatted_bits[:mid])
        line2 = "  ·  ".join(formatted_bits[mid:]) if mid < len(formatted_bits) else ""
        if line1:
            blocks.append(Paragraph(line1, styles["meta_line"]))
        if line2:
            blocks.append(Paragraph(line2, styles["meta_line"]))
        blocks.append(Spacer(1, 6))

    if abstract_text and str(abstract_text).strip():
        abs_lead = "Özet." if is_tr else "Abstract."
        abs_p = Paragraph(f"<b>{abs_lead}</b> {esc(str(abstract_text).strip())}", styles["abstract"])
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


def build_kpi_strip_table(
    kpis: Sequence[Tuple[Any, Any]],
    styles: Dict[str, ParagraphStyle],
) -> Any:
    """
    Build a clean booktabs-style 4-column summary strip from arbitrary
    `[(label, value), ...]`. Wraps cleanly into rows of 4 when len > 4.
    """
    items = [(str(lbl or ""), format_value(val, max_len=36)) for lbl, val in (kpis or [])]
    if not items:
        return Spacer(1, 0)

    n_cols = min(4, len(items))
    grid_rows: List[List[Any]] = []
    for start in range(0, len(items), 4):
        chunk = items[start : start + 4]
        row_cells: List[Any] = []
        for lbl, val in chunk:
            row_cells.append(
                [
                    Paragraph(esc(lbl.upper()), styles["kpi_label"]),
                    Paragraph(esc(truncate_text(val, 24)), styles["kpi_value"]),
                ]
            )
        while len(row_cells) < n_cols:
            row_cells.append([Paragraph("", styles["kpi_label"]), Paragraph("", styles["kpi_value"])])
        grid_rows.append(row_cells)

    col_w = CONTENT_WIDTH / float(n_cols)
    tbl = Table(grid_rows, colWidths=[col_w] * n_cols, hAlign="LEFT")
    ts_cmds: List[Tuple[Any, ...]] = [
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
    if len(grid_rows) > 1:
        ts_cmds.append(("LINEBELOW", (0, 0), (-1, -2), 0.4, COLOR_RULE_LIGHT))
    tbl.setStyle(TableStyle(ts_cmds))
    return tbl


# ---------------------------------------------------------------------------
# Zero-Dependency Pure-Python PDF 1.4 Fallback (when ReportLab is absent)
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


def render_plain_text_pdf_fallback(title: str, markdown_text: str, lang: str = "en") -> bytes:
    """Minimal pure-Python PDF 1.4 generator used when `reportlab` is not installed."""
    is_tr = normalize_lang(lang) == "tr"
    ts_utc = utc_now_str()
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
        footer_left = f"SignalML Scientific Report - {ts_utc} (Fallback PDF: rebuild image for vector ReportLab)"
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
