"""
Shared identifiers, localization tables, hashing, and formatting helpers
for the SignalML scientific reporting architecture.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from app.core.responses import sanitize_for_json

REPORT_SCHEMA_VERSION = "2.0"

_BATCH_PLACEHOLDERS = frozenset({"none", "null", "-1", "?"})

_STAGE_LABELS: Dict[str, Dict[str, str]] = {
    "en": {
        "raw_file": "Raw Source File",
        "raw_dataset": "Raw Dataset",
        "dataset": "Dataset",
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
        "feature": "Feature Extraction",
        "feature_extraction": "Feature Extraction",
        "feature_dataset": "Feature Dataset",
        "clustering": "Clustering",
        "subclustering": "Sub-Clustering",
        "merged_clustering": "Merged Clustering",
        "export": "Export Artifact",
    },
    "tr": {
        "raw_file": "Ham Kaynak Dosya",
        "raw_dataset": "Ham Veri Seti",
        "dataset": "Veri Seti",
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
        "feature": "Özellik Çıkarımı",
        "feature_extraction": "Özellik Çıkarımı",
        "feature_dataset": "Özellik Veri Seti",
        "clustering": "Kümeleme",
        "subclustering": "Alt Kümeleme",
        "merged_clustering": "Birleştirilmiş Kümeleme",
        "export": "Dışa Aktarım Artefaktı",
    },
}

_STAGE_SHORT_LABELS: Dict[str, Dict[int, str]] = {
    "en": {
        0: "Raw File",
        1: "Dataset",
        2: "Preprocess",
        3: "Model",
        4: "Training",
        5: "Features",
        6: "Clustering",
        7: "Sub-Cluster",
        8: "Merged",
    },
    "tr": {
        0: "Ham Dosya",
        1: "Veri Seti",
        2: "Ön İşleme",
        3: "Model",
        4: "Eğitim",
        5: "Özellikler",
        6: "Kümeleme",
        7: "Alt Küme",
        8: "Birleşik",
    },
}


def make_provenance_report_id(entity_type: str, entity_id: str) -> str:
    """Build a deterministic provenance report identifier."""
    return f"PROV-{str(entity_type or 'ENT')[:4].upper()}-{str(entity_id or '00000000')[:8]}"


def make_experiment_id(entity_type: str, entity_id: str) -> str:
    """Build a deterministic experiment record identifier."""
    return f"EXP-{str(entity_type or 'ENT')[:4].upper()}-{str(entity_id or '00000000')[:8]}"


def make_artifact_id(artifact_type: str, entity_id: str) -> str:
    """Build a deterministic artifact registry identifier."""
    return f"ART-{str(artifact_type or 'FILE')[:4].upper()}-{str(entity_id or '00000000')[:8]}"


def normalize_lang(lang: Optional[str]) -> str:
    """Normalize a locale code to either 'tr' or 'en'."""
    val = str(lang or "en").strip().lower()
    return "tr" if val.startswith("tr") else "en"


def stage_label(kind: str, lang: str = "en") -> str:
    """Return the localized display label for a SignalML node kind."""
    norm_kind = str(kind or "").strip()
    table = _STAGE_LABELS[normalize_lang(lang)]
    if norm_kind in table:
        return table[norm_kind]
    return norm_kind.replace("_", " ").title() if norm_kind else "Unknown"


def stage_short_label(stage_num: int, lang: str = "en") -> str:
    """Return a concise localized label for pipeline stage indices 0..8."""
    norm_lang = normalize_lang(lang)
    table = _STAGE_SHORT_LABELS[norm_lang]
    try:
        idx = int(stage_num)
    except (TypeError, ValueError):
        return "Aşama" if norm_lang == "tr" else "Stage"
    if idx in table:
        return table[idx]
    return f"Aşama {idx}" if norm_lang == "tr" else f"Stage {idx}"


def safe_json_loads(raw: Any, default: Any = None) -> Any:
    """Safely deserialize JSON strings, returning a fallback value on failure."""
    fallback = {} if default is None else default
    if raw is None:
        return fallback
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return fallback
        try:
            return json.loads(s)
        except Exception:
            return fallback
    return fallback


def sha256_file(path: Optional[Path]) -> Optional[str]:
    """Compute the lowercase hex SHA-256 digest of a file, or None if unavailable."""
    if not path:
        return None
    try:
        p = Path(path)
        if not p.exists() or not p.is_file():
            return None
        digest = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except Exception:
        return None


def sha256_json(obj: Any) -> str:
    """Compute a canonical SHA-256 digest for any JSON-serializable object."""
    payload = json.dumps(
        sanitize_for_json(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def format_size_bytes(n: Any) -> str:
    """Format a byte count into a human-readable string (B, KB, MB, GB)."""
    if n is None or isinstance(n, bool):
        return "—"
    try:
        v = float(n)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(v) or v < 0:
        return "—"
    if v < 1024:
        return f"{int(v)} B"
    if v < 1024 ** 2:
        return f"{v / 1024:.1f} KB"
    if v < 1024 ** 3:
        return f"{v / (1024 ** 2):.2f} MB"
    return f"{v / (1024 ** 3):.2f} GB"


def _truncate(text: str, max_len: int) -> str:
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    if max_len == 1:
        return "…"
    cut = text[: max_len - 1].rstrip()
    # Avoid leaving a dangling escape backslash before ellipsis.
    if cut.endswith("\\") and not cut.endswith("\\\\"):
        cut = cut[:-1].rstrip()
    return cut + "…"


def format_scalar(val: Any, max_len: int = 240) -> str:
    """Format scalar or nested metadata values into a clean readable string."""
    if val is None:
        return "—"
    if isinstance(val, bool) or type(val).__name__ == "bool_":
        return "true" if bool(val) else "false"
    if isinstance(val, numbers.Integral):
        return f"{int(val):,}"
    if isinstance(val, numbers.Real):
        fval = float(val)
        if not math.isfinite(fval):
            return str(fval)
        if fval == 0.0:
            return "0"
        if abs(fval) < 1e-4 or abs(fval) >= 1e6:
            return f"{fval:.4e}"
        return f"{fval:.6g}"
    if isinstance(val, (list, tuple)):
        if not val:
            return "—"
        if all(not isinstance(x, (dict, list, tuple)) for x in val):
            s = ", ".join(format_scalar(x, max_len=60) for x in val[:20])
            if len(val) > 20:
                s += f", … (+{len(val) - 20})"
        else:
            s = "; ".join(format_scalar(x, max_len=80) for x in val[:10])
            if len(val) > 10:
                s += f"; … (+{len(val) - 10})"
    elif isinstance(val, dict):
        if not val:
            return "—"
        parts = [
            f"{k}={format_scalar(v, max_len=70)}"
            for k, v in list(val.items())[:12]
            if v not in (None, "", [], {})
        ]
        if len(val) > 12:
            parts.append(f"… (+{len(val) - 12})")
        s = "; ".join(parts) if parts else "—"
    else:
        s = str(val)
    return _truncate(s.strip(), max_len) or "—"


def format_md_cell(val: Any, max_len: int = 220) -> str:
    """Format a value safely for inclusion inside a Markdown table cell."""
    # Format with generous limit before escaping so escaping and final truncation stay accurate.
    raw = format_scalar(val, max_len=max(max_len * 2, 512))
    escaped = raw.replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()
    return _truncate(escaped, max_len) or "—"


def _is_batch_placeholder(dim: Any) -> bool:
    if dim is None:
        return True
    if isinstance(dim, bool):
        return False
    if isinstance(dim, numbers.Integral) and int(dim) == -1:
        return True
    return str(dim).strip().lower() in _BATCH_PLACEHOLDERS


def _format_dim_token(dim: Any) -> str:
    if _is_batch_placeholder(dim):
        s = str(dim).strip() if dim is not None else "None"
        return "None" if s.lower() in ("none", "null", "-1") else s
    return str(dim).strip()


def format_tensor_shape(val: Any) -> str:
    """
    Format per-sample tensor shapes, stripping leading Keras batch placeholders
    (None, -1, "None", "none", "null", "?") when rank >= 2.
    """
    if val is None:
        return "—"

    def _strip(seq: Any) -> Any:
        if isinstance(seq, (list, tuple)):
            if not seq:
                return seq
            if all(isinstance(x, (list, tuple)) for x in seq):
                return [_strip(sub) for sub in seq]
            items = list(seq)
            if len(items) >= 2 and _is_batch_placeholder(items[0]):
                return items[1:]
            return items
        return seq

    def _fmt_one(seq: Any) -> str:
        cleaned = _strip(seq)
        if not isinstance(cleaned, (list, tuple)):
            return str(cleaned)
        dims = [_format_dim_token(d) for d in cleaned]
        if not dims:
            return "()"
        if len(dims) == 1:
            return f"({dims[0]},)"
        return "(" + ", ".join(dims) + ")"

    if isinstance(val, str):
        s = val.strip()
        if not s:
            return "—"

        def _clean_match(match: re.Match) -> str:
            inner = match.group(1)
            parts = [p.strip() for p in inner.split(",") if p.strip() != ""]
            if len(parts) >= 2 and _is_batch_placeholder(parts[0]):
                parts = parts[1:]
            if not parts:
                return "()"
            if len(parts) == 1:
                return f"({parts[0]},)"
            return "(" + ", ".join(parts) + ")"

        if s.startswith("[") and s.endswith("]") and ("[" in s[1:-1] or "(" in s[1:-1]):
            inner_matches = list(re.finditer(r"[\(\[]([^\(\)\[\]]+)[\)\]]", s[1:-1]))
            if inner_matches:
                return ", ".join(_clean_match(m) for m in inner_matches)
        return re.sub(r"[\(\[]([^\(\)\[\]]+)[\)\]]", _clean_match, s)

    if isinstance(val, (list, tuple)):
        if not val:
            return "—"
        if all(isinstance(x, (list, tuple)) for x in val):
            return ", ".join(_fmt_one(sub) for sub in val)
        if all(isinstance(x, str) for x in val):
            # Distinguish a single string-encoded shape like ["None", "512", "1"] from multiple shapes.
            if not any("(" in x or "[" in x or "," in x for x in val):
                return _fmt_one(val)
            return ", ".join(format_tensor_shape(x) for x in val)
        return _fmt_one(val)

    return str(val)


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def utc_now_display() -> str:
    """Return the current UTC timestamp formatted as 'YYYY-MM-DD HH:MM:SS UTC'."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
