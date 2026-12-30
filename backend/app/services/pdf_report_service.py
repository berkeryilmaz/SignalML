"""
Thin backward-compatible facade for SignalML offline academic PDF generation.

Delegates all rendering to the modular reporting templates built on the unified
corporate/scientific design system:
  - `app.services.reporting.pdf_components`
  - `app.services.reporting.pdf_charts`
  - `app.services.reporting.pdf_provenance_template` (10-section Provenance PDF)
  - `app.services.reporting.pdf_experiment_template` (14-section Experiment PDF)

Checks `REPORTLAB_AVAILABLE` directly inside each public entrypoint so tests
that monkeypatch `pdf_report_service.REPORTLAB_AVAILABLE = False` seamlessly
exercise the zero-dependency pure-Python PDF 1.4 fallback.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Optional, Sequence

from app.services.reporting.pdf_charts import (
    build_cluster_distribution_chart as _build_cluster_distribution_chart,
    build_cluster_mean_waveforms_chart as _build_cluster_mean_waveforms_chart,
    build_lineage_dag_drawing as _build_lineage_dag_drawing,
    build_training_history_chart as _build_training_history_chart,
)
from app.services.reporting.pdf_components import (
    REPORTLAB_AVAILABLE,
    format_tensor_shapes as _format_tensor_shapes,
    normalize_lang as _normalize_lang,
    render_plain_text_pdf_fallback as _render_plain_text_pdf_fallback,
)
from app.services.reporting.pdf_experiment_template import (
    render_experiment_record_pdf as _render_experiment_record_pdf_impl,
)
from app.services.reporting.pdf_provenance_template import render_provenance_pdf

__all__ = [
    "REPORTLAB_AVAILABLE",
    "render_methods_pdf",
    "render_experiment_record_pdf",
    "_build_lineage_dag_drawing",
    "_build_training_history_chart",
    "_build_cluster_mean_waveforms_chart",
    "_build_cluster_distribution_chart",
    "_format_tensor_shapes",
]


def render_methods_pdf(lineage: Dict[str, Any], lang: str = "en") -> bytes:
    """Render the 10-section Computational Methods & Provenance Report PDF."""
    if not REPORTLAB_AVAILABLE:
        norm_lang = _normalize_lang(lang)
        is_tr = norm_lang == "tr"
        lin = lineage if isinstance(lineage, dict) else {}
        target_node = lin.get("target_node") if isinstance(lin.get("target_node"), dict) else {}
        entity_label = str(target_node.get("label") or lin.get("entity_id") or "Entity")
        doc_title = (
            "Hesaplamalı Yöntemler ve Köken Raporu"
            if is_tr
            else "Computational Methods & Provenance Report"
        )
        prov_md = (
            lin["provenance_report"].get("markdown")
            if isinstance(lin.get("provenance_report"), dict)
            else None
        )
        md_text = str(prov_md or lin.get("methods_markdown") or f"# {doc_title}: {entity_label}\n")
        return _render_plain_text_pdf_fallback(f"{doc_title} - {entity_label}", md_text, lang=norm_lang)

    return render_provenance_pdf(lineage, lang=lang)


def render_experiment_record_pdf(
    record: Dict[str, Any],
    lineage: Dict[str, Any],
    lang: str = "en",
    include_model_artifact: Optional[bool] = None,
    include_dim_reduction: Optional[bool] = None,
    waveform_layout: str = "overlay",
    waveform_grid_cols: int = 2,
    waveform_shared_y: bool = True,
    waveform_stats: Optional[Sequence[str]] = None,
    waveform_show_std: bool = False,
) -> bytes:
    """Render the task-aware ML Experiment Record PDF (14-section v2.0 or legacy v1.0)."""
    if not REPORTLAB_AVAILABLE:
        norm_lang = _normalize_lang(lang)
        is_tr = norm_lang == "tr"
        rec = record if isinstance(record, dict) else {}
        lin = lineage if isinstance(lineage, dict) else {}
        target_node = lin.get("target_node") if isinstance(lin.get("target_node"), dict) else {}
        entity_label = str(
            rec.get("entity_name")
            or rec.get("target_label")
            or target_node.get("label")
            or rec.get("entity_id")
            or lin.get("entity_id")
            or "Experiment"
        )
        doc_title = "ML Deney Kaydı (Experiment Record)" if is_tr else "ML Experiment Record"
        md_text = str(rec.get("markdown") or json.dumps(rec, indent=2, ensure_ascii=False))
        return _render_plain_text_pdf_fallback(f"{doc_title} - {entity_label}", md_text, lang=norm_lang)

    return _render_experiment_record_pdf_impl(
        record,
        lineage,
        lang=lang,
        include_model_artifact=include_model_artifact,
        include_dim_reduction=include_dim_reduction,
        waveform_layout=waveform_layout,
        waveform_grid_cols=waveform_grid_cols,
        waveform_shared_y=waveform_shared_y,
        waveform_stats=waveform_stats,
        waveform_show_std=waveform_show_std,
    )
