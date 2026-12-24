"""
10-Section Computational Methods & Provenance Report PDF Template (Schema v2.0).

Renders a publication-grade A4 PDF document using ONLY the unified
`pdf_components` design system and `pdf_charts` vector figures:
  1. Report Identification
  2. Executive Summary
  3. Dataset Provenance
  4. Dataset Lineage
  5. Processing History (concise ML cross-references; no layer/epoch bloat)
  6. Transformation Parameters
  7. Provenance Lineage Graph (DAG) — vector Figure 1
  8. Artifact Registry
  9. Data Integrity & Checksums (full SHA-256 + discrepancy callout)
  10. Reproducibility Statement
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.services.reporting import pdf_charts as _charts
from app.services.reporting import pdf_components as _pc
from app.services.reporting.identifiers import (
    REPORT_SCHEMA_VERSION,
    make_experiment_id,
    make_provenance_report_id,
)

if _pc.REPORTLAB_AVAILABLE:
    import io

    from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer


# ---------------------------------------------------------------------------
# Section Titles & Helpers
# ---------------------------------------------------------------------------

_SECTION_TITLES: Dict[str, Dict[str, str]] = {
    "en": {
        "report_identification": "1. Report Identification",
        "executive_summary": "2. Executive Summary",
        "dataset_provenance": "3. Dataset Provenance",
        "dataset_lineage": "4. Dataset Lineage",
        "processing_history": "5. Processing History",
        "transformation_parameters": "6. Transformation Parameters",
        "provenance_lineage_graph": "7. Provenance Lineage Graph (DAG)",
        "artifact_registry": "8. Artifact Registry",
        "data_integrity_and_checksums": "9. Data Integrity & Checksums",
        "reproducibility_statement": "10. Reproducibility Statement",
    },
    "tr": {
        "report_identification": "1. Rapor Kimliği (Report Identification)",
        "executive_summary": "2. Yönetici Özeti (Executive Summary)",
        "dataset_provenance": "3. Veri Seti Kökeni (Dataset Provenance)",
        "dataset_lineage": "4. Veri Seti Soy Ağacı (Dataset Lineage)",
        "processing_history": "5. İşlem Geçmişi (Processing History)",
        "transformation_parameters": "6. Dönüşüm Parametreleri (Transformation Parameters)",
        "provenance_lineage_graph": "7. Köken Akış Diyagramı (Provenance DAG)",
        "artifact_registry": "8. Artefakt Kayıt Defteri (Artifact Registry)",
        "data_integrity_and_checksums": "9. Veri Bütünlüğü ve Doğrulama Özetleri (Data Integrity & Checksums)",
        "reproducibility_statement": "10. Tekrarlanabilirlik Beyanı (Reproducibility Statement)",
    },
}

_VERIFIED_STATUSES = frozenset({"verified", "ok", "valid"})
_VIRTUAL_STATUSES = frozenset({"virtual", "metadata_only", "not_applicable", "none"})
_ML_NODE_KINDS = frozenset({"model", "training_run"})


def _first_nonempty(*values: Any) -> Any:
    for v in values:
        if v is not None and (not isinstance(v, str) or v.strip() != ""):
            return v
    return None


def _format_timestamp_short(raw: Any) -> str:
    if raw is None:
        return "—"
    s = str(raw).strip()
    if not s:
        return "—"
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    except Exception:
        return _pc.truncate_text(s, 26)


def _format_missing_cell(mv: Any) -> str:
    if not isinstance(mv, dict):
        return "—"
    nan_c = mv.get("nan_count")
    inf_c = mv.get("inf_count")
    ratio = mv.get("missing_ratio")
    if nan_c is None and inf_c is None and ratio is None:
        return "—"
    nan_s = _pc.format_value(nan_c, 12) if nan_c is not None else "—"
    inf_s = _pc.format_value(inf_c, 12) if inf_c is not None else "—"
    ratio_s = "—"
    if ratio is not None:
        rf = _pc.to_finite_float(ratio)
        if rf is not None:
            ratio_s = "0%" if rf == 0.0 else f"{rf * 100.0:.4f}%"
        else:
            ratio_s = str(ratio)
    return f"NaN={nan_s}, Inf={inf_s} ({ratio_s})"


def _format_artifact_shape_dtype(art: Dict[str, Any]) -> str:
    shape = art.get("shape")
    dtype = _first_nonempty(art.get("dtype"), art.get("data_type"), art.get("file_format"), art.get("format"))
    if isinstance(shape, (list, tuple)) and shape:
        shape_s = " × ".join(str(x) for x in shape)
    elif shape not in (None, ""):
        shape_s = str(shape)
    else:
        shape_s = ""
    dtype_s = str(dtype) if dtype not in (None, "") else ""
    if shape_s and dtype_s:
        return f"{shape_s} / {dtype_s}"
    return shape_s or dtype_s or "—"


def _resolve_artifact_status(art: Dict[str, Any]) -> str:
    status = _first_nonempty(art.get("integrity_status"), art.get("status"))
    if status is not None:
        return str(status).strip().lower()
    if art.get("file_exists") is False:
        return "missing"
    if art.get("file_exists") is True and _first_nonempty(art.get("sha256"), art.get("sha256_checksum")):
        return "verified"
    if art.get("file_exists") is True:
        return "unverified"
    return "unknown"


def _strip_md_backticks(text: Any) -> str:
    """Remove inline markdown backticks so ReportLab prose reads cleanly."""
    return re.sub(r"`([^`]+)`", r"\1", str(text or "")).strip()


def _render_pipeline_ops_table(
    pipeline_steps: Sequence[Dict[str, Any]],
    styles: Dict[str, Any],
    lang: str,
) -> Any:
    is_tr = _pc.normalize_lang(lang) == "tr"
    headers = ["#", "İşlem", "Parametreler"] if is_tr else ["#", "Operation", "Parameters"]
    rows: List[List[str]] = []
    for idx, step in enumerate(pipeline_steps, 1):
        if not isinstance(step, dict):
            rows.append([str(idx), str(step), "—"])
            continue
        op_name = str(
            _first_nonempty(
                step.get("operation"),
                step.get("op"),
                step.get("name"),
                step.get("type"),
                f"op_{idx}",
            )
        )
        raw_params = (
            step.get("params")
            if isinstance(step.get("params"), dict)
            else {
                k: v
                for k, v in step.items()
                if k not in ("step_index", "order", "operation", "op", "name", "type", "id", "enabled")
            }
        )
        p_str = _pc.format_value(raw_params, max_len=260) if raw_params else "—"
        rows.append([str(_first_nonempty(step.get("step_index"), step.get("order"), idx)), op_name, p_str])

    return _pc.make_booktabs_table(
        headers,
        rows,
        [24.0, 132.0, _pc.CONTENT_WIDTH - 156.0],
        styles=styles,
        right_align_cols=[0],
        mono_cols=[1],
    )


def _render_kv_param_block(
    heading: str,
    caption: str,
    items: Sequence[Tuple[str, Any]],
    counters: Dict[str, int],
    styles: Dict[str, Any],
    lang: str,
) -> List[Any]:
    clean_items = [(k, v) for k, v in items if v not in (None, "", [], {})]
    if not clean_items:
        return []
    return [
        _pc.Paragraph(_pc.esc(heading), styles["h2"]),
        _pc.make_table_caption(counters, caption, styles=styles, lang=lang),
        _pc.make_kv_table(clean_items, styles=styles, lang=lang),
        _pc.Spacer(1, 4),
    ]


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

def render_provenance_pdf(
    lineage: Dict[str, Any],
    lang: str = "en",
    provenance_report: Optional[Dict[str, Any]] = None,
) -> bytes:
    """
    Render the 10-section Computational Methods & Provenance Report PDF
    from `lineage` and an optional pre-built `provenance_report` dict.
    """
    norm_lang = _pc.normalize_lang(lang)
    is_tr = norm_lang == "tr"
    lineage = lineage if isinstance(lineage, dict) else {}

    report: Optional[Dict[str, Any]] = None
    if isinstance(provenance_report, dict):
        report = provenance_report
    elif isinstance(lineage.get("provenance_report"), dict):
        report = lineage["provenance_report"]
    else:
        from app.services.reporting.provenance_report import ProvenanceReportService

        report = ProvenanceReportService.build_provenance_report(lineage, lang=norm_lang)

    sections = report.get("sections") if isinstance(report.get("sections"), dict) else {}
    id_sec = sections.get("report_identification") if isinstance(sections.get("report_identification"), dict) else {}
    exec_sec = sections.get("executive_summary") if isinstance(sections.get("executive_summary"), dict) else {}
    ds_sec = sections.get("dataset_provenance") if isinstance(sections.get("dataset_provenance"), dict) else {}
    lin_sec = sections.get("dataset_lineage") if isinstance(sections.get("dataset_lineage"), dict) else {}
    hist_sec = sections.get("processing_history") if isinstance(sections.get("processing_history"), dict) else {}
    tx_sec = sections.get("transformation_parameters") if isinstance(sections.get("transformation_parameters"), dict) else {}
    dag_sec = sections.get("provenance_lineage_graph") if isinstance(sections.get("provenance_lineage_graph"), dict) else {}
    reg_sec = sections.get("artifact_registry") if isinstance(sections.get("artifact_registry"), dict) else {}
    int_sec = sections.get("data_integrity_and_checksums") if isinstance(sections.get("data_integrity_and_checksums"), dict) else {}
    repro_sec = sections.get("reproducibility_statement") if isinstance(sections.get("reproducibility_statement"), dict) else {}

    target_node = lineage.get("target_node") if isinstance(lineage.get("target_node"), dict) else {}
    target_ent = id_sec.get("target_entity") if isinstance(id_sec.get("target_entity"), dict) else {}

    entity_type = str(
        _first_nonempty(report.get("entity_type"), target_ent.get("type"), lineage.get("entity_type"), target_node.get("entity_type"), "entity")
    )
    entity_id = str(
        _first_nonempty(report.get("entity_id"), target_ent.get("id"), lineage.get("entity_id"), target_node.get("entity_id"), "—")
    )
    entity_label = str(
        _first_nonempty(report.get("target_label"), target_ent.get("label"), target_node.get("label"), entity_id, "Entity")
    )
    target_node_kind = str(
        _first_nonempty(report.get("target_node_kind"), target_ent.get("node_kind"), target_node.get("node_kind"), entity_type)
    )

    report_id = str(
        _first_nonempty(report.get("report_id"), id_sec.get("report_id"), make_provenance_report_id(entity_type, entity_id))
    )
    linked_experiment_id = str(
        _first_nonempty(report.get("linked_experiment_id"), id_sec.get("linked_experiment_id"), make_experiment_id(entity_type, entity_id))
    )
    schema_version = str(
        _first_nonempty(id_sec.get("report_version"), report.get("schema_version"), REPORT_SCHEMA_VERSION)
    ).lstrip("vV")
    project_id = str(_first_nonempty(report.get("project_id"), id_sec.get("project_id"), lineage.get("project_id"), "—"))
    project_name = str(_first_nonempty(report.get("project_name"), id_sec.get("project_name"), lineage.get("project_name"), project_id))
    gen_utc_raw = _first_nonempty(report.get("generated_at_utc"), id_sec.get("generated_at_utc"), _pc.utc_now_str())
    gen_utc_display = _format_timestamp_short(gen_utc_raw)

    doc_title = (
        "Hesaplamalı Yöntemler ve Köken Raporu"
        if is_tr
        else "Computational Methods & Provenance Report"
    )

    if not _pc.REPORTLAB_AVAILABLE:
        md_text = str(
            _first_nonempty(
                report.get("markdown"),
                lineage.get("methods_markdown"),
                f"# {doc_title}: {entity_label}\n",
            )
        )
        return _pc.render_plain_text_pdf_fallback(f"{doc_title} - {entity_label}", md_text, lang=norm_lang)

    _pc.register_unicode_fonts()
    styles = _pc.build_styles()
    counters: Dict[str, int] = {"table": 0, "figure": 0}
    titles = _SECTION_TITLES[norm_lang]

    ds_rows = [d for d in (ds_sec.get("datasets") or []) if isinstance(d, dict)]
    lin_chain = [c for c in (lin_sec.get("chain") or []) if isinstance(c, dict)]
    hist_steps = [s for s in (hist_sec.get("steps") or []) if isinstance(s, dict)]
    tx_list = [t for t in (tx_sec.get("transformations") or []) if isinstance(t, dict)]
    reg_artifacts = [a for a in (reg_sec.get("artifacts") or []) if isinstance(a, dict)]
    reg_summary = reg_sec.get("summary") if isinstance(reg_sec.get("summary"), dict) else {}
    audit_entries = [a for a in (int_sec.get("audit_entries") or []) if isinstance(a, dict)]
    discrepancies = list(int_sec.get("discrepancies") or [])
    int_summary = int_sec.get("summary") if isinstance(int_sec.get("summary"), dict) else {}
    exec_sm = exec_sec.get("summary_metrics") if isinstance(exec_sec.get("summary_metrics"), dict) else {}

    narrative_raw = _first_nonempty(
        exec_sec.get("narrative"),
        report.get("narrative"),
        lineage.get("methods_narrative"),
        "",
    )
    narrative_clean = _strip_md_backticks(narrative_raw)

    total_artifacts = int(
        _first_nonempty(exec_sm.get("total_artifacts"), reg_summary.get("total_artifacts"), len(reg_artifacts))
    )
    total_fb = int(_first_nonempty(int_summary.get("total_file_backed"), len(audit_entries)))
    verified_fb = int(
        _first_nonempty(
            int_summary.get("verified_count"),
            exec_sm.get("verified_artifacts"),
            reg_summary.get("verified_files"),
            sum(1 for a in audit_entries if _resolve_artifact_status(a) in _VERIFIED_STATUSES),
        )
    )
    verified_kpi_str = f"{verified_fb} / {total_fb}" if total_fb > 0 else str(verified_fb)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=_pc.A4,
        leftMargin=_pc.MARGIN_LEFT,
        rightMargin=_pc.MARGIN_RIGHT,
        topMargin=_pc.MARGIN_TOP,
        bottomMargin=_pc.MARGIN_BOTTOM,
        title=f"{doc_title} — {entity_label}",
        author="SignalML",
    )

    story: List[Any] = []

    # Title Block + Executive Summary Abstract Box + 4-Column Provenance KPI Strip
    kicker = (
        "SIGNALML HESAPLAMALI YÖNTEMLER VE KÖKEN RAPORU"
        if is_tr
        else "SIGNALML COMPUTATIONAL METHODS & PROVENANCE REPORT"
    )
    meta_pairs = [
        ("Rapor ID" if is_tr else "Report ID", report_id),
        ("Sürüm" if is_tr else "Version", f"v{schema_version}"),
        ("Eşlik Eden Deney ID" if is_tr else "Linked Experiment ID", linked_experiment_id),
        ("Proje" if is_tr else "Project", project_name),
        ("Hedef" if is_tr else "Target", f"{entity_type} ({_pc.truncate_text(entity_id, 16)})"),
        ("Oluşturulma (UTC)" if is_tr else "Generated UTC", gen_utc_display),
    ]
    story.extend(
        _pc.build_manuscript_header(
            kicker=kicker,
            title=doc_title,
            subtitle=entity_label,
            meta_pairs=meta_pairs,
            abstract_text=narrative_clean or None,
            styles=styles,
            lang=norm_lang,
        )
    )
    kpis = [
        ("Veri Seti Sürümleri" if is_tr else "Dataset Revisions", exec_sm.get("dataset_revisions", len(ds_rows))),
        ("Dönüşümler" if is_tr else "Transformations", exec_sm.get("transformation_steps", len(tx_list))),
        ("Kayıtlı Artefakt" if is_tr else "Tracked Artifacts", total_artifacts),
        ("Doğrulanan SHA-256" if is_tr else "Verified SHA-256", verified_kpi_str),
    ]
    story.append(_pc.build_kpi_strip_table(kpis, styles=styles))
    story.append(Spacer(1, 8))

    # ------------------------------------------------------------------
    # Section 1: Report Identification
    # ------------------------------------------------------------------
    story.extend(_pc.make_section_header(titles["report_identification"], styles))
    stage_display = str(_first_nonempty(target_ent.get("stage"), _pc.stage_label(target_node_kind, norm_lang)))
    target_disp = f"{entity_type} / {entity_id} — {entity_label}"
    proj_disp = f"{project_name} ({project_id})" if project_name != project_id else project_id
    id_items: List[Tuple[str, Any]] = [
        ("Rapor ID" if is_tr else "Report ID", report_id),
        ("Rapor Sürümü" if is_tr else "Report Version", f"v{schema_version}"),
        ("Eşlik Eden Deney ID" if is_tr else "Linked Experiment ID", linked_experiment_id),
        ("Proje" if is_tr else "Project", proj_disp),
        ("Hedef Varlık" if is_tr else "Target Entity", target_disp),
        ("Hedef Aşama" if is_tr else "Target Stage", stage_display),
        ("Kök Veri Seti ID" if is_tr else "Root Dataset ID", id_sec.get("root_dataset_id") or "—"),
        ("Aktif Veri Seti ID" if is_tr else "Active Dataset ID", id_sec.get("active_dataset_id") or "—"),
        ("Model ID Listesi" if is_tr else "Model IDs", id_sec.get("model_ids") or "—"),
        ("Eğitim Koşusu ID Listesi" if is_tr else "Training Run IDs", id_sec.get("training_run_ids") or "—"),
        ("Kümeleme ID Listesi" if is_tr else "Clustering IDs", id_sec.get("clustering_ids") or "—"),
        ("Oluşturulma (UTC)" if is_tr else "Generated UTC", str(gen_utc_raw)),
    ]
    cap_id = (
        "Rapor kimliği ve çapraz referans üst verileri."
        if is_tr
        else "Report identification and cross-reference metadata."
    )
    story.append(_pc.make_table_caption(counters, cap_id, styles=styles, lang=norm_lang))
    story.append(
        _pc.make_kv_table(
            id_items,
            styles=styles,
            lang=norm_lang,
            headers=["Alan", "Değer"] if is_tr else ["Field", "Value"],
        )
    )
    story.append(Spacer(1, 6))

    # ------------------------------------------------------------------
    # Section 2: Executive Summary
    # ------------------------------------------------------------------
    story.extend(_pc.make_section_header(titles["executive_summary"], styles))
    if narrative_clean:
        story.append(Paragraph(_pc.esc(narrative_clean), styles["body"]))
        story.append(Spacer(1, 3))
    else:
        story.append(_pc.make_na_callout(styles, lang=norm_lang))

    disc_cnt = int(_first_nonempty(exec_sm.get("discrepancy_count"), int_summary.get("discrepancy_count"), len(discrepancies)))
    exec_counts = [
        ("Veri Seti Sürümleri" if is_tr else "Dataset Revisions", exec_sm.get("dataset_revisions", len(ds_rows))),
        ("Dönüşüm Adımları" if is_tr else "Transformation Steps", exec_sm.get("transformation_steps", len(tx_list))),
        ("Kayıtlı Artefakt Sayısı" if is_tr else "Tracked Artifacts", total_artifacts),
        ("Doğrulanan Dosya Destekli Artefakt" if is_tr else "Verified File-Backed Artifacts", verified_kpi_str),
        ("Bütünlük Uyuşmazlıkları" if is_tr else "Integrity Discrepancies", disc_cnt),
    ]
    cap_ex = (
        "Köken ve bütünlük özet sayıları."
        if is_tr
        else "Key provenance and integrity summary counts."
    )
    story.append(_pc.make_table_caption(counters, cap_ex, styles=styles, lang=norm_lang))
    story.append(
        _pc.make_kv_table(
            exec_counts,
            styles=styles,
            lang=norm_lang,
            headers=["Gösterge", "Sayı"] if is_tr else ["Indicator", "Count"],
        )
    )
    story.append(Spacer(1, 6))

    # ------------------------------------------------------------------
    # Section 3: Dataset Provenance
    # ------------------------------------------------------------------
    story.extend(_pc.make_section_header(titles["dataset_provenance"], styles))
    if ds_rows:
        cap_ds = (
            "Köken zincirindeki veri setlerinin boyut, veri tipi, eksik değer ve sürüm özeti."
            if is_tr
            else "Dataset provenance, dimensions, data types, missingness audit, and revision metadata."
        )
        story.append(_pc.make_table_caption(counters, cap_ds, styles=styles, lang=norm_lang))
        ds_hdr = (
            ["Veri Seti", "Aşama", "Boyut", "Dtype", "Eksik Değerler", "Dosya Boyutu", "Veri Sürümü"]
            if is_tr
            else ["Dataset", "Stage", "Shape", "Dtype", "Missing Values", "File Size", "Data Version"]
        )
        ds_table_rows: List[List[str]] = []
        for ds in ds_rows:
            ds_name = str(_first_nonempty(ds.get("name"), ds.get("dataset_id"), "—"))
            ds_stage = str(_first_nonempty(ds.get("stage_label"), _pc.stage_label(str(ds.get("node_kind") or "raw_dataset"), norm_lang)))
            ds_table_rows.append([
                ds_name,
                ds_stage,
                str(_first_nonempty(ds.get("shape"), "—")),
                str(_first_nonempty(ds.get("dtype"), "—")),
                _format_missing_cell(ds.get("missing_values")),
                _pc.format_size_bytes(ds.get("file_size_bytes")),
                str(_first_nonempty(ds.get("data_version"), "—")),
            ])
        story.append(
            _pc.make_booktabs_table(
                ds_hdr,
                ds_table_rows,
                [102.0, 72.0, 62.0, 44.0, 108.0, 50.0, _pc.CONTENT_WIDTH - 438.0],
                styles=styles,
                right_align_cols=[5],
                mono_cols=[2, 3, 6],
                bold_first_col=True,
            )
        )
    else:
        story.append(_pc.make_na_callout(styles, lang=norm_lang))
    story.append(Spacer(1, 6))

    # ------------------------------------------------------------------
    # Section 4: Dataset Lineage
    # ------------------------------------------------------------------
    story.extend(_pc.make_section_header(titles["dataset_lineage"], styles))
    if lin_chain:
        cap_lin = (
            "Sıralı veri seti türetme zinciri (üst -> alt)."
            if is_tr
            else "Ordered dataset derivation lineage chain (parent -> child)."
        )
        story.append(_pc.make_table_caption(counters, cap_lin, styles=styles, lang=norm_lang))
        lin_hdr = (
            ["#", "Üst -> Alt Veri Seti", "Aşama", "Boyut", "Rol", "Artefakt ID"]
            if is_tr
            else ["#", "Parent -> Child Dataset", "Stage", "Shape", "Role", "Artifact ID"]
        )
        lin_table_rows: List[List[str]] = []
        for idx, item in enumerate(lin_chain, 1):
            parent_id = item.get("parent_dataset_id")
            child_id = str(_first_nonempty(item.get("dataset_id"), "—"))
            arrow_raw = item.get("lineage_arrow") or (f"{parent_id} -> {child_id}" if parent_id else f"ORIGIN -> {child_id}")
            lin_table_rows.append([
                str(_first_nonempty(item.get("step_order"), idx)),
                str(arrow_raw),
                str(_first_nonempty(item.get("stage_label"), _pc.stage_label(str(item.get("node_kind") or ""), norm_lang))),
                str(_first_nonempty(item.get("shape"), "—")),
                str(_first_nonempty(item.get("role"), "—")),
                str(_first_nonempty(item.get("artifact_id"), "—")),
            ])
        story.append(
            _pc.make_booktabs_table(
                lin_hdr,
                lin_table_rows,
                [20.0, 178.0, 72.0, 58.0, 70.0, _pc.CONTENT_WIDTH - 398.0],
                styles=styles,
                right_align_cols=[0],
                mono_cols=[1, 3, 5],
            )
        )
    else:
        story.append(_pc.make_na_callout(styles, lang=norm_lang))
    story.append(Spacer(1, 6))

    # ------------------------------------------------------------------
    # Section 5: Processing History (concise cross-refs for model/training)
    # ------------------------------------------------------------------
    story.extend(_pc.make_section_header(titles["processing_history"], styles))
    if hist_steps:
        cap_hist = (
            "Kronolojik işlem geçmişi (model ve eğitim düğümleri yalnızca çapraz referans olarak gösterilmiştir)."
            if is_tr
            else "Chronological processing history (model and training steps shown as concise cross-references only)."
        )
        story.append(_pc.make_table_caption(counters, cap_hist, styles=styles, lang=norm_lang))
        hist_hdr = (
            ["Adım", "Aşama", "İşlem / Varlık", "Giriş -> Çıkış", "Boyut", "Oluşturulma"]
            if is_tr
            else ["Step", "Stage", "Operation / Entity", "Input -> Output", "Shape", "Created"]
        )
        hist_table_rows: List[List[str]] = []
        for idx, st in enumerate(hist_steps, 1):
            nk = str(st.get("node_kind") or "")
            st_title = str(_first_nonempty(st.get("title"), st.get("entity_id"), "—"))
            if nk in _ML_NODE_KINDS:
                xr_ref = st.get("cross_reference") if isinstance(st.get("cross_reference"), dict) else {}
                xr_exp = str(_first_nonempty(xr_ref.get("linked_experiment_id"), linked_experiment_id))
                op_cell = f"{st_title} ({'bkz.' if is_tr else 'ref.'} {xr_exp})"
                shape_cell = "—"
            else:
                op_cell = st_title
                shape_cell = str(_first_nonempty(st.get("shape"), "—"))

            in_ids = [str(x) for x in (st.get("input_ids") or []) if x not in (None, "")]
            out_id = str(_first_nonempty(st.get("output_id"), st.get("entity_id"), "—"))
            if in_ids:
                in_disp = ", ".join(_pc.truncate_text(x, 14) for x in in_ids[:3])
                if len(in_ids) > 3:
                    in_disp += f", +{len(in_ids) - 3}"
                io_cell = f"{in_disp} -> {_pc.truncate_text(out_id, 14)}"
            else:
                io_cell = f"ORIGIN -> {_pc.truncate_text(out_id, 16)}"

            hist_table_rows.append([
                str(_first_nonempty(st.get("step_number"), idx)),
                str(_first_nonempty(st.get("stage_label"), _pc.stage_label(nk, norm_lang))),
                op_cell,
                io_cell,
                shape_cell,
                _format_timestamp_short(st.get("created_at")),
            ])
        story.append(
            _pc.make_booktabs_table(
                hist_hdr,
                hist_table_rows,
                [26.0, 68.0, 128.0, 126.0, 56.0, _pc.CONTENT_WIDTH - 404.0],
                styles=styles,
                right_align_cols=[0],
                mono_cols=[3, 4],
            )
        )
    else:
        story.append(_pc.make_na_callout(styles, lang=norm_lang))
    story.append(Spacer(1, 6))

    # ------------------------------------------------------------------
    # Section 6: Transformation Parameters
    # ------------------------------------------------------------------
    story.extend(_pc.make_section_header(titles["transformation_parameters"], styles))
    excl_note = _strip_md_backticks(tx_sec.get("excluded_ml_details_note") or "")
    if excl_note:
        story.append(Paragraph(f"<i>{_pc.esc(excl_note)}</i>", styles["muted"]))
        story.append(Spacer(1, 2))

    any_tx_rendered = False

    # 6a. Signal Processing Pipelines
    for pipe in (tx_sec.get("signal_processing_pipelines") or []):
        if not isinstance(pipe, dict):
            continue
        psteps = pipe.get("pipeline_steps") or []
        if not isinstance(psteps, list) or not psteps:
            continue
        any_tx_rendered = True
        p_title = str(_first_nonempty(pipe.get("title"), pipe.get("dataset_id"), "Signal Pipeline"))
        p_ds = str(_first_nonempty(pipe.get("dataset_id"), ""))
        story.append(
            Paragraph(
                _pc.esc(f"{'Sinyal Ön İşleme' if is_tr else 'Signal Processing'}: {p_title}" + (f" ({p_ds})" if p_ds else "")),
                styles["h2"],
            )
        )
        cap_p = (
            f"{p_title} sıralı sinyal işleme işlemleri ve parametreleri."
            if is_tr
            else f"Ordered signal processing operations and parameters for {p_title}."
        )
        story.append(_pc.make_table_caption(counters, cap_p, styles=styles, lang=norm_lang))
        story.append(_render_pipeline_ops_table(psteps, styles=styles, lang=norm_lang))
        story.append(Spacer(1, 4))

    # 6b. Dataset Splits
    for srec in (tx_sec.get("dataset_splits") or []):
        if not isinstance(srec, dict):
            continue
        sinfo = srec.get("split_info") if isinstance(srec.get("split_info"), dict) else {}
        s_items = [(_pc.humanize_key(k), v) for k, v in sinfo.items() if v not in (None, "", [], {})]
        if s_items:
            any_tx_rendered = True
            s_title = str(_first_nonempty(srec.get("title"), srec.get("dataset_id"), "Split"))
            story.extend(
                _render_kv_param_block(
                    heading=f"{'Veri Seti Bölme' if is_tr else 'Dataset Split'}: {s_title}",
                    caption=(f"{s_title} bölme parametreleri." if is_tr else f"Split parameters for {s_title}."),
                    items=s_items,
                    counters=counters,
                    styles=styles,
                    lang=norm_lang,
                )
            )

    # 6c. Dataset Balancing
    for brec in (tx_sec.get("dataset_balancing") or []):
        if not isinstance(brec, dict):
            continue
        binfo = brec.get("balance_info") if isinstance(brec.get("balance_info"), dict) else {}
        b_items = [(_pc.humanize_key(k), v) for k, v in binfo.items() if v not in (None, "", [], {})]
        if b_items:
            any_tx_rendered = True
            b_title = str(_first_nonempty(brec.get("title"), brec.get("dataset_id"), "Balance"))
            story.extend(
                _render_kv_param_block(
                    heading=f"{'Veri Seti Dengeleme' if is_tr else 'Dataset Balancing'}: {b_title}",
                    caption=(f"{b_title} dengeleme parametreleri." if is_tr else f"Balancing parameters for {b_title}."),
                    items=b_items,
                    counters=counters,
                    styles=styles,
                    lang=norm_lang,
                )
            )

    # 6d. Dataset Shuffles
    for shrec in (tx_sec.get("dataset_shuffles") or []):
        if not isinstance(shrec, dict):
            continue
        shinfo = shrec.get("shuffle_info") if isinstance(shrec.get("shuffle_info"), dict) else {}
        sh_items = [(_pc.humanize_key(k), v) for k, v in shinfo.items() if v not in (None, "", [], {})]
        if sh_items:
            any_tx_rendered = True
            sh_title = str(_first_nonempty(shrec.get("title"), shrec.get("dataset_id"), "Shuffle"))
            story.extend(
                _render_kv_param_block(
                    heading=f"{'Veri Seti Karıştırma' if is_tr else 'Dataset Shuffle'}: {sh_title}",
                    caption=(f"{sh_title} karıştırma parametreleri." if is_tr else f"Shuffle parameters for {sh_title}."),
                    items=sh_items,
                    counters=counters,
                    styles=styles,
                    lang=norm_lang,
                )
            )

    # 6e. Feature Extraction Layer References (no neural architecture dump)
    for frec in (tx_sec.get("feature_extractions") or []):
        if not isinstance(frec, dict):
            continue
        f_items = [
            ("Feature ID", frec.get("feature_id")),
            ("Artifact ID", frec.get("artifact_id")),
            ("Kaynak Katman" if is_tr else "Source Layer ID", frec.get("layer_id")),
            ("Model ID", frec.get("model_id")),
            ("Dataset ID", frec.get("dataset_id")),
            ("Boyut" if is_tr else "Shape", frec.get("shape")),
            ("Eşlik Eden Deney ID" if is_tr else "Linked Experiment ID", frec.get("linked_experiment_id") or linked_experiment_id),
        ]
        f_title = str(_first_nonempty(frec.get("title"), frec.get("feature_id"), "Feature Extraction"))
        block = _render_kv_param_block(
            heading=f"{'Özellik Çıkarımı' if is_tr else 'Feature Extraction'}: {f_title}",
            caption=(
                f"{f_title} öznitelik çıkarımı katman referansı."
                if is_tr
                else f"Feature extraction layer reference for {f_title}."
            ),
            items=f_items,
            counters=counters,
            styles=styles,
            lang=norm_lang,
        )
        if block:
            any_tx_rendered = True
            story.extend(block)

    # 6f. Clustering Algorithm & Hyperparameters
    for crec in (tx_sec.get("clustering_operations") or []):
        if not isinstance(crec, dict):
            continue
        c_items: List[Tuple[str, Any]] = []
        if crec.get("algorithm") is not None:
            c_items.append(("Algoritma" if is_tr else "Algorithm", str(crec.get("algorithm")).upper()))
        hp = crec.get("hyperparameters") if isinstance(crec.get("hyperparameters"), dict) else {}
        for k, v in hp.items():
            if k == "algorithm" or v in (None, "", [], {}):
                continue
            c_items.append((_pc.humanize_key(k), v))
        c_title = str(_first_nonempty(crec.get("title"), crec.get("clustering_id"), "Clustering"))
        c_stage = _pc.stage_label(str(crec.get("node_kind") or "clustering"), norm_lang)
        block = _render_kv_param_block(
            heading=f"{c_stage}: {c_title}",
            caption=(
                f"{c_title} algoritması ve hiperparametreleri."
                if is_tr
                else f"Algorithm and hyperparameters for {c_title}."
            ),
            items=c_items,
            counters=counters,
            styles=styles,
            lang=norm_lang,
        )
        if block:
            any_tx_rendered = True
            story.extend(block)

    # 6g. Workflow Operations
    for wrec in (tx_sec.get("workflow_operations") or []):
        if not isinstance(wrec, dict):
            continue
        wparams = wrec.get("parameters") if isinstance(wrec.get("parameters"), dict) else {}
        w_items = [(_pc.humanize_key(k), v) for k, v in wparams.items() if v not in (None, "", [], {})]
        if w_items:
            any_tx_rendered = True
            w_title = str(_first_nonempty(wrec.get("title"), wrec.get("dataset_id"), "Workflow"))
            story.extend(
                _render_kv_param_block(
                    heading=f"{'İş Akışı Veri Seti' if is_tr else 'Workflow Dataset'}: {w_title}",
                    caption=(f"{w_title} iş akışı parametreleri." if is_tr else f"Workflow parameters for {w_title}."),
                    items=w_items,
                    counters=counters,
                    styles=styles,
                    lang=norm_lang,
                )
            )

    if not any_tx_rendered:
        story.append(
            _pc.make_na_callout(
                styles,
                lang=norm_lang,
                reason=(
                    "Bu köken zincirinde parametreli veri dönüşümü bulunmamaktadır."
                    if is_tr
                    else "No parameterized data transformations are recorded in this lineage."
                ),
            )
        )
    story.append(Spacer(1, 6))

    # ------------------------------------------------------------------
    # Section 7: Provenance Lineage Graph (DAG) — Figure 1
    # ------------------------------------------------------------------
    story.extend(_pc.make_section_header(titles["provenance_lineage_graph"], styles))
    dag_subgraph = (
        dag_sec.get("subgraph")
        if isinstance(dag_sec.get("subgraph"), dict) and (dag_sec["subgraph"].get("nodes") or [])
        else (lineage.get("subgraph") if isinstance(lineage.get("subgraph"), dict) else {})
    )
    n_nodes = int(_first_nonempty(dag_sec.get("node_count"), len(dag_subgraph.get("nodes") or [])))
    n_edges = int(_first_nonempty(dag_sec.get("edge_count"), len(dag_subgraph.get("edges") or [])))
    n_stages = len(dag_sec.get("stages") or [])
    if n_nodes > 0:
        meta_dag = (
            f"Düğüm sayısı: {n_nodes:,} · Kenar sayısı: {n_edges:,}"
            + (f" · Aşama sayısı: {n_stages:,}" if n_stages else "")
            if is_tr
            else f"Nodes: {n_nodes:,} · Edges: {n_edges:,}"
            + (f" · Stages: {n_stages:,}" if n_stages else "")
        )
        story.append(Paragraph(_pc.esc(meta_dag), styles["muted"]))
        story.append(Spacer(1, 2))

    target_nid = str(_first_nonempty(target_node.get("id"), f"{entity_type}:{entity_id}"))
    dag_drawing = _charts.build_lineage_dag_drawing(
        dag_subgraph,
        max_width=_pc.CONTENT_WIDTH,
        lang=norm_lang,
        target_node_id=target_nid,
    )
    if dag_drawing is not None:
        fig_cap = (
            f"'{entity_label}' varlığına ulaşan kanonik hesaplama köken grafiği ({n_nodes} düğüm, {n_edges} kenar)."
            if is_tr
            else f"Canonical computational provenance DAG leading to '{entity_label}' ({n_nodes} nodes, {n_edges} edges)."
        )
        story.append(_pc.make_figure_block(counters, fig_cap, dag_drawing, styles=styles, lang=norm_lang))
    else:
        story.append(_pc.make_na_callout(styles, lang=norm_lang))
    story.append(Spacer(1, 6))

    # ------------------------------------------------------------------
    # Section 8: Artifact Registry
    # ------------------------------------------------------------------
    story.extend(_pc.make_section_header(titles["artifact_registry"], styles))
    if reg_artifacts:
        reg_meta_bits = [
            f"{'Toplam artefakt' if is_tr else 'Total artifacts'}: {total_artifacts:,}",
            f"{'Dosya destekli' if is_tr else 'File-backed'}: {total_fb:,}",
            f"{'Doğrulanmış' if is_tr else 'Verified'}: {verified_fb:,}",
        ]
        if reg_summary.get("total_size_bytes") is not None:
            reg_meta_bits.append(
                f"{'Toplam boyut' if is_tr else 'Total size'}: {_pc.format_size_bytes(reg_summary['total_size_bytes'])}"
            )
        story.append(Paragraph(_pc.esc(" · ".join(reg_meta_bits)), styles["muted"]))
        story.append(Spacer(1, 2))

        cap_reg = (
            "Kayıtlı veri, model, öznitelik ve kümeleme artefakt envanteri."
            if is_tr
            else "Registered provenance artifact inventory."
        )
        story.append(_pc.make_table_caption(counters, cap_reg, styles=styles, lang=norm_lang))
        reg_hdr = (
            ["Artefakt ID", "Ad", "Tür", "Üst Artefakt", "Boyut / Dtype", "Dosya Boyutu", "Durum"]
            if is_tr
            else ["Artifact ID", "Name", "Type", "Parent Artifact", "Shape / Dtype", "Size", "Status"]
        )
        reg_table_rows: List[List[str]] = []
        for art in reg_artifacts:
            art_id = str(_first_nonempty(art.get("artifact_id"), "—"))
            art_name = str(_first_nonempty(art.get("artifact_name"), art.get("name"), art.get("label"), art.get("entity_id"), "—"))
            art_type = str(_first_nonempty(art.get("artifact_type"), art.get("type"), art.get("entity_type"), "artifact"))
            parent_art = str(_first_nonempty(art.get("parent_artifact_id"), "—"))
            sz = _first_nonempty(art.get("file_size_bytes"), art.get("size_bytes"))
            reg_table_rows.append([
                art_id,
                art_name,
                art_type,
                parent_art,
                _format_artifact_shape_dtype(art),
                _pc.format_size_bytes(sz),
                _resolve_artifact_status(art),
            ])
        story.append(
            _pc.make_booktabs_table(
                reg_hdr,
                reg_table_rows,
                [66.0, 94.0, 60.0, 66.0, 98.0, 50.0, _pc.CONTENT_WIDTH - 434.0],
                styles=styles,
                right_align_cols=[5],
                mono_cols=[0, 3, 4],
            )
        )
    else:
        story.append(_pc.make_na_callout(styles, lang=norm_lang))
    story.append(Spacer(1, 6))

    # ------------------------------------------------------------------
    # Section 9: Data Integrity & Checksums
    # ------------------------------------------------------------------
    story.extend(_pc.make_section_header(titles["data_integrity_and_checksums"], styles))
    missing_cnt = int(_first_nonempty(int_summary.get("missing_count"), 0))
    mismatch_cnt = int(_first_nonempty(int_summary.get("mismatch_count"), 0))
    int_meta = (
        f"Denetlenen: {total_fb:,} · Doğrulanan: {verified_fb:,} · Eksik: {missing_cnt:,} · "
        f"Uyuşmayan: {mismatch_cnt:,} · Bulgular: {disc_cnt:,}"
        if is_tr
        else f"Audited: {total_fb:,} · Verified: {verified_fb:,} · Missing: {missing_cnt:,} · "
        f"Mismatch: {mismatch_cnt:,} · Discrepancies: {disc_cnt:,}"
    )
    story.append(Paragraph(_pc.esc(int_meta), styles["muted"]))
    story.append(Spacer(1, 2))

    if audit_entries:
        cap_int = (
            "Dosya destekli artefaktların tam SHA-256 doğrulama denetim tablosu."
            if is_tr
            else "Cryptographic integrity audit table with full SHA-256 digests for file-backed artifacts."
        )
        story.append(_pc.make_table_caption(counters, cap_int, styles=styles, lang=norm_lang))
        int_hdr = (
            ["Artefakt ID", "Ad", "Tür", "Durum", "Boyut", "Tam SHA-256"]
            if is_tr
            else ["Artifact ID", "Name", "Type", "Status", "Size", "Full SHA-256"]
        )
        int_table_rows: List[List[str]] = []
        for entry in audit_entries:
            sha_val = _first_nonempty(entry.get("sha256"), entry.get("sha256_checksum"))
            int_table_rows.append([
                str(_first_nonempty(entry.get("artifact_id"), "—")),
                str(_first_nonempty(entry.get("artifact_name"), entry.get("name"), "—")),
                str(_first_nonempty(entry.get("artifact_type"), entry.get("type"), "—")),
                _resolve_artifact_status(entry),
                _pc.format_size_bytes(_first_nonempty(entry.get("file_size_bytes"), entry.get("size_bytes"))),
                str(sha_val) if sha_val is not None else "N/A",
            ])
        story.append(
            _pc.make_booktabs_table(
                int_hdr,
                int_table_rows,
                [64.0, 86.0, 56.0, 48.0, 44.0, _pc.CONTENT_WIDTH - 298.0],
                styles=styles,
                right_align_cols=[4],
                mono_cols=[0, 5],
            )
        )
        story.append(Spacer(1, 5))
    else:
        story.append(
            _pc.make_na_callout(
                styles,
                lang=norm_lang,
                reason=(
                    "Doğrulama özeti denetimi için dosya destekli artefakt bulunmamaktadır."
                    if is_tr
                    else "No file-backed artifacts were present for SHA-256 integrity auditing."
                ),
            )
        )
        story.append(Spacer(1, 4))

    if discrepancies:
        callout_items: List[Dict[str, Any]] = []
        for d in discrepancies:
            if isinstance(d, dict):
                status_s = str(_first_nonempty(d.get("integrity_status"), d.get("status"), d.get("code"), "warning"))
                sev = "error" if status_s.lower() in ("missing", "missing_on_disk", "artifact_missing_on_disk", "mismatch", "checksum_mismatch", "corrupted", "error") else "warning"
                art_tag = str(_first_nonempty(d.get("artifact_name"), d.get("artifact_id"), "Artifact"))
                aid = d.get("artifact_id")
                title_txt = f"{art_tag} ({aid})" if (aid and str(aid) != art_tag) else art_tag
                callout_items.append({
                    "severity": sev,
                    "title": title_txt,
                    "message": str(_first_nonempty(d.get("detail"), d.get("message_tr" if is_tr else "message_en"), d.get("message_en"), status_s)),
                })
            else:
                callout_items.append({"severity": "warning", "message": str(d)})
        story.append(_pc.make_discrepancy_callout(callout_items, styles=styles, lang=norm_lang))
        story.append(Spacer(1, 4))
    story.append(Spacer(1, 4))

    # ------------------------------------------------------------------
    # Section 10: Reproducibility Statement
    # ------------------------------------------------------------------
    repro_stmt = _strip_md_backticks(
        _first_nonempty(
            repro_sec.get("statement"),
            (
                f"Bu veri kökeni raporu ({report_id}, şema v{schema_version}) SignalML köken grafiğinden (DAG) "
                f"deterministik olarak oluşturulmuştur. Dosya destekli artefaktların SHA-256 doğrulama kapsamı "
                f"{verified_kpi_str} olup model mimarisi, eğitim konfigürasyonu ve değerlendirme metrikleri için "
                f"eşlik eden Makine Öğrenmesi Deney Kaydı ({linked_experiment_id}) incelenmelidir."
                if is_tr
                else f"This data provenance report ({report_id}, schema v{schema_version}) was deterministically compiled "
                f"from the SignalML provenance DAG. SHA-256 verification covers {verified_kpi_str} file-backed artifact(s). "
                f"Model architecture, training configuration, and evaluation metrics reside in the companion ML Experiment "
                f"Record ({linked_experiment_id})."
            ),
        )
    )
    repro_hdr = _pc.make_section_header(titles["reproducibility_statement"], styles)
    story.append(KeepTogether(repro_hdr + [Paragraph(_pc.esc(repro_stmt), styles["body"])]))

    seeds = [s for s in (repro_sec.get("detected_seeds") or []) if isinstance(s, dict)]
    if seeds:
        story.append(Spacer(1, 4))
        cap_sd = (
            "Dönüşüm adımlarında tespit edilen deterministik rastgele tohumlar."
            if is_tr
            else "Deterministic random seeds detected across data transformation steps."
        )
        story.append(_pc.make_table_caption(counters, cap_sd, styles=styles, lang=norm_lang))
        sd_hdr = (
            ["Adım", "Varlık ID", "Aşama", "Parametre", "Tohum"]
            if is_tr
            else ["Step", "Entity ID", "Stage", "Parameter", "Seed Value"]
        )
        sd_rows = [
            [
                str(_first_nonempty(sd.get("step_number"), "—")),
                str(_first_nonempty(sd.get("entity_id"), "—")),
                _pc.stage_label(str(sd.get("node_kind") or ""), norm_lang),
                str(_first_nonempty(sd.get("param_name"), "seed")),
                _pc.format_value(sd.get("value"), 24),
            ]
            for sd in seeds
        ]
        story.append(
            _pc.make_booktabs_table(
                sd_hdr,
                sd_rows,
                [32.0, 148.0, 102.0, 128.0, _pc.CONTENT_WIDTH - 410.0],
                styles=styles,
                right_align_cols=[0, 4],
                mono_cols=[1, 3],
            )
        )

    cov = repro_sec.get("checksum_coverage") if isinstance(repro_sec.get("checksum_coverage"), dict) else {}
    cov_lbl = str(_first_nonempty(cov.get("label"), verified_kpi_str))
    ref_items = [
        ("Rapor ID" if is_tr else "Report ID", report_id),
        ("Eşlik Eden Deney Kaydı" if is_tr else "Companion ML Experiment Record", linked_experiment_id),
        ("Doğrulama Özeti Kapsamı" if is_tr else "SHA-256 Coverage", cov_lbl),
        ("Bütünlük Uyuşmazlıkları" if is_tr else "Discrepancies Recorded", disc_cnt),
    ]
    story.append(Spacer(1, 4))
    cap_rc = (
        "Tekrarlanabilirlik çapraz referans özeti."
        if is_tr
        else "Reproducibility cross-reference summary."
    )
    story.append(_pc.make_table_caption(counters, cap_rc, styles=styles, lang=norm_lang))
    story.append(_pc.make_kv_table(ref_items, styles=styles, lang=norm_lang))

    canvas_cls = _pc.make_canvas_class(
        doc_title=doc_title,
        entity_name=entity_label,
        timestamp_utc=gen_utc_display,
        lang=norm_lang,
        report_id=report_id,
        report_version=schema_version,
    )
    doc.build(story, canvasmaker=canvas_cls)
    return buf.getvalue()
