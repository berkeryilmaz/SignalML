"""
API Router for Research Flow DAG, Entity Provenance/Lineage Reports, and Raw Signal Export.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.core.responses import SafeJSONResponse, sanitize_for_json
from app.services.experiment_record_service import ExperimentRecordService
from app.services.lineage_service import LineageService, _normalize_lang
from app.services.pdf_report_service import render_experiment_record_pdf, render_methods_pdf
from app.services.reporting.artifact_registry import ArtifactRegistryService


router = APIRouter(
    prefix="/api/lineage",
    tags=["Lineage & Research Flow"],
    default_response_class=SafeJSONResponse,
)


class RawSignalExportRequest(BaseModel):
    output_format: str = Field(default="csv")
    signal_source: str = Field(default="raw")
    target_dataset_id: Optional[str] = Field(default=None)
    cluster_labels: Optional[List[int]] = Field(default=None)
    filters: Optional[Dict[str, List[Any]]] = Field(default=None)
    exclude_filters: Optional[Dict[str, List[Any]]] = Field(default=None)
    extra_columns: Optional[List[str]] = Field(default=None)
    include_probabilities: bool = Field(default=False)
    include_ground_truth: bool = Field(default=True)
    include_unmatched: bool = Field(default=False)


def _to_http_exception(exc: Exception) -> HTTPException:
    msg = str(exc)
    lower = msg.lower()
    if "not found" in lower:
        return HTTPException(status_code=404, detail=msg)
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=msg)
    return HTTPException(status_code=500, detail=msg)


@router.get("/project/{project_id}", response_model=Dict[str, Any], response_class=SafeJSONResponse)
def get_project_research_flow(project_id: str):
    """Returns the full project-wide Research Flow DAG (nodes, edges, summary, focus targets)."""
    try:
        return LineageService.get_project_research_flow(project_id)
    except Exception as exc:
        raise _to_http_exception(exc) from exc


@router.get("/entity/{entity_type}/{entity_id}", response_model=Dict[str, Any], response_class=SafeJSONResponse)
def get_entity_lineage(
    entity_type: str,
    entity_id: str,
    lang: str = Query(default="en"),
):
    """Returns upstream provenance subgraph, chronological steps, ancestor datasets, and Methods report."""
    try:
        return LineageService.get_entity_lineage(entity_type, entity_id, lang=_normalize_lang(lang))
    except Exception as exc:
        raise _to_http_exception(exc) from exc


@router.get("/entity/{entity_type}/{entity_id}/artifacts", response_model=Dict[str, Any], response_class=SafeJSONResponse)
def get_entity_artifact_registry(entity_type: str, entity_id: str):
    """Returns the canonical, integrity-verified Artifact Registry for an entity's lineage subgraph."""
    try:
        lineage = LineageService.get_entity_lineage(entity_type, entity_id)
        if lineage.get("artifact_registry") is not None:
            return lineage["artifact_registry"]
        return ArtifactRegistryService.build_registry(lineage)
    except Exception as exc:
        raise _to_http_exception(exc) from exc


@router.get("/entity/{entity_type}/{entity_id}/report")
def get_entity_lineage_report(
    entity_type: str,
    entity_id: str,
    format: str = Query(default="markdown"),
    lang: str = Query(default="en"),
):
    """Downloads the 10-section Computational Methods & Provenance Report as Markdown, PDF, or JSON."""
    fmt = str(format or "markdown").strip().lower()
    norm_lang = _normalize_lang(lang)
    if fmt not in ("markdown", "md", "json", "pdf"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported report format '{format}'. Expected 'markdown', 'pdf', or 'json'.",
        )
    try:
        lineage = LineageService.get_entity_lineage(entity_type, entity_id, lang=norm_lang)
    except Exception as exc:
        raise _to_http_exception(exc) from exc

    if fmt == "json":
        payload = json.dumps(sanitize_for_json(lineage["methods_json"]), indent=2).encode("utf-8")
        return Response(
            content=payload,
            media_type="application/json; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="provenance_{entity_type}_{entity_id[:8]}_{norm_lang}.json"'
            },
        )

    if fmt == "pdf":
        try:
            pdf_bytes = render_methods_pdf(lineage, lang=norm_lang)
        except Exception as exc:
            raise _to_http_exception(exc) from exc
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="methods_provenance_{entity_type}_{entity_id[:8]}_{norm_lang}.pdf"'
            },
        )

    md_bytes = str(lineage.get("methods_markdown") or "").encode("utf-8")
    return Response(
        content=md_bytes,
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="methods_provenance_{entity_type}_{entity_id[:8]}_{norm_lang}.md"'
        },
    )


@router.get("/entity/{entity_type}/{entity_id}/experiment-record", response_model=Dict[str, Any], response_class=SafeJSONResponse)
def get_entity_experiment_record(
    entity_type: str,
    entity_id: str,
    lang: str = Query(default="en"),
    include_model_artifact: bool = Query(default=True),
    include_dim_reduction: bool = Query(default=True),
):
    """Returns the detailed 14-section task-aware ML Experiment Record (JSON + Markdown)."""
    try:
        return ExperimentRecordService.build_experiment_record(
            entity_type=entity_type,
            entity_id=entity_id,
            lang=_normalize_lang(lang),
            include_model_artifact=include_model_artifact,
            include_dim_reduction=include_dim_reduction,
        )
    except Exception as exc:
        raise _to_http_exception(exc) from exc


@router.get("/entity/{entity_type}/{entity_id}/experiment-record/report")
def get_entity_experiment_record_report(
    entity_type: str,
    entity_id: str,
    format: str = Query(default="pdf"),
    lang: str = Query(default="en"),
    include_model_artifact: bool = Query(default=True),
    include_dim_reduction: bool = Query(default=True),
    waveform_layout: str = Query(default="overlay"),
    waveform_grid_cols: int = Query(default=2, ge=1, le=12),
    waveform_shared_y: bool = Query(default=True),
    waveform_stats: str = Query(default="mean"),
    waveform_show_std: bool = Query(default=False),
):
    """Downloads the 14-section task-aware ML Experiment Record as PDF, Markdown, or JSON."""
    fmt = str(format or "pdf").strip().lower()
    norm_lang = _normalize_lang(lang)
    if fmt not in ("pdf", "markdown", "md", "json"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported report format '{format}'. Expected 'pdf', 'markdown', or 'json'.",
        )
    norm_wf_layout = str(waveform_layout or "overlay").strip().lower()
    if norm_wf_layout not in ("overlay", "grid"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported waveform_layout '{waveform_layout}'. Expected 'overlay' or 'grid'.",
        )
    raw_stat_tokens = [tok.strip().lower() for tok in str(waveform_stats or "").split(",") if tok.strip()]
    if not raw_stat_tokens or any(tok not in ("mean", "median", "mode") for tok in raw_stat_tokens):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported waveform_stats '{waveform_stats}'. Expected comma-separated subset of 'mean', 'median', 'mode'.",
        )
    parsed_wf_stats = [k for k in ("mean", "median", "mode") if k in set(raw_stat_tokens)]
    try:
        record = ExperimentRecordService.build_experiment_record(
            entity_type=entity_type,
            entity_id=entity_id,
            lang=norm_lang,
            include_model_artifact=include_model_artifact,
            include_dim_reduction=include_dim_reduction,
        )
    except Exception as exc:
        raise _to_http_exception(exc) from exc

    if fmt == "json":
        payload_obj = {k: v for k, v in record.items() if k != "markdown"}
        payload = json.dumps(sanitize_for_json(payload_obj), indent=2, ensure_ascii=False).encode("utf-8")
        return Response(
            content=payload,
            media_type="application/json; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="ml_experiment_record_{entity_type}_{entity_id[:8]}_{norm_lang}.json"'
            },
        )

    if fmt in ("markdown", "md"):
        md_bytes = str(record.get("markdown") or "").encode("utf-8")
        return Response(
            content=md_bytes,
            media_type="text/markdown; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="ml_experiment_record_{entity_type}_{entity_id[:8]}_{norm_lang}.md"'
            },
        )

    try:
        lineage = LineageService.get_entity_lineage(entity_type, entity_id, lang=norm_lang)
        pdf_bytes = render_experiment_record_pdf(
            record,
            lineage,
            lang=norm_lang,
            include_model_artifact=include_model_artifact,
            include_dim_reduction=include_dim_reduction,
            waveform_layout=norm_wf_layout,
            waveform_grid_cols=waveform_grid_cols,
            waveform_shared_y=waveform_shared_y,
            waveform_stats=parsed_wf_stats,
            waveform_show_std=bool(waveform_show_std),
        )
    except Exception as exc:
        raise _to_http_exception(exc) from exc
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="ml_experiment_record_{entity_type}_{entity_id[:8]}_{norm_lang}.pdf"'
        },
    )


@router.get("/clustering/{clustering_id}/stages", response_model=Dict[str, Any], response_class=SafeJSONResponse)
def get_clustering_signal_stages(clustering_id: str):
    """Returns available ancestor signal stages and alignment preview stats for root raw signals."""
    try:
        aligned = LineageService.align_clustering_to_dataset(
            clustering_id=clustering_id,
            signal_source="raw",
        )
        return sanitize_for_json({
            "clustering_id": clustering_id,
            "project_id": aligned["project_id"],
            "active_dataset_id": aligned["active_dataset_id"],
            "root_raw_dataset": aligned["target_dataset"],
            "available_stages": aligned["available_stages"],
            "alignment_method": aligned["alignment_method"],
            "alignment_stats": aligned["alignment_stats"],
            "signal_length": len(aligned["signal_columns"]),
            "signal_columns_preview": aligned["signal_columns"][:20],
        })
    except Exception as exc:
        raise _to_http_exception(exc) from exc


@router.post("/clustering/{clustering_id}/export_raw_signals")
def export_clustering_raw_signals(clustering_id: str, payload: RawSignalExportRequest):
    """
    Exports raw (or selected ancestor) signals aligned 1:1 with clustering labels,
    confidence/uncertainty, optional probabilities, ground truth, and extra columns
    as a downloadable CSV or compressed NPZ file.
    """
    try:
        payload_bytes, media_type, filename, summary = LineageService.export_clustering_raw_signals(
            clustering_id=clustering_id,
            output_format=payload.output_format,
            signal_source=payload.signal_source,
            target_dataset_id=payload.target_dataset_id,
            cluster_labels=payload.cluster_labels,
            filters=payload.filters,
            exclude_filters=payload.exclude_filters,
            extra_columns=payload.extra_columns,
            include_probabilities=payload.include_probabilities,
            include_ground_truth=payload.include_ground_truth,
            include_unmatched=payload.include_unmatched,
        )
        stats = summary.get("alignment_stats") or {}
        t_ds = summary.get("target_dataset") or {}
        return Response(
            content=payload_bytes,
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-SignalML-Matched-Count": str(stats.get("matched_count", 0)),
                "X-SignalML-Total-Count": str(stats.get("total_samples", 0)),
                "X-SignalML-Target-Dataset": str(t_ds.get("dataset_id", "")),
                "X-SignalML-Alignment-Method": str(summary.get("alignment_method", "")),
            },
        )
    except Exception as exc:
        raise _to_http_exception(exc) from exc
