"""
14-Section Task-Aware ML Experiment Record PDF Template (Schema v2.0).

Renders a publication-grade A4 PDF document using ONLY the unified
`pdf_components` design system and `pdf_charts` vector figures:
  1. Experiment Identification
  2. Executive Summary
  3. Dataset Reference
  4. Preprocessing Configuration
  5. Model Architecture
  6. Training Configuration
  7. Training History (+ vector loss curve)
  8. Feature Extraction
  9. Dimensionality Reduction (optional; excludable via `include_dim_reduction=False`)
  10. Analysis Results (task-aware: Clustering w/ bar & waveform charts OR Task Analysis)
  11. Evaluation (4-column table incl. Data Scope)
  12. Execution Environment (system KV + compact 4-column software libraries table)
  13. Artifacts & Reproducibility (optional; excludable via `include_model_artifact=False`)
  14. Limitations & Notes (honest audit callout)

Also seamlessly renders legacy 11-section v1.0 experiment records using the
same shared academic booktabs renderers and vector charts.
"""

from __future__ import annotations

import json
import math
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

    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


# ---------------------------------------------------------------------------
# Section Definitions (v2.0 14-Section & Legacy v1.0 11-Section)
# ---------------------------------------------------------------------------

_EXPERIMENT_SECTIONS_V2: List[Tuple[str, str, str]] = [
    ("experiment_identification", "1. Experiment Identification", "1. Deney Kimliği (Experiment Identification)"),
    ("executive_summary", "2. Executive Summary", "2. Yönetici Özeti (Executive Summary)"),
    ("dataset_reference", "3. Dataset Reference", "3. Veri Seti Referansı (Dataset Reference)"),
    ("preprocessing_configuration", "4. Preprocessing Configuration", "4. Ön İşleme Yapılandırması (Preprocessing Configuration)"),
    ("model_architecture", "5. Model Architecture", "5. Model Mimarisi (Model Architecture)"),
    ("training_configuration", "6. Training Configuration", "6. Eğitim Yapılandırması (Training Configuration)"),
    ("training_history", "7. Training History", "7. Eğitim Geçmişi (Training History)"),
    ("feature_extraction", "8. Feature Extraction", "8. Özellik Çıkarımı (Feature Extraction)"),
    ("dimensionality_reduction", "9. Dimensionality Reduction", "9. Boyut İndirgeme (Dimensionality Reduction)"),
    ("analysis_results", "10. Clustering / Prediction / Analysis", "10. Kümeleme / Tahmin / Analiz (Clustering / Prediction / Analysis)"),
    ("evaluation", "11. Evaluation", "11. Değerlendirme (Evaluation)"),
    ("execution_environment", "12. Execution Environment", "12. Çalışma Ortamı (Execution Environment)"),
    ("artifacts_and_reproducibility", "13. Artifacts & Reproducibility", "13. Artefaktlar ve Tekrarlanabilirlik (Artifacts & Reproducibility)"),
    ("limitations_and_notes", "14. Limitations & Notes", "14. Sınırlılıklar ve Notlar (Limitations & Notes)"),
]

_EXPERIMENT_SECTIONS_V1: List[Tuple[str, str, str]] = [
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

_V2_MARKER_KEYS = frozenset({
    "experiment_identification",
    "executive_summary",
    "dataset_reference",
    "analysis_results",
    "artifacts_and_reproducibility",
    "limitations_and_notes",
})


# ---------------------------------------------------------------------------
# Generic Formatting Helpers
# ---------------------------------------------------------------------------

def _first_nonempty(*values: Any) -> Any:
    for v in values:
        if v is not None and (not isinstance(v, str) or v.strip() != ""):
            return v
    return None


def _strip_md_backticks(text: Any) -> str:
    return re.sub(r"`([^`]+)`", r"\1", str(text or "")).strip()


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


def _format_missing_compact(mv: Any) -> str:
    if not isinstance(mv, dict):
        return "—"
    nan_c = mv.get("nan_count")
    inf_c = mv.get("inf_count")
    ratio = mv.get("missing_ratio")
    if nan_c is None and inf_c is None and ratio is None:
        return "—"
    nan_s = _pc.format_value(nan_c, 10) if nan_c is not None else "—"
    inf_s = _pc.format_value(inf_c, 10) if inf_c is not None else "—"
    if ratio is not None:
        rf = _pc.to_finite_float(ratio)
        r_s = "0%" if (rf is not None and rf == 0.0) else (f"{rf * 100.0:.3f}%" if rf is not None else str(ratio))
        return f"NaN={nan_s}, Inf={inf_s} ({r_s})"
    return f"NaN={nan_s}, Inf={inf_s}"


def _format_mean_sd(mean_v: Any, sd_v: Any) -> str:
    mv = _pc.to_finite_float(mean_v)
    sv = _pc.to_finite_float(sd_v)
    if mv is None:
        return "—"
    m_s = _pc.fmt_profile_stat(mv)
    if sv is None:
        return m_s
    return f"{m_s} ± {_pc.fmt_profile_stat(sv)}"


def _is_v2_record(record: Dict[str, Any]) -> bool:
    sections = record.get("sections") if isinstance(record.get("sections"), dict) else {}
    if any(k in sections for k in _V2_MARKER_KEYS):
        return True
    ver = str(record.get("schema_version") or "").strip().lstrip("vV")
    if ver:
        try:
            return float(ver.split(".", 1)[0]) >= 2.0
        except Exception:
            pass
    return False


def _is_section_empty(sec: Any) -> Tuple[bool, Optional[str]]:
    if sec is None:
        return True, None
    if isinstance(sec, dict):
        if sec.get("applicable") is False:
            reason = _first_nonempty(sec.get("reason"), sec.get("note"), sec.get("message"))
            return True, str(reason) if reason else None
        meaningful = {
            k: v
            for k, v in sec.items()
            if k not in ("applicable", "section", "title") and v not in (None, "", [], {})
        }
        return (len(meaningful) == 0), None
    if isinstance(sec, list):
        return (len(sec) == 0), None
    return False, None


# ---------------------------------------------------------------------------
# Reusable Specialized Booktabs Tables
# ---------------------------------------------------------------------------

def _render_pipeline_steps_table(
    pipeline_steps: Sequence[Dict[str, Any]],
    styles: Dict[str, Any],
    lang: str,
) -> Any:
    is_tr = _pc.normalize_lang(lang) == "tr"
    headers = ["#", "İşlem (Operation)", "Parametreler"] if is_tr else ["#", "Operation", "Parameters"]
    rows: List[List[str]] = []
    for idx, step in enumerate(pipeline_steps, 1):
        if not isinstance(step, dict):
            rows.append([str(idx), str(step), "—"])
            continue
        op_name = str(
            _first_nonempty(step.get("operation"), step.get("op"), step.get("type"), step.get("name"), f"op_{idx}")
        )
        raw_params = (
            step.get("params")
            if isinstance(step.get("params"), dict)
            else {
                k: v
                for k, v in step.items()
                if k not in ("operation", "op", "type", "name", "id", "enabled", "order", "step_index")
            }
        )
        p_str = _pc.format_value(raw_params, max_len=240) if raw_params else "—"
        rows.append([str(_first_nonempty(step.get("order"), step.get("step_index"), idx)), op_name, p_str])

    return _pc.make_booktabs_table(
        headers,
        rows,
        [24.0, 128.0, _pc.CONTENT_WIDTH - 152.0],
        styles=styles,
        right_align_cols=[0],
        mono_cols=[1],
    )


def _render_architecture_layers_table(
    layers: Sequence[Dict[str, Any]],
    styles: Dict[str, Any],
    lang: str,
) -> Any:
    is_tr = _pc.normalize_lang(lang) == "tr"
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
        cfg_str = (
            ", ".join(f"{k}={_pc.format_value(v, 30)}" for k, v in list(cfg.items())[:5])
            if isinstance(cfg, dict) and cfg
            else "—"
        )
        trainable = layer.get("trainable", True)
        tr_txt = ("Evet" if trainable else "Hayır") if is_tr else ("Yes" if trainable else "No")
        params_val = int(layer.get("params") or 0)
        rows.append([
            str(layer.get("index", idx)),
            str(layer.get("name") or f"layer_{idx}"),
            str(layer.get("layer_type") or layer.get("type") or "Layer"),
            _pc.format_tensor_shapes(layer.get("input_shape")),
            _pc.format_tensor_shapes(layer.get("output_shape")),
            str(layer.get("activation") or "—"),
            f"{params_val:,}",
            tr_txt,
            cfg_str,
        ])

    return _pc.make_booktabs_table(
        headers,
        rows,
        [18.0, 66.0, 52.0, 58.0, 58.0, 44.0, 46.0, 40.0, _pc.CONTENT_WIDTH - 382.0],
        styles=styles,
        right_align_cols=[0, 6],
        mono_cols=[3, 4],
    )


def _select_epoch_rows(
    epochs_table: Sequence[Dict[str, Any]],
    best_epoch: Optional[int],
    lang: str,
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
    is_tr = _pc.normalize_lang(lang) == "tr"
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
    styles: Dict[str, Any],
    lang: str,
) -> Optional[Any]:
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
    headers = [_pc.humanize_key(c) for c in cols]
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
                    row_vals.append(_pc.format_value(v, max_len=24))
            rows.append(row_vals)

    n_cols = len(cols)
    ep_w = 52.0
    other_w = (_pc.CONTENT_WIDTH - ep_w) / max(1, n_cols - 1)
    return _pc.make_booktabs_table(
        headers,
        rows,
        [ep_w] + [other_w] * (n_cols - 1),
        styles=styles,
        right_align_cols=list(range(n_cols)),
    )


def _render_model_artifacts_table(
    artifacts: Sequence[Dict[str, Any]],
    styles: Dict[str, Any],
    lang: str,
) -> Any:
    is_tr = _pc.normalize_lang(lang) == "tr"
    hdr = (
        ["Model / Sürüm", "Ağırlık Dosyası", "Boyut", "Ağırlık SHA-256", "Mimari SHA-256"]
        if is_tr
        else ["Model / Version", "Weights File", "Size", "Weights SHA-256", "Architecture SHA-256"]
    )
    rows: List[List[str]] = []
    for art in artifacts:
        if not isinstance(art, dict):
            continue
        rows.append([
            f"{_first_nonempty(art.get('name'), art.get('model_id'), '—')}\n({_first_nonempty(art.get('version'), '—')})",
            _pc.truncate_text(_first_nonempty(art.get("weights_path"), art.get("file_path"), "—"), 48),
            _pc.format_size_bytes(_first_nonempty(art.get("weights_size_bytes"), art.get("file_size_bytes"))),
            str(_first_nonempty(art.get("weights_sha256"), art.get("sha256"), "N/A")),
            str(_first_nonempty(art.get("architecture_sha256"), "N/A")),
        ])
    return _pc.make_booktabs_table(
        hdr,
        rows,
        [88.0, 92.0, 42.0, 136.0, _pc.CONTENT_WIDTH - 358.0],
        styles=styles,
        right_align_cols=[2],
        mono_cols=[1, 3, 4],
        bold_first_col=True,
    )


def _render_artifact_registry_table(
    artifacts: Sequence[Dict[str, Any]],
    styles: Dict[str, Any],
    lang: str,
) -> Any:
    is_tr = _pc.normalize_lang(lang) == "tr"
    hdr = (
        ["Artefakt ID", "Ad", "Tür", "Üst Artefakt", "Boyut", "Durum", "SHA-256"]
        if is_tr
        else ["Artifact ID", "Name", "Type", "Parent", "Size", "Status", "SHA-256"]
    )
    rows: List[List[str]] = []
    for art in artifacts:
        if not isinstance(art, dict):
            continue
        status_val = _first_nonempty(art.get("integrity_status"), art.get("status"))
        if status_val is None:
            if art.get("file_exists") is False:
                status_val = "missing"
            elif art.get("file_exists") is True and _first_nonempty(art.get("sha256"), art.get("sha256_checksum")):
                status_val = "verified"
            else:
                status_val = "—"
        rows.append([
            str(_first_nonempty(art.get("artifact_id"), "—")),
            str(_first_nonempty(art.get("artifact_name"), art.get("name"), art.get("label"), art.get("entity_id"), "—")),
            str(_first_nonempty(art.get("artifact_type"), art.get("type"), art.get("entity_type"), "artifact")),
            str(_first_nonempty(art.get("parent_artifact_id"), "—")),
            _pc.format_size_bytes(_first_nonempty(art.get("file_size_bytes"), art.get("size_bytes"))),
            str(status_val),
            str(_first_nonempty(art.get("sha256"), art.get("sha256_checksum"), "—")),
        ])
    return _pc.make_booktabs_table(
        hdr,
        rows,
        [58.0, 74.0, 52.0, 54.0, 40.0, 44.0, _pc.CONTENT_WIDTH - 322.0],
        styles=styles,
        right_align_cols=[4],
        mono_cols=[0, 3, 6],
    )


def _render_clustering_entries(
    clusts: Sequence[Dict[str, Any]],
    sec_n: int,
    styles: Dict[str, Any],
    counters: Dict[str, int],
    lang: str,
    waveform_layout: str = "overlay",
    waveform_grid_cols: int = 2,
    waveform_shared_y: bool = True,
    waveform_stats: Optional[Sequence[str]] = None,
    waveform_show_std: bool = False,
) -> List[Any]:
    is_tr = _pc.normalize_lang(lang) == "tr"
    flowables: List[Any] = []
    for idx, cl in enumerate(clusts, 1):
        cname = str(_first_nonempty(cl.get("name"), cl.get("clustering_id"), f"Clustering {idx}"))
        flowables.append(Paragraph(_pc.esc(f"{sec_n}.{idx}  {cname}"), styles["h2"]))

        inp = cl.get("input_data_ref") if isinstance(cl.get("input_data_ref"), dict) else {}
        nr = cl.get("noise_records") if isinstance(cl.get("noise_records"), dict) else {}
        noise_preview = nr.get("noise_sample_ids_preview") or []
        noise_txt = f"{int(nr.get('noise_count') or 0):,} ({float(nr.get('noise_ratio') or 0) * 100:.2f}%)"
        if noise_preview:
            noise_txt += f" — {_pc.truncate_text(', '.join(str(x) for x in noise_preview[:10]), 80)}"

        kv_items = [
            ("Algoritma" if is_tr else "Algorithm", str(_first_nonempty(cl.get("algorithm"), "—")).upper()),
            ("Çalıştırma Türü" if is_tr else "Run Kind / Depth", f"{cl.get('run_kind', 'standard')} (depth={cl.get('hierarchy_depth', 0)})"),
            ("Giriş Verisi" if is_tr else "Input Data Reference", f"{inp.get('source_type', '—')}:{inp.get('source_id', '—')} (N={int(inp.get('num_samples') or 0):,}, D={_pc.format_value(inp.get('input_dim'), 12)})"),
            ("Küme Sayısı" if is_tr else "Number of Clusters", cl.get("n_clusters")),
            ("Gürültü Kayıtları" if is_tr else "Noise Records", noise_txt),
            ("Hiperparametreler" if is_tr else "Hyperparameters", cl.get("parameters")),
        ]
        cap_c = f"Kümeleme yapılandırması ({cname})." if is_tr else f"Clustering configuration and noise summary ({cname})."
        flowables.append(_pc.make_table_caption(counters, cap_c, styles=styles, lang=lang))
        flowables.append(_pc.make_kv_table(kv_items, styles=styles, lang=lang))
        flowables.append(Spacer(1, 4))

        def _fmt_cluster_lbl(raw: Any, is_noise: bool = False, cluster_id: Any = None) -> str:
            s = str(raw or "").strip()
            noise_flag = bool(is_noise) or str(cluster_id).strip() == "-1"
            if not s or (noise_flag and s in ("-1", "Cluster -1", "Küme -1")):
                s = "Noise (-1)" if noise_flag else (f"Cluster {cluster_id}" if cluster_id is not None else "—")
            if not is_tr:
                return s
            if s.lower() in ("noise (-1)", "noise", "gürültü (-1)", "gürültü"):
                return "Gürültü (-1)"
            if s.startswith("Cluster "):
                return "Küme " + s[len("Cluster "):]
            return s

        dist = cl.get("cluster_labels") or []
        if isinstance(dist, list) and dist:
            cap_d = f"Küme atama dağılımı ({cname})." if is_tr else f"Cluster assignment distribution ({cname})."
            flowables.append(_pc.make_table_caption(counters, cap_d, styles=styles, lang=lang))
            d_hdr = ["Küme", "Örnek Sayısı", "Oran (%)"] if is_tr else ["Cluster", "Samples", "Proportion (%)"]
            d_rows = [
                [
                    _fmt_cluster_lbl(
                        item.get("label"),
                        is_noise=bool(item.get("is_noise")),
                        cluster_id=item.get("cluster_id"),
                    ),
                    f"{int(item.get('count') or 0):,}",
                    f"{float(item.get('ratio') or 0) * 100:.2f}%",
                ]
                for item in dist
                if isinstance(item, dict)
            ]
            flowables.append(
                _pc.make_booktabs_table(
                    d_hdr,
                    d_rows,
                    [_pc.CONTENT_WIDTH * 0.48, _pc.CONTENT_WIDTH * 0.26, _pc.CONTENT_WIDTH * 0.26],
                    styles=styles,
                    right_align_cols=[1, 2],
                    bold_first_col=True,
                )
            )
            flowables.append(Spacer(1, 5))

            dist_chart = _charts.build_cluster_distribution_chart(dist, max_width=_pc.CONTENT_WIDTH, lang=lang)
            if dist_chart is not None:
                fig_d_cap = (
                    f"Küme örnek dağılımı grafiği ({cname})."
                    if is_tr
                    else f"Cluster sample distribution ({cname})."
                )
                flowables.append(_pc.make_figure_block(counters, fig_d_cap, dist_chart, styles=styles, lang=lang))
                flowables.append(Spacer(1, 5))

        profiles_info = cl.get("cluster_signal_profiles")
        if isinstance(profiles_info, dict) and profiles_info.get("available"):
            profiles = [p for p in (profiles_info.get("profiles") or []) if isinstance(p, dict)]
            if profiles:
                src_name = str(_first_nonempty(profiles_info.get("signal_source_name"), "Ham Sinyal" if is_tr else "Signal Source"))
                is_raw = bool(profiles_info.get("is_root_raw"))
                if is_tr:
                    src_kind = f"ham kaynak: {src_name}" if is_raw else f"aktif sinyal kaynağı: {src_name}"
                    prof_cap = f"Küme sinyal profilleri (Ort. ± SS; {cname}; {src_kind})."
                    p_hdr = ["Küme", "N", "Ort. ± SS", "RMS ± SS", "Tepe |x| ± SS", "Min / Maks", "Tepe İnd."]
                else:
                    src_kind = f"raw source: {src_name}" if is_raw else f"active signal source: {src_name}"
                    prof_cap = f"Cluster signal profiles (Mean ± SD; {cname}; {src_kind})."
                    p_hdr = ["Cluster", "N", "Mean ± SD", "RMS ± SD", "Peak |x| ± SD", "Min / Max", "Peak Idx"]

                p_rows: List[List[str]] = []
                for prof in profiles:
                    sc_v = prof.get("sample_count")
                    min_s = _pc.fmt_profile_stat(prof.get("min_val"))
                    max_s = _pc.fmt_profile_stat(prof.get("max_val"))
                    minmax_str = "—" if (min_s == "—" and max_s == "—") else f"{min_s} / {max_s}"
                    pi_v = prof.get("peak_index")
                    p_rows.append([
                        _fmt_cluster_lbl(
                            prof.get("label"),
                            is_noise=bool(prof.get("is_noise")),
                            cluster_id=prof.get("cluster_id"),
                        ),
                        f"{int(sc_v):,}" if sc_v is not None else "—",
                        _format_mean_sd(prof.get("mean_val"), prof.get("mean_val_std")),
                        _format_mean_sd(prof.get("rms_mean"), prof.get("rms_std")),
                        _format_mean_sd(prof.get("peak_abs_mean"), prof.get("peak_abs_std")),
                        minmax_str,
                        f"{int(pi_v):,}" if pi_v is not None else "—",
                    ])

                flowables.append(_pc.make_table_caption(counters, prof_cap, styles=styles, lang=lang))
                flowables.append(
                    _pc.make_booktabs_table(
                        p_hdr,
                        p_rows,
                        [70.0, 35.0, 81.0, 81.0, 82.0, 96.0, _pc.CONTENT_WIDTH - 445.0],
                        styles=styles,
                        right_align_cols=[1, 2, 3, 4, 5, 6],
                        bold_first_col=True,
                    )
                )
                flowables.append(Spacer(1, 6))

                norm_wf_layout = "grid" if str(waveform_layout or "overlay").strip().lower() == "grid" else "overlay"
                active_wf_stats = _charts._normalize_waveform_stats(waveform_stats)
                wf_show_std = bool(waveform_show_std)
                stat_lbl_map = {"mean": "Ortalama" if is_tr else "Mean", "median": "Medyan" if is_tr else "Median", "mode": "Mod" if is_tr else "Mode"}
                stat_parts = [stat_lbl_map[s] for s in active_wf_stats]
                if wf_show_std:
                    stat_parts.append("±1σ")
                stat_note = "" if (active_wf_stats == ("mean",) and not wf_show_std) else f"; {', '.join(stat_parts)}"

                if norm_wf_layout == "grid":
                    eff_cols = max(1, min(8, int(waveform_grid_cols or 2)))
                    wf_drawings = _charts.build_cluster_mean_waveforms_grid_drawings(
                        profiles_info,
                        max_width=_pc.CONTENT_WIDTH,
                        lang=lang,
                        grid_cols=eff_cols,
                        shared_y=bool(waveform_shared_y),
                        stats=active_wf_stats,
                        show_std=wf_show_std,
                    )
                    n_chunks = len(wf_drawings)
                    for chunk_i, wf_drw in enumerate(wf_drawings, 1):
                        part_suffix = f" ({chunk_i}/{n_chunks})" if n_chunks > 1 else ""
                        grid_note = f"; grid, {eff_cols} kolon" if is_tr else f"; grid, {eff_cols} cols"
                        fig_cap = (
                            f"Küme bazlı ortalama sinyal dalga formları ({cname}; {src_kind}{stat_note}{grid_note}){part_suffix}."
                            if is_tr
                            else f"Mean cluster signal waveforms ({cname}; {src_kind}{stat_note}{grid_note}){part_suffix}."
                        )
                        flowables.append(_pc.make_figure_block(counters, fig_cap, wf_drw, styles=styles, lang=lang))
                        flowables.append(Spacer(1, 5))
                else:
                    wf_chart = _charts.build_cluster_mean_waveforms_chart(
                        profiles_info,
                        max_width=_pc.CONTENT_WIDTH,
                        lang=lang,
                        layout="overlay",
                        stats=active_wf_stats,
                        show_std=wf_show_std,
                    )
                    if wf_chart is not None:
                        trunc_note = ""
                        if len(profiles) > 10:
                            trunc_note = "; ilk 10 küme gösterilmiştir" if is_tr else "; first 10 clusters shown"
                        fig_cap = (
                            f"Küme bazlı ortalama sinyal dalga formları ({cname}; {src_kind}{stat_note}{trunc_note})."
                            if is_tr
                            else f"Mean cluster signal waveforms ({cname}; {src_kind}{stat_note}{trunc_note})."
                        )
                        flowables.append(_pc.make_figure_block(counters, fig_cap, wf_chart, styles=styles, lang=lang))
                        flowables.append(Spacer(1, 5))
    return flowables


def _render_task_analysis_entries(
    task_analysis: Any,
    styles: Dict[str, Any],
    counters: Dict[str, int],
    lang: str,
) -> List[Any]:
    """Render non-clustering task analysis (classification / regression / autoencoder / anomaly detection)."""
    is_tr = _pc.normalize_lang(lang) == "tr"
    entries = (
        [x for x in task_analysis if isinstance(x, dict)]
        if isinstance(task_analysis, list)
        else ([task_analysis] if isinstance(task_analysis, dict) else [])
    )
    if not entries:
        return []

    flowables: List[Any] = []
    hdr = (
        ["Görev Türü", "Model", "Veri Seti", "Hedef / Etiket", "Giriş -> Çıkış", "Değerlendirilen"]
        if is_tr
        else ["Task Type", "Model", "Dataset", "Target / Label Col", "Input -> Output Shapes", "Evaluated On"]
    )
    rows: List[List[str]] = []
    for entry in entries:
        in_sh = _pc.format_tensor_shapes(_first_nonempty(entry.get("input_shapes"), entry.get("input_shape")))
        out_sh = _pc.format_tensor_shapes(_first_nonempty(entry.get("output_shapes"), entry.get("output_shape")))
        io_sh = f"{in_sh} -> {out_sh}" if (in_sh != "—" or out_sh != "—") else "—"
        rows.append([
            str(_first_nonempty(entry.get("task_type"), entry.get("task_category"), "—")),
            str(_first_nonempty(entry.get("model_name"), entry.get("model_id"), "—")),
            str(_first_nonempty(entry.get("dataset_name"), entry.get("dataset_id"), "—")),
            str(_first_nonempty(entry.get("label_col"), entry.get("target_col"), "—")),
            io_sh,
            str(_first_nonempty(entry.get("evaluated_on"), entry.get("split"), "—")),
        ])

    cap = (
        "Görev bazlı analiz özeti (gerçek hesaplanan çıktılar)."
        if is_tr
        else "Task-specific analysis summary (computed model outputs; no clustering fields synthesized)."
    )
    flowables.append(_pc.make_table_caption(counters, cap, styles=styles, lang=lang))
    flowables.append(
        _pc.make_booktabs_table(
            hdr,
            rows,
            [72.0, 92.0, 82.0, 68.0, 114.0, _pc.CONTENT_WIDTH - 428.0],
            styles=styles,
            mono_cols=[4],
            bold_first_col=True,
        )
    )
    flowables.append(Spacer(1, 4))

    for idx, entry in enumerate(entries, 1):
        sm = _first_nonempty(entry.get("summary_metrics"), entry.get("metrics"), entry.get("computed_metrics"))
        if isinstance(sm, dict) and sm:
            m_items = [(_pc.humanize_key(k), v) for k, v in sm.items() if v not in (None, "", [], {})]
            if m_items:
                label = str(_first_nonempty(entry.get("model_name"), entry.get("task_type"), f"Task {idx}"))
                cap_m = (
                    f"Hesaplanan özet metrikler ({label})."
                    if is_tr
                    else f"Computed summary metrics ({label})."
                )
                flowables.append(_pc.make_table_caption(counters, cap_m, styles=styles, lang=lang))
                flowables.append(
                    _pc.make_kv_table(
                        m_items,
                        styles=styles,
                        lang=lang,
                        headers=["Metrik", "Değer"] if is_tr else ["Metric", "Value"],
                    )
                )
                flowables.append(Spacer(1, 4))

        notes = entry.get("summary") or entry.get("note")
        if notes:
            flowables.append(Paragraph(_pc.esc(_strip_md_backticks(notes)), styles["muted"]))
            flowables.append(Spacer(1, 3))

    return flowables


# ---------------------------------------------------------------------------
# Unified Section Body Dispatcher (All 14 v2.0 + Legacy v1.0 Sections)
# ---------------------------------------------------------------------------

def _render_section_body(
    sec_key: str,
    sec_data: Any,
    context: Dict[str, Any],
    styles: Dict[str, Any],
    counters: Dict[str, int],
    lang: str,
    section_num: int,
) -> List[Any]:
    is_tr = _pc.normalize_lang(lang) == "tr"
    record: Dict[str, Any] = context["record"]
    lineage: Dict[str, Any] = context["lineage"]
    sections: Dict[str, Any] = context["sections"]
    experiment_id: str = context["experiment_id"]
    linked_prov_id: str = context["linked_prov_id"]
    task_category: str = context["task_category"]
    schema_version: str = context["schema_version"]

    # Limitations section handles empty explicitly with a neutral notice.
    if sec_key == "limitations_and_notes":
        collected: List[Any] = []
        if isinstance(sec_data, dict):
            for list_k in ("discrepancies", "limitations", "audit_notes", "warnings", "notes", "items"):
                raw = sec_data.get(list_k)
                if isinstance(raw, list):
                    collected.extend(raw)
                elif isinstance(raw, str) and raw.strip():
                    collected.append(raw.strip())
        elif isinstance(sec_data, list):
            collected.extend(sec_data)
        elif isinstance(sec_data, str) and sec_data.strip():
            collected.append(sec_data.strip())

        if collected:
            return [_pc.make_discrepancy_callout(collected, styles=styles, lang=lang)]
        return [
            Paragraph(
                _pc.esc(
                    "Bu deney kaydı için raporlanan ek kısıt veya bütünlük uyuşmazlığı bulunmamaktadır."
                    if is_tr
                    else "No additional limitations, audit warnings, or integrity discrepancies were recorded for this experiment."
                ),
                styles["muted"],
            )
        ]

    is_empty, reason = _is_section_empty(sec_data)
    if is_empty and sec_key not in ("experiment_identification", "executive_summary", "execution_environment"):
        return [_pc.make_na_callout(styles, lang=lang, reason=reason)]

    sec_dict = sec_data if isinstance(sec_data, dict) else {}
    flowables: List[Any] = []

    # ------------------------------------------------------------------
    # 1. Experiment Identification
    # ------------------------------------------------------------------
    if sec_key == "experiment_identification":
        target_ent = sec_dict.get("target_entity") if isinstance(sec_dict.get("target_entity"), dict) else {}
        t_type = str(_first_nonempty(target_ent.get("type"), record.get("entity_type"), lineage.get("entity_type"), "—"))
        t_id = str(_first_nonempty(target_ent.get("id"), record.get("entity_id"), lineage.get("entity_id"), "—"))
        t_lbl = str(_first_nonempty(target_ent.get("label"), context["entity_label"], t_id))
        proj_id = str(_first_nonempty(sec_dict.get("project_id"), record.get("project_id"), lineage.get("project_id"), "—"))
        proj_name = str(_first_nonempty(sec_dict.get("project_name"), record.get("project_name"), proj_id))
        items = [
            ("Deney ID" if is_tr else "Experiment ID", _first_nonempty(sec_dict.get("experiment_id"), experiment_id)),
            ("Eşlik Eden Köken Rapor ID" if is_tr else "Linked Provenance Report ID", _first_nonempty(sec_dict.get("linked_provenance_report_id"), sec_dict.get("provenance_report_id"), linked_prov_id)),
            ("Görev Kategorisi" if is_tr else "Task Category", _first_nonempty(sec_dict.get("task_category"), task_category, "—")),
            ("Proje" if is_tr else "Project", f"{proj_name} ({proj_id})" if proj_name != proj_id else proj_id),
            ("Hedef Varlık" if is_tr else "Target Entity", f"{t_type} / {t_id} — {t_lbl}"),
            ("Kök / Aktif Veri Seti" if is_tr else "Root / Active Dataset IDs", f"{_first_nonempty(sec_dict.get('root_dataset_id'), '—')} / {_first_nonempty(sec_dict.get('active_dataset_id'), '—')}"),
            ("Model ID Listesi" if is_tr else "Model IDs", sec_dict.get("model_ids") or "—"),
            ("Eğitim Koşusu ID Listesi" if is_tr else "Training Run IDs", sec_dict.get("training_run_ids") or "—"),
            ("Kümeleme ID Listesi" if is_tr else "Clustering IDs", sec_dict.get("clustering_ids") or "—"),
            ("Sürüm" if is_tr else "Record Version", f"v{schema_version}"),
            ("Oluşturulma (UTC)" if is_tr else "Generated UTC", str(_first_nonempty(sec_dict.get("generated_at_utc"), record.get("generated_at_utc"), context["ts_utc"]))),
        ]
        cap = (
            "Deney kimliği ve köken çapraz referans üst verileri."
            if is_tr
            else "Experiment identification and provenance cross-reference metadata."
        )
        flowables.append(_pc.make_table_caption(counters, cap, styles=styles, lang=lang))
        flowables.append(
            _pc.make_kv_table(items, styles=styles, lang=lang, headers=["Alan", "Değer"] if is_tr else ["Field", "Value"])
        )
        return flowables

    # ------------------------------------------------------------------
    # 2. Executive Summary
    # ------------------------------------------------------------------
    if sec_key == "executive_summary":
        narrative = _strip_md_backticks(
            _first_nonempty(sec_dict.get("narrative"), sec_dict.get("summary"), sec_dict.get("abstract"), record.get("abstract"), "")
        )
        if narrative:
            flowables.append(Paragraph(_pc.esc(narrative), styles["body"]))
            flowables.append(Spacer(1, 3))

        raw_metrics = sec_dict.get("key_indicators") or sec_dict.get("summary_metrics") or sec_dict.get("highlights")
        ind_items: List[Tuple[str, Any]] = []
        if isinstance(raw_metrics, dict):
            ind_items = [(_pc.humanize_key(k), v) for k, v in raw_metrics.items() if v not in (None, "", [], {})]
        elif isinstance(raw_metrics, list):
            for it in raw_metrics:
                if isinstance(it, dict) and it.get("label") is not None:
                    ind_items.append((str(it["label"]), it.get("value")))
                elif isinstance(it, (list, tuple)) and len(it) == 2:
                    ind_items.append((str(it[0]), it[1]))

        if ind_items:
            cap = "Temel deney göstergeleri (gerçek hesaplanan değerler)." if is_tr else "Key experiment indicators (computed real-data metrics)."
            flowables.append(_pc.make_table_caption(counters, cap, styles=styles, lang=lang))
            flowables.append(
                _pc.make_kv_table(ind_items, styles=styles, lang=lang, headers=["Gösterge", "Değer"] if is_tr else ["Indicator", "Value"])
            )
        elif not narrative:
            flowables.append(_pc.make_na_callout(styles, lang=lang))
        return flowables

    # ------------------------------------------------------------------
    # 3 (v2.0). Dataset Reference — concise table referencing PROV-...
    # ------------------------------------------------------------------
    if sec_key == "dataset_reference":
        datasets = [d for d in (sec_dict.get("datasets") or []) if isinstance(d, dict)]
        if not datasets:
            return [_pc.make_na_callout(styles, lang=lang)]

        cap = (
            "Kök ve aktif veri seti referansları (tam köken zinciri için köken raporuna bakınız)."
            if is_tr
            else "Root and active dataset references with cryptographic SHA-256 verification."
        )
        flowables.append(_pc.make_table_caption(counters, cap, styles=styles, lang=lang))
        hdr = (
            ["Veri Seti", "Rol", "Artefakt ID", "Boyut", "Dtype", "Eksik Değerler", "SHA-256"]
            if is_tr
            else ["Dataset", "Role", "Artifact ID", "Shape", "Dtype", "Missing Values", "SHA-256"]
        )
        rows: List[List[str]] = []
        for ds in datasets:
            role_txt = str(_first_nonempty(ds.get("role"), ds.get("stage_label"), "—"))
            if role_txt == "—":
                tags = []
                if ds.get("is_root_raw"):
                    tags.append("Kök Ham" if is_tr else "Root Raw")
                if ds.get("is_active_source"):
                    tags.append("Aktif" if is_tr else "Active")
                role_txt = ", ".join(tags) if tags else _pc.stage_label(str(ds.get("node_kind") or "raw_dataset"), lang)
            rows.append([
                str(_first_nonempty(ds.get("name"), ds.get("dataset_id"), "—")),
                role_txt,
                str(_first_nonempty(ds.get("artifact_id"), "—")),
                str(_first_nonempty(ds.get("shape"), "—")),
                str(_first_nonempty(ds.get("dtype"), "—")),
                _format_missing_compact(ds.get("missing_values")),
                str(_first_nonempty(ds.get("sha256_checksum"), ds.get("sha256"), "N/A")),
            ])
        flowables.append(
            _pc.make_booktabs_table(
                hdr,
                rows,
                [80.0, 56.0, 62.0, 54.0, 40.0, 74.0, _pc.CONTENT_WIDTH - 366.0],
                styles=styles,
                mono_cols=[2, 3, 4, 6],
                bold_first_col=True,
            )
        )
        flowables.append(Spacer(1, 3))
        prov_ref_id = str(_first_nonempty(sec_dict.get("linked_provenance_report_id"), linked_prov_id))
        note = (
            f"Tam veri seti soy ağacı, işlem geçmişi ve dönüşüm parametreleri için eşlik eden "
            f"Hesaplamalı Yöntemler ve Köken Raporuna ({prov_ref_id}) bakınız."
            if is_tr
            else f"For the complete dataset lineage chain, processing history, and transformation parameters, "
            f"refer to companion Computational Methods & Provenance Report ({prov_ref_id})."
        )
        flowables.append(Paragraph(f"<i>{_pc.esc(note)}</i>", styles["muted"]))
        return flowables

    # ------------------------------------------------------------------
    # Legacy v1.0: Dataset Provenance (2 full booktabs tables)
    # ------------------------------------------------------------------
    if sec_key == "dataset_provenance":
        datasets = [d for d in (sec_dict.get("datasets") or []) if isinstance(d, dict)]
        if not datasets:
            return [_pc.make_na_callout(styles, lang=lang)]

        cap1 = (
            "Veri seti köken zinciri, boyut, veri tipi ve eksik değer analizi."
            if is_tr
            else "Dataset provenance chain, array dimensions, data types, and missing-value audit."
        )
        flowables.append(_pc.make_table_caption(counters, cap1, styles=styles, lang=lang))
        hdr1 = (
            ["Veri Seti", "Aşama", "Boyut", "Dtype", "Eksik Değerler", "Boyut (Bayt)"]
            if is_tr
            else ["Dataset", "Stage", "Shape", "Dtype", "Missing Values", "File Size"]
        )
        rows1 = [
            [
                str(_first_nonempty(ds.get("name"), ds.get("dataset_id"), "—")),
                str(_first_nonempty(ds.get("stage_label"), _pc.stage_label(str(ds.get("node_kind") or "raw_dataset"), lang))),
                str(_first_nonempty(ds.get("shape"), "—")),
                str(_first_nonempty(ds.get("dtype"), "—")),
                _format_missing_compact(ds.get("missing_values")),
                _pc.format_size_bytes(ds.get("file_size_bytes")),
            ]
            for ds in datasets
        ]
        flowables.append(
            _pc.make_booktabs_table(
                hdr1,
                rows1,
                [108.0, 76.0, 62.0, 46.0, 145.0, _pc.CONTENT_WIDTH - 437.0],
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
        flowables.append(_pc.make_table_caption(counters, cap2, styles=styles, lang=lang))
        hdr2 = (
            ["Veri Seti", "Kaynak Dosya", "Kolonlar / Etiket", "SHA-256 Checksum"]
            if is_tr
            else ["Dataset", "Source File", "Columns / Label", "SHA-256 Checksum"]
        )
        rows2 = []
        for ds in datasets:
            cols = ds.get("columns") or {}
            col_str = f"{cols.get('count', ds.get('col_count', 0))} (label={cols.get('label_col') or 'None'})"
            src_str = str(_first_nonempty(ds.get("original_filename"), ds.get("file_path"), "—"))
            rows2.append([
                str(_first_nonempty(ds.get("name"), ds.get("dataset_id"), "—")),
                _pc.truncate_text(src_str, 55),
                col_str,
                str(_first_nonempty(ds.get("sha256_checksum"), ds.get("sha256"), "N/A")),
            ])
        flowables.append(
            _pc.make_booktabs_table(
                hdr2,
                rows2,
                [86.0, 98.0, 86.0, _pc.CONTENT_WIDTH - 270.0],
                styles=styles,
                mono_cols=[1, 3],
                bold_first_col=True,
            )
        )
        return flowables

    # ------------------------------------------------------------------
    # Preprocessing Configuration
    # ------------------------------------------------------------------
    if sec_key == "preprocessing_configuration":
        stages = [s for s in (sec_dict.get("stages") or sec_dict.get("pipelines") or []) if isinstance(s, dict)]
        if not stages:
            return [_pc.make_na_callout(styles, lang=lang)]

        for idx, st in enumerate(stages, 1):
            order_no = st.get("order", idx)
            st_label = str(_first_nonempty(st.get("stage_label"), _pc.stage_label(str(st.get("node_kind") or ""), lang)))
            st_name = str(_first_nonempty(st.get("name"), st.get("dataset_name"), st.get("output_dataset_id"), f"Stage {order_no}"))
            flowables.append(Paragraph(_pc.esc(f"{section_num}.{order_no}  {st_label}: {st_name}"), styles["h2"]))

            meta_bits = [
                f"{'Giriş -> Çıkış' if is_tr else 'Input -> Output'}: {st.get('input_dataset_id') or 'root'} -> {st.get('output_dataset_id') or '—'}"
            ]
            if st.get("output_checksum"):
                meta_bits.append(f"SHA-256: {st['output_checksum']}")
            flowables.append(Paragraph(_pc.esc(" · ".join(meta_bits)), styles["muted"]))

            steps_list = st.get("steps") or st.get("pipeline_steps") or []
            if isinstance(steps_list, list) and steps_list:
                cap = (
                    f"{st_name} sinyal ön işleme dönüşümleri."
                    if is_tr
                    else f"Signal preprocessing operations for {st_name}."
                )
                flowables.append(_pc.make_table_caption(counters, cap, styles=styles, lang=lang))
                flowables.append(_render_pipeline_steps_table(steps_list, styles=styles, lang=lang))
                flowables.append(Spacer(1, 4))
            elif isinstance(st.get("parameters"), dict) and st["parameters"]:
                p_items = [(_pc.humanize_key(pk), pv) for pk, pv in st["parameters"].items() if pv not in (None, "", [], {})]
                if p_items:
                    cap = (
                        f"{st_name} yapılandırma parametreleri."
                        if is_tr
                        else f"Configuration parameters for {st_name}."
                    )
                    flowables.append(_pc.make_table_caption(counters, cap, styles=styles, lang=lang))
                    flowables.append(_pc.make_kv_table(p_items, styles=styles, lang=lang))
                    flowables.append(Spacer(1, 4))
        return flowables

    # ------------------------------------------------------------------
    # Model Architecture
    # ------------------------------------------------------------------
    if sec_key == "model_architecture":
        models = [m for m in (sec_dict.get("models") or []) if isinstance(m, dict)]
        if not models and (sec_dict.get("layers") or sec_dict.get("architecture_layers")):
            models = [sec_dict]
        if not models:
            return [_pc.make_na_callout(styles, lang=lang)]

        for idx, mdl in enumerate(models, 1):
            m_name = str(_first_nonempty(mdl.get("name"), mdl.get("model_id"), f"Model {idx}"))
            flowables.append(Paragraph(_pc.esc(f"{section_num}.{idx}  {m_name}"), styles["h2"]))

            summary_items = [
                ("Model ID", mdl.get("model_id") or "—"),
                ("Görev Türü" if is_tr else "Task Type", mdl.get("task_type") or "—"),
                ("Katman Sayısı" if is_tr else "Layer Count", mdl.get("layer_count") or len(mdl.get("layers") or [])),
                ("Toplam Parametre" if is_tr else "Total Parameters", mdl.get("total_params") or 0),
                ("Eğitilebilir Parametre" if is_tr else "Trainable Parameters", mdl.get("trainable_params") or 0),
                ("Eğitilemez Parametre" if is_tr else "Non-Trainable Parameters", mdl.get("non_trainable_params") or 0),
                (
                    "Giriş / Çıkış Şekli" if is_tr else "Input / Output Shapes",
                    f"{_pc.format_tensor_shapes(mdl.get('input_shapes'))} -> {_pc.format_tensor_shapes(mdl.get('output_shapes'))}",
                ),
            ]
            cap_s = f"{m_name} mimari özeti." if is_tr else f"Architectural summary of {m_name}."
            flowables.append(_pc.make_table_caption(counters, cap_s, styles=styles, lang=lang))
            flowables.append(
                _pc.make_kv_table(
                    summary_items,
                    styles=styles,
                    lang=lang,
                    headers=["Özellik", "Değer"] if is_tr else ["Property", "Value"],
                )
            )
            flowables.append(Spacer(1, 4))

            layers = mdl.get("layers") or mdl.get("architecture_layers") or []
            if isinstance(layers, list) and layers:
                cap_l = (
                    f"{m_name} katman bazlı mimari tablosu (yığın boyutu hariç örnek bazlı tensör şekilleri)."
                    if is_tr
                    else f"Layer-by-layer specification of {m_name} (per-sample tensor shapes excluding batch dimension)."
                )
                flowables.append(_pc.make_table_caption(counters, cap_l, styles=styles, lang=lang))
                flowables.append(_render_architecture_layers_table(layers, styles=styles, lang=lang))
                flowables.append(Spacer(1, 5))
        return flowables

    # ------------------------------------------------------------------
    # Training Configuration
    # ------------------------------------------------------------------
    if sec_key == "training_configuration":
        runs = [r for r in (sec_dict.get("runs") or []) if isinstance(r, dict)]
        if not runs:
            return [_pc.make_na_callout(styles, lang=lang)]

        for idx, run in enumerate(runs, 1):
            rid = str(_first_nonempty(run.get("training_run_id"), f"run_{idx}"))
            flowables.append(Paragraph(_pc.esc(f"{section_num}.{idx}  {'Eğitim Koşusu' if is_tr else 'Training Run'}: {rid}"), styles["h2"]))

            sp = run.get("split_configuration") if isinstance(run.get("split_configuration"), dict) else {}
            sp_info = sp.get("split_info") if isinstance(sp.get("split_info"), dict) else {}
            sp_idx = sp.get("split_indices") or sp_info.get("split_indices") or {}
            cb_list = run.get("callbacks") if isinstance(run.get("callbacks"), list) else []
            cb_str = (
                "; ".join(
                    f"{c.get('name', 'Callback')}({_pc.format_value({k: v for k, v in c.items() if k != 'name'}, 80)})"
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

            kv_items: List[Tuple[str, Any]] = [
                ("Dataset ID", run.get("dataset_id") or "—"),
                ("Optimizer", run.get("optimizer") or "—"),
                ("Öğrenme Oranı" if is_tr else "Learning Rate", run.get("learning_rate")),
                ("Kayıp Fonksiyonu" if is_tr else "Loss Function", run.get("loss") or "—"),
                ("Yığın Boyutu" if is_tr else "Batch Size", run.get("batch_size")),
                ("Hedef Epok" if is_tr else "Configured Epochs", run.get("epochs")),
                ("Rastgele Tohum" if is_tr else "Random Seed", run.get("seed")),
                ("Karıştırma" if is_tr else "Shuffle", run.get("shuffle")),
                ("Eğitim Öncesi Ağırlık Sıfırlama" if is_tr else "Weights Reset Before Training", bool(run.get("reset_weights", False))),
                ("Ağırlık Seçim Stratejisi" if is_tr else "Final Weight Selection", run.get("weight_selection") or ("best_epoch" if run.get("restore_best_weights", True) else "final_epoch")),
                ("Callbacks", cb_str),
                ("Veri Bölme ve İndeks SHA-256" if is_tr else "Data Split & Indices SHA-256", " · ".join(split_parts) if split_parts else "—"),
            ]
            if run.get("loss_weights"):
                kv_items.append(("Kayıp Ağırlıkları" if is_tr else "Loss Weights", run.get("loss_weights")))
            if run.get("idec_mode"):
                kv_items.append(("IDEC Modu" if is_tr else "IDEC Mode", True))

            cap = f"Eğitim hiperparametreleri ({rid})." if is_tr else f"Training hyperparameters and split configuration ({rid})."
            flowables.append(_pc.make_table_caption(counters, cap, styles=styles, lang=lang))
            flowables.append(
                _pc.make_kv_table(
                    kv_items,
                    styles=styles,
                    lang=lang,
                    headers=["Hiperparametre", "Değer"] if is_tr else ["Hyperparameter", "Value"],
                )
            )
            flowables.append(Spacer(1, 5))
        return flowables

    # ------------------------------------------------------------------
    # Training History (+ vector loss curve figure)
    # ------------------------------------------------------------------
    if sec_key == "training_history":
        entries: List[Dict[str, Any]] = []
        for list_key in ("runs", "histories", "training_runs"):
            if isinstance(sec_dict.get(list_key), list) and sec_dict[list_key]:
                entries = [e for e in sec_dict[list_key] if isinstance(e, dict)]
                break
        if not entries:
            entries = [sec_dict]

        for idx, entry in enumerate(entries, 1):
            rid = str(_first_nonempty(entry.get("training_run_id"), entry.get("model_name"), f"Run {idx}"))
            if len(entries) > 1:
                flowables.append(Paragraph(_pc.esc(f"{section_num}.{idx}  {'Eğitim Koşusu' if is_tr else 'Training Run'}: {rid}"), styles["h2"]))

            best_ep = entry.get("best_epoch")
            best_ep_int: Optional[int] = None
            if best_ep is not None:
                try:
                    best_ep_int = int(best_ep)
                except Exception:
                    best_ep_int = None

            best_str = (
                f"Epoch {best_ep} ({entry.get('best_metric_name')}={_pc.format_value(entry.get('best_metric_value'), 24)})"
                if best_ep is not None
                else "—"
            )
            summary_items = [
                ("Eğitim Koşusu ID" if is_tr else "Training Run ID", rid),
                ("Durum" if is_tr else "Status", entry.get("status") or "—"),
                (
                    "Tamamlanan / Hedef Epok" if is_tr else "Completed / Configured Epochs",
                    f"{entry.get('completed_epochs', 0)} / {_pc.format_value(entry.get('configured_epochs'), 16)}",
                ),
                ("Durma Nedeni" if is_tr else "Stop Reason", entry.get("stop_reason") or "—"),
                ("En İyi Epok" if is_tr else "Best Epoch", best_str),
                ("Geçen Süre" if is_tr else "Elapsed Time", f"{entry['elapsed_seconds']} s" if entry.get("elapsed_seconds") is not None else "—"),
            ]
            cap_s = f"Eğitim yakınsama özeti ({rid})." if is_tr else f"Training convergence summary ({rid})."
            flowables.append(_pc.make_table_caption(counters, cap_s, styles=styles, lang=lang))
            flowables.append(_pc.make_kv_table(summary_items, styles=styles, lang=lang))
            flowables.append(Spacer(1, 6))

            chart = _charts.build_training_history_chart(entry, max_width=_pc.CONTENT_WIDTH, lang=lang)
            if chart is not None:
                fig_cap = (
                    f"Eğitim ve doğrulama kayıp eğrisi ({rid})."
                    if is_tr
                    else f"Training and validation loss trajectory across epochs ({rid})."
                )
                flowables.append(_pc.make_figure_block(counters, fig_cap, chart, styles=styles, lang=lang))
                flowables.append(Spacer(1, 4))

            ep_table = entry.get("epochs_table")
            if isinstance(ep_table, list) and ep_table:
                cap_e = (
                    f"Epok bazlı optimizasyon metrikleri ({len(ep_table)} epok; ★ en iyi epok)."
                    if is_tr
                    else f"Epoch-by-epoch optimization metrics ({len(ep_table)} epochs; ★ denotes best epoch)."
                )
                flowables.append(_pc.make_table_caption(counters, cap_e, styles=styles, lang=lang))
                ep_tbl = _render_epochs_table(ep_table, best_ep_int, styles=styles, lang=lang)
                if ep_tbl is not None:
                    flowables.append(ep_tbl)
                    flowables.append(Spacer(1, 5))
        return flowables or [_pc.make_na_callout(styles, lang=lang)]

    # ------------------------------------------------------------------
    # Legacy v1.0: Model Artifact
    # ------------------------------------------------------------------
    if sec_key == "model_artifact":
        artifacts = [a for a in (sec_dict.get("artifacts") or []) if isinstance(a, dict)]
        if not artifacts:
            return [_pc.make_na_callout(styles, lang=lang)]
        cap = (
            "Model artefaktları ve kriptografik bütünlük özetleri (SHA-256)."
            if is_tr
            else "Serialized model artifacts and SHA-256 cryptographic integrity digests."
        )
        flowables.append(_pc.make_table_caption(counters, cap, styles=styles, lang=lang))
        flowables.append(_render_model_artifacts_table(artifacts, styles=styles, lang=lang))
        return flowables

    # ------------------------------------------------------------------
    # Feature Extraction
    # ------------------------------------------------------------------
    if sec_key == "feature_extraction":
        exts = [f for f in (sec_dict.get("extractions") or []) if isinstance(f, dict)]
        if not exts:
            return [_pc.make_na_callout(styles, lang=lang)]
        cap = (
            "Gizli öznitelik çıkarımı kayıtları ve doğrulama özetleri."
            if is_tr
            else "Latent feature extraction records and integrity checksums."
        )
        flowables.append(_pc.make_table_caption(counters, cap, styles=styles, lang=lang))
        hdr = (
            ["Kaynak Model", "Katman", "Örnek × Boyut", "Dosya Boyutu", "SHA-256 Checksum"]
            if is_tr
            else ["Source Model", "Layer", "Samples × Dim", "File Size", "SHA-256 Checksum"]
        )
        rows = [
            [
                str(_first_nonempty(fe.get("source_model_name"), fe.get("source_model_id"), "—")),
                str(_first_nonempty(fe.get("layer_id"), "—")),
                f"{int(fe.get('sample_count') or 0):,} × {int(fe.get('feature_dim') or 0):,}",
                _pc.format_size_bytes(fe.get("file_size_bytes")),
                str(_first_nonempty(fe.get("sha256_checksum"), fe.get("sha256"), "N/A")),
            ]
            for fe in exts
        ]
        flowables.append(
            _pc.make_booktabs_table(
                hdr,
                rows,
                [92.0, 68.0, 66.0, 48.0, _pc.CONTENT_WIDTH - 274.0],
                styles=styles,
                right_align_cols=[2, 3],
                mono_cols=[1, 4],
                bold_first_col=True,
            )
        )
        return flowables

    # ------------------------------------------------------------------
    # Dimensionality Reduction (UI preview disclaimer)
    # ------------------------------------------------------------------
    if sec_key == "dimensionality_reduction":
        reds = [r for r in (sec_dict.get("reductions") or []) if isinstance(r, dict)]
        if not reds:
            return [_pc.make_na_callout(styles, lang=lang)]

        note_txt = _strip_md_backticks(
            _first_nonempty(
                sec_dict.get("note"),
                (
                    "Not: 2B/3B boyut indirgeme yalnızca arayüzde görsel önizleme amacıyla hesaplanmıştır; kümeleme girdisi olarak kullanılmamıştır."
                    if is_tr
                    else "Note: 2D/3D projection is computed solely for visual preview in the UI and is not used as an input to clustering."
                ),
            )
        )
        flowables.append(Paragraph(f"<i>{_pc.esc(note_txt)}</i>", styles["muted"]))
        flowables.append(Spacer(1, 2))

        cap = (
            "Boyut indirgeme, özellik ölçekleme ve açıklanan varyans oranları."
            if is_tr
            else "Dimensionality reduction, feature scaling, and explained variance ratios."
        )
        flowables.append(_pc.make_table_caption(counters, cap, styles=styles, lang=lang))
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
                f"{_pc.format_value(dr.get('input_dim'), 10)} -> 2D({dr.get('n_components_2d')}) / 3D({dr.get('n_components_3d')})",
                ev2_txt,
                ev3_txt,
            ])
        flowables.append(
            _pc.make_booktabs_table(
                hdr,
                rows,
                [66.0, 72.0, 90.0, 128.0, _pc.CONTENT_WIDTH - 356.0],
                styles=styles,
                bold_first_col=True,
            )
        )
        return flowables

    # ------------------------------------------------------------------
    # Analysis Results (v2.0 task-aware) & Clustering Config (legacy v1.0)
    # ------------------------------------------------------------------
    if sec_key in ("analysis_results", "clustering_configuration"):
        clusts = [c for c in (sec_dict.get("clusterings") or []) if isinstance(c, dict)]
        task_analysis = sec_dict.get("task_analysis")
        if clusts:
            flowables.extend(
                _render_clustering_entries(
                    clusts,
                    section_num,
                    styles,
                    counters,
                    lang,
                    waveform_layout=str(context.get("waveform_layout") or "overlay"),
                    waveform_grid_cols=int(context.get("waveform_grid_cols") or 2),
                    waveform_shared_y=bool(context.get("waveform_shared_y", True)),
                    waveform_stats=context.get("waveform_stats"),
                    waveform_show_std=bool(context.get("waveform_show_std", False)),
                )
            )
        if task_analysis:
            if flowables:
                flowables.append(Spacer(1, 5))
            flowables.extend(_render_task_analysis_entries(task_analysis, styles, counters, lang))
        return flowables or [_pc.make_na_callout(styles, lang=lang, reason=reason)]

    # ------------------------------------------------------------------
    # Evaluation (4 columns: Metric, Value, Calculation Method, Data Scope)
    # ------------------------------------------------------------------
    if sec_key == "evaluation":
        tr_evals = [e for e in (sec_dict.get("training_evaluations") or []) if isinstance(e, dict)]
        cl_evals = [e for e in (sec_dict.get("clustering_evaluations") or []) if isinstance(e, dict)]
        hdr = (
            ["Metrik", "Değer", "Hesaplama Yöntemi", "Veri Kapsamı"]
            if is_tr
            else ["Metric", "Value", "Calculation Method", "Data Scope"]
        )
        col_widths = [114.0, 62.0, _pc.CONTENT_WIDTH - 266.0, 90.0]

        for te in tr_evals:
            metrics = te.get("metrics") or {}
            methods = te.get("metric_methods") or {}
            if not metrics:
                continue
            eval_on = str(_first_nonempty(te.get("evaluated_on"), "eval"))
            ds_ref = str(_first_nonempty(te.get("dataset_id"), ""))
            scope_str = str(
                _first_nonempty(
                    te.get("data_scope"),
                    f"{eval_on} ({ds_ref[:8]})" if ds_ref else eval_on,
                )
            )
            cap = (
                f"Model değerlendirme metrikleri ({te.get('training_run_id')} · {eval_on})."
                if is_tr
                else f"Model evaluation metrics ({te.get('training_run_id')} · {eval_on})."
            )
            flowables.append(_pc.make_table_caption(counters, cap, styles=styles, lang=lang))
            rows = [
                [
                    str(k),
                    _pc.format_value(v, 24),
                    str(methods.get(k) or k),
                    scope_str,
                ]
                for k, v in metrics.items()
            ]
            flowables.append(
                _pc.make_booktabs_table(
                    hdr,
                    rows,
                    col_widths,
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
            dref = ce.get("evaluation_dataset_ref") if isinstance(ce.get("evaluation_dataset_ref"), dict) else {}
            n_samp = dref.get("num_samples")
            src_t = str(_first_nonempty(dref.get("source_type"), "dataset"))
            base_scope = str(
                _first_nonempty(
                    ce.get("data_scope"),
                    f"{src_t} (N={int(n_samp):,})" if n_samp is not None else src_t,
                )
            )
            cap = (
                f"Kümeleme geçerlilik metrikleri ({str(ce.get('algorithm') or '').upper()}, N={int(n_samp or 0):,})."
                if is_tr
                else f"Clustering validity indices ({str(ce.get('algorithm') or '').upper()}, N={int(n_samp or 0):,})."
            )
            flowables.append(_pc.make_table_caption(counters, cap, styles=styles, lang=lang))
            rows = []
            metric_scopes = ce.get("metric_scopes") if isinstance(ce.get("metric_scopes"), dict) else {}
            for k, v in metrics.items():
                ms = metric_scopes.get(k)
                if ms is None:
                    kl = str(k).lower()
                    if "excl_noise" in kl:
                        ms = f"{base_scope}, {'gürültü hariç' if is_tr else 'excl. noise'}"
                    elif "incl_noise" in kl:
                        ms = f"{base_scope}, {'gürültü dahil' if is_tr else 'incl. noise'}"
                    else:
                        ms = base_scope
                rows.append([str(k), _pc.format_value(v, 24), str(methods.get(k) or k), str(ms)])
            flowables.append(
                _pc.make_booktabs_table(
                    hdr,
                    rows,
                    col_widths,
                    styles=styles,
                    right_align_cols=[1],
                    mono_cols=[0],
                )
            )
            flowables.append(Spacer(1, 5))

        return flowables or [_pc.make_na_callout(styles, lang=lang)]

    # ------------------------------------------------------------------
    # Execution Environment (system KV + compact 4-column libraries table)
    # ------------------------------------------------------------------
    if sec_key == "execution_environment":
        env = sec_dict.get("effective_environment") if isinstance(sec_dict.get("effective_environment"), dict) else {}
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
            ("Kayıt Kaynağı" if is_tr else "Snapshot Source", sec_dict.get("source") or "live_runtime"),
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
        flowables.append(_pc.make_table_caption(counters, cap_sys, styles=styles, lang=lang))
        flowables.append(
            _pc.make_kv_table(
                sys_items,
                styles=styles,
                lang=lang,
                headers=["Bileşen", "Özellik"] if is_tr else ["Component", "Specification"],
            )
        )
        flowables.append(Spacer(1, 5))

        lib_pairs = [(str(k), str(v or "not installed")) for k, v in libs.items()]
        if lib_pairs:
            cap_lib = (
                "Yazılım kütüphane sürümleri."
                if is_tr
                else "Software library versions recorded for reproducibility."
            )
            flowables.append(_pc.make_table_caption(counters, cap_lib, styles=styles, lang=lang))
            half = (len(lib_pairs) + 1) // 2
            left_col = lib_pairs[:half]
            right_col = lib_pairs[half:]
            paired_rows = [
                [
                    left_col[i][0],
                    left_col[i][1],
                    right_col[i][0] if i < len(right_col) else "",
                    right_col[i][1] if i < len(right_col) else "",
                ]
                for i in range(half)
            ]
            lib_hdr = (
                ["Kütüphane", "Sürüm", "Kütüphane", "Sürüm"]
                if is_tr
                else ["Library", "Version", "Library", "Version"]
            )
            flowables.append(
                _pc.make_booktabs_table(
                    lib_hdr,
                    paired_rows,
                    [_pc.CONTENT_WIDTH * 0.28, _pc.CONTENT_WIDTH * 0.22, _pc.CONTENT_WIDTH * 0.28, _pc.CONTENT_WIDTH * 0.22],
                    styles=styles,
                    mono_cols=[0, 1, 2, 3],
                )
            )
        return flowables

    # ------------------------------------------------------------------
    # 13 (v2.0). Artifacts & Reproducibility
    # ------------------------------------------------------------------
    if sec_key == "artifacts_and_reproducibility":
        repro = sec_dict.get("reproducibility") if isinstance(sec_dict.get("reproducibility"), dict) else {}
        seeds = sec_dict.get("random_seeds") or sec_dict.get("seeds") or repro.get("random_seeds") or repro.get("seeds")
        cov = sec_dict.get("checksum_coverage") or repro.get("checksum_coverage")
        cov_lbl = (
            cov.get("label")
            if isinstance(cov, dict) and cov.get("label")
            else (_pc.format_value(cov, 40) if cov is not None else "—")
        )
        repro_items: List[Tuple[str, Any]] = [
            ("Deney ID" if is_tr else "Experiment ID", _first_nonempty(repro.get("experiment_id"), experiment_id)),
            ("Eşlik Eden Köken Rapor ID" if is_tr else "Linked Provenance Report ID", _first_nonempty(repro.get("linked_provenance_report_id"), linked_prov_id)),
            ("Rastgele Tohumlar" if is_tr else "Random Seeds", seeds if seeds not in (None, "", [], {}) else "—"),
            ("Determinizm / Not" if is_tr else "Determinism / Notes", _first_nonempty(repro.get("determinism_note"), sec_dict.get("determinism_note"), "—")),
            ("SHA-256 Kapsamı" if is_tr else "Checksum Coverage", cov_lbl),
        ]
        cap_r = (
            "Tekrarlanabilirlik ve rastgele tohum özeti."
            if is_tr
            else "Reproducibility controls, random seeds, and checksum coverage."
        )
        flowables.append(_pc.make_table_caption(counters, cap_r, styles=styles, lang=lang))
        flowables.append(_pc.make_kv_table(repro_items, styles=styles, lang=lang))
        flowables.append(Spacer(1, 5))

        reg_arts = sec_dict.get("artifacts")
        if not isinstance(reg_arts, list) and isinstance(sec_dict.get("artifact_registry"), dict):
            reg_arts = sec_dict["artifact_registry"].get("artifacts")
        if isinstance(reg_arts, list) and reg_arts:
            cap_reg = (
                "Deney kapsamındaki tüm kayıtlı artefaktlar ve SHA-256 doğrulama özetleri."
                if is_tr
                else "Full artifact registry and SHA-256 digests for this experiment."
            )
            flowables.append(_pc.make_table_caption(counters, cap_reg, styles=styles, lang=lang))
            flowables.append(_render_artifact_registry_table(reg_arts, styles=styles, lang=lang))
            flowables.append(Spacer(1, 5))

        mdl_arts = sec_dict.get("model_artifacts")
        if not isinstance(mdl_arts, list):
            mdl_sec_legacy = sections.get("model_artifact") if isinstance(sections.get("model_artifact"), dict) else {}
            mdl_arts = mdl_sec_legacy.get("artifacts")
        if isinstance(mdl_arts, list) and mdl_arts:
            cap_ma = (
                "Model ağırlık ve mimari doğrulama özetleri (SHA-256)."
                if is_tr
                else "Serialized model weights and architecture SHA-256 digests."
            )
            flowables.append(_pc.make_table_caption(counters, cap_ma, styles=styles, lang=lang))
            flowables.append(_render_model_artifacts_table(mdl_arts, styles=styles, lang=lang))
            flowables.append(Spacer(1, 4))

        discs = sec_dict.get("discrepancies")
        if isinstance(discs, list) and discs:
            flowables.append(_pc.make_discrepancy_callout(discs, styles=styles, lang=lang))

        return flowables

    # Fallback for any unrecognized section
    data = {k: v for k, v in sec_dict.items() if k not in ("applicable", "section", "title") and v not in (None, "", [], {})}
    if not data:
        return [_pc.make_na_callout(styles, lang=lang)]
    kv_items = [(_pc.humanize_key(k), v) for k, v in data.items()]
    return [_pc.make_kv_table(kv_items, styles=styles, lang=lang)]


# ---------------------------------------------------------------------------
# Summary KPI Strip
# ---------------------------------------------------------------------------

def _build_kpi_strip(
    record: Dict[str, Any],
    lineage: Dict[str, Any],
    styles: Dict[str, Any],
    lang: str,
) -> Any:
    is_tr = _pc.normalize_lang(lang) == "tr"
    sections = record.get("sections") if isinstance(record.get("sections"), dict) else {}
    target_node = lineage.get("target_node") if isinstance(lineage.get("target_node"), dict) else {}
    steps = lineage.get("steps") if isinstance(lineage.get("steps"), list) else []

    stage_val = _pc.stage_label(str(target_node.get("node_kind") or record.get("entity_type") or ""), lang)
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
        perf_val = _pc.format_value(best_loss, 16)
    else:
        perf_lbl = "BOYUT" if is_tr else "SHAPE"
        perf_val = str(_first_nonempty(target_node.get("shape"), "—"))

    kpis = [
        ("AŞAMA" if is_tr else "STAGE", stage_val),
        ("SÜREÇ ADIMLARI" if is_tr else "PIPELINE STEPS", steps_val),
        ("MODEL PARAMETRE" if is_tr else "MODEL PARAMS", params_val),
        (perf_lbl, perf_val),
    ]
    return _pc.build_kpi_strip_table(kpis, styles=styles)


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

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
    """
    Render the task-aware ML Experiment Record PDF (14-section v2.0 or legacy
    11-section v1.0) with dynamic sequential renumbering when optional
    artifact/dimensionality-reduction sections are excluded.
    """
    norm_lang = _pc.normalize_lang(lang)
    is_tr = norm_lang == "tr"
    record = record if isinstance(record, dict) else {}
    lineage = lineage if isinstance(lineage, dict) else {}
    sections = record.get("sections") if isinstance(record.get("sections"), dict) else {}
    opts = record.get("options") if isinstance(record.get("options"), dict) else {}

    inc_art = opts.get("include_model_artifact", True) if include_model_artifact is None else bool(include_model_artifact)
    inc_dr = opts.get("include_dim_reduction", True) if include_dim_reduction is None else bool(include_dim_reduction)

    is_v2 = _is_v2_record(record)
    all_sections = _EXPERIMENT_SECTIONS_V2 if is_v2 else _EXPERIMENT_SECTIONS_V1
    art_key = "artifacts_and_reproducibility" if is_v2 else "model_artifact"

    visible_sections = [
        sec
        for sec in all_sections
        if (sec[0] != art_key or inc_art)
        and (sec[0] != "dimensionality_reduction" or inc_dr)
    ]

    target_node = lineage.get("target_node") if isinstance(lineage.get("target_node"), dict) else {}
    entity_type = str(_first_nonempty(record.get("entity_type"), lineage.get("entity_type"), target_node.get("entity_type"), "entity"))
    entity_id = str(_first_nonempty(record.get("entity_id"), lineage.get("entity_id"), target_node.get("entity_id"), "—"))
    entity_label = str(_first_nonempty(record.get("entity_name"), record.get("target_label"), target_node.get("label"), entity_id, "Experiment"))
    doc_title = "ML Deney Kaydı (Experiment Record)" if is_tr else "ML Experiment Record"

    if not _pc.REPORTLAB_AVAILABLE:
        md_text = str(record.get("markdown") or json.dumps(record, indent=2, ensure_ascii=False))
        return _pc.render_plain_text_pdf_fallback(f"{doc_title} - {entity_label}", md_text, lang=norm_lang)

    _pc.register_unicode_fonts()
    styles = _pc.build_styles()
    counters: Dict[str, int] = {"table": 0, "figure": 0}

    id_sec = sections.get("experiment_identification") if isinstance(sections.get("experiment_identification"), dict) else {}
    exec_sec = sections.get("executive_summary") if isinstance(sections.get("executive_summary"), dict) else {}
    ma_sec = sections.get("model_architecture") if isinstance(sections.get("model_architecture"), dict) else {}
    first_model = (ma_sec.get("models") or [{}])[0] if isinstance(ma_sec.get("models"), list) and ma_sec.get("models") else {}

    experiment_id = str(
        _first_nonempty(record.get("experiment_id"), id_sec.get("experiment_id"), make_experiment_id(entity_type, entity_id))
    )
    linked_prov_id = str(
        _first_nonempty(
            record.get("linked_provenance_report_id"),
            record.get("provenance_report_id"),
            id_sec.get("linked_provenance_report_id"),
            id_sec.get("provenance_report_id"),
            make_provenance_report_id(entity_type, entity_id),
        )
    )
    ar_sec = sections.get("analysis_results") if isinstance(sections.get("analysis_results"), dict) else {}
    cc_sec = sections.get("clustering_configuration") if isinstance(sections.get("clustering_configuration"), dict) else {}
    task_category = str(
        _first_nonempty(
            record.get("task_category"),
            id_sec.get("task_category"),
            first_model.get("task_type") if isinstance(first_model, dict) else None,
            "clustering" if (ar_sec.get("clusterings") or cc_sec.get("clusterings")) else None,
            _pc.stage_label(str(target_node.get("node_kind") or entity_type), norm_lang),
        )
    )
    schema_version = str(
        _first_nonempty(record.get("schema_version"), id_sec.get("record_version"), REPORT_SCHEMA_VERSION if is_v2 else "1.0")
    ).lstrip("vV")
    project_name = str(_first_nonempty(record.get("project_name"), id_sec.get("project_name"), record.get("project_id"), lineage.get("project_id"), "—"))
    gen_utc_raw = _first_nonempty(record.get("generated_at_utc"), id_sec.get("generated_at_utc"), _pc.utc_now_str())
    gen_utc_display = _format_timestamp_short(gen_utc_raw)

    abstract_txt = _strip_md_backticks(
        _first_nonempty(record.get("abstract"), exec_sec.get("narrative"), lineage.get("methods_narrative"), "")
    )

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

    # 1. Centered Manuscript Header + Executive Summary Box + 4-Column KPI Strip
    n_vis = len(visible_sections)
    kicker = (
        f"SIGNALML TEKRARLANABİLİR ML DENEY KAYDI ({n_vis} BÖLÜM)"
        if is_tr
        else f"SIGNALML REPRODUCIBLE ML EXPERIMENT RECORD ({n_vis}-SECTION)"
    )
    header_meta = [
        ("Deney ID" if is_tr else "Experiment ID", experiment_id),
        ("Köken Rapor ID" if is_tr else "Linked Provenance ID", linked_prov_id),
        ("Görev" if is_tr else "Task Category", task_category),
        ("Sürüm" if is_tr else "Version", f"v{schema_version}"),
        ("Proje" if is_tr else "Project", project_name),
        ("UTC", gen_utc_display),
    ]
    story.extend(
        _pc.build_manuscript_header(
            kicker=kicker,
            title=doc_title,
            subtitle=entity_label,
            meta_pairs=header_meta,
            abstract_text=abstract_txt or None,
            styles=styles,
            lang=norm_lang,
        )
    )
    story.append(_build_kpi_strip(record, lineage, styles=styles, lang=norm_lang))
    story.append(Spacer(1, 8))

    # 2. Shared Vector Lineage DAG — Figure 1
    dag_heading = "Köken Akış Diyagramı (Provenance DAG)" if is_tr else "Provenance Lineage Graph (DAG)"
    story.extend(_pc.make_section_header(dag_heading, styles))
    subgraph = lineage.get("subgraph") if isinstance(lineage.get("subgraph"), dict) else {}
    target_nid = str(_first_nonempty(target_node.get("id"), f"{entity_type}:{entity_id}"))
    dag_drawing = _charts.build_lineage_dag_drawing(
        subgraph,
        max_width=_pc.CONTENT_WIDTH,
        lang=norm_lang,
        target_node_id=target_nid,
    )
    if dag_drawing is not None:
        fig_cap = (
            f"'{entity_label}' deneyine ait uçtan uca hesaplamalı köken grafiği."
            if is_tr
            else f"End-to-end computational provenance DAG for experiment '{entity_label}'."
        )
        story.append(_pc.make_figure_block(counters, fig_cap, dag_drawing, styles=styles, lang=norm_lang))
    else:
        story.append(_pc.make_na_callout(styles, lang=norm_lang))
    story.append(Spacer(1, 6))

    # 3. Visible Sections with Dynamic Sequential Renumbering (1..N, zero gaps)
    # Pitfall guard: never wrap multi-row tables in KeepTogether.
    context: Dict[str, Any] = {
        "record": record,
        "lineage": lineage,
        "sections": sections,
        "entity_label": entity_label,
        "experiment_id": experiment_id,
        "linked_prov_id": linked_prov_id,
        "task_category": task_category,
        "schema_version": schema_version,
        "ts_utc": gen_utc_display,
        "waveform_layout": waveform_layout,
        "waveform_grid_cols": waveform_grid_cols,
        "waveform_shared_y": waveform_shared_y,
        "waveform_stats": waveform_stats,
        "waveform_show_std": waveform_show_std,
    }

    for vis_idx, (sec_key, title_en, title_tr) in enumerate(visible_sections, 1):
        raw_title = title_tr if is_tr else title_en
        clean_title = re.sub(r"^\d+\.\s*", "", raw_title)
        sec_title = f"{vis_idx}. {clean_title}"
        sec_data = sections.get(sec_key)
        story.extend(_pc.make_section_header(sec_title, styles))
        story.extend(
            _render_section_body(
                sec_key=sec_key,
                sec_data=sec_data,
                context=context,
                styles=styles,
                counters=counters,
                lang=norm_lang,
                section_num=vis_idx,
            )
        )
        story.append(Spacer(1, 6))

    canvas_cls = _pc.make_canvas_class(
        doc_title=doc_title,
        entity_name=entity_label,
        timestamp_utc=gen_utc_display,
        lang=norm_lang,
        report_id=experiment_id,
        report_version=schema_version,
    )
    doc.build(story, canvasmaker=canvas_cls)
    return buf.getvalue()
