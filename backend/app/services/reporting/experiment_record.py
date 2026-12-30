"""
Modular, Task-Aware 14-Section Academic ML Experiment Record Service (Schema v2.0).

Builds a reproducible, self-contained academic ML Experiment Record (JSON + Markdown)
covering all 14 standard scientific documentation sections:
  1. Experiment Identification
  2. Executive Summary
  3. Dataset Reference
  4. Preprocessing Configuration
  5. Model Architecture
  6. Training Configuration
  7. Training History
  8. Feature Extraction
  9. Dimensionality Reduction
  10. Clustering / Prediction / Analysis
  11. Evaluation
  12. Execution Environment
  13. Artifacts & Reproducibility
  14. Limitations & Notes

Reuses the shared `ArtifactRegistryService` and `reporting.identifiers` helpers so
identifiers, NPZ inspections, SHA-256 digests, and discrepancies match the companion
Computational Methods & Provenance Report 1:1.

Supports selectable English (`en`) and Turkish (`tr`) localized rendering and works
retroactively on historical SignalML SQLite/NPZ records as well as enriched new runs.
"""

from __future__ import annotations

import math
import numbers
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.core.config import resolve_storage_path
from app.core.database import get_db_connection
from app.core.responses import sanitize_for_json
from app.services.lineage_service import LineageService
from app.services.reporting.artifact_registry import ArtifactRegistryService
from app.services.reporting.identifiers import (
    REPORT_SCHEMA_VERSION,
    format_md_cell,
    format_size_bytes,
    format_tensor_shape,
    make_artifact_id,
    make_experiment_id,
    make_provenance_report_id,
    normalize_lang,
    safe_json_loads,
    sha256_file,
    sha256_json,
    stage_label,
    utc_now_iso,
)


EXPERIMENT_REPORT_TYPE = "ml_experiment_record"

SECTION_KEYS: Tuple[str, ...] = (
    "experiment_identification",
    "executive_summary",
    "dataset_reference",
    "preprocessing_configuration",
    "model_architecture",
    "training_configuration",
    "training_history",
    "feature_extraction",
    "dimensionality_reduction",
    "analysis_results",
    "evaluation",
    "execution_environment",
    "artifacts_and_reproducibility",
    "limitations_and_notes",
)

SECTION_TITLES: Dict[str, Dict[str, str]] = {
    "en": {
        "experiment_identification": "1. Experiment Identification",
        "executive_summary": "2. Executive Summary",
        "dataset_reference": "3. Dataset Reference",
        "preprocessing_configuration": "4. Preprocessing Configuration",
        "model_architecture": "5. Model Architecture",
        "training_configuration": "6. Training Configuration",
        "training_history": "7. Training History",
        "feature_extraction": "8. Feature Extraction",
        "dimensionality_reduction": "9. Dimensionality Reduction",
        "analysis_results": "10. Clustering / Prediction / Analysis",
        "evaluation": "11. Evaluation",
        "execution_environment": "12. Execution Environment",
        "artifacts_and_reproducibility": "13. Artifacts & Reproducibility",
        "limitations_and_notes": "14. Limitations & Notes",
    },
    "tr": {
        "experiment_identification": "1. Deney Kimliği (Experiment Identification)",
        "executive_summary": "2. Yönetici Özeti (Executive Summary)",
        "dataset_reference": "3. Veri Seti Referansı (Dataset Reference)",
        "preprocessing_configuration": "4. Ön İşleme Yapılandırması (Preprocessing Configuration)",
        "model_architecture": "5. Model Mimarisi (Model Architecture)",
        "training_configuration": "6. Eğitim Yapılandırması (Training Configuration)",
        "training_history": "7. Eğitim Geçmişi (Training History)",
        "feature_extraction": "8. Özellik Çıkarımı (Feature Extraction)",
        "dimensionality_reduction": "9. Boyut İndirgeme (Dimensionality Reduction)",
        "analysis_results": "10. Kümeleme / Tahmin / Analiz (Clustering / Prediction / Analysis)",
        "evaluation": "11. Değerlendirme (Evaluation)",
        "execution_environment": "12. Çalışma Ortamı (Execution Environment)",
        "artifacts_and_reproducibility": "13. Artefaktlar ve Tekrarlanabilirlik (Artifacts & Reproducibility)",
        "limitations_and_notes": "14. Sınırlılıklar ve Notlar (Limitations & Notes)",
    },
}

_METRIC_METHOD_DESCRIPTIONS: Dict[str, Dict[str, str]] = {
    "en": {
        "silhouette_score": "Mean Silhouette Coefficient (b - a) / max(a, b); higher is better [-1, 1]",
        "silhouette_score_excl_noise": "Mean Silhouette Coefficient excluding noise (-1) samples",
        "silhouette_score_incl_noise": "Mean Silhouette Coefficient including noise (-1) samples",
        "davies_bouldin_index": "Davies-Bouldin Index (average max intra/inter scatter ratio); lower is better",
        "calinski_harabasz_score": "Calinski-Harabasz Variance Ratio Criterion; higher is better",
        "dbcv_score": "Density-Based Clustering Validation (DBCV) via mutual reachability MST; higher is better [-1, 1]",
        "cdbw_score": "CDbw (Composing Density Between and Within clusters); higher is better",
        "s_dbw_score": "S_Dbw validity index (intra scatter + inter-cluster density); lower is better",
        "dunn_index": "Dunn Index (min inter-cluster distance / max intra-cluster diameter); higher is better",
        "xie_beni_index": "Xie-Beni Index (compactness / min squared centroid separation); lower is better",
        "pbm_index": "PBM Index (Pakhira-Bandyopadhyay-Maulik); higher is better",
        "inertia_wcss": "Within-Cluster Sum of Squared Distances (WCSS / Inertia); lower is better",
        "mean_intra_distance": "Mean Euclidean distance of samples to their assigned cluster centroid",
        "noise_ratio": "Fraction of samples assigned to noise label (-1)",
        "adjusted_rand_index": "Adjusted Rand Index (ARI) vs ground truth labels; 1.0 = exact match",
        "normalized_mutual_info": "Normalized Mutual Information (NMI) vs ground truth labels [0, 1]",
        "accuracy": "Classification accuracy (correct predictions / total samples)",
        "val_accuracy": "Validation classification accuracy",
        "precision": "Precision score (weighted/macro as configured)",
        "recall": "Recall score (weighted/macro as configured)",
        "f1_score": "F1 harmonic mean of precision and recall",
        "loss": "Training/evaluation loss value",
        "val_loss": "Validation loss value",
        "mse": "Mean Squared Error: mean((y_true - y_pred)^2)",
        "mae": "Mean Absolute Error: mean(|y_true - y_pred|)",
        "rmse": "Root Mean Squared Error: sqrt(MSE)",
        "r2": "Coefficient of Determination (R^2)",
    },
    "tr": {
        "silhouette_score": "Ortalama Silhouette Katsayısı (b - a) / max(a, b); yüksek değer daha iyidir [-1, 1]",
        "silhouette_score_excl_noise": "Gürültü (-1) örnekleri hariç Ortalama Silhouette Katsayısı",
        "silhouette_score_incl_noise": "Gürültü (-1) örnekleri dahil Ortalama Silhouette Katsayısı",
        "davies_bouldin_index": "Davies-Bouldin İndeksi (küme içi/arası dağılım oranı); düşük değer daha iyidir",
        "calinski_harabasz_score": "Calinski-Harabasz Varyans Oranı Kriteri; yüksek değer daha iyidir",
        "dbcv_score": "Yoğunluk Tabanlı Kümeleme Doğrulama (DBCV, karşılıklı erişilebilirlik MST); yüksek daha iyi [-1, 1]",
        "cdbw_score": "CDbw (Kümeler arası ve içi yoğunluk kompozisyonu); yüksek değer daha iyidir",
        "s_dbw_score": "S_Dbw geçerlilik indeksi (küme içi saçılım + kümeler arası yoğunluk); düşük daha iyidir",
        "dunn_index": "Dunn İndeksi (min kümeler arası mesafe / maks küme içi çap); yüksek değer daha iyidir",
        "xie_beni_index": "Xie-Beni İndeksi (sıkılık / min merkez ayrımı karesi); düşük değer daha iyidir",
        "pbm_index": "PBM İndeksi (Pakhira-Bandyopadhyay-Maulik); yüksek değer daha iyidir",
        "inertia_wcss": "Küme İçi Kareler Toplamı (WCSS / Inertia); düşük değer daha iyidir",
        "mean_intra_distance": "Örneklerin atandıkları küme merkezine ortalama Öklid mesafesi",
        "noise_ratio": "Gürültü (-1) etiketi alan örneklerin oranı",
        "adjusted_rand_index": "Düzeltilmiş Rand İndeksi (ARI, gerçek etiketlere göre); 1.0 = tam eşleşme",
        "normalized_mutual_info": "Normalize Karşılıklı Bilgi (NMI, gerçek etiketlere göre) [0, 1]",
        "accuracy": "Sınıflandırma doğruluğu (doğru tahmin / toplam örnek)",
        "val_accuracy": "Doğrulama sınıflandırma doğruluğu",
        "precision": "Kesinlik (Precision) skoru",
        "recall": "Duyarlılık (Recall) skoru",
        "f1_score": "F1 skoru (kesinlik ve duyarlılığın harmonik ortalaması)",
        "loss": "Eğitim/değerlendirme kayıp değeri",
        "val_loss": "Doğrulama kayıp değeri",
        "mse": "Ortalama Kare Hata (MSE): ortalama((y_gerçek - y_tahmin)^2)",
        "mae": "Ortalama Mutlak Hata (MAE): ortalama(|y_gerçek - y_tahmin|)",
        "rmse": "Kök Ortalama Kare Hata (RMSE): sqrt(MSE)",
        "r2": "Belirtme Katsayısı (R^2)",
    },
}

_HIGHER_IS_BETTER_TOKENS = ("acc", "f1", "auc", "precision", "recall", "r2", "score")
_CLUSTERING_PRIMARY_PRIORITY = (
    "silhouette_score",
    "silhouette_score_excl_noise",
    "dbcv_score",
    "calinski_harabasz_score",
    "davies_bouldin_index",
)
_TRAINING_PRIMARY_PRIORITY: Dict[str, Tuple[str, ...]] = {
    "classification": ("accuracy", "f1_score", "precision", "recall", "loss"),
    "regression": ("r2", "rmse", "mae", "mse", "loss"),
    "autoencoder": ("mse", "mae", "rmse", "loss"),
    "reconstruction": ("mse", "mae", "rmse", "loss"),
    "anomaly_detection": ("f1_score", "precision", "recall", "accuracy", "mse", "mae", "loss"),
}
_DEFAULT_TRAINING_PRIMARY_PRIORITY = ("accuracy", "f1_score", "r2", "rmse", "mae", "mse", "loss")


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    if not isinstance(val, numbers.Real):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError, OverflowError):
        return False


def _to_clean_number(val: Any) -> Any:
    if isinstance(val, numbers.Integral) and not isinstance(val, bool):
        return int(val)
    return float(val)


def _is_higher_better_metric(name: str) -> bool:
    low = str(name or "").lower()
    if "loss" in low or "error" in low or low in ("mse", "mae", "rmse"):
        return False
    return any(tok in low for tok in _HIGHER_IS_BETTER_TOKENS)


def _fetch_rows_by_id(conn: Any, table: str, ids: List[str]) -> Dict[str, Dict[str, Any]]:
    unique_ids = list(dict.fromkeys(str(i) for i in ids if i))
    if not unique_ids:
        return {}
    placeholders = ",".join("?" for _ in unique_ids)
    rows = conn.execute(
        f"SELECT * FROM {table} WHERE id IN ({placeholders})",
        tuple(unique_ids),
    ).fetchall()
    return {str(r["id"]): dict(r) for r in rows}


def _derive_training_history_summary(
    tr_row: Dict[str, Any],
    cfg: Dict[str, Any],
    hist: Dict[str, Any],
    eval_res: Dict[str, Any],
) -> Dict[str, Any]:
    persisted = eval_res.get("training_summary") if isinstance(eval_res.get("training_summary"), dict) else {}
    metric_keys = [k for k, v in (hist or {}).items() if isinstance(v, list) and len(v) > 0]
    completed_epochs = int(
        persisted.get("completed_epochs")
        if persisted.get("completed_epochs") is not None
        else max((len(hist[k]) for k in metric_keys), default=0)
    )
    configured_epochs = (
        persisted.get("configured_epochs")
        if persisted.get("configured_epochs") is not None
        else cfg.get("epochs")
    )
    status = str(tr_row.get("status") or "unknown").lower()

    stop_reason = persisted.get("stop_reason")
    if not stop_reason:
        if status == "stopped":
            stop_reason = "user_cancelled"
        elif status == "failed":
            stop_reason = "failed"
        elif bool(cfg.get("early_stopping")) and configured_epochs is not None and completed_epochs < int(configured_epochs):
            stop_reason = "early_stopping"
        elif completed_epochs > 0:
            stop_reason = "completed_all_epochs"
        else:
            stop_reason = status

    best_metric_name = persisted.get("best_metric_name")
    best_epoch = persisted.get("best_epoch")
    best_metric_value = persisted.get("best_metric_value")
    if best_epoch is None and metric_keys:
        monitor_key = "val_loss" if "val_loss" in metric_keys else ("loss" if "loss" in metric_keys else metric_keys[0])
        maximize = _is_higher_better_metric(monitor_key)
        vals = hist.get(monitor_key) or []
        best_idx: Optional[int] = None
        best_val: Optional[float] = None
        for idx, val in enumerate(vals, 1):
            if not _is_finite_number(val):
                continue
            fv = float(val)
            is_better = best_val is None or (fv > best_val if maximize else fv < best_val)
            if is_better:
                best_val = fv
                best_idx = idx
        best_metric_name = monitor_key
        best_epoch = best_idx
        best_metric_value = round(best_val, 6) if best_val is not None else None

    epochs_table: List[Dict[str, Any]] = []
    for ep_idx in range(completed_epochs):
        row: Dict[str, Any] = {"epoch": ep_idx + 1}
        for mk in metric_keys:
            vals = hist[mk]
            if ep_idx < len(vals):
                row[mk] = vals[ep_idx]
        epochs_table.append(row)

    final_metrics = {mk: hist[mk][-1] for mk in metric_keys if hist[mk]}
    elapsed = persisted.get("elapsed_seconds")
    if elapsed is None and tr_row.get("created_at") and tr_row.get("finished_at"):
        try:
            t0 = datetime.fromisoformat(str(tr_row["created_at"]).replace("Z", "+00:00"))
            t1 = datetime.fromisoformat(str(tr_row["finished_at"]).replace("Z", "+00:00"))
            elapsed = round(max(0.0, (t1 - t0).total_seconds()), 3)
        except Exception:
            elapsed = None

    restore_best = bool(
        persisted.get("restore_best_weights")
        if persisted.get("restore_best_weights") is not None
        else cfg.get("restore_best_weights", True)
    )
    weight_selection = persisted.get("weight_selection") or ("best_epoch" if restore_best else "final_epoch")
    weights_epoch = persisted.get("weights_epoch")
    if weights_epoch is None:
        weights_epoch = best_epoch if weight_selection == "best_epoch" else (completed_epochs or None)

    return {
        "training_run_id": str(tr_row["id"]),
        "model_id": str(tr_row.get("model_id") or ""),
        "status": str(tr_row.get("status") or "unknown"),
        "configured_epochs": configured_epochs,
        "completed_epochs": completed_epochs,
        "stop_reason": stop_reason,
        "best_epoch": best_epoch,
        "best_metric_name": best_metric_name,
        "best_metric_value": best_metric_value,
        "weight_selection": weight_selection,
        "weights_epoch": weights_epoch,
        "weights_reset_before_training": bool(persisted.get("weights_reset_before_training", cfg.get("reset_weights", False))),
        "metric_names": metric_keys,
        "epochs_table": epochs_table,
        "final_metrics": final_metrics,
        "elapsed_seconds": elapsed,
        "created_at": tr_row.get("created_at"),
        "finished_at": tr_row.get("finished_at"),
    }


def _collect_live_environment() -> Dict[str, Any]:
    try:
        from app.services.environment_info import collect_execution_environment

        return collect_execution_environment()
    except Exception:
        import os
        import platform
        import sys

        return {
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "python": {
                "version": platform.python_version(),
                "implementation": platform.python_implementation(),
                "executable": sys.executable,
            },
            "os": {
                "system": platform.system(),
                "release": platform.release(),
                "machine": platform.machine(),
                "platform": platform.platform(),
            },
            "hardware": {"cpu_count": os.cpu_count(), "cpu_model": platform.processor(), "ram_total_gb": None},
            "gpu_cuda": {
                "gpu_available": False,
                "gpu_count": 0,
                "gpu_devices": [],
                "cuda_version": None,
                "cudnn_version": None,
            },
            "libraries": {},
        }


def _parse_cluster_label_map_from_npz(npz: Any) -> Dict[str, str]:
    """Safely extract `cluster_label_map_json` from an open `.npz` archive."""
    if npz is None or "cluster_label_map_json" not in getattr(npz, "files", ()):
        return {}
    try:
        raw_item = npz["cluster_label_map_json"].item()
        if isinstance(raw_item, (bytes, np.bytes_)):
            raw_item = raw_item.decode("utf-8", errors="replace")
        parsed = safe_json_loads(str(raw_item), {})
        if isinstance(parsed, dict):
            return {
                str(k): str(v).strip()
                for k, v in parsed.items()
                if v is not None and str(v).strip()
            }
    except Exception:
        pass
    return {}


def _is_noise_cluster_label(cluster_id: int, mapped_token: Optional[str] = None) -> bool:
    """
    Determine whether a cluster label represents noise.
    Exact `Noise` / `Gürültü` or hierarchical `*.Noise` (e.g. `Noise.Noise`, `0.Noise`)
    are noise, while sub-clusters discovered inside Noise (e.g. `Noise.0`) are valid clusters.
    """
    if mapped_token is not None and str(mapped_token).strip():
        tok = str(mapped_token).strip().lower()
        return tok in ("noise", "noise (-1)", "gürültü", "gürültü (-1)") or tok.endswith(".noise")
    return int(cluster_id) == -1


def _format_cluster_display_label(
    cluster_id: int,
    label_map: Optional[Dict[str, str]] = None,
) -> Tuple[str, str, bool]:
    """
    Resolve canonical `(label, display_token, is_noise)` for an internal integer cluster ID
    using `cluster_label_map_json` (matching Clustering & Cluster Analysis UI 1-to-1).
    """
    cid = int(cluster_id)
    mapped = ""
    if isinstance(label_map, dict):
        raw_val = label_map.get(str(cid))
        if raw_val is not None:
            mapped = str(raw_val).strip()

    is_noise = _is_noise_cluster_label(cid, mapped or None)
    if mapped:
        if mapped.lower() == "noise":
            return "Noise (-1)", "Noise", True
        return f"Cluster {mapped}", mapped, is_noise
    if cid == -1:
        return "Noise (-1)", "Noise", True
    return f"Cluster {cid}", str(cid), False


def _compute_cluster_signal_profiles(clustering_id: str) -> Dict[str, Any]:
    """Compute per-cluster signal summary statistics and downsampled mean/SD waveforms."""
    for signal_source in ("raw", "active"):
        try:
            aligned = LineageService.align_clustering_to_dataset(
                clustering_id=clustering_id,
                signal_source=signal_source,
            )
            signals = np.asarray(aligned["aligned_signals"], dtype=np.float64)
            labels = np.asarray(aligned["cluster_labels"], dtype=np.int64).reshape(-1)
            label_map = (aligned.get("lineage_meta") or {}).get("cluster_label_map") or {}
            matched_mask = aligned.get("matched_mask")
            if matched_mask is not None:
                mask = np.asarray(matched_mask, dtype=bool).reshape(-1)
                if len(mask) == len(labels) and len(mask) == signals.shape[0]:
                    signals = signals[mask]
                    labels = labels[mask]

            if signals.ndim != 2 or signals.shape[0] == 0 or signals.shape[1] == 0:
                continue

            sig_len = int(signals.shape[1])
            if sig_len <= 256:
                x_idx = np.arange(sig_len, dtype=np.int64)
            else:
                x_idx = np.linspace(0, sig_len - 1, 256, dtype=np.int64)

            all_cids = sorted({int(c) for c in np.unique(labels)})
            profiles: List[Dict[str, Any]] = []
            for c in all_cids:
                disp_label, disp_token, is_noise = _format_cluster_display_label(c, label_map)
                x_c = signals[labels == c]
                n_c = int(x_c.shape[0])
                if n_c == 0:
                    continue
                m = np.mean(x_c, axis=1)
                r = np.sqrt(np.mean(x_c ** 2, axis=1))
                p = np.max(np.abs(x_c), axis=1)
                mean_wf_full = np.mean(x_c, axis=0)
                std_wf_full = np.std(x_c, axis=0)
                x_sub = x_c[:, x_idx]
                median_wf_sub = np.median(x_sub, axis=0)
                from app.services.clustering_service import ClusteringService
                mode_wf_sub = ClusteringService._compute_pointwise_mode(x_sub)
                profiles.append({
                    "cluster_id": int(c),
                    "label": disp_label,
                    "display_token": disp_token,
                    "is_noise": bool(is_noise),
                    "sample_count": n_c,
                    "mean_val": float(np.mean(m)),
                    "mean_val_std": float(np.std(m)),
                    "rms_mean": float(np.mean(r)),
                    "rms_std": float(np.std(r)),
                    "peak_abs_mean": float(np.mean(p)),
                    "peak_abs_std": float(np.std(p)),
                    "min_val": float(np.min(x_c)),
                    "max_val": float(np.max(x_c)),
                    "peak_index": int(np.argmax(np.abs(mean_wf_full))),
                    "mean_waveform": [round(float(x), 6) for x in mean_wf_full[x_idx]],
                    "std_waveform": [round(float(x), 6) for x in std_wf_full[x_idx]],
                    "median_waveform": [round(float(x), 6) for x in median_wf_sub],
                    "mode_waveform": [round(float(x), 6) for x in mode_wf_sub],
                })

            if not profiles:
                continue

            profiles.sort(key=lambda prof: (bool(prof.get("is_noise")), int(prof["cluster_id"])))

            target_ds = aligned.get("target_dataset") or {}
            return {
                "available": len(profiles) > 0,
                "signal_source_name": target_ds.get("name") or "",
                "is_root_raw": bool(target_ds.get("is_root_raw", False)),
                "signal_length": int(sig_len),
                "x_axis_indices": [int(i) for i in x_idx.tolist()],
                "profiles": profiles,
            }
        except Exception:
            continue

    return {"available": False, "profiles": []}


def _summarize_dataset_ref(entry: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not entry:
        return None
    cols = entry.get("columns") or {}
    return {
        "dataset_id": entry.get("dataset_id"),
        "artifact_id": entry.get("artifact_id"),
        "name": entry.get("name"),
        "stage_label": entry.get("stage_label"),
        "shape": entry.get("shape"),
        "dtype": entry.get("dtype"),
        "row_count": entry.get("row_count"),
        "col_count": entry.get("col_count"),
        "label_col": cols.get("label_col"),
        "data_version": entry.get("data_version"),
        "file_size_bytes": entry.get("file_size_bytes"),
        "sha256_checksum": entry.get("sha256_checksum"),
        "original_filename": entry.get("original_filename"),
    }


def _detect_task_category(
    clust_cfg_entries: List[Dict[str, Any]],
    model_arch_entries: List[Dict[str, Any]],
    training_hist_entries: List[Dict[str, Any]],
    feature_entries: List[Dict[str, Any]],
) -> str:
    if clust_cfg_entries:
        return "clustering"
    if model_arch_entries or training_hist_entries:
        if model_arch_entries:
            raw_task = str(model_arch_entries[-1].get("task_type") or "").strip().lower()
            if raw_task and raw_task not in ("unknown", "none", "null"):
                return raw_task
        return "model_training"
    if feature_entries:
        return "feature_extraction"
    return "data_preparation"


def _select_primary_metric(
    task_category: str,
    clust_eval_entries: List[Dict[str, Any]],
    training_eval_entries: List[Dict[str, Any]],
    training_hist_entries: List[Dict[str, Any]],
) -> Tuple[Optional[str], Any]:
    if task_category == "clustering" and clust_eval_entries:
        metrics = clust_eval_entries[-1].get("metrics") or {}
        for key in _CLUSTERING_PRIMARY_PRIORITY:
            if key in metrics and _is_finite_number(metrics[key]):
                return key, _to_clean_number(metrics[key])
        for key, val in metrics.items():
            if _is_finite_number(val):
                return key, _to_clean_number(val)

    if training_eval_entries:
        metrics = training_eval_entries[-1].get("metrics") or {}
        prio = _TRAINING_PRIMARY_PRIORITY.get(task_category, _DEFAULT_TRAINING_PRIMARY_PRIORITY)
        for key in prio:
            if key in metrics and _is_finite_number(metrics[key]):
                return key, _to_clean_number(metrics[key])
        for key, val in metrics.items():
            if _is_finite_number(val):
                return key, _to_clean_number(val)

    if training_hist_entries:
        last_hist = training_hist_entries[-1]
        bm_name = last_hist.get("best_metric_name")
        bm_val = last_hist.get("best_metric_value")
        if bm_name and _is_finite_number(bm_val):
            return str(bm_name), _to_clean_number(bm_val)

    return None, None


def _build_training_eval_scope(evaluated_on: str, split_info: Dict[str, Any], eval_res: Dict[str, Any]) -> str:
    eval_label = str(evaluated_on or "eval").strip() or "eval"
    n_eval: Any = split_info.get(f"{eval_label}_count")
    if n_eval is None:
        n_eval = eval_res.get("num_samples") if eval_res.get("num_samples") is not None else eval_res.get("n_samples")
    if n_eval is None:
        n_eval = split_info.get("eval_count")
    if _is_finite_number(n_eval):
        return f"Evaluation split: {eval_label} (N={int(float(n_eval)):,})"
    return f"Evaluation split: {eval_label}"


def _build_clustering_metric_scope(metric_key: str, num_samples: int, noise_count: int) -> str:
    n_total = max(0, int(num_samples))
    n_noise = max(0, int(noise_count))
    n_valid = max(0, n_total - n_noise)
    if metric_key == "silhouette_score_incl_noise":
        return f"Clustering feature/signal space (N={n_total:,}, including noise)"
    if metric_key == "silhouette_score_excl_noise":
        return f"Clustering feature/signal space (N={n_valid:,}, excluding noise)"
    if metric_key == "noise_ratio":
        return f"All samples (N={n_total:,})"
    if metric_key in ("adjusted_rand_index", "normalized_mutual_info"):
        return f"Ground-truth label comparison (N={n_total:,})"
    if n_noise > 0:
        return f"Clustering feature/signal space (N={n_valid:,}, excluding noise)"
    return f"Clustering feature/signal space (N={n_total:,})"


class ExperimentRecordService:
    """Assembles the modular, task-aware 14-section ML Experiment Record (JSON + Markdown)."""

    @staticmethod
    def build_experiment_record(
        entity_type: str,
        entity_id: str,
        lang: str = "en",
        include_model_artifact: bool = True,
        include_dim_reduction: bool = True,
        lineage: Optional[Dict[str, Any]] = None,
        registry: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        norm_lang = normalize_lang(lang)
        is_tr = norm_lang == "tr"
        if lineage is None:
            lineage = LineageService.get_entity_lineage(
                entity_type=entity_type,
                entity_id=entity_id,
                lang=norm_lang,
            )

        project_id = str(lineage["project_id"])
        lineage_entity_type = str(lineage.get("entity_type") or entity_type)
        lineage_entity_id = str(lineage.get("entity_id") or entity_id)
        target_node = lineage.get("target_node") or {}
        sub_nodes: List[Dict[str, Any]] = list((lineage.get("subgraph") or {}).get("nodes") or [])
        sub_edges: List[Dict[str, Any]] = list((lineage.get("subgraph") or {}).get("edges") or [])

        experiment_id = make_experiment_id(lineage_entity_type, lineage_entity_id)
        linked_provenance_report_id = make_provenance_report_id(lineage_entity_type, lineage_entity_id)

        # Collect entity IDs in chronological subgraph order
        ds_ids = [str(n["entity_id"]) for n in sub_nodes if n.get("entity_type") == "dataset" and n.get("entity_id")]
        model_ids = [str(n["entity_id"]) for n in sub_nodes if n.get("entity_type") == "model" and n.get("entity_id")]
        run_ids = [str(n["entity_id"]) for n in sub_nodes if n.get("entity_type") == "training_run" and n.get("entity_id")]
        feat_ids = [str(n["entity_id"]) for n in sub_nodes if n.get("entity_type") == "feature" and n.get("entity_id")]
        clust_ids = [str(n["entity_id"]) for n in sub_nodes if n.get("entity_type") == "clustering" and n.get("entity_id")]
        export_ids = [str(n["entity_id"]) for n in sub_nodes if n.get("entity_type") == "export" and n.get("entity_id")]

        # Load DB rows once for all entities in subgraph
        with get_db_connection() as conn:
            proj_row = conn.execute(
                "SELECT id, name, description FROM projects WHERE id = ?",
                (project_id,),
            ).fetchone()
            project_name = str(proj_row["name"]) if proj_row else project_id

            ds_map = _fetch_rows_by_id(conn, "datasets", ds_ids)
            model_map = _fetch_rows_by_id(conn, "models", model_ids)
            run_map = _fetch_rows_by_id(conn, "training_runs", run_ids)
            feat_map = _fetch_rows_by_id(conn, "features", feat_ids)
            clust_map = _fetch_rows_by_id(conn, "clusterings", clust_ids)
            export_map = _fetch_rows_by_id(conn, "exports", export_ids)

        db_maps = {
            "datasets": ds_map,
            "models": model_map,
            "training_runs": run_map,
            "features": feat_map,
            "clusterings": clust_map,
            "exports": export_map,
        }

        # Reuse shared ArtifactRegistryService so NPZ inspections, SHA-256 digests,
        # and discrepancies are computed ONCE and match the Provenance Report 1:1.
        if registry is None:
            registry = ArtifactRegistryService.build_registry(lineage, db_maps=db_maps)
        if not isinstance(registry, dict):
            registry = {
                "schema_version": REPORT_SCHEMA_VERSION,
                "project_id": project_id,
                "experiment_id": experiment_id,
                "provenance_report_id": linked_provenance_report_id,
                "summary": {},
                "artifacts": [],
                "discrepancies": [],
                "dataset_inspections": {},
            }

        reg_summary: Dict[str, Any] = dict(registry.get("summary") or {})
        reg_artifacts: List[Dict[str, Any]] = list(registry.get("artifacts") or [])
        reg_discrepancies: List[Dict[str, Any]] = list(registry.get("discrepancies") or [])
        dataset_inspections: Dict[str, Dict[str, Any]] = dict(registry.get("dataset_inspections") or {})

        reg_art_by_entity: Dict[Tuple[str, str], Dict[str, Any]] = {
            (str(a.get("entity_type") or ""), str(a.get("entity_id") or "")): a
            for a in reg_artifacts
            if a.get("entity_type") and a.get("entity_id")
        }

        node_by_entity: Dict[Tuple[str, str], Dict[str, Any]] = {
            (str(n.get("entity_type")), str(n.get("entity_id"))): n for n in sub_nodes
        }

        parent_ds_by_child: Dict[str, str] = {}
        for e in sub_edges:
            src = str(e.get("source") or "")
            tgt = str(e.get("target") or "")
            if src.startswith("dataset:") and tgt.startswith("dataset:"):
                parent_ds_by_child[tgt.split(":", 1)[1]] = src.split(":", 1)[1]

        saved_feat_ds_by_feat: Dict[str, str] = {}
        for ds_id in ds_ids:
            drow = ds_map.get(ds_id)
            if not drow:
                continue
            dmeta = safe_json_loads(drow.get("metadata_json"), {})
            if isinstance(dmeta, dict):
                sfid = str(dmeta.get("source_feature_id") or dmeta.get("feature_id") or "").strip()
                if sfid:
                    saved_feat_ds_by_feat[sfid] = ds_id

        # ------------------------------------------------------------------
        # Section 3: Dataset Reference (reusing registry inspections)
        # ------------------------------------------------------------------
        dataset_entries: List[Dict[str, Any]] = []
        ds_checksums: Dict[str, Optional[str]] = {}
        for ds_id in ds_ids:
            drow = ds_map.get(ds_id)
            if not drow:
                continue
            dmeta = safe_json_loads(drow.get("metadata_json"), {})
            if not isinstance(dmeta, dict):
                dmeta = {}
            nd = node_by_entity.get(("dataset", ds_id), {})
            nk = str(nd.get("node_kind") or "raw_dataset")
            art_entry = reg_art_by_entity.get(("dataset", ds_id)) or {}
            art_id = str(art_entry.get("artifact_id") or make_artifact_id("dataset", ds_id))

            npz_info = dataset_inspections.get(ds_id)
            if npz_info is None:
                npz_path = ArtifactRegistryService.resolve_dataset_path(drow)
                npz_info = ArtifactRegistryService.inspect_dataset_npz(npz_path)

            ds_checksums[ds_id] = npz_info.get("sha256_checksum") or art_entry.get("sha256")

            cols_raw = dmeta.get("columns") if isinstance(dmeta.get("columns"), list) else []
            seq_cols = (
                (dmeta.get("pipeline_state") or {}).get("sequence_columns")
                if isinstance(dmeta.get("pipeline_state"), dict)
                else None
            ) or dmeta.get("sequence_columns") or []
            schema_cols = (
                (dmeta.get("schema_config") or {}).get("columns")
                if isinstance(dmeta.get("schema_config"), dict)
                else {}
            )
            extra_roles: Dict[str, str] = {}
            if isinstance(schema_cols, dict):
                for cname, ccfg in schema_cols.items():
                    if isinstance(ccfg, dict) and ccfg.get("role") not in (None, "input"):
                        extra_roles[str(cname)] = str(ccfg.get("role"))

            arr_shape = npz_info.get("array_shape")
            row_count = int(drow.get("row_count") or 0)
            col_count = int(drow.get("col_count") or 0)
            shape_str = (
                " × ".join(str(x) for x in arr_shape)
                if isinstance(arr_shape, list) and arr_shape
                else f"{row_count} × {col_count}"
            )
            dataset_entries.append({
                "dataset_id": ds_id,
                "artifact_id": art_id,
                "name": str(drow.get("name") or ds_id),
                "node_kind": nk,
                "stage_label": stage_label(nk, norm_lang),
                "shape": shape_str,
                "array_shape": arr_shape,
                "row_count": row_count,
                "col_count": col_count,
                "dtype": npz_info.get("dtype"),
                "columns": {
                    "count": len(cols_raw) if cols_raw else col_count,
                    "sample_columns": [str(c) for c in cols_raw[:20]],
                    "sequence_column_count": len(seq_cols) if isinstance(seq_cols, list) else col_count,
                    "label_col": drow.get("label_col"),
                    "extra_columns_roles": extra_roles,
                },
                "missing_values": npz_info.get("missing_values") or {},
                "data_version": f"{ds_id[:8]}@{drow.get('created_at') or ''}",
                "file_size_bytes": npz_info.get("file_size_bytes"),
                "sha256_checksum": ds_checksums[ds_id],
                "original_filename": dmeta.get("original_filename"),
                "file_exists": bool(art_entry.get("file_exists", npz_info.get("file_exists", False))),
                "integrity_status": art_entry.get("integrity_status"),
            })

        # ------------------------------------------------------------------
        # Section 4: Preprocessing Configuration + seed/synthetic tracking
        # ------------------------------------------------------------------
        preproc_stages: List[Dict[str, Any]] = []
        random_seeds: List[Dict[str, Any]] = []
        synthetic_warnings: List[Dict[str, Any]] = []
        order_idx = 0
        for ds_id in ds_ids:
            nd = node_by_entity.get(("dataset", ds_id), {})
            nk = str(nd.get("node_kind") or "raw_dataset")
            if nk in ("raw_dataset", "feature_dataset"):
                continue
            drow = ds_map.get(ds_id) or {}
            dmeta = safe_json_loads(drow.get("metadata_json"), {})
            if not isinstance(dmeta, dict):
                dmeta = {}
            order_idx += 1
            stage_steps: List[Dict[str, Any]] = []
            stage_params: Dict[str, Any] = {}
            if nk in ("signal_processing", "signal_processed"):
                raw_steps = dmeta.get("pipeline") or (nd.get("params") or {}).get("pipeline_steps") or []
                for s_i, st in enumerate(raw_steps, 1):
                    if isinstance(st, dict):
                        stage_steps.append({
                            "order": s_i,
                            "operation": str(st.get("op") or st.get("name") or st.get("type") or "op"),
                            "params": st.get("params") if isinstance(st.get("params"), dict) else {
                                k: v for k, v in st.items() if k not in ("op", "name", "type")
                            },
                        })
            elif nk == "split":
                stage_params = dmeta.get("split_info") or (nd.get("params") or {}).get("split_info") or {}
            elif nk in ("balance", "balanced"):
                stage_params = dmeta.get("balance_info") or (nd.get("params") or {}).get("balance_info") or {}
            elif nk in ("shuffle", "shuffled"):
                stage_params = dmeta.get("shuffle_info") or (nd.get("params") or {}).get("shuffle_info") or {}
            else:
                stage_params = nd.get("params") if isinstance(nd.get("params"), dict) else {}

            stage_name = str(drow.get("name") or nd.get("label") or ds_id)
            if isinstance(stage_params, dict):
                sp_seed = stage_params.get("seed")
                if sp_seed is None:
                    sp_seed = stage_params.get("random_state")
                if sp_seed is not None:
                    random_seeds.append({
                        "stage": f"{stage_label(nk, norm_lang)}: {stage_name}",
                        "seed": sp_seed,
                    })
                if nk in ("balance", "balanced"):
                    raw_synth = stage_params.get("n_synthetic")
                    if _is_finite_number(raw_synth) and int(float(raw_synth)) > 0:
                        synthetic_warnings.append({
                            "stage_name": stage_name,
                            "dataset_id": ds_id,
                            "n_synthetic": int(float(raw_synth)),
                            "split_recommended": bool(stage_params.get("split_recommended_before_balancing")),
                        })

            preproc_stages.append({
                "order": order_idx,
                "node_kind": nk,
                "stage_label": stage_label(nk, norm_lang),
                "name": stage_name,
                "input_dataset_id": parent_ds_by_child.get(ds_id),
                "output_dataset_id": ds_id,
                "output_checksum": ds_checksums.get(ds_id),
                "steps": stage_steps,
                "parameters": stage_params,
                "created_at": drow.get("created_at"),
            })

        # ------------------------------------------------------------------
        # Section 5: Model Architecture & Model Artifact metadata
        # ------------------------------------------------------------------
        model_arch_entries: List[Dict[str, Any]] = []
        model_artifact_entries: List[Dict[str, Any]] = []
        model_arch_by_id: Dict[str, Dict[str, Any]] = {}
        for mid in model_ids:
            mrow = model_map.get(mid)
            if not mrow:
                continue
            arch = LineageService._extract_model_architecture(mrow)
            cleaned_input_shapes = format_tensor_shape(arch.get("input_shapes"))
            cleaned_output_shapes = format_tensor_shape(arch.get("output_shapes"))
            cleaned_layers: List[Dict[str, Any]] = []
            for ly in arch.get("architecture_layers") or []:
                ly_copy = dict(ly)
                if "input_shape" in ly_copy:
                    ly_copy["input_shape"] = format_tensor_shape(ly_copy.get("input_shape"))
                if "output_shape" in ly_copy:
                    ly_copy["output_shape"] = format_tensor_shape(ly_copy.get("output_shape"))
                cleaned_layers.append(ly_copy)

            arch_entry = {
                "model_id": mid,
                "name": str(mrow.get("name") or mid),
                "task_type": str(mrow.get("task_type") or "unknown"),
                "total_params": arch["total_params"],
                "trainable_params": arch["trainable_params"],
                "non_trainable_params": arch["non_trainable_params"],
                "input_shapes": cleaned_input_shapes,
                "output_shapes": cleaned_output_shapes,
                "layer_count": arch["layer_count"],
                "layers": cleaned_layers,
                "connections": arch["connections"],
            }
            model_arch_entries.append(arch_entry)
            model_arch_by_id[mid] = arch_entry

            art_entry = reg_art_by_entity.get(("model", mid)) or {}
            art_id = str(art_entry.get("artifact_id") or make_artifact_id("model_weights", mid))
            if art_entry:
                w_exists = bool(art_entry.get("file_exists", False))
                w_size = art_entry.get("file_size_bytes")
                w_sha = art_entry.get("sha256")
            else:
                wpath = resolve_storage_path(mrow.get("weights_path"))
                w_exists = bool(wpath and wpath.exists() and wpath.is_file())
                w_size = int(wpath.stat().st_size) if (w_exists and wpath is not None) else None
                w_sha = sha256_file(wpath) if w_exists else None

            graph_obj = safe_json_loads(mrow.get("graph_json"), {})
            summary_obj = safe_json_loads(mrow.get("summary_json"), {})
            updated_at = mrow.get("updated_at") or mrow.get("created_at") or ""
            model_artifact_entries.append({
                "model_id": mid,
                "artifact_id": art_id,
                "name": str(mrow.get("name") or mid),
                "weights_path": str(mrow.get("weights_path") or ""),
                "weights_exists": w_exists,
                "weights_size_bytes": w_size,
                "weights_sha256": w_sha,
                "architecture_sha256": sha256_json(graph_obj),
                "summary_sha256": sha256_json(summary_obj),
                "version": f"{mid[:8]}@{updated_at}",
                "created_at": mrow.get("created_at"),
                "updated_at": mrow.get("updated_at"),
            })

        model_disk_sha_by_id = {m["model_id"]: m.get("weights_sha256") for m in model_artifact_entries}
        model_name_by_id = {m["model_id"]: m.get("name") for m in model_artifact_entries}
        weight_drift_warnings: List[Tuple[str, str, str, str, str]] = []
        seen_drift_keys: set = set()

        def _record_weight_drift(m_id: str, src_id: str, rec_sha: Any) -> None:
            cur_sha = model_disk_sha_by_id.get(m_id)
            if (
                isinstance(rec_sha, str)
                and rec_sha
                and isinstance(cur_sha, str)
                and cur_sha
                and str(rec_sha) != str(cur_sha)
            ):
                dkey = (m_id, src_id)
                if dkey not in seen_drift_keys:
                    seen_drift_keys.add(dkey)
                    weight_drift_warnings.append(
                        (m_id, str(model_name_by_id.get(m_id) or m_id[:8]), src_id, str(rec_sha), str(cur_sha))
                    )

        # ------------------------------------------------------------------
        # Section 6: Training Config, Section 7: Training History, Eval
        # ------------------------------------------------------------------
        training_cfg_entries: List[Dict[str, Any]] = []
        training_hist_entries: List[Dict[str, Any]] = []
        training_eval_entries: List[Dict[str, Any]] = []
        recorded_env_snapshots: List[Dict[str, Any]] = []
        missing_training_seed_ids: List[str] = []
        abnormal_training_runs: List[Tuple[str, str]] = []
        run_eval_meta: Dict[str, Dict[str, Any]] = {}
        method_desc = _METRIC_METHOD_DESCRIPTIONS[norm_lang]

        for tid in run_ids:
            tr = run_map.get(tid)
            if not tr:
                continue
            cfg = safe_json_loads(tr.get("config_json"), {})
            hist = safe_json_loads(tr.get("history_json"), {})
            eval_res = safe_json_loads(tr.get("evaluation_json"), {})
            if not isinstance(cfg, dict):
                cfg = {}
            if not isinstance(hist, dict):
                hist = {}
            if not isinstance(eval_res, dict):
                eval_res = {}

            split_info = eval_res.get("split_info") if isinstance(eval_res.get("split_info"), dict) else {}
            restore_best = bool(cfg.get("restore_best_weights", True))
            callbacks_info: List[Dict[str, Any]] = []
            if cfg.get("early_stopping"):
                callbacks_info.append({
                    "name": "EarlyStopping",
                    "patience": cfg.get("patience", 5),
                    "monitor": "val_loss" if (cfg.get("val_split") or cfg.get("val_dataset_id")) else "loss",
                    "restore_best_weights": restore_best,
                })
            if cfg.get("frozen_layers"):
                callbacks_info.append({
                    "name": "FrozenLayers",
                    "layers": cfg.get("frozen_layers"),
                })

            tr_seed = cfg.get("seed")
            if tr_seed is not None:
                random_seeds.append({"stage": f"training_run:{tid[:8]}", "seed": tr_seed})
            else:
                missing_training_seed_ids.append(tid)

            training_cfg_entries.append({
                "training_run_id": tid,
                "model_id": str(tr.get("model_id") or ""),
                "dataset_id": str(tr.get("dataset_id") or ""),
                "loss": cfg.get("loss") or "auto",
                "loss_weights": cfg.get("loss_weights"),
                "optimizer": cfg.get("optimizer") or "adam",
                "learning_rate": cfg.get("learning_rate"),
                "batch_size": cfg.get("batch_size"),
                "epochs": cfg.get("epochs"),
                "seed": tr_seed,
                "shuffle": cfg.get("shuffle"),
                "metrics": cfg.get("metrics"),
                "restore_best_weights": restore_best,
                "weight_selection": "best_epoch" if restore_best else "final_epoch",
                "resume": bool(cfg.get("resume", False)),
                "reset_weights": bool(cfg.get("reset_weights", False)),
                "idec_mode": bool(cfg.get("idec_mode", False)),
                "callbacks": callbacks_info,
                "split_configuration": {
                    "val_split": cfg.get("val_split"),
                    "test_split": cfg.get("test_split"),
                    "val_dataset_id": cfg.get("val_dataset_id"),
                    "test_dataset_id": cfg.get("test_dataset_id"),
                    "split_info": split_info,
                    "split_indices": split_info.get("split_indices"),
                },
            })

            hist_summary = _derive_training_history_summary(tr, cfg, hist, eval_res)
            training_hist_entries.append(hist_summary)

            status_low = str(tr.get("status") or "unknown").strip().lower()
            if status_low in ("stopped", "failed"):
                abnormal_training_runs.append((tid, status_low))

            # Strictly finite numeric evaluation metrics only (never fabricate or emit NaN/Inf)
            scalar_eval = {
                k: _to_clean_number(v)
                for k, v in eval_res.items()
                if k not in ("split_info", "training_summary", "execution_environment", "evaluated_on", "num_samples", "n_samples")
                and _is_finite_number(v)
            }
            evaluated_on = str(eval_res.get("evaluated_on") or split_info.get("evaluated_on") or "eval")
            run_eval_meta[tid] = {
                "evaluated_on": evaluated_on,
                "metrics": scalar_eval,
                "final_metrics": {
                    k: _to_clean_number(v)
                    for k, v in (hist_summary.get("final_metrics") or {}).items()
                    if _is_finite_number(v)
                },
            }
            if scalar_eval:
                scope_str = _build_training_eval_scope(evaluated_on, split_info, eval_res)
                metric_methods = {k: method_desc.get(k, k) for k in scalar_eval}
                metric_rows = [
                    {
                        "metric": k,
                        "value": v,
                        "method": metric_methods[k],
                        "scope": scope_str,
                    }
                    for k, v in scalar_eval.items()
                ]
                training_eval_entries.append({
                    "training_run_id": tid,
                    "dataset_id": str(tr.get("dataset_id") or ""),
                    "evaluated_on": evaluated_on,
                    "evaluated_at": tr.get("finished_at") or tr.get("created_at"),
                    "scope": scope_str,
                    "metrics": scalar_eval,
                    "metric_methods": metric_methods,
                    "metric_rows": metric_rows,
                })

            if isinstance(eval_res.get("execution_environment"), dict):
                recorded_env_snapshots.append({
                    "source_type": "training_run",
                    "source_id": tid,
                    "environment": eval_res["execution_environment"],
                })

        # ------------------------------------------------------------------
        # Section 8: Feature Extraction (reusing registry digests)
        # ------------------------------------------------------------------
        feature_entries: List[Dict[str, Any]] = []
        for fid in feat_ids:
            frow = feat_map.get(fid)
            if not frow:
                continue
            mid = str(frow.get("model_id") or "")
            art_entry = reg_art_by_entity.get(("feature", fid)) or {}
            art_id = str(art_entry.get("artifact_id") or make_artifact_id("feature_matrix", fid))
            if art_entry:
                f_size = art_entry.get("file_size_bytes")
                f_sha = art_entry.get("sha256")
            else:
                fpath = resolve_storage_path(frow.get("file_path"))
                f_size = int(fpath.stat().st_size) if (fpath and fpath.exists()) else None
                f_sha = sha256_file(fpath)

            f_run_id = frow.get("training_run_id")
            f_w_sha = frow.get("model_weights_sha256")
            _record_weight_drift(mid, fid, f_w_sha)

            feature_entries.append({
                "feature_id": fid,
                "artifact_id": art_id,
                "source_model_id": mid,
                "source_model_name": str((model_map.get(mid) or {}).get("name") or mid[:8]),
                "source_dataset_id": str(frow.get("dataset_id") or ""),
                "layer_id": str(frow.get("layer_id") or ""),
                "training_run_id": f_run_id,
                "model_weights_sha256": f_w_sha,
                "shape": safe_json_loads(frow.get("shape_json"), []),
                "sample_count": int(frow.get("sample_count") or 0),
                "feature_dim": int(frow.get("feature_dim") or 0),
                "file_path": str(frow.get("file_path") or ""),
                "file_size_bytes": f_size,
                "sha256_checksum": f_sha,
                "saved_feature_dataset_id": saved_feat_ds_by_feat.get(fid),
                "created_at": frow.get("created_at"),
            })

        # ------------------------------------------------------------------
        # Section 9: Dimensionality Reduction, Section 10: Clustering Analysis,
        # Section 11: Clustering Evaluation
        # ------------------------------------------------------------------
        dim_red_entries: List[Dict[str, Any]] = []
        clust_cfg_entries: List[Dict[str, Any]] = []
        clust_eval_entries: List[Dict[str, Any]] = []
        missing_clust_seed_ids: List[Tuple[str, str]] = []

        for cid in clust_ids:
            crow = clust_map.get(cid)
            if not crow:
                continue
            cparams = safe_json_loads(crow.get("params_json"), {})
            cmetrics = safe_json_loads(crow.get("metrics_json"), {})
            if not isinstance(cparams, dict):
                cparams = {}
            if not isinstance(cmetrics, dict):
                cmetrics = {}

            c_mid = cparams.get("model_id")
            if isinstance(c_mid, str) and c_mid:
                _record_weight_drift(c_mid, cid, cparams.get("model_weights_sha256"))

            algo = str(crow.get("algorithm") or "unknown")
            c_seed = cparams.get("seed") if cparams.get("seed") is not None else cparams.get("random_state")
            if c_seed is not None:
                random_seeds.append({"stage": f"clustering:{algo}:{cid[:8]}", "seed": c_seed})
            else:
                missing_clust_seed_ids.append((cid, algo))

            rpath = resolve_storage_path(crow.get("result_path"))
            red_method = str(cparams.get("reduction_method") or "pca")
            red_metric = cparams.get("reduction_metric")
            red_info: Dict[str, Any] = {}
            ev2: Optional[List[float]] = None
            ev3: Optional[List[float]] = None
            input_dim: Optional[int] = None
            n_comp_2d: Optional[int] = None
            n_comp_3d: Optional[int] = None
            cluster_dist_list: List[Dict[str, Any]] = []
            noise_count = 0
            noise_sample_ids_preview: List[str] = []
            num_samples = int(cmetrics.get("num_samples") or cmetrics.get("n_samples") or 0)
            cluster_label_map: Dict[str, str] = {}
            noise_cids: List[int] = []

            if rpath and rpath.exists():
                try:
                    with np.load(str(rpath), allow_pickle=False) as npz:
                        cluster_label_map = _parse_cluster_label_map_from_npz(npz)
                        if "reduction_method" in npz.files:
                            red_method = str(
                                npz["reduction_method"].item()
                                if npz["reduction_method"].ndim == 0
                                else npz["reduction_method"]
                            )
                        if "reduction_info_json" in npz.files:
                            raw_ri = (
                                npz["reduction_info_json"].item()
                                if npz["reduction_info_json"].ndim == 0
                                else str(npz["reduction_info_json"])
                            )
                            parsed_ri = safe_json_loads(raw_ri, {})
                            if isinstance(parsed_ri, dict):
                                red_info = parsed_ri
                        if "explained_variance_2d" in npz.files:
                            ev2 = [
                                round(float(x), 6)
                                for x in np.asarray(npz["explained_variance_2d"]).reshape(-1).tolist()
                                if _is_finite_number(float(x))
                            ]
                        if "explained_variance_3d" in npz.files:
                            ev3 = [
                                round(float(x), 6)
                                for x in np.asarray(npz["explained_variance_3d"]).reshape(-1).tolist()
                                if _is_finite_number(float(x))
                            ]
                        if "pca_2d" in npz.files:
                            n_comp_2d = int(npz["pca_2d"].shape[1]) if npz["pca_2d"].ndim == 2 else None
                        if "pca_3d" in npz.files:
                            n_comp_3d = int(npz["pca_3d"].shape[1]) if npz["pca_3d"].ndim == 2 else None
                        if "proj_input_matrix" in npz.files and npz["proj_input_matrix"].ndim == 2:
                            input_dim = int(npz["proj_input_matrix"].shape[1])
                        if "cluster_labels" in npz.files:
                            labels_arr = np.asarray(npz["cluster_labels"], dtype=np.int64).reshape(-1)
                            num_samples = int(len(labels_arr))
                            uniq, counts = np.unique(labels_arr, return_counts=True)
                            for u_lbl, u_cnt in zip(uniq.tolist(), counts.tolist()):
                                disp_label, disp_token, is_noise = _format_cluster_display_label(
                                    int(u_lbl), cluster_label_map
                                )
                                cluster_dist_list.append({
                                    "cluster_id": int(u_lbl),
                                    "label": disp_label,
                                    "display_token": disp_token,
                                    "is_noise": is_noise,
                                    "count": int(u_cnt),
                                    "ratio": round(float(u_cnt) / num_samples, 6) if num_samples > 0 else 0.0,
                                })
                                if is_noise:
                                    noise_count += int(u_cnt)
                                    noise_cids.append(int(u_lbl))
                            if noise_count > 0 and noise_cids:
                                noise_idxs = np.where(np.isin(labels_arr, noise_cids))[0][:25]
                                if "sample_ids" in npz.files and len(npz["sample_ids"]) == num_samples:
                                    sids = npz["sample_ids"]
                                    for ni in noise_idxs.tolist():
                                        sv = sids[ni]
                                        noise_sample_ids_preview.append(
                                            sv.decode("utf-8", errors="replace")
                                            if isinstance(sv, (bytes, np.bytes_))
                                            else str(sv)
                                        )
                                else:
                                    noise_sample_ids_preview = [str(int(ni)) for ni in noise_idxs.tolist()]
                except Exception:
                    pass

            if isinstance(red_info.get("execution_environment"), dict):
                recorded_env_snapshots.append({
                    "source_type": "clustering",
                    "source_id": cid,
                    "environment": red_info["execution_environment"],
                })

            scaler_info = red_info.get("scaler")
            if not isinstance(scaler_info, dict):
                std_applied = bool(cparams.get("standardize", False))
                scaler_info = {
                    "type": "StandardScaler" if std_applied else None,
                    "applied": std_applied,
                }

            red_params_clean = {
                k: v for k, v in red_info.items() if k not in ("scaler", "execution_environment")
            }
            for rk in ("reduction_method", "reduction_metric", "perplexity", "n_neighbors", "min_dist"):
                if rk in cparams and rk not in red_params_clean:
                    red_params_clean[rk] = cparams[rk]

            dim_red_entries.append({
                "clustering_id": cid,
                "method": red_method,
                "metric": red_metric,
                "parameters": red_params_clean,
                "scaler": scaler_info,
                "input_dim": input_dim,
                "n_components_2d": n_comp_2d or (len(ev2) if ev2 else 2),
                "n_components_3d": n_comp_3d or (len(ev3) if ev3 else 3),
                "explained_variance_2d": ev2,
                "explained_variance_3d": ev3,
                "cumulative_variance_2d": round(sum(ev2), 6) if ev2 else None,
                "cumulative_variance_3d": round(sum(ev3), 6) if ev3 else None,
            })

            valid_cluster_ids = [d["cluster_id"] for d in cluster_dist_list if not d.get("is_noise")]
            n_clusters = (
                len(valid_cluster_ids)
                if cluster_dist_list
                else cmetrics.get("n_clusters", cparams.get("n_clusters"))
            )
            noise_ratio = (
                round(float(noise_count) / num_samples, 6)
                if num_samples > 0
                else cmetrics.get("noise_ratio", 0.0)
            )
            art_entry = reg_art_by_entity.get(("clustering", cid)) or {}
            clust_cfg_entries.append({
                "clustering_id": cid,
                "artifact_id": str(art_entry.get("artifact_id") or make_artifact_id("clustering_result", cid)),
                "name": str(cparams.get("name") or f"{algo.upper()} ({cid[:8]})"),
                "run_kind": str(crow.get("run_kind") or "standard"),
                "hierarchy_depth": int(crow.get("hierarchy_depth") or 0),
                "parent_clustering_id": crow.get("parent_clustering_id"),
                "parent_clusters": safe_json_loads(crow.get("parent_clusters_json"), None),
                "algorithm": algo,
                "parameters": cparams,
                "input_data_ref": {
                    "source_type": str(crow.get("source_type") or ""),
                    "source_id": str(crow.get("source_id") or ""),
                    "num_samples": num_samples,
                    "input_dim": input_dim,
                },
                "n_clusters": n_clusters,
                "cluster_label_map": cluster_label_map,
                "cluster_labels": cluster_dist_list,
                "cluster_signal_profiles": _compute_cluster_signal_profiles(cid),
                "noise_records": {
                    "has_noise": noise_count > 0,
                    "noise_count": noise_count,
                    "noise_ratio": noise_ratio,
                    "noise_sample_ids_preview": noise_sample_ids_preview,
                },
                "created_at": crow.get("created_at"),
            })

            scalar_cmetrics = {
                k: _to_clean_number(v)
                for k, v in cmetrics.items()
                if k not in ("num_samples", "n_samples", "n_clusters") and _is_finite_number(v)
            }
            if scalar_cmetrics:
                metric_methods = {k: method_desc.get(k, k) for k in scalar_cmetrics}
                metric_rows = [
                    {
                        "metric": k,
                        "value": v,
                        "method": metric_methods[k],
                        "scope": _build_clustering_metric_scope(k, num_samples, noise_count),
                    }
                    for k, v in scalar_cmetrics.items()
                ]
                clust_eval_entries.append({
                    "clustering_id": cid,
                    "algorithm": algo,
                    "evaluation_dataset_ref": {
                        "source_type": str(crow.get("source_type") or ""),
                        "source_id": str(crow.get("source_id") or ""),
                        "num_samples": num_samples,
                    },
                    "evaluated_at": crow.get("created_at"),
                    "metrics": scalar_cmetrics,
                    "metric_methods": metric_methods,
                    "metric_rows": metric_rows,
                })

        # ------------------------------------------------------------------
        # Task Category Detection & Non-Clustering Task Analysis Entries
        # ------------------------------------------------------------------
        task_category = _detect_task_category(
            clust_cfg_entries=clust_cfg_entries,
            model_arch_entries=model_arch_entries,
            training_hist_entries=training_hist_entries,
            feature_entries=feature_entries,
        )

        task_analysis_entries: List[Dict[str, Any]] = []
        if task_category != "clustering":
            if training_cfg_entries:
                for tr_cfg in training_cfg_entries:
                    tid = tr_cfg["training_run_id"]
                    tr = run_map.get(tid) or {}
                    mid = str(tr.get("model_id") or "")
                    did = str(tr.get("dataset_id") or "")
                    mrow = model_map.get(mid) or {}
                    drow = ds_map.get(did) or {}
                    march = model_arch_by_id.get(mid) or {}
                    emeta = run_eval_meta.get(tid) or {}
                    real_eval_metrics = dict(emeta.get("metrics") or {})
                    if real_eval_metrics:
                        summary_metrics = real_eval_metrics
                        eval_on = emeta.get("evaluated_on")
                    else:
                        summary_metrics = dict(emeta.get("final_metrics") or {})
                        eval_on = "training_history_final" if summary_metrics else None

                    task_analysis_entries.append({
                        "training_run_id": tid,
                        "model_id": mid,
                        "model_name": str(mrow.get("name") or march.get("name") or mid),
                        "task_type": str(mrow.get("task_type") or march.get("task_type") or task_category),
                        "dataset_id": did,
                        "dataset_name": str(drow.get("name") or did),
                        "label_col": drow.get("label_col"),
                        "input_shape": march.get("input_shapes") or "—",
                        "output_shape": march.get("output_shapes") or "—",
                        "evaluated_on": eval_on,
                        "status": str(tr.get("status") or "unknown"),
                        "summary_metrics": summary_metrics,
                    })
            elif model_arch_entries:
                last_ds = dataset_entries[-1] if dataset_entries else {}
                for march in model_arch_entries:
                    mid = march["model_id"]
                    task_analysis_entries.append({
                        "training_run_id": None,
                        "model_id": mid,
                        "model_name": march["name"],
                        "task_type": march["task_type"],
                        "dataset_id": last_ds.get("dataset_id"),
                        "dataset_name": last_ds.get("name"),
                        "label_col": (last_ds.get("columns") or {}).get("label_col"),
                        "input_shape": march["input_shapes"],
                        "output_shape": march["output_shapes"],
                        "evaluated_on": None,
                        "status": "untrained",
                        "summary_metrics": {},
                    })

        # ------------------------------------------------------------------
        # Section 12: Execution Environment
        # ------------------------------------------------------------------
        live_env = _collect_live_environment()
        if recorded_env_snapshots:
            effective_env = recorded_env_snapshots[-1]["environment"]
            env_source = "recorded_at_run"
        else:
            effective_env = live_env
            env_source = "live_runtime"

        dr_note = (
            "Yalnızca arayüzde 2B/3B görsel önizleme amacıyla hesaplanmıştır; kümeleme girdisi olarak kullanılmamıştır."
            if is_tr
            else "Computed solely for 2D/3D visual preview in the UI; not used as an input to clustering."
        )

        # ------------------------------------------------------------------
        # Section 14: Limitations & Notes (strictly grounded findings)
        # ------------------------------------------------------------------
        limitations_items: List[Dict[str, str]] = []
        for disc in reg_discrepancies:
            if not isinstance(disc, dict):
                continue
            sev = str(disc.get("severity") or "warning").lower()
            if sev not in ("info", "warning", "error"):
                sev = "warning"
            raw_msg = (
                (disc.get("message_tr") or disc.get("message_en") or disc.get("message") or "")
                if is_tr
                else (disc.get("message_en") or disc.get("message_tr") or disc.get("message") or "")
            )
            text = str(raw_msg).strip()
            if text:
                limitations_items.append({
                    "severity": sev,
                    "code": str(disc.get("code") or "artifact_discrepancy"),
                    "text": text,
                })

        if env_source != "recorded_at_run":
            limitations_items.append({
                "severity": "warning",
                "code": "environment_live_fallback",
                "text": (
                    "Koşu anına ait çalışma ortamı anlık görüntüsü bulunamadığından rapor oluşturma anındaki canlı ortam bilgileri kullanılmıştır."
                    if is_tr
                    else "No execution environment snapshot was recorded at run time; the live runtime environment at report generation time is shown."
                ),
            })

        for tid in missing_training_seed_ids:
            limitations_items.append({
                "severity": "warning",
                "code": "missing_training_seed",
                "text": (
                    f"Eğitim koşusu `{tid}` için rastgele tohum (seed) değeri kayıtlı değildir; tam stokastik tekrarlanabilirlik sınırlı olabilir."
                    if is_tr
                    else f"Training run `{tid}` has no recorded random seed; exact stochastic reproducibility may be limited."
                ),
            })

        for cid, algo in missing_clust_seed_ids:
            limitations_items.append({
                "severity": "warning",
                "code": "missing_clustering_seed",
                "text": (
                    f"Kümeleme koşusu `{cid}` ({algo.upper()}) için rastgele tohum (seed / random_state) kayıtlı değildir; algoritma deterministik değilse sonuçlar değişebilir."
                    if is_tr
                    else f"Clustering run `{cid}` ({algo.upper()}) has no recorded random seed (seed / random_state); results may vary if the algorithm is stochastic."
                ),
            })

        for sw in synthetic_warnings:
            split_note_tr = " (veri bölme işleminin dengelemeden önce yapılması önerilir)" if sw["split_recommended"] else ""
            split_note_en = " (splitting prior to balancing is recommended to prevent leakage)" if sw["split_recommended"] else ""
            limitations_items.append({
                "severity": "warning",
                "code": "synthetic_samples_generated",
                "text": (
                    f"Dengeleme aşaması `{sw['stage_name']}` ({sw['dataset_id'][:8]}) {sw['n_synthetic']:,} sentetik örnek üretmiştir{split_note_tr}."
                    if is_tr
                    else f"Balancing stage `{sw['stage_name']}` ({sw['dataset_id'][:8]}) generated {sw['n_synthetic']:,} synthetic sample(s){split_note_en}."
                ),
            })

        if dim_red_entries:
            limitations_items.append({
                "severity": "info",
                "code": "dim_reduction_ui_only",
                "text": dr_note,
            })

        for tid, status_low in abnormal_training_runs:
            limitations_items.append({
                "severity": "error" if status_low == "failed" else "warning",
                "code": f"training_run_{status_low}",
                "text": (
                    f"Eğitim koşusu `{tid}` `{status_low}` durumu ile sonlanmıştır."
                    if is_tr
                    else f"Training run `{tid}` ended with status `{status_low}`."
                ),
            })

        for _mid, mname, src_id, rec_sha, cur_sha in weight_drift_warnings:
            limitations_items.append({
                "severity": "info",
                "code": "model_weights_modified_after_extraction",
                "text": (
                    f"'{mname}' modelinin diskteki ağırlıkları `{src_id[:8]}` çıkarımından sonra sıfırlanmış veya yeniden eğitilmiştir "
                    f"(çıkarım SHA-256: {rec_sha[:12]}… vs. güncel disk SHA-256: {cur_sha[:12]}…). "
                    "Bu rapor, çıkarım anındaki eğitim koşusunu yansıtmaktadır."
                    if is_tr
                    else f"Model '{mname}' weights on disk were reset or retrained after extraction `{src_id[:8]}` "
                    f"(extraction SHA-256: {rec_sha[:12]}… vs. current disk SHA-256: {cur_sha[:12]}…). "
                    "This report reflects the training run active at extraction time."
                ),
            })

        if not limitations_items:
            limitations_items.append({
                "severity": "info",
                "code": "all_checks_consistent",
                "text": (
                    "İncelenen tüm artefaktlar, doğrulama özetleri ve deney parametreleri tutarlıdır; ek bir sınırlılık tespit edilmemiştir."
                    if is_tr
                    else "All inspected artifacts, checksums, and experiment parameters were consistent; no limitations or discrepancies were detected."
                ),
            })

        # ------------------------------------------------------------------
        # KPIs & Assemble All 14 Sections
        # ------------------------------------------------------------------
        primary_metric_name, primary_metric_value = _select_primary_metric(
            task_category=task_category,
            clust_eval_entries=clust_eval_entries,
            training_eval_entries=training_eval_entries,
            training_hist_entries=training_hist_entries,
        )
        key_indicators: Dict[str, Any] = {
            "task_category": task_category,
            "pipeline_steps": int(len(lineage.get("steps") or sub_nodes)),
            "total_params": int(model_arch_entries[-1]["total_params"]) if model_arch_entries else None,
            "completed_epochs": int(training_hist_entries[-1]["completed_epochs"]) if training_hist_entries else None,
            "n_clusters": clust_cfg_entries[-1].get("n_clusters") if clust_cfg_entries else None,
            "primary_metric_name": primary_metric_name,
            "primary_metric_value": primary_metric_value,
            "verified_artifacts": int(reg_summary.get("verified_files") or 0),
        }

        generated_at = utc_now_iso()
        root_ds_summary = _summarize_dataset_ref(dataset_entries[0]) if dataset_entries else None
        active_ds_summary = _summarize_dataset_ref(dataset_entries[-1]) if dataset_entries else None

        sections: Dict[str, Any] = {
            "experiment_identification": {
                "applicable": True,
                "experiment_id": experiment_id,
                "report_version": REPORT_SCHEMA_VERSION,
                "linked_provenance_report_id": linked_provenance_report_id,
                "project_id": project_id,
                "project_name": project_name,
                "entity_type": lineage_entity_type,
                "entity_id": lineage_entity_id,
                "target_label": target_node.get("label"),
                "target_stage": stage_label(str(target_node.get("node_kind") or lineage_entity_type), norm_lang),
                "task_category": task_category,
                "model_ids": list(model_ids),
                "dataset_ids": list(ds_ids),
                "generated_at_utc": generated_at,
            },
            "executive_summary": {
                "applicable": True,
                "abstract": "",
                "key_indicators": key_indicators,
            },
            "dataset_reference": {
                "applicable": len(dataset_entries) > 0,
                "linked_provenance_report_id": linked_provenance_report_id,
                "root_dataset": root_ds_summary,
                "active_dataset": active_ds_summary,
                "datasets": dataset_entries,
            },
            "preprocessing_configuration": {
                "applicable": len(preproc_stages) > 0,
                "stages": preproc_stages,
            },
            "model_architecture": {
                "applicable": len(model_arch_entries) > 0,
                "models": model_arch_entries,
            },
            "training_configuration": {
                "applicable": len(training_cfg_entries) > 0,
                "runs": training_cfg_entries,
            },
            "training_history": {
                "applicable": len(training_hist_entries) > 0,
                "runs": training_hist_entries,
            },
            "feature_extraction": {
                "applicable": len(feature_entries) > 0,
                "extractions": feature_entries,
            },
            "dimensionality_reduction": {
                "applicable": len(dim_red_entries) > 0,
                "note": dr_note,
                "reductions": dim_red_entries,
            },
            "analysis_results": {
                "applicable": bool(clust_cfg_entries or task_analysis_entries),
                "task_category": task_category,
                "clusterings": clust_cfg_entries,
                "task_analysis": task_analysis_entries,
            },
            "evaluation": {
                "applicable": bool(training_eval_entries or clust_eval_entries),
                "training_evaluations": training_eval_entries,
                "clustering_evaluations": clust_eval_entries,
            },
            "execution_environment": {
                "applicable": True,
                "source": env_source,
                "effective_environment": effective_env,
                "recorded_snapshots": recorded_env_snapshots,
                "current_runtime": live_env,
            },
            "artifacts_and_reproducibility": {
                "applicable": True,
                "linked_provenance_report_id": linked_provenance_report_id,
                "experiment_id": experiment_id,
                "random_seeds": random_seeds,
                "summary": reg_summary,
                "artifacts": reg_artifacts,
                "model_artifacts": model_artifact_entries,
            },
            "limitations_and_notes": {
                "applicable": True,
                "items": limitations_items,
            },
        }

        visible_section_keys = [
            k
            for k in SECTION_KEYS
            if not (
                (k == "artifacts_and_reproducibility" and not include_model_artifact)
                or (k == "dimensionality_reduction" and not include_dim_reduction)
            )
        ]

        record: Dict[str, Any] = {
            "schema_version": REPORT_SCHEMA_VERSION,
            "report_type": EXPERIMENT_REPORT_TYPE,
            "experiment_id": experiment_id,
            "linked_provenance_report_id": linked_provenance_report_id,
            "task_category": task_category,
            "lang": norm_lang,
            "generated_at_utc": generated_at,
            "project_id": project_id,
            "project_name": project_name,
            "entity_type": lineage_entity_type,
            "entity_id": lineage_entity_id,
            "target_label": target_node.get("label"),
            "target_node_kind": target_node.get("node_kind"),
            "options": {
                "include_model_artifact": bool(include_model_artifact),
                "include_dim_reduction": bool(include_dim_reduction),
            },
            "visible_section_keys": visible_section_keys,
            "section_titles": dict(SECTION_TITLES[norm_lang]),
            "sections": sections,
            "artifact_registry": registry,
        }

        abstract_text = ExperimentRecordService._build_experiment_abstract(record, lang=norm_lang)
        record["sections"]["executive_summary"]["abstract"] = abstract_text
        record["abstract"] = abstract_text
        record["markdown"] = ExperimentRecordService._render_markdown(
            record,
            lang=norm_lang,
            include_model_artifact=include_model_artifact,
            include_dim_reduction=include_dim_reduction,
        )
        return sanitize_for_json(record)

    @staticmethod
    def _format_md_val(val: Any, max_len: int = 220) -> str:
        return format_md_cell(val, max_len=max_len)

    @staticmethod
    def _format_tensor_shape(val: Any) -> str:
        return format_tensor_shape(val)

    @staticmethod
    def _format_size_bytes(n: Any) -> str:
        return format_size_bytes(n)

    @staticmethod
    def _build_experiment_abstract(record: Dict[str, Any], lang: str = "en") -> str:
        is_tr = normalize_lang(lang) == "tr"
        secs = record.get("sections") or {}
        parts: List[str] = []

        exp_id = record.get("experiment_id") or ""
        prov_id = record.get("linked_provenance_report_id") or ""
        ds_ref = secs.get("dataset_reference") or {}
        ds_list = ds_ref.get("datasets") or []
        if ds_list:
            ds0 = ds_list[0]
            mv = ds0.get("missing_values") or {}
            miss_ratio = mv.get("missing_ratio")
            miss_txt = (
                f" (eksik değer oranı={miss_ratio:.4f})"
                if (is_tr and _is_finite_number(miss_ratio))
                else f" (missing ratio={float(miss_ratio):.4f})"
                if _is_finite_number(miss_ratio)
                else ""
            )
            if is_tr:
                parts.append(
                    f"Bu tekrarlanabilir makine öğrenmesi deney kaydı (`{exp_id}`, ilişkili köken raporu `{prov_id}`), "
                    f"`{ds0.get('name')}` kök veri seti ({ds0.get('shape')}, {ds0.get('dtype') or 'float'}{miss_txt}) "
                    f"üzerinden toplam {len(ds_list)} veri seti sürümünü kapsamaktadır."
                )
            else:
                parts.append(
                    f"This reproducible machine learning experiment record (`{exp_id}`, linked provenance report `{prov_id}`) "
                    f"documents the computational workflow originating from root dataset `{ds0.get('name')}` "
                    f"({ds0.get('shape')}, {ds0.get('dtype') or 'float'}{miss_txt}) across {len(ds_list)} tracked dataset revision(s)."
                )

        pp_stages = (secs.get("preprocessing_configuration") or {}).get("stages") or []
        if pp_stages:
            stage_names = [str(s.get("stage_label") or s.get("node_kind")) for s in pp_stages]
            if is_tr:
                parts.append(f"Veri hazırlama süreci {len(pp_stages)} aşamadan ({', '.join(stage_names)}) oluşmaktadır.")
            else:
                parts.append(f"Data preparation comprised {len(pp_stages)} tracked stage(s) ({', '.join(stage_names)}).")

        models = (secs.get("model_architecture") or {}).get("models") or []
        th_runs = (secs.get("training_history") or {}).get("runs") or []
        if models:
            m0 = models[-1]
            if is_tr:
                parts.append(
                    f"Sinir ağı mimarisi olarak {m0.get('layer_count', 0)} katmanlı ve "
                    f"{int(m0.get('total_params') or 0):,} parametreli `{m0.get('name')}` ({m0.get('task_type')}) kullanılmıştır."
                )
            else:
                parts.append(
                    f"The neural model `{m0.get('name')}` ({m0.get('task_type')}) comprises "
                    f"{m0.get('layer_count', 0)} layer(s) and {int(m0.get('total_params') or 0):,} total parameters."
                )
        if th_runs:
            r0 = th_runs[-1]
            best_part = (
                f", en iyi epok={r0.get('best_epoch')} ({r0.get('best_metric_name')}={r0.get('best_metric_value')})"
                if (is_tr and r0.get("best_epoch") is not None)
                else f", reaching best epoch {r0.get('best_epoch')} ({r0.get('best_metric_name')}={r0.get('best_metric_value')})"
                if r0.get("best_epoch") is not None
                else ""
            )
            if is_tr:
                parts.append(
                    f"Eğitim {r0.get('completed_epochs', 0)}/{r0.get('configured_epochs') or '—'} epok tamamlanarak "
                    f"`{r0.get('stop_reason')}` nedeni ile sonlanmıştır{best_part}."
                )
            else:
                parts.append(
                    f"Training executed for {r0.get('completed_epochs', 0)}/{r0.get('configured_epochs') or '—'} epochs "
                    f"(stop reason: `{r0.get('stop_reason')}`){best_part}."
                )

        feats = (secs.get("feature_extraction") or {}).get("extractions") or []
        if feats:
            f0 = feats[-1]
            if is_tr:
                parts.append(
                    f"`{f0.get('layer_id')}` katmanından {int(f0.get('sample_count') or 0):,} × {int(f0.get('feature_dim') or 0)} "
                    f"boyutunda öznitelik temsilleri çıkarılmıştır."
                )
            else:
                parts.append(
                    f"Latent representations ({int(f0.get('sample_count') or 0):,} × {int(f0.get('feature_dim') or 0)}) "
                    f"were extracted from layer `{f0.get('layer_id')}`."
                )

        ar_sec = secs.get("analysis_results") or {}
        clusts = ar_sec.get("clusterings") or []
        cevals = (secs.get("evaluation") or {}).get("clustering_evaluations") or []
        if clusts:
            c0 = clusts[-1]
            n_cl = c0.get("n_clusters")
            sil_val = (cevals[-1].get("metrics") or {}).get("silhouette_score") if cevals else None
            sil_txt = (
                (f" ve Silhouette skoru {float(sil_val):.4f} elde edilmiştir" if is_tr else f" with a Silhouette score of {float(sil_val):.4f}")
                if _is_finite_number(sil_val)
                else ""
            )
            nr = c0.get("noise_records") or {}
            noise_txt = ""
            if nr.get("has_noise"):
                noise_txt = (
                    f" (gürültü: {nr.get('noise_count', 0)}, {float(nr.get('noise_ratio') or 0) * 100:.2f}%)"
                    if is_tr
                    else f" (noise: {nr.get('noise_count', 0)}, {float(nr.get('noise_ratio') or 0) * 100:.2f}%)"
                )
            if is_tr:
                if n_cl is not None:
                    parts.append(
                        f"Kümeleme aşamasında doğrudan öznitelik/sinyal uzayında {str(c0.get('algorithm') or '').upper()} kullanılarak "
                        f"{n_cl} küme oluşturulmuş{noise_txt}{sil_txt}."
                    )
                else:
                    parts.append(
                        f"Kümeleme aşamasında doğrudan öznitelik/sinyal uzayında {str(c0.get('algorithm') or '').upper()} "
                        f"uygulanmış{noise_txt}{sil_txt}."
                    )
            else:
                k_part = f" (k = {n_cl})" if n_cl is not None else ""
                parts.append(
                    f"Unsupervised clustering via {str(c0.get('algorithm') or '').upper()}{k_part} "
                    f"partitioned the feature/signal space directly{noise_txt}{sil_txt}."
                )
        elif ar_sec.get("task_analysis"):
            ta_last = ar_sec["task_analysis"][-1]
            t_type = str(ta_last.get("task_type") or record.get("task_category") or "analysis")
            s_metrics = ta_last.get("summary_metrics") or {}
            if s_metrics:
                top_k = next(iter(s_metrics.keys()))
                top_v = s_metrics[top_k]
                m_txt = f" (`{top_k}`={format_md_cell(top_v, 32)})"
            else:
                m_txt = ""
            if is_tr:
                parts.append(f"Görev analizi `{t_type}` kapsamında kayıtlı gerçek metrikler ile raporlanmıştır{m_txt}.")
            else:
                parts.append(f"Task analysis is reported for `{t_type}` using recorded empirical metrics{m_txt}.")

        env_sec = secs.get("execution_environment") or {}
        env = env_sec.get("effective_environment") or {}
        py_v = (env.get("python") or {}).get("version")
        gpu = env.get("gpu_cuda") or {}
        hw_txt = (
            f"{gpu.get('gpu_count', 1)} GPU (CUDA {gpu.get('cuda_version') or 'N/A'})"
            if gpu.get("gpu_available")
            else "CPU"
        )
        reg_sum = ((secs.get("artifacts_and_reproducibility") or {}).get("summary") or {})
        verified = reg_sum.get("verified_files")
        file_backed = reg_sum.get("file_backed_artifacts")
        art_txt = (
            f"{int(verified)}/{int(file_backed)}"
            if (_is_finite_number(verified) and _is_finite_number(file_backed))
            else "—"
        )
        if py_v:
            if is_tr:
                parts.append(
                    f"Deney Python {py_v} ({hw_txt}) ortamında kayıt altına alınmış olup dosya tabanlı artefaktların "
                    f"{art_txt} adedi SHA-256 doğrulama özetleri ile teyit edilmiştir."
                )
            else:
                parts.append(
                    f"Recorded under Python {py_v} ({hw_txt}), with {art_txt} file-backed artifacts verified via SHA-256 digests."
                )

        if not parts:
            return (
                f"Bu belge `{record.get('target_label')}` için 14 bölümlük tekrarlanabilir ML Deney Kaydını sunmaktadır."
                if is_tr
                else f"This document presents the 14-section reproducible ML Experiment Record for `{record.get('target_label')}`."
            )
        return " ".join(parts)

    @staticmethod
    def _render_markdown(
        record: Dict[str, Any],
        lang: str = "en",
        include_model_artifact: bool = True,
        include_dim_reduction: bool = True,
    ) -> str:
        is_tr = normalize_lang(lang) == "tr"
        titles = SECTION_TITLES["tr" if is_tr else "en"]
        sections = record["sections"]
        fmt = format_md_cell
        fmt_shape = format_tensor_shape
        fmt_sz = format_size_bytes
        tbl_lbl = "Tablo" if is_tr else "Table"
        tbl_num = 0

        opts = record.get("options") if isinstance(record.get("options"), dict) else {}
        show_artifacts = bool(include_model_artifact) and bool(opts.get("include_model_artifact", True))
        show_dim_reduction = bool(include_dim_reduction) and bool(opts.get("include_dim_reduction", True))
        if isinstance(record.get("visible_section_keys"), list) and include_model_artifact and include_dim_reduction:
            visible_keys = [k for k in record["visible_section_keys"] if k in SECTION_KEYS]
        else:
            visible_keys = [
                k
                for k in SECTION_KEYS
                if not (
                    (k == "artifacts_and_reproducibility" and not show_artifacts)
                    or (k == "dimensionality_reduction" and not show_dim_reduction)
                )
            ]

        sec_num_map = {k: i for i, k in enumerate(visible_keys, 1)}

        def sec_heading(key: str) -> str:
            base = re.sub(r"^\d+\.\s*", "", str(titles[key] or "")).strip()
            return f"## {sec_num_map[key]}. {base}"

        def next_table(caption: str) -> str:
            nonlocal tbl_num
            tbl_num += 1
            return f"**{tbl_lbl} {tbl_num}.** {caption}"

        na_msg = (
            "_Bu varlık aşaması için uygulanabilir kayıt bulunmamaktadır (N/A)._"
            if is_tr
            else "_Not applicable for this entity stage — no upstream records in lineage (N/A)._"
        )

        doc_title = (
            f"# ML Deney Kaydı (ML Experiment Record): {record.get('target_label')}"
            if is_tr
            else f"# ML Experiment Record: {record.get('target_label')}"
        )

        lines: List[str] = [
            doc_title,
            "",
            f"- **{'Deney Kimliği' if is_tr else 'Experiment ID'}**: `{record.get('experiment_id')}`",
            f"- **{'İlişkili Köken Raporu' if is_tr else 'Linked Provenance Report'}**: `{record.get('linked_provenance_report_id')}`",
            f"- **{'Görev Kategorisi' if is_tr else 'Task Category'}**: `{record.get('task_category')}`",
            f"- **{'Proje' if is_tr else 'Project'}**: `{record.get('project_name')}` (`{record.get('project_id')}`)",
            f"- **{'Hedef Varlık' if is_tr else 'Target Entity'}**: `{record.get('entity_type')}` (`{record.get('entity_id')}`)",
            f"- **{'Şema Sürümü' if is_tr else 'Schema Version'}**: `{record.get('schema_version', REPORT_SCHEMA_VERSION)}`",
            f"- **{'Oluşturulma (UTC)' if is_tr else 'Generated (UTC)'}**: `{record.get('generated_at_utc')}`",
            "",
        ]

        # 1. Experiment Identification
        if "experiment_identification" in sec_num_map:
            ident = sections["experiment_identification"]
            lines.append(sec_heading("experiment_identification"))
            lines.append("")
            lines.append(
                next_table(
                    "Deney kimlik bilgileri ve köken raporu bağlantıları."
                    if is_tr
                    else "Experiment identification metadata and provenance cross-references."
                )
            )
            lines.append("")
            lines.append("| Alan | Değer |" if is_tr else "| Field | Value |")
            lines.append("|---|---|")
            ident_rows = [
                ("Experiment ID" if not is_tr else "Deney Kimliği", f"`{ident.get('experiment_id')}`"),
                ("Report Schema Version" if not is_tr else "Rapor Şema Sürümü", f"`{ident.get('report_version')}`"),
                ("Linked Provenance Report" if not is_tr else "İlişkili Köken Raporu", f"`{ident.get('linked_provenance_report_id')}`"),
                ("Project" if not is_tr else "Proje", f"{fmt(ident.get('project_name'))} (`{ident.get('project_id')}`)"),
                ("Target Entity" if not is_tr else "Hedef Varlık", f"`{ident.get('entity_type')}:{ident.get('entity_id')}`"),
                ("Target Label" if not is_tr else "Hedef Etiket", fmt(ident.get("target_label"))),
                ("Target Stage" if not is_tr else "Hedef Aşama", fmt(ident.get("target_stage"))),
                ("Task Category" if not is_tr else "Görev Kategorisi", f"`{ident.get('task_category')}`"),
                ("Model IDs" if not is_tr else "Model Kimlikleri", fmt(ident.get("model_ids"))),
                ("Dataset IDs" if not is_tr else "Veri Seti Kimlikleri", fmt(ident.get("dataset_ids"))),
                ("Generated (UTC)" if not is_tr else "Oluşturulma (UTC)", f"`{ident.get('generated_at_utc')}`"),
            ]
            for fk, fv in ident_rows:
                lines.append(f"| {fk} | {fv} |")
            lines.append("")

        # 2. Executive Summary
        if "executive_summary" in sec_num_map:
            es = sections["executive_summary"]
            lines.append(sec_heading("executive_summary"))
            lines.append("")
            lines.append(es.get("abstract") or record.get("abstract") or ExperimentRecordService._build_experiment_abstract(record, lang=lang))
            lines.append("")
            ki = es.get("key_indicators") or {}
            reg_sum = (sections.get("artifacts_and_reproducibility") or {}).get("summary") or {}
            kpi_rows: List[Tuple[str, str]] = []
            if ki.get("task_category") is not None:
                kpi_rows.append(("Görev Kategorisi" if is_tr else "Task Category", f"`{ki['task_category']}`"))
            if ki.get("pipeline_steps") is not None:
                kpi_rows.append(("İşlem Adımı Sayısı" if is_tr else "Pipeline Steps", fmt(ki["pipeline_steps"])))
            if ki.get("total_params") is not None:
                kpi_rows.append(("Toplam Model Parametresi" if is_tr else "Total Model Parameters", fmt(ki["total_params"])))
            if ki.get("completed_epochs") is not None:
                kpi_rows.append(("Tamamlanan Epok" if is_tr else "Completed Epochs", fmt(ki["completed_epochs"])))
            if ki.get("n_clusters") is not None:
                kpi_rows.append(("Küme Sayısı" if is_tr else "Number of Clusters", fmt(ki["n_clusters"])))
            if ki.get("primary_metric_name") is not None and ki.get("primary_metric_value") is not None:
                kpi_rows.append((
                    f"{'Birincil Metrik' if is_tr else 'Primary Metric'} (`{ki['primary_metric_name']}`)",
                    fmt(ki["primary_metric_value"]),
                ))
            fb_cnt = reg_sum.get("file_backed_artifacts")
            ver_cnt = ki.get("verified_artifacts")
            if ver_cnt is not None and _is_finite_number(fb_cnt):
                kpi_rows.append(("Doğrulanan Artefaktlar" if is_tr else "Verified Artifacts", f"{int(ver_cnt)} / {int(fb_cnt)}"))
            elif ver_cnt is not None:
                kpi_rows.append(("Doğrulanan Artefaktlar" if is_tr else "Verified Artifacts", fmt(ver_cnt)))
            if kpi_rows:
                lines.append(
                    next_table(
                        "Temel deney performans ve doğrulama göstergeleri."
                        if is_tr
                        else "Key experiment performance and verification indicators."
                    )
                )
                lines.append("")
                lines.append("| Gösterge | Değer |" if is_tr else "| Indicator | Value |")
                lines.append("|---|---:|")
                for ik, iv in kpi_rows:
                    lines.append(f"| {ik} | {iv} |")
                lines.append("")

        # 3. Dataset Reference
        if "dataset_reference" in sec_num_map:
            ds_sec = sections["dataset_reference"]
            lines.append(sec_heading("dataset_reference"))
            lines.append("")
            if not ds_sec["applicable"]:
                lines.append(na_msg)
                lines.append("")
            else:
                if is_tr:
                    lines.append(
                        f"> _Tam veri seti köken zinciri ve dosya soy ağacı ilişkili "
                        f"`{ds_sec.get('linked_provenance_report_id')}` raporunda belgelenmiştir._"
                    )
                else:
                    lines.append(
                        f"> _Full dataset derivation lineage and file provenance are documented in linked report "
                        f"`{ds_sec.get('linked_provenance_report_id')}`._"
                    )
                lines.append("")

                root_ds = ds_sec.get("root_dataset")
                active_ds = ds_sec.get("active_dataset")
                if root_ds or active_ds:
                    lines.append(
                        next_table(
                            "Kök ve aktif veri seti özeti."
                            if is_tr
                            else "Root and active dataset reference summary."
                        )
                    )
                    lines.append("")
                    lines.append("| Rol | Veri Seti | Artefakt ID | Boyut | Dtype | Sürüm | SHA-256 |" if is_tr else "| Role | Dataset | Artifact ID | Shape | Dtype | Version | SHA-256 |")
                    lines.append("|---|---|---|---|---|---|---|")
                    if root_ds:
                        lines.append(
                            f"| {'Kök' if is_tr else 'Root'} | {fmt(root_ds.get('name'))} | `{root_ds.get('artifact_id') or '—'}` | "
                            f"`{fmt(root_ds.get('shape'))}` | `{fmt(root_ds.get('dtype'))}` | "
                            f"`{fmt(root_ds.get('data_version'), 40)}` | `{root_ds.get('sha256_checksum') or 'N/A'}` |"
                        )
                    if active_ds:
                        lines.append(
                            f"| {'Aktif' if is_tr else 'Active'} | {fmt(active_ds.get('name'))} | `{active_ds.get('artifact_id') or '—'}` | "
                            f"`{fmt(active_ds.get('shape'))}` | `{fmt(active_ds.get('dtype'))}` | "
                            f"`{fmt(active_ds.get('data_version'), 40)}` | `{active_ds.get('sha256_checksum') or 'N/A'}` |"
                        )
                    lines.append("")

                lines.append(
                    next_table(
                        "Deney kapsamındaki veri seti referansları, boyutlar ve doğrulama özetleri."
                        if is_tr
                        else "Referenced dataset revisions, dimensions, missing-value counts, and SHA-256 digests."
                    )
                )
                lines.append("")
                if is_tr:
                    lines.append("| Veri Seti | Artefakt ID | Aşama | Boyut | Dtype | Eksik Değer | Kolon / Etiket | Boyut (Bayt) | SHA-256 |")
                else:
                    lines.append("| Dataset | Artifact ID | Stage | Shape | Dtype | Missing Values | Columns / Label | File Size | SHA-256 |")
                lines.append("|---|---|---|---|---|---|---|---:|---|")
                for ds in ds_sec["datasets"]:
                    mv = ds.get("missing_values") or {}
                    mv_str = (
                        f"NaN={mv.get('nan_count')}, Inf={mv.get('inf_count')} ({mv.get('missing_ratio')})"
                        if mv.get("nan_count") is not None
                        else "—"
                    )
                    cols = ds.get("columns") or {}
                    col_str = f"{cols.get('count', 0)} (label={cols.get('label_col') or 'None'})"
                    lines.append(
                        f"| {fmt(ds.get('name'))} | `{ds.get('artifact_id') or '—'}` | {fmt(ds.get('stage_label'))} | "
                        f"`{fmt(ds.get('shape'))}` | `{fmt(ds.get('dtype'))}` | {mv_str} | {col_str} | "
                        f"{fmt_sz(ds.get('file_size_bytes'))} | `{ds.get('sha256_checksum') or 'N/A'}` |"
                    )
                lines.append("")

        # 4. Preprocessing Configuration
        if "preprocessing_configuration" in sec_num_map:
            lines.append(sec_heading("preprocessing_configuration"))
            lines.append("")
            pp_sec = sections["preprocessing_configuration"]
            if not pp_sec["applicable"]:
                lines.append(na_msg)
                lines.append("")
            else:
                pp_num = sec_num_map["preprocessing_configuration"]
                for st in pp_sec["stages"]:
                    lines.append(f"### {pp_num}.{st['order']} {st['stage_label']}: {st['name']}")
                    lines.append("")
                    lines.append(
                        f"- **{'Giriş -> Çıkış Veri Seti' if is_tr else 'Input -> Output Dataset'}**: "
                        f"`{st.get('input_dataset_id') or 'root'}` -> `{st.get('output_dataset_id')}`"
                    )
                    if st.get("output_checksum"):
                        lines.append(f"- **{'Çıktı SHA-256' if is_tr else 'Output SHA-256'}**: `{st['output_checksum']}`")
                    lines.append("")
                    if st.get("steps"):
                        lines.append(
                            next_table(
                                f"{st['name']} sinyal ön işleme adımları."
                                if is_tr
                                else f"Signal preprocessing operations for {st['name']}."
                            )
                        )
                        lines.append("")
                        lines.append("| # | İşlem | Parametreler |" if is_tr else "| # | Operation | Parameters |")
                        lines.append("|---:|---|---|")
                        for op in st["steps"]:
                            lines.append(f"| {op['order']} | `{op['operation']}` | {fmt(op.get('params'))} |")
                        lines.append("")
                    elif st.get("parameters"):
                        lines.append(
                            next_table(
                                f"{st['name']} ön işleme yapılandırma parametreleri."
                                if is_tr
                                else f"Configuration parameters for {st['name']}."
                            )
                        )
                        lines.append("")
                        lines.append("| Parametre | Değer |" if is_tr else "| Parameter | Value |")
                        lines.append("|---|---|")
                        for pk, pv in (st.get("parameters") or {}).items():
                            if pv not in (None, "", [], {}):
                                lines.append(f"| `{pk}` | {fmt(pv)} |")
                        lines.append("")

        # 5. Model Architecture
        if "model_architecture" in sec_num_map:
            lines.append(sec_heading("model_architecture"))
            lines.append("")
            ma_sec = sections["model_architecture"]
            if not ma_sec["applicable"]:
                lines.append(na_msg)
                lines.append("")
            else:
                ma_num = sec_num_map["model_architecture"]
                for idx, mdl in enumerate(ma_sec["models"], 1):
                    lines.append(f"### {ma_num}.{idx} {mdl['name']} (`{mdl['model_id']}`)")
                    lines.append("")
                    lines.append(
                        next_table(
                            f"{mdl['name']} model özeti (örnek bazlı tensör şekilleri)."
                            if is_tr
                            else f"Architectural summary for {mdl['name']} (per-sample tensor shapes)."
                        )
                    )
                    lines.append("")
                    lines.append("| Özellik | Değer |" if is_tr else "| Property | Value |")
                    lines.append("|---|---|")
                    lines.append(f"| {'Görev Türü' if is_tr else 'Task Type'} | `{mdl['task_type']}` |")
                    lines.append(f"| {'Katman Sayısı' if is_tr else 'Layer Count'} | {int(mdl.get('layer_count') or 0):,} |")
                    lines.append(f"| {'Toplam Parametre' if is_tr else 'Total Parameters'} | {int(mdl.get('total_params') or 0):,} |")
                    lines.append(f"| {'Eğitilebilir Parametre' if is_tr else 'Trainable Parameters'} | {int(mdl.get('trainable_params') or 0):,} |")
                    lines.append(f"| {'Eğitilemez Parametre' if is_tr else 'Non-Trainable Parameters'} | {int(mdl.get('non_trainable_params') or 0):,} |")
                    lines.append(
                        f"| {'Giriş / Çıkış Şekli' if is_tr else 'Input / Output Shapes'} | "
                        f"`{fmt_shape(mdl.get('input_shapes'))}` -> `{fmt_shape(mdl.get('output_shapes'))}` |"
                    )
                    lines.append("")

                    lines.append(
                        next_table(
                            f"{mdl['name']} katman bazlı mimari detayları (örnek bazlı tensör şekilleri)."
                            if is_tr
                            else f"Layer-by-layer specification of {mdl['name']} (per-sample tensor shapes)."
                        )
                    )
                    lines.append("")
                    if is_tr:
                        lines.append("| # | Katman | Tip | Giriş Şekli | Çıkış Şekli | Aktivasyon | Parametre | Eğitilebilir | Yapılandırma |")
                    else:
                        lines.append("| # | Layer | Type | Input Shape | Output Shape | Activation | Params | Trainable | Config |")
                    lines.append("|---:|---|---|---|---|---|---:|---|---|")
                    for ly in mdl.get("layers") or []:
                        cfg_str = ", ".join(f"{k}={v}" for k, v in list((ly.get("config") or {}).items())[:6]) or "—"
                        tr_s = ("Evet" if ly.get("trainable") else "Hayır") if is_tr else ("Yes" if ly.get("trainable") else "No")
                        lines.append(
                            f"| {ly.get('index', '')} | `{ly.get('name', '')}` | `{ly.get('layer_type', '')}` | "
                            f"`{fmt_shape(ly.get('input_shape'))}` | `{fmt_shape(ly.get('output_shape'))}` | "
                            f"`{ly.get('activation') or '—'}` | {int(ly.get('params') or 0):,} | {tr_s} | {fmt(cfg_str, 140)} |"
                        )
                    lines.append("")

        # 6. Training Configuration
        if "training_configuration" in sec_num_map:
            lines.append(sec_heading("training_configuration"))
            lines.append("")
            tc_sec = sections["training_configuration"]
            if not tc_sec["applicable"]:
                lines.append(na_msg)
                lines.append("")
            else:
                tc_num = sec_num_map["training_configuration"]
                for idx, run in enumerate(tc_sec["runs"], 1):
                    lines.append(f"### {tc_num}.{idx} {'Eğitim Koşusu' if is_tr else 'Training Run'} `{run['training_run_id']}`")
                    lines.append("")
                    sp = run.get("split_configuration") or {}
                    sp_info = sp.get("split_info") or {}
                    sp_idx = sp.get("split_indices") or sp_info.get("split_indices") or {}
                    cb_list = run.get("callbacks") or []
                    cb_str = (
                        "; ".join(
                            f"{c.get('name', 'callback')}({fmt({k: v for k, v in c.items() if k != 'name'}, 80)})"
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
                    if sp_info.get("train_count") is not None:
                        split_parts.append(f"train={sp_info['train_count']}")
                    if sp_info.get("val_count") is not None:
                        split_parts.append(f"val={sp_info['val_count']}")
                    if sp_info.get("test_count") is not None:
                        split_parts.append(f"test={sp_info['test_count']}")
                    if isinstance(sp_idx, dict):
                        for part_k in ("train", "val", "test"):
                            sub = sp_idx.get(part_k)
                            if isinstance(sub, dict) and sub.get("sha256"):
                                split_parts.append(f"{part_k}_sha256={str(sub['sha256'])[:16]}…")

                    lines.append(
                        next_table(
                            f"Eğitim hiperparametreleri ve veri bölme yapılandırması ({run['training_run_id']})."
                            if is_tr
                            else f"Training hyperparameters and data split configuration ({run['training_run_id']})."
                        )
                    )
                    lines.append("")
                    lines.append("| Parametre | Değer |" if is_tr else "| Hyperparameter | Value |")
                    lines.append("|---|---|")
                    cfg_rows = [
                        ("Optimizer", run.get("optimizer")),
                        ("Learning Rate" if not is_tr else "Öğrenme Oranı", run.get("learning_rate")),
                        ("Loss" if not is_tr else "Kayıp Fonksiyonu", run.get("loss")),
                        ("Batch Size" if not is_tr else "Yığın Boyutu", run.get("batch_size")),
                        ("Configured Epochs" if not is_tr else "Hedef Epok", run.get("epochs")),
                        ("Random Seed" if not is_tr else "Rastgele Tohum", run.get("seed")),
                        ("Shuffle" if not is_tr else "Karıştırma", run.get("shuffle")),
                        ("Callbacks", cb_str),
                        ("Data Split" if not is_tr else "Veri Bölme", " · ".join(split_parts) if split_parts else "—"),
                    ]
                    for rk, rv in cfg_rows:
                        lines.append(f"| {rk} | {fmt(rv)} |")
                    lines.append("")

        # 7. Training History
        if "training_history" in sec_num_map:
            lines.append(sec_heading("training_history"))
            lines.append("")
            th_sec = sections["training_history"]
            if not th_sec["applicable"]:
                lines.append(na_msg)
                lines.append("")
            else:
                th_num = sec_num_map["training_history"]
                for idx, run in enumerate(th_sec["runs"], 1):
                    lines.append(f"### {th_num}.{idx} {'Eğitim Geçmişi' if is_tr else 'Training Trajectory'} `{run['training_run_id']}`")
                    lines.append("")
                    lines.append(
                        next_table(
                            f"Eğitim yakınsama özeti ({run['training_run_id']})."
                            if is_tr
                            else f"Training convergence summary ({run['training_run_id']})."
                        )
                    )
                    lines.append("")
                    lines.append("| Alan | Değer |" if is_tr else "| Field | Value |")
                    lines.append("|---|---|")
                    best_str = (
                        f"Epoch {run.get('best_epoch')} ({run.get('best_metric_name')}={fmt(run.get('best_metric_value'))})"
                        if run.get("best_epoch") is not None
                        else "—"
                    )
                    lines.append(f"| {'Durum' if is_tr else 'Status'} | `{run.get('status')}` |")
                    lines.append(
                        f"| {'Tamamlanan / Hedef Epok' if is_tr else 'Completed / Configured Epochs'} | "
                        f"{run.get('completed_epochs')} / {fmt(run.get('configured_epochs'))} |"
                    )
                    lines.append(f"| {'Durma Nedeni' if is_tr else 'Stop Reason'} | `{run.get('stop_reason')}` |")
                    lines.append(f"| {'En İyi Epok' if is_tr else 'Best Epoch'} | {best_str} |")
                    elapsed_str = f"{run['elapsed_seconds']} s" if run.get("elapsed_seconds") is not None else "—"
                    lines.append(f"| {'Süre' if is_tr else 'Elapsed Time'} | {elapsed_str} |")
                    lines.append("")

                    mnames = run.get("metric_names") or []
                    etable = run.get("epochs_table") or []
                    if etable and mnames:
                        lines.append(
                            next_table(
                                f"Epok bazlı eğitim metrikleri ({len(etable)} epok)."
                                if is_tr
                                else f"Epoch-by-epoch optimization metrics ({len(etable)} epochs)."
                            )
                        )
                        lines.append("")
                        lines.append("| Epoch | " + " | ".join(mnames) + " |")
                        lines.append("|---:|" + "|".join("---:" for _ in mnames) + "|")
                        best_ep = run.get("best_epoch")
                        for erow in etable:
                            ep_lbl = (
                                f"{erow['epoch']} ★"
                                if (best_ep is not None and str(erow["epoch"]) == str(best_ep))
                                else str(erow["epoch"])
                            )
                            vals = []
                            for mn in mnames:
                                v = erow.get(mn)
                                vals.append(f"{float(v):.6f}" if _is_finite_number(v) else fmt(v, 32))
                            lines.append(f"| {ep_lbl} | " + " | ".join(vals) + " |")
                        lines.append("")

        # 8. Feature Extraction
        if "feature_extraction" in sec_num_map:
            lines.append(sec_heading("feature_extraction"))
            lines.append("")
            fe_sec = sections["feature_extraction"]
            if not fe_sec["applicable"]:
                lines.append(na_msg)
                lines.append("")
            else:
                lines.append(
                    next_table(
                        "Gizli öznitelik çıkarımı kayıtları ve doğrulama özetleri."
                        if is_tr
                        else "Latent feature extraction records and integrity checksums."
                    )
                )
                lines.append("")
                if is_tr:
                    lines.append("| Öznitelik ID | Artefakt ID | Kaynak Model | Katman | Boyut | Boyut (Bayt) | SHA-256 Checksum |")
                else:
                    lines.append("| Feature ID | Artifact ID | Source Model | Layer | Shape | File Size | SHA-256 Checksum |")
                lines.append("|---|---|---|---|---|---:|---|")
                for fe in fe_sec["extractions"]:
                    shape_txt = f"{int(fe.get('sample_count') or 0):,} × {int(fe.get('feature_dim') or 0):,}"
                    lines.append(
                        f"| `{fe['feature_id']}` | `{fe.get('artifact_id') or '—'}` | "
                        f"{fmt(fe.get('source_model_name'))} | `{fmt(fe.get('layer_id'))}` | "
                        f"`{shape_txt}` | {fmt_sz(fe.get('file_size_bytes'))} | `{fe.get('sha256_checksum') or 'N/A'}` |"
                    )
                lines.append("")

        # 9. Dimensionality Reduction
        if "dimensionality_reduction" in sec_num_map:
            lines.append(sec_heading("dimensionality_reduction"))
            lines.append("")
            dr_sec = sections["dimensionality_reduction"]
            dr_note = dr_sec.get("note") or (
                "Yalnızca arayüzde 2B/3B görsel önizleme amacıyla hesaplanmıştır; kümeleme girdisi olarak kullanılmamıştır."
                if is_tr
                else "Computed solely for 2D/3D visual preview in the UI; not used as an input to clustering."
            )
            lines.append(f"> _{dr_note}_")
            lines.append("")
            if not dr_sec["applicable"]:
                lines.append(na_msg)
                lines.append("")
            else:
                lines.append(
                    next_table(
                        "Boyut indirgeme, ölçekleme ve açıklanan varyans oranları."
                        if is_tr
                        else "Dimensionality reduction, feature scaling, and explained variance ratios."
                    )
                )
                lines.append("")
                if is_tr:
                    lines.append("| Kümeleme ID | Yöntem | Ölçekleyici | Giriş -> Çıkış | 2D Açıklanan Varyans | 3D Açıklanan Varyans |")
                else:
                    lines.append("| Clustering ID | Method | Scaler | Input -> Components | Explained Variance (2D) | Explained Variance (3D) |")
                lines.append("|---|---|---|---|---|---|")
                for dr in dr_sec["reductions"]:
                    sc = dr.get("scaler") or {}
                    sc_txt = f"{sc.get('type') or 'StandardScaler'}" if sc.get("applied") else ("Yok" if is_tr else "None")
                    ev2 = dr.get("explained_variance_2d")
                    ev2_txt = (
                        ", ".join(f"{float(x) * 100:.2f}%" for x in ev2)
                        + f" (Σ={float(dr.get('cumulative_variance_2d') or 0) * 100:.2f}%)"
                        if isinstance(ev2, list) and ev2
                        else "—"
                    )
                    ev3 = dr.get("explained_variance_3d")
                    ev3_txt = (
                        ", ".join(f"{float(x) * 100:.2f}%" for x in ev3)
                        + f" (Σ={float(dr.get('cumulative_variance_3d') or 0) * 100:.2f}%)"
                        if isinstance(ev3, list) and ev3
                        else "—"
                    )
                    meth = str(dr.get("method") or "pca").upper()
                    if dr.get("metric"):
                        meth = f"{meth} ({dr['metric']})"
                    lines.append(
                        f"| `{dr['clustering_id']}` | {meth} | {sc_txt} | "
                        f"{fmt(dr.get('input_dim'))} -> 2D({dr.get('n_components_2d')}) / 3D({dr.get('n_components_3d')}) | "
                        f"{ev2_txt} | {ev3_txt} |"
                    )
                lines.append("")

        # 10. Clustering / Prediction / Analysis
        if "analysis_results" in sec_num_map:
            lines.append(sec_heading("analysis_results"))
            lines.append("")
            ar_sec = sections["analysis_results"]
            if not ar_sec["applicable"]:
                lines.append(na_msg)
                lines.append("")
            else:
                ar_num = sec_num_map["analysis_results"]
                lines.append(
                    f"- **{'Görev Kategorisi' if is_tr else 'Task Category'}**: `{ar_sec.get('task_category')}`"
                )
                lines.append("")
                for idx, cl in enumerate(ar_sec.get("clusterings") or [], 1):
                    nr = cl.get("noise_records") or {}
                    inp = cl.get("input_data_ref") or {}
                    lines.append(f"### {ar_num}.{idx} {cl['name']} (`{cl['algorithm'].upper()}` · `{cl['run_kind']}`)")
                    lines.append("")
                    lines.append(
                        next_table(
                            f"Kümeleme yapılandırması ve gürültü özeti ({cl['name']})."
                            if is_tr
                            else f"Clustering configuration and noise summary ({cl['name']})."
                        )
                    )
                    lines.append("")
                    lines.append("| Alan | Değer |" if is_tr else "| Field | Value |")
                    lines.append("|---|---|")
                    lines.append(f"| {'Algoritma' if is_tr else 'Algorithm'} | `{str(cl.get('algorithm') or '').upper()}` |")
                    lines.append(
                        f"| {'Giriş Verisi' if is_tr else 'Input Data Reference'} | "
                        f"`{inp.get('source_type')}:{inp.get('source_id')}` (N={int(inp.get('num_samples') or 0):,}, D={fmt(inp.get('input_dim'))}) |"
                    )
                    lines.append(f"| {'Küme Sayısı' if is_tr else 'Number of Clusters'} | {fmt(cl.get('n_clusters'))} |")
                    lines.append(
                        f"| {'Gürültü Kayıtları' if is_tr else 'Noise Records'} | "
                        f"{int(nr.get('noise_count') or 0):,} ({float(nr.get('noise_ratio') or 0) * 100:.2f}%) |"
                    )
                    lines.append(f"| {'Parametreler' if is_tr else 'Hyperparameters'} | {fmt(cl.get('parameters'))} |")
                    lines.append("")

                    if cl.get("cluster_labels"):
                        lines.append(
                            next_table(
                                f"Küme dağılım tablosu ({cl['name']})."
                                if is_tr
                                else f"Cluster assignment distribution ({cl['name']})."
                            )
                        )
                        lines.append("")
                        lines.append("| Küme | Örnek Sayısı | Oran (%) |" if is_tr else "| Cluster | Samples | Proportion (%) |")
                        lines.append("|---|---:|---:|")
                        for item in cl["cluster_labels"]:
                            lines.append(f"| {item['label']} | {int(item['count']):,} | {float(item['ratio']) * 100:.2f}% |")
                        lines.append("")

                    csp = cl.get("cluster_signal_profiles") or {}
                    if csp.get("available") and csp.get("profiles"):
                        src_name = str(csp.get("signal_source_name") or "").strip()
                        src_kind_txt = (
                            ("ham sinyal" if csp.get("is_root_raw") else "aktif sinyal")
                            if is_tr
                            else ("raw signals" if csp.get("is_root_raw") else "active signals")
                        )
                        sig_len = csp.get("signal_length")
                        src_detail = (
                            f" ({src_kind_txt}: {src_name}, L={sig_len})"
                            if src_name and sig_len
                            else (f" ({src_kind_txt}, L={sig_len})" if sig_len else "")
                        )
                        lines.append(
                            next_table(
                                f"Küme sinyal profilleri (Ort. ± SS) — {cl['name']}{src_detail}."
                                if is_tr
                                else f"Cluster signal profiles (Mean ± SD) — {cl['name']}{src_detail}."
                            )
                        )
                        lines.append("")
                        if is_tr:
                            lines.append("| Küme | N | Ort. ± SS | RMS ± SS | Tepe \\|x\\| | Min / Maks | Tepe İndeksi |")
                        else:
                            lines.append("| Cluster | N | Mean ± SD | RMS ± SD | Peak \\|x\\| | Min / Max | Peak Idx |")
                        lines.append("|---|---:|---:|---:|---:|---:|---:|")
                        for prof in csp["profiles"]:
                            mean_s = f"{fmt(prof.get('mean_val'))} ± {fmt(prof.get('mean_val_std'))}"
                            rms_s = f"{fmt(prof.get('rms_mean'))} ± {fmt(prof.get('rms_std'))}"
                            peak_s = f"{fmt(prof.get('peak_abs_mean'))} ± {fmt(prof.get('peak_abs_std'))}"
                            minmax_s = f"{fmt(prof.get('min_val'))} / {fmt(prof.get('max_val'))}"
                            lines.append(
                                f"| {prof.get('label') or ('Cluster ' + str(prof.get('cluster_id')))} | "
                                f"{int(prof.get('sample_count') or 0):,} | {mean_s} | {rms_s} | {peak_s} | "
                                f"{minmax_s} | {int(prof.get('peak_index') or 0):,} |"
                            )
                        lines.append("")

                task_entries = ar_sec.get("task_analysis") or []
                if task_entries:
                    lines.append(
                        next_table(
                            "Görev bazlı model analiz özeti."
                            if is_tr
                            else "Task-aware model analysis summary."
                        )
                    )
                    lines.append("")
                    if is_tr:
                        lines.append("| Model | Görev | Veri Seti | Hedef Kolon | Giriş -> Çıkış | Durum | Değerlendirme | Metrik Özeti |")
                    else:
                        lines.append("| Model | Task | Dataset | Label Col | Input -> Output | Status | Evaluated On | Summary Metrics |")
                    lines.append("|---|---|---|---|---|---|---|---|")
                    for ta in task_entries:
                        lines.append(
                            f"| {fmt(ta.get('model_name'))} | `{fmt(ta.get('task_type'))}` | "
                            f"{fmt(ta.get('dataset_name'))} | `{fmt(ta.get('label_col'))}` | "
                            f"`{fmt_shape(ta.get('input_shape'))}` -> `{fmt_shape(ta.get('output_shape'))}` | "
                            f"`{fmt(ta.get('status'))}` | `{fmt(ta.get('evaluated_on'))}` | "
                            f"{fmt(ta.get('summary_metrics'), 160)} |"
                        )
                    lines.append("")

        # 11. Evaluation
        if "evaluation" in sec_num_map:
            lines.append(sec_heading("evaluation"))
            lines.append("")
            ev_sec = sections["evaluation"]
            if not ev_sec["applicable"]:
                lines.append(na_msg)
                lines.append("")
            else:
                for te in ev_sec.get("training_evaluations") or []:
                    lines.append(
                        f"### {'Model Değerlendirmesi' if is_tr else 'Model Evaluation'} "
                        f"(`{te['training_run_id']}` · `{te['evaluated_on']}`)"
                    )
                    lines.append("")
                    lines.append(
                        next_table(
                            f"Model değerlendirme metrikleri ({te['evaluated_on']})."
                            if is_tr
                            else f"Supervised/reconstruction evaluation metrics ({te['evaluated_on']})."
                        )
                    )
                    lines.append("")
                    if is_tr:
                        lines.append("| Metrik | Değer | Kapsam | Hesaplama Yöntemi |")
                    else:
                        lines.append("| Metric | Value | Scope | Calculation Method |")
                    lines.append("|---|---:|---|---|")
                    for row in te.get("metric_rows") or []:
                        lines.append(
                            f"| `{row.get('metric')}` | {fmt(row.get('value'))} | "
                            f"{fmt(row.get('scope'), 120)} | {fmt(row.get('method'), 160)} |"
                        )
                    lines.append("")
                for ce in ev_sec.get("clustering_evaluations") or []:
                    dref = ce.get("evaluation_dataset_ref") or {}
                    lines.append(
                        f"### {'Kümeleme Değerlendirmesi' if is_tr else 'Clustering Quality Evaluation'} "
                        f"(`{ce['clustering_id']}` · `{ce['algorithm'].upper()}`)"
                    )
                    lines.append("")
                    lines.append(
                        next_table(
                            f"Kümeleme geçerlilik metrikleri (N={int(dref.get('num_samples') or 0):,})."
                            if is_tr
                            else f"Clustering validity indices (N={int(dref.get('num_samples') or 0):,})."
                        )
                    )
                    lines.append("")
                    if is_tr:
                        lines.append("| Metrik | Değer | Kapsam | Hesaplama Yöntemi |")
                    else:
                        lines.append("| Metric | Value | Scope | Calculation Method |")
                    lines.append("|---|---:|---|---|")
                    for row in ce.get("metric_rows") or []:
                        lines.append(
                            f"| `{row.get('metric')}` | {fmt(row.get('value'))} | "
                            f"{fmt(row.get('scope'), 120)} | {fmt(row.get('method'), 160)} |"
                        )
                    lines.append("")

        # 12. Execution Environment
        if "execution_environment" in sec_num_map:
            lines.append(sec_heading("execution_environment"))
            lines.append("")
            env_sec = sections["execution_environment"]
            env = env_sec.get("effective_environment") or {}
            py = env.get("python") or {}
            os_i = env.get("os") or {}
            hw = env.get("hardware") or {}
            gpu = env.get("gpu_cuda") or {}
            libs = env.get("libraries") or {}

            lines.append(
                next_table(
                    "Sistem ve donanım çalışma ortamı özellikleri."
                    if is_tr
                    else "Computational hardware and runtime environment specifications."
                )
            )
            lines.append("")
            lines.append("| Bileşen | Özellik |" if is_tr else "| Component | Specification |")
            lines.append("|---|---|")
            lines.append(f"| {'Kayıt Kaynağı' if is_tr else 'Snapshot Source'} | `{env_sec.get('source')}` |")
            lines.append(f"| Python | `{py.get('version')}` ({py.get('implementation')}) |")
            lines.append(f"| {'İşletim Sistemi' if is_tr else 'Operating System'} | `{os_i.get('platform')}` |")
            lines.append(f"| CPU / RAM | {hw.get('cpu_model') or 'N/A'} ({hw.get('cpu_count')} cores) · {hw.get('ram_total_gb')} GB RAM |")
            gpu_str = (
                f"{gpu.get('gpu_count', 1)} GPU (CUDA={gpu.get('cuda_version')}, cuDNN={gpu.get('cudnn_version')})"
                if gpu.get("gpu_available")
                else ("CPU Only (GPU yok)" if is_tr else "CPU Only (No GPU)")
            )
            lines.append(f"| GPU / CUDA | {gpu_str} |")
            lines.append("")

            if libs:
                lines.append(
                    next_table(
                        "Yazılım kütüphane sürümleri."
                        if is_tr
                        else "Software library versions recorded for reproducibility."
                    )
                )
                lines.append("")
                lines.append("| Kütüphane | Sürüm |" if is_tr else "| Library | Version |")
                lines.append("|---|---|")
                for lk, lv in libs.items():
                    lines.append(f"| `{lk}` | `{lv or 'not installed'}` |")
                lines.append("")

        # 13. Artifacts & Reproducibility
        if "artifacts_and_reproducibility" in sec_num_map:
            lines.append(sec_heading("artifacts_and_reproducibility"))
            lines.append("")
            ar_sec = sections["artifacts_and_reproducibility"]
            reg_sum = ar_sec.get("summary") or {}
            lines.append(
                f"- **{'Deney Kimliği' if is_tr else 'Experiment ID'}**: `{ar_sec.get('experiment_id')}`"
            )
            lines.append(
                f"- **{'İlişkili Köken Raporu' if is_tr else 'Linked Provenance Report'}**: `{ar_sec.get('linked_provenance_report_id')}`"
            )
            cov_val = reg_sum.get("checksum_coverage_ratio")
            cov_str = f"{float(cov_val) * 100:.1f}%" if _is_finite_number(cov_val) else "—"
            lines.append(
                f"- **{'Bütünlük Özeti' if is_tr else 'Integrity Summary'}**: "
                f"{int(reg_sum.get('verified_files') or 0)} / {int(reg_sum.get('file_backed_artifacts') or 0)} "
                f"{'dosya doğrulandı' if is_tr else 'file-backed artifacts verified'} ({cov_str})"
            )
            lines.append("")

            seeds = ar_sec.get("random_seeds") or []
            if seeds:
                lines.append(
                    next_table(
                        "Kayıtlı rastgele tohum (seed) değerleri."
                        if is_tr
                        else "Recorded random seeds across pipeline stages."
                    )
                )
                lines.append("")
                lines.append("| Aşama | Tohum (Seed) |" if is_tr else "| Stage | Seed |")
                lines.append("|---|---:|")
                for s_item in seeds:
                    lines.append(f"| {fmt(s_item.get('stage'))} | `{fmt(s_item.get('seed'), 40)}` |")
                lines.append("")

            model_arts = ar_sec.get("model_artifacts") or []
            if model_arts:
                lines.append(
                    next_table(
                        "Model artefaktları ve kriptografik bütünlük özetleri."
                        if is_tr
                        else "Serialized model artifacts and cryptographic integrity digests."
                    )
                )
                lines.append("")
                if is_tr:
                    lines.append("| Model | Sürüm | Ağırlık Dosyası | Boyut | Ağırlık SHA-256 | Mimari SHA-256 |")
                else:
                    lines.append("| Model | Version | Weights Path | Size | Weights SHA-256 | Architecture SHA-256 |")
                lines.append("|---|---|---|---:|---|---|")
                for art in model_arts:
                    lines.append(
                        f"| {fmt(art.get('name'))} | `{fmt(art.get('version'), 40)}` | "
                        f"`{fmt(art.get('weights_path'), 60)}` | {fmt_sz(art.get('weights_size_bytes'))} | "
                        f"`{art.get('weights_sha256') or 'N/A'}` | `{art.get('architecture_sha256') or 'N/A'}` |"
                    )
                lines.append("")

            all_arts = ar_sec.get("artifacts") or []
            if all_arts:
                lines.append(
                    next_table(
                        "Kanıtlanabilir artefakt kayıt defteri (Artifact Registry)."
                        if is_tr
                        else "Canonical artifact registry and SHA-256 integrity audit."
                    )
                )
                lines.append("")
                if is_tr:
                    lines.append("| Artefakt ID | İsim | Tip | Durum | Boyut | SHA-256 |")
                else:
                    lines.append("| Artifact ID | Name | Type | Status | Size | SHA-256 |")
                lines.append("|---|---|---|---|---:|---|")
                for a in all_arts:
                    lines.append(
                        f"| `{a.get('artifact_id') or '—'}` | {fmt(a.get('artifact_name'))} | "
                        f"`{fmt(a.get('artifact_type'))}` | `{fmt(a.get('integrity_status'))}` | "
                        f"{fmt_sz(a.get('file_size_bytes'))} | `{a.get('sha256') or 'N/A'}` |"
                    )
                lines.append("")

        # 14. Limitations & Notes
        if "limitations_and_notes" in sec_num_map:
            lines.append(sec_heading("limitations_and_notes"))
            lines.append("")
            lim_sec = sections["limitations_and_notes"]
            items = lim_sec.get("items") or []
            if not items:
                lines.append(na_msg)
                lines.append("")
            else:
                lines.append(
                    next_table(
                        "Tespit edilen sınırlılıklar, uyarılar ve tekrarlanabilirlik notları."
                        if is_tr
                        else "Identified limitations, discrepancies, and reproducibility notes."
                    )
                )
                lines.append("")
                if is_tr:
                    lines.append("| Önem | Kod | Açıklama |")
                else:
                    lines.append("| Severity | Code | Description |")
                lines.append("|---|---|---|")
                for it in items:
                    lines.append(
                        f"| `{str(it.get('severity') or 'info').upper()}` | `{fmt(it.get('code'), 60)}` | "
                        f"{fmt(it.get('text'), 360)} |"
                    )
                lines.append("")

        return "\n".join(lines).strip() + "\n"


ExperimentRecordBuilder = ExperimentRecordService
