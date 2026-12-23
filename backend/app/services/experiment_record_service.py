"""
Detailed 11-Section Academic ML Experiment Record Service.

Builds a reproducible, self-contained academic ML Experiment Record (JSON + Markdown)
covering all 11 standard scientific documentation sections:
  1. Dataset Provenance
  2. Preprocessing Configuration
  3. Model Architecture
  4. Training Configuration
  5. Training History
  6. Model Artifact
  7. Feature Extraction
  8. Dimensionality Reduction
  9. Clustering Configuration
  10. Evaluation
  11. Execution Environment

Supports selectable English (`en`) and Turkish (`tr`) localized rendering and works
retroactively on all historical SignalML SQLite/NPZ records as well as enriched new runs.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.core.config import DATASETS_DIR, resolve_storage_path
from app.core.database import get_db_connection
from app.core.responses import sanitize_for_json
from app.services.lineage_service import (
    LineageService,
    _normalize_lang,
    _safe_json_loads,
    _stage_label,
)


SECTION_KEYS = (
    "dataset_provenance",
    "preprocessing_configuration",
    "model_architecture",
    "training_configuration",
    "training_history",
    "model_artifact",
    "feature_extraction",
    "dimensionality_reduction",
    "clustering_configuration",
    "evaluation",
    "execution_environment",
)

SECTION_TITLES: Dict[str, Dict[str, str]] = {
    "en": {
        "dataset_provenance": "1. Dataset Provenance",
        "preprocessing_configuration": "2. Preprocessing Configuration",
        "model_architecture": "3. Model Architecture",
        "training_configuration": "4. Training Configuration",
        "training_history": "5. Training History",
        "model_artifact": "6. Model Artifact",
        "feature_extraction": "7. Feature Extraction",
        "dimensionality_reduction": "8. Dimensionality Reduction",
        "clustering_configuration": "9. Clustering Configuration",
        "evaluation": "10. Evaluation",
        "execution_environment": "11. Execution Environment",
    },
    "tr": {
        "dataset_provenance": "1. Veri Seti Kökeni (Dataset Provenance)",
        "preprocessing_configuration": "2. Ön İşleme Yapılandırması (Preprocessing Configuration)",
        "model_architecture": "3. Model Mimarisi (Model Architecture)",
        "training_configuration": "4. Eğitim Yapılandırması (Training Configuration)",
        "training_history": "5. Eğitim Geçmişi (Training History)",
        "model_artifact": "6. Model Artefaktı (Model Artifact)",
        "feature_extraction": "7. Özellik Çıkarımı (Feature Extraction)",
        "dimensionality_reduction": "8. Boyut İndirgeme (Dimensionality Reduction)",
        "clustering_configuration": "9. Kümeleme Yapılandırması (Clustering Configuration)",
        "evaluation": "10. Değerlendirme (Evaluation)",
        "execution_environment": "11. Çalışma Ortamı (Execution Environment)",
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
        "precision": "Precision score (weighted/macro as configured)",
        "recall": "Recall score (weighted/macro as configured)",
        "f1_score": "F1 harmonic mean of precision and recall",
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
        "precision": "Kesinlik (Precision) skoru",
        "recall": "Duyarlılık (Recall) skoru",
        "f1_score": "F1 skoru (kesinlik ve duyarlılığın harmonik ortalaması)",
        "mse": "Ortalama Kare Hata (MSE): ortalama((y_gerçek - y_tahmin)^2)",
        "mae": "Ortalama Mutlak Hata (MAE): ortalama(|y_gerçek - y_tahmin|)",
        "rmse": "Kök Ortalama Kare Hata (RMSE): sqrt(MSE)",
        "r2": "Belirtme Katsayısı (R^2)",
    },
}


def _sha256_file(path: Optional[Path]) -> Optional[str]:
    if not path or not path.exists() or not path.is_file():
        return None
    try:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(sanitize_for_json(obj), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _resolve_ds_path(record: Dict[str, Any]) -> Optional[Path]:
    fpath = resolve_storage_path(record.get("file_path"))
    if fpath and fpath.exists():
        return fpath
    ds_id = str(record.get("id") or "")
    proj_id = str(record.get("project_id") or "")
    if ds_id and proj_id:
        cand = DATASETS_DIR / proj_id / f"{ds_id}.npz"
        if cand.exists():
            return cand
    return None


def _inspect_dataset_npz(path: Optional[Path]) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "file_exists": bool(path and path.exists()),
        "file_size_bytes": int(path.stat().st_size) if (path and path.exists()) else None,
        "sha256_checksum": _sha256_file(path),
        "dtype": None,
        "array_shape": None,
        "missing_values": {
            "nan_count": None,
            "inf_count": None,
            "total_elements": None,
            "missing_ratio": None,
        },
    }
    if not path or not path.exists():
        return info
    try:
        with np.load(str(path), allow_pickle=False) as npz:
            arr_key = "data" if "data" in npz.files else ("X_seq" if "X_seq" in npz.files else None)
            if arr_key is not None:
                arr = npz[arr_key]
                info["dtype"] = str(arr.dtype)
                info["array_shape"] = [int(x) for x in arr.shape]
                total_el = int(arr.size)
                if np.issubdtype(arr.dtype, np.floating):
                    nan_cnt = int(np.isnan(arr).sum())
                    inf_cnt = int(np.isinf(arr).sum())
                else:
                    nan_cnt = 0
                    inf_cnt = 0
                info["missing_values"] = {
                    "nan_count": nan_cnt,
                    "inf_count": inf_cnt,
                    "total_elements": total_el,
                    "missing_ratio": round((nan_cnt + inf_cnt) / total_el, 6) if total_el > 0 else 0.0,
                }
    except Exception:
        pass
    return info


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
        vals = hist.get(monitor_key) or []
        best_idx = None
        best_val = None
        for idx, val in enumerate(vals, 1):
            try:
                fv = float(val)
                if np.isfinite(fv) and (best_val is None or fv < best_val):
                    best_val = fv
                    best_idx = idx
            except Exception:
                continue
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
            "gpu_cuda": {"gpu_available": False, "gpu_count": 0, "gpu_devices": [], "cuda_version": None, "cudnn_version": None},
            "libraries": {},
        }


def _compute_cluster_signal_profiles(clustering_id: str) -> Dict[str, Any]:
    """Computes per-cluster signal summary statistics and downsampled mean/SD waveforms."""
    for signal_source in ("raw", "active"):
        try:
            aligned = LineageService.align_clustering_to_dataset(
                clustering_id=clustering_id,
                signal_source=signal_source,
            )
            signals = np.asarray(aligned["aligned_signals"], dtype=np.float64)
            labels = np.asarray(aligned["cluster_labels"], dtype=np.int64).reshape(-1)
            matched_mask = aligned.get("matched_mask")
            if matched_mask is not None:
                mask = np.asarray(matched_mask, dtype=bool).reshape(-1)
                if len(mask) == len(labels) and len(mask) == signals.shape[0]:
                    signals = signals[mask]
                    labels = labels[mask]

            if signals.ndim != 2 or signals.shape[0] == 0 or signals.shape[1] == 0:
                continue

            L = int(signals.shape[1])
            if L <= 256:
                x_idx = np.arange(L, dtype=np.int64)
            else:
                x_idx = np.linspace(0, L - 1, 256, dtype=np.int64)

            valid_cids = sorted({int(c) for c in np.unique(labels) if int(c) >= 0})
            profiles: List[Dict[str, Any]] = []
            for c in valid_cids:
                X_c = signals[labels == c]
                n_c = int(X_c.shape[0])
                if n_c == 0:
                    continue
                m = np.mean(X_c, axis=1)
                r = np.sqrt(np.mean(X_c ** 2, axis=1))
                p = np.max(np.abs(X_c), axis=1)
                mean_wf_full = np.mean(X_c, axis=0)
                std_wf_full = np.std(X_c, axis=0)
                profiles.append({
                    "cluster_id": int(c),
                    "label": f"Cluster {int(c)}",
                    "sample_count": n_c,
                    "mean_val": float(np.mean(m)),
                    "mean_val_std": float(np.std(m)),
                    "rms_mean": float(np.mean(r)),
                    "rms_std": float(np.std(r)),
                    "peak_abs_mean": float(np.mean(p)),
                    "peak_abs_std": float(np.std(p)),
                    "min_val": float(np.min(X_c)),
                    "max_val": float(np.max(X_c)),
                    "peak_index": int(np.argmax(np.abs(mean_wf_full))),
                    "mean_waveform": [round(float(x), 6) for x in mean_wf_full[x_idx]],
                    "std_waveform": [round(float(x), 6) for x in std_wf_full[x_idx]],
                })

            if not profiles:
                continue

            target_ds = aligned.get("target_dataset") or {}
            return {
                "available": len(profiles) > 0,
                "signal_source_name": target_ds.get("name") or "",
                "is_root_raw": bool(target_ds.get("is_root_raw", False)),
                "signal_length": int(L),
                "x_axis_indices": [int(i) for i in x_idx.tolist()],
                "profiles": profiles,
            }
        except Exception:
            continue

    return {"available": False, "profiles": []}


class ExperimentRecordService:
    """Assembles the full 11-section ML Experiment Record (JSON + Markdown) for any entity."""

    @staticmethod
    def build_experiment_record(
        entity_type: str,
        entity_id: str,
        lang: str = "en",
        include_model_artifact: bool = True,
        include_dim_reduction: bool = True,
    ) -> Dict[str, Any]:
        norm_lang = _normalize_lang(lang)
        lineage = LineageService.get_entity_lineage(entity_type=entity_type, entity_id=entity_id, lang=norm_lang)
        project_id = str(lineage["project_id"])
        target_node = lineage["target_node"]
        sub_nodes = lineage["subgraph"]["nodes"]
        sub_edges = lineage["subgraph"]["edges"]

        # Collect entity IDs in chronological subgraph order
        ds_ids = [n["entity_id"] for n in sub_nodes if n.get("entity_type") == "dataset"]
        model_ids = [n["entity_id"] for n in sub_nodes if n.get("entity_type") == "model"]
        run_ids = [n["entity_id"] for n in sub_nodes if n.get("entity_type") == "training_run"]
        feat_ids = [n["entity_id"] for n in sub_nodes if n.get("entity_type") == "feature"]
        clust_ids = [n["entity_id"] for n in sub_nodes if n.get("entity_type") == "clustering"]

        # Load DB rows for all entities in subgraph
        with get_db_connection() as conn:
            proj_row = conn.execute("SELECT id, name, description FROM projects WHERE id = ?", (project_id,)).fetchone()
            project_name = str(proj_row["name"]) if proj_row else project_id

            def _fetch_map(table: str, ids: List[str]) -> Dict[str, Dict[str, Any]]:
                if not ids:
                    return {}
                placeholders = ",".join("?" for _ in ids)
                rows = conn.execute(f"SELECT * FROM {table} WHERE id IN ({placeholders})", tuple(ids)).fetchall()
                return {str(r["id"]): dict(r) for r in rows}

            ds_map = _fetch_map("datasets", ds_ids)
            model_map = _fetch_map("models", model_ids)
            run_map = _fetch_map("training_runs", run_ids)
            feat_map = _fetch_map("features", feat_ids)
            clust_map = _fetch_map("clusterings", clust_ids)

        node_by_entity: Dict[Tuple[str, str], Dict[str, Any]] = {
            (str(n.get("entity_type")), str(n.get("entity_id"))): n for n in sub_nodes
        }

        # Map parent dataset IDs from subgraph edges
        parent_ds_by_child: Dict[str, str] = {}
        for e in sub_edges:
            if str(e.get("source", "")).startswith("dataset:") and str(e.get("target", "")).startswith("dataset:"):
                parent_ds_by_child[e["target"].split(":", 1)[1]] = e["source"].split(":", 1)[1]

        # Map feature_id -> saved feature dataset_id if present
        saved_feat_ds_by_feat: Dict[str, str] = {}
        for ds_id in ds_ids:
            drow = ds_map.get(ds_id)
            if not drow:
                continue
            dmeta = _safe_json_loads(drow.get("metadata_json"), {})
            sfid = str(dmeta.get("source_feature_id") or dmeta.get("feature_id") or "").strip()
            if sfid:
                saved_feat_ds_by_feat[sfid] = ds_id

        # ------------------------------------------------------------------
        # Section 1: Dataset Provenance
        # ------------------------------------------------------------------
        dataset_entries: List[Dict[str, Any]] = []
        ds_checksums: Dict[str, Optional[str]] = {}
        for ds_id in ds_ids:
            drow = ds_map.get(ds_id)
            if not drow:
                continue
            dmeta = _safe_json_loads(drow.get("metadata_json"), {})
            nd = node_by_entity.get(("dataset", ds_id), {})
            nk = str(nd.get("node_kind") or "raw_dataset")
            npz_path = _resolve_ds_path(drow)
            npz_info = _inspect_dataset_npz(npz_path)
            ds_checksums[ds_id] = npz_info["sha256_checksum"]

            cols_raw = dmeta.get("columns") if isinstance(dmeta.get("columns"), list) else []
            seq_cols = (
                (dmeta.get("pipeline_state") or {}).get("sequence_columns")
                if isinstance(dmeta.get("pipeline_state"), dict)
                else None
            ) or dmeta.get("sequence_columns") or []
            schema_cols = (dmeta.get("schema_config") or {}).get("columns") if isinstance(dmeta.get("schema_config"), dict) else {}
            extra_roles: Dict[str, str] = {}
            if isinstance(schema_cols, dict):
                for cname, ccfg in schema_cols.items():
                    if isinstance(ccfg, dict) and ccfg.get("role") not in (None, "input"):
                        extra_roles[str(cname)] = str(ccfg.get("role"))

            shape_str = (
                " × ".join(str(x) for x in npz_info["array_shape"])
                if npz_info.get("array_shape")
                else f"{int(drow.get('row_count') or 0)} × {int(drow.get('col_count') or 0)}"
            )
            dataset_entries.append({
                "dataset_id": ds_id,
                "name": str(drow.get("name") or ds_id),
                "node_kind": nk,
                "stage_label": _stage_label(nk, norm_lang),
                "original_filename": dmeta.get("original_filename"),
                "file_path": str(drow.get("file_path") or ""),
                "file_format": str(drow.get("file_format") or "npz"),
                "sha256_checksum": npz_info["sha256_checksum"],
                "file_size_bytes": npz_info["file_size_bytes"],
                "columns": {
                    "count": len(cols_raw) if cols_raw else int(drow.get("col_count") or 0),
                    "sample_columns": [str(c) for c in cols_raw[:20]],
                    "sequence_column_count": len(seq_cols) if isinstance(seq_cols, list) else int(drow.get("col_count") or 0),
                    "label_col": drow.get("label_col"),
                    "extra_columns_roles": extra_roles,
                },
                "dtype": npz_info["dtype"],
                "shape": shape_str,
                "array_shape": npz_info["array_shape"],
                "row_count": int(drow.get("row_count") or 0),
                "col_count": int(drow.get("col_count") or 0),
                "missing_values": npz_info["missing_values"],
                "data_version": f"{ds_id[:8]}@{drow.get('created_at') or ''}",
                "created_at": drow.get("created_at"),
            })

        # ------------------------------------------------------------------
        # Section 2: Preprocessing Configuration
        # ------------------------------------------------------------------
        preproc_stages: List[Dict[str, Any]] = []
        order_idx = 0
        for ds_id in ds_ids:
            nd = node_by_entity.get(("dataset", ds_id), {})
            nk = str(nd.get("node_kind") or "raw_dataset")
            if nk in ("raw_dataset", "feature_dataset"):
                continue
            drow = ds_map.get(ds_id) or {}
            dmeta = _safe_json_loads(drow.get("metadata_json"), {})
            order_idx += 1
            stage_steps: List[Dict[str, Any]] = []
            stage_params: Dict[str, Any] = {}
            if nk == "signal_processing":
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
            elif nk == "balance":
                stage_params = dmeta.get("balance_info") or (nd.get("params") or {}).get("balance_info") or {}
            elif nk == "shuffle":
                stage_params = dmeta.get("shuffle_info") or (nd.get("params") or {}).get("shuffle_info") or {}
            else:
                stage_params = nd.get("params") or {}

            preproc_stages.append({
                "order": order_idx,
                "node_kind": nk,
                "stage_label": _stage_label(nk, norm_lang),
                "name": str(drow.get("name") or nd.get("label") or ds_id),
                "input_dataset_id": parent_ds_by_child.get(ds_id),
                "output_dataset_id": ds_id,
                "output_checksum": ds_checksums.get(ds_id),
                "steps": stage_steps,
                "parameters": stage_params,
                "created_at": drow.get("created_at"),
            })

        # ------------------------------------------------------------------
        # Section 3: Model Architecture & Section 6: Model Artifact
        # ------------------------------------------------------------------
        model_arch_entries: List[Dict[str, Any]] = []
        model_artifact_entries: List[Dict[str, Any]] = []
        for mid in model_ids:
            mrow = model_map.get(mid)
            if not mrow:
                continue
            arch = LineageService._extract_model_architecture(mrow)
            model_arch_entries.append({
                "model_id": mid,
                "name": str(mrow.get("name") or mid),
                "task_type": str(mrow.get("task_type") or "unknown"),
                "total_params": arch["total_params"],
                "trainable_params": arch["trainable_params"],
                "non_trainable_params": arch["non_trainable_params"],
                "input_shapes": arch["input_shapes"],
                "output_shapes": arch["output_shapes"],
                "layer_count": arch["layer_count"],
                "layers": arch["architecture_layers"],
                "connections": arch["connections"],
            })

            wpath = resolve_storage_path(mrow.get("weights_path"))
            w_exists = bool(wpath and wpath.exists())
            w_size = int(wpath.stat().st_size) if w_exists else None
            w_sha = _sha256_file(wpath) if w_exists else None
            graph_obj = _safe_json_loads(mrow.get("graph_json"), {})
            summary_obj = _safe_json_loads(mrow.get("summary_json"), {})
            updated_at = mrow.get("updated_at") or mrow.get("created_at") or ""
            model_artifact_entries.append({
                "model_id": mid,
                "name": str(mrow.get("name") or mid),
                "weights_path": str(mrow.get("weights_path") or ""),
                "weights_exists": w_exists,
                "weights_size_bytes": w_size,
                "weights_sha256": w_sha,
                "architecture_sha256": _sha256_json(graph_obj),
                "summary_sha256": _sha256_json(summary_obj),
                "version": f"{mid[:8]}@{updated_at}",
                "created_at": mrow.get("created_at"),
                "updated_at": mrow.get("updated_at"),
            })

        # ------------------------------------------------------------------
        # Section 4: Training Configuration & Section 5: Training History
        # ------------------------------------------------------------------
        training_cfg_entries: List[Dict[str, Any]] = []
        training_hist_entries: List[Dict[str, Any]] = []
        training_eval_entries: List[Dict[str, Any]] = []
        recorded_env_snapshots: List[Dict[str, Any]] = []

        for tid in run_ids:
            tr = run_map.get(tid)
            if not tr:
                continue
            cfg = _safe_json_loads(tr.get("config_json"), {})
            hist = _safe_json_loads(tr.get("history_json"), {})
            eval_res = _safe_json_loads(tr.get("evaluation_json"), {})
            if not isinstance(cfg, dict):
                cfg = {}
            if not isinstance(hist, dict):
                hist = {}
            if not isinstance(eval_res, dict):
                eval_res = {}

            split_info = eval_res.get("split_info") if isinstance(eval_res.get("split_info"), dict) else {}
            callbacks_info: List[Dict[str, Any]] = []
            if cfg.get("early_stopping"):
                callbacks_info.append({
                    "name": "EarlyStopping",
                    "patience": cfg.get("patience", 5),
                    "monitor": "val_loss" if (cfg.get("val_split") or cfg.get("val_dataset_id")) else "loss",
                    "restore_best_weights": True,
                })
            if cfg.get("frozen_layers"):
                callbacks_info.append({
                    "name": "FrozenLayers",
                    "layers": cfg.get("frozen_layers"),
                })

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
                "seed": cfg.get("seed"),
                "shuffle": cfg.get("shuffle"),
                "metrics": cfg.get("metrics"),
                "resume": bool(cfg.get("resume", False)),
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

            training_hist_entries.append(_derive_training_history_summary(tr, cfg, hist, eval_res))

            # Collect scalar training evaluation metrics
            scalar_eval = {
                k: v for k, v in eval_res.items()
                if k not in ("split_info", "training_summary", "execution_environment", "evaluated_on")
                and isinstance(v, (int, float, str, bool))
            }
            if scalar_eval:
                method_desc = _METRIC_METHOD_DESCRIPTIONS[norm_lang]
                training_eval_entries.append({
                    "training_run_id": tid,
                    "dataset_id": str(tr.get("dataset_id") or ""),
                    "evaluated_on": eval_res.get("evaluated_on") or split_info.get("evaluated_on") or "eval",
                    "evaluated_at": tr.get("finished_at") or tr.get("created_at"),
                    "metrics": scalar_eval,
                    "metric_methods": {k: method_desc.get(k, k) for k in scalar_eval},
                })

            if isinstance(eval_res.get("execution_environment"), dict):
                recorded_env_snapshots.append({
                    "source_type": "training_run",
                    "source_id": tid,
                    "environment": eval_res["execution_environment"],
                })

        # ------------------------------------------------------------------
        # Section 7: Feature Extraction
        # ------------------------------------------------------------------
        feature_entries: List[Dict[str, Any]] = []
        for fid in feat_ids:
            frow = feat_map.get(fid)
            if not frow:
                continue
            fpath = resolve_storage_path(frow.get("file_path"))
            mid = str(frow.get("model_id") or "")
            feature_entries.append({
                "feature_id": fid,
                "source_model_id": mid,
                "source_model_name": str((model_map.get(mid) or {}).get("name") or mid[:8]),
                "source_dataset_id": str(frow.get("dataset_id") or ""),
                "layer_id": str(frow.get("layer_id") or ""),
                "shape": _safe_json_loads(frow.get("shape_json"), []),
                "sample_count": int(frow.get("sample_count") or 0),
                "feature_dim": int(frow.get("feature_dim") or 0),
                "file_path": str(frow.get("file_path") or ""),
                "file_size_bytes": int(fpath.stat().st_size) if (fpath and fpath.exists()) else None,
                "sha256_checksum": _sha256_file(fpath),
                "saved_feature_dataset_id": saved_feat_ds_by_feat.get(fid),
                "created_at": frow.get("created_at"),
            })

        # ------------------------------------------------------------------
        # Section 8: Dimensionality Reduction & Section 9: Clustering Config
        # & Section 10: Clustering Evaluation
        # ------------------------------------------------------------------
        dim_red_entries: List[Dict[str, Any]] = []
        clust_cfg_entries: List[Dict[str, Any]] = []
        clust_eval_entries: List[Dict[str, Any]] = []

        for cid in clust_ids:
            crow = clust_map.get(cid)
            if not crow:
                continue
            cparams = _safe_json_loads(crow.get("params_json"), {})
            cmetrics = _safe_json_loads(crow.get("metrics_json"), {})
            if not isinstance(cparams, dict):
                cparams = {}
            if not isinstance(cmetrics, dict):
                cmetrics = {}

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

            if rpath and rpath.exists():
                try:
                    with np.load(str(rpath), allow_pickle=False) as npz:
                        if "reduction_method" in npz.files:
                            red_method = str(npz["reduction_method"].item() if npz["reduction_method"].ndim == 0 else npz["reduction_method"])
                        if "reduction_info_json" in npz.files:
                            raw_ri = npz["reduction_info_json"].item() if npz["reduction_info_json"].ndim == 0 else str(npz["reduction_info_json"])
                            parsed_ri = _safe_json_loads(raw_ri, {})
                            if isinstance(parsed_ri, dict):
                                red_info = parsed_ri
                        if "explained_variance_2d" in npz.files:
                            ev2 = [round(float(x), 6) for x in np.asarray(npz["explained_variance_2d"]).reshape(-1).tolist()]
                        if "explained_variance_3d" in npz.files:
                            ev3 = [round(float(x), 6) for x in np.asarray(npz["explained_variance_3d"]).reshape(-1).tolist()]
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
                                cluster_dist_list.append({
                                    "cluster_id": int(u_lbl),
                                    "label": "Noise (-1)" if int(u_lbl) == -1 else f"Cluster {int(u_lbl)}",
                                    "count": int(u_cnt),
                                    "ratio": round(float(u_cnt) / num_samples, 6) if num_samples > 0 else 0.0,
                                })
                                if int(u_lbl) == -1:
                                    noise_count = int(u_cnt)
                            if noise_count > 0:
                                noise_idxs = np.where(labels_arr == -1)[0][:25]
                                if "sample_ids" in npz.files and len(npz["sample_ids"]) == num_samples:
                                    sids = npz["sample_ids"]
                                    for ni in noise_idxs.tolist():
                                        sv = sids[ni]
                                        noise_sample_ids_preview.append(
                                            sv.decode("utf-8", errors="replace") if isinstance(sv, (bytes, np.bytes_)) else str(sv)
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
                k: v for k, v in red_info.items()
                if k not in ("scaler", "execution_environment")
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

            valid_cluster_ids = [d["cluster_id"] for d in cluster_dist_list if d["cluster_id"] != -1]
            n_clusters = len(valid_cluster_ids) if cluster_dist_list else cmetrics.get("n_clusters", cparams.get("n_clusters"))
            noise_ratio = (
                round(float(noise_count) / num_samples, 6)
                if num_samples > 0
                else cmetrics.get("noise_ratio", 0.0)
            )
            clust_cfg_entries.append({
                "clustering_id": cid,
                "name": str(cparams.get("name") or f"{str(crow.get('algorithm') or 'clustering').upper()} ({cid[:8]})"),
                "run_kind": str(crow.get("run_kind") or "standard"),
                "hierarchy_depth": int(crow.get("hierarchy_depth") or 0),
                "parent_clustering_id": crow.get("parent_clustering_id"),
                "parent_clusters": _safe_json_loads(crow.get("parent_clusters_json"), None),
                "algorithm": str(crow.get("algorithm") or "unknown"),
                "parameters": cparams,
                "input_data_ref": {
                    "source_type": str(crow.get("source_type") or ""),
                    "source_id": str(crow.get("source_id") or ""),
                    "num_samples": num_samples,
                    "input_dim": input_dim,
                },
                "n_clusters": n_clusters,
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
                k: v for k, v in cmetrics.items()
                if isinstance(v, (int, float, str, bool)) and k not in ("num_samples", "n_samples", "n_clusters")
            }
            method_desc = _METRIC_METHOD_DESCRIPTIONS[norm_lang]
            clust_eval_entries.append({
                "clustering_id": cid,
                "algorithm": str(crow.get("algorithm") or "unknown"),
                "evaluation_dataset_ref": {
                    "source_type": str(crow.get("source_type") or ""),
                    "source_id": str(crow.get("source_id") or ""),
                    "num_samples": num_samples,
                },
                "evaluated_at": crow.get("created_at"),
                "metrics": scalar_cmetrics,
                "metric_methods": {k: method_desc.get(k, k) for k in scalar_cmetrics},
            })

        # ------------------------------------------------------------------
        # Section 11: Execution Environment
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
            if norm_lang == "tr"
            else "Computed solely for 2D/3D visual preview in the UI; not used as an input to clustering."
        )
        sections: Dict[str, Any] = {
            "dataset_provenance": {
                "applicable": len(dataset_entries) > 0,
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
            "model_artifact": {
                "applicable": len(model_artifact_entries) > 0,
                "artifacts": model_artifact_entries,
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
            "clustering_configuration": {
                "applicable": len(clust_cfg_entries) > 0,
                "clusterings": clust_cfg_entries,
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
        }

        visible_section_keys = [
            k for k in SECTION_KEYS
            if not (
                (k == "model_artifact" and not include_model_artifact)
                or (k == "dimensionality_reduction" and not include_dim_reduction)
            )
        ]

        generated_at = datetime.now(timezone.utc).isoformat()
        record: Dict[str, Any] = {
            "schema_version": "1.0",
            "lang": norm_lang,
            "generated_at_utc": generated_at,
            "project_id": project_id,
            "project_name": project_name,
            "entity_type": lineage["entity_type"],
            "entity_id": lineage["entity_id"],
            "target_label": target_node.get("label"),
            "target_node_kind": target_node.get("node_kind"),
            "options": {
                "include_model_artifact": bool(include_model_artifact),
                "include_dim_reduction": bool(include_dim_reduction),
            },
            "visible_section_keys": visible_section_keys,
            "section_titles": SECTION_TITLES[norm_lang],
            "sections": sections,
        }
        record["abstract"] = ExperimentRecordService._build_experiment_abstract(record, lang=norm_lang)
        record["markdown"] = ExperimentRecordService._render_markdown(
            record,
            lang=norm_lang,
            include_model_artifact=include_model_artifact,
            include_dim_reduction=include_dim_reduction,
        )
        return sanitize_for_json(record)

    @staticmethod
    def _format_md_val(val: Any, max_len: int = 220) -> str:
        if val is None:
            return "—"
        if isinstance(val, bool):
            return "true" if val else "false"
        if isinstance(val, int):
            return f"{val:,}"
        if isinstance(val, float):
            if not np.isfinite(val):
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
                s = ", ".join(ExperimentRecordService._format_md_val(x, max_len=60) for x in val[:20])
                if len(val) > 20:
                    s += f", … (+{len(val) - 20})"
            else:
                s = "; ".join(ExperimentRecordService._format_md_val(x, max_len=80) for x in val[:10])
        elif isinstance(val, dict):
            if not val:
                return "—"
            parts = [
                f"{k}={ExperimentRecordService._format_md_val(v, max_len=70)}"
                for k, v in list(val.items())[:12]
                if v not in (None, "", [], {})
            ]
            if len(val) > 12:
                parts.append(f"… (+{len(val) - 12})")
            s = "; ".join(parts) if parts else "—"
        else:
            s = str(val)
        s = s.replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()
        if len(s) > max_len:
            s = s[: max_len - 1].rstrip() + "…"
        return s or "—"

    @staticmethod
    def _format_tensor_shape(val: Any) -> str:
        """Formats per-sample tensor shapes, stripping leading Keras batch dims (`None`/`-1`)."""
        if val is None:
            return "—"

        def _strip(seq: Any) -> Any:
            if isinstance(seq, (list, tuple)):
                if not seq:
                    return seq
                if all(isinstance(x, (list, tuple)) for x in seq):
                    return [_strip(sub) for sub in seq]
                items = list(seq)
                if len(items) >= 2 and items[0] in (None, -1, "None", "none", "?"):
                    return items[1:]
                return items
            return seq

        def _fmt_one(seq: Any) -> str:
            cleaned = _strip(seq)
            if not isinstance(cleaned, (list, tuple)):
                return str(cleaned)
            dims = ["None" if d in (None, -1, "None") else str(d) for d in cleaned]
            if not dims:
                return "()"
            if len(dims) == 1:
                return f"({dims[0]},)"
            return "(" + ", ".join(dims) + ")"

        if isinstance(val, str):
            s = val.strip()
            if not s:
                return "—"

            def _clean_match(m: re.Match) -> str:
                inner = m.group(1)
                parts = [p.strip() for p in inner.split(",") if p.strip() != ""]
                if len(parts) >= 2 and parts[0] in ("None", "none", "-1", "?"):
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
                return ", ".join(ExperimentRecordService._format_tensor_shape(x) for x in val)
            return _fmt_one(val)

        return str(val)

    @staticmethod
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

    @staticmethod
    def _build_experiment_abstract(record: Dict[str, Any], lang: str = "en") -> str:
        is_tr = _normalize_lang(lang) == "tr"
        secs = record.get("sections") or {}
        parts: List[str] = []

        # Dataset provenance
        ds_list = (secs.get("dataset_provenance") or {}).get("datasets") or []
        if ds_list:
            ds0 = ds_list[0]
            mv = ds0.get("missing_values") or {}
            miss_ratio = mv.get("missing_ratio")
            miss_txt = (
                f" (eksik değer oranı={miss_ratio:.4f})" if (is_tr and isinstance(miss_ratio, (int, float)))
                else f" (missing ratio={miss_ratio:.4f})" if isinstance(miss_ratio, (int, float))
                else ""
            )
            if is_tr:
                parts.append(
                    f"Bu tekrarlanabilir makine öğrenmesi deney kaydı, `{ds0.get('name')}` kök veri seti "
                    f"({ds0.get('shape')}, {ds0.get('dtype') or 'float'}{miss_txt}) ile başlayan ve toplam "
                    f"{len(ds_list)} veri seti sürümünü kapsayan hesaplamalı hattı belgelemektedir."
                )
            else:
                parts.append(
                    f"This reproducible machine learning experiment record documents the end-to-end computational workflow "
                    f"originating from root dataset `{ds0.get('name')}` ({ds0.get('shape')}, {ds0.get('dtype') or 'float'}{miss_txt}) "
                    f"across {len(ds_list)} tracked dataset revision(s)."
                )

        # Preprocessing
        pp_stages = (secs.get("preprocessing_configuration") or {}).get("stages") or []
        if pp_stages:
            stage_names = [str(s.get("stage_label") or s.get("node_kind")) for s in pp_stages]
            if is_tr:
                parts.append(
                    f"Veri hazırlama süreci {len(pp_stages)} aşamadan ({', '.join(stage_names)}) oluşmaktadır."
                )
            else:
                parts.append(
                    f"Data preparation comprised {len(pp_stages)} tracked stage(s) ({', '.join(stage_names)})."
                )

        # Model & Training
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

        # Features, Dim Red & Clustering
        feats = (secs.get("feature_extraction") or {}).get("extractions") or []
        if feats:
            f0 = feats[-1]
            if is_tr:
                parts.append(
                    f"`{f0.get('layer_id')}` katmanından {f0.get('sample_count', 0):,} × {f0.get('feature_dim', 0)} "
                    f"boyutunda öznitelik temsilleri çıkarılmıştır."
                )
            else:
                parts.append(
                    f"Latent representations ({f0.get('sample_count', 0):,} × {f0.get('feature_dim', 0)}) "
                    f"were extracted from layer `{f0.get('layer_id')}`."
                )

        clusts = (secs.get("clustering_configuration") or {}).get("clusterings") or []
        cevals = (secs.get("evaluation") or {}).get("clustering_evaluations") or []
        if clusts:
            c0 = clusts[-1]
            n_cl = c0.get("n_clusters")
            sil_val = None
            if cevals:
                sil_val = (cevals[-1].get("metrics") or {}).get("silhouette_score")
            sil_txt = (
                (f" ve Silhouette skoru {sil_val:.4f} elde edilmiştir" if is_tr else f" with a Silhouette score of {sil_val:.4f}")
                if isinstance(sil_val, (int, float))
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

        # Environment
        env = (secs.get("execution_environment") or {}).get("effective_environment") or {}
        py_v = (env.get("python") or {}).get("version")
        gpu = env.get("gpu_cuda") or {}
        hw_txt = (
            f"{gpu.get('gpu_count', 1)} GPU (CUDA {gpu.get('cuda_version') or 'N/A'})"
            if gpu.get("gpu_available")
            else "CPU"
        )
        if py_v:
            if is_tr:
                parts.append(f"Deney Python {py_v} ve {hw_txt} çalışma ortamında doğrulanabilir SHA-256 özetleri ile kayıt altına alınmıştır.")
            else:
                parts.append(f"All artifacts were verified with SHA-256 cryptographic digests under Python {py_v} ({hw_txt}).")

        if not parts:
            return (
                f"Bu belge `{record.get('target_label')}` için 11 bölümlük tekrarlanabilir ML Deney Kaydını sunmaktadır."
                if is_tr
                else f"This document presents the 11-section reproducible ML Experiment Record for `{record.get('target_label')}`."
            )
        return " ".join(parts)

    @staticmethod
    def _render_markdown(
        record: Dict[str, Any],
        lang: str = "en",
        include_model_artifact: bool = True,
        include_dim_reduction: bool = True,
    ) -> str:
        is_tr = _normalize_lang(lang) == "tr"
        titles = SECTION_TITLES["tr" if is_tr else "en"]
        sections = record["sections"]
        fmt = ExperimentRecordService._format_md_val
        fmt_shape = ExperimentRecordService._format_tensor_shape
        fmt_sz = ExperimentRecordService._format_size_bytes
        tbl_lbl = "Tablo" if is_tr else "Table"
        tbl_num = 0

        opts = record.get("options") if isinstance(record.get("options"), dict) else {}
        show_model_artifact = bool(include_model_artifact) and bool(opts.get("include_model_artifact", True))
        show_dim_reduction = bool(include_dim_reduction) and bool(opts.get("include_dim_reduction", True))
        if isinstance(record.get("visible_section_keys"), list) and include_model_artifact and include_dim_reduction:
            visible_keys = [k for k in record["visible_section_keys"] if k in SECTION_KEYS]
        else:
            visible_keys = [
                k for k in SECTION_KEYS
                if not (
                    (k == "model_artifact" and not show_model_artifact)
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
        abstract_txt = record.get("abstract") or ExperimentRecordService._build_experiment_abstract(record, lang=lang)

        lines: List[str] = [
            doc_title,
            "",
            f"- **{'Proje' if is_tr else 'Project'}**: `{record.get('project_name')}` (`{record.get('project_id')}`)",
            f"- **{'Hedef Varlık' if is_tr else 'Target Entity'}**: `{record.get('entity_type')}` (`{record.get('entity_id')}`)",
            f"- **{'Şema Sürümü' if is_tr else 'Schema Version'}**: `{record.get('schema_version', '1.0')}`",
            f"- **{'Oluşturulma (UTC)' if is_tr else 'Generated (UTC)'}**: `{record.get('generated_at_utc')}`",
            "",
            f"## {'Özet' if is_tr else 'Abstract'}",
            "",
            abstract_txt,
            "",
        ]

        # 1. Dataset Provenance
        if "dataset_provenance" in sec_num_map:
            lines.append(sec_heading("dataset_provenance"))
            lines.append("")
            ds_sec = sections["dataset_provenance"]
            if not ds_sec["applicable"]:
                lines.append(na_msg)
                lines.append("")
            else:
                lines.append(
                    next_table(
                        "Veri seti köken zinciri, boyut ve eksik değer özeti."
                        if is_tr
                        else "Dataset provenance chain, dimensions, data types, and missing-value summary."
                    )
                )
                lines.append("")
                if is_tr:
                    lines.append("| Veri Seti | Aşama | Boyut | Dtype | Eksik Değerler | Dosya Boyutu |")
                else:
                    lines.append("| Dataset | Stage | Shape | Dtype | Missing Values | File Size |")
                lines.append("|---|---|---|---|---|---:|")
                for ds in ds_sec["datasets"]:
                    mv = ds.get("missing_values") or {}
                    mv_str = (
                        f"NaN={mv.get('nan_count')}, Inf={mv.get('inf_count')} ({mv.get('missing_ratio')})"
                        if mv.get("nan_count") is not None
                        else "—"
                    )
                    lines.append(
                        f"| {fmt(ds.get('name'))} | {fmt(ds.get('stage_label'))} | `{fmt(ds.get('shape'))}` | "
                        f"`{fmt(ds.get('dtype'))}` | {mv_str} | {fmt_sz(ds.get('file_size_bytes'))} |"
                    )
                lines.append("")

                lines.append(
                    next_table(
                        "Veri seti şema ve kriptografik bütünlük (SHA-256) doğrulaması."
                        if is_tr
                        else "Dataset schema and cryptographic integrity (SHA-256) verification."
                    )
                )
                lines.append("")
                if is_tr:
                    lines.append("| Veri Seti | Kaynak Dosya | Kolonlar / Etiket | Sürüm | SHA-256 Checksum |")
                else:
                    lines.append("| Dataset | Source File | Columns / Label | Data Version | SHA-256 Checksum |")
                lines.append("|---|---|---|---|---|")
                for ds in ds_sec["datasets"]:
                    cols = ds.get("columns") or {}
                    col_str = f"{cols.get('count', 0)} (label={cols.get('label_col') or 'None'})"
                    src_str = ds.get("original_filename") or ds.get("file_path") or "—"
                    lines.append(
                        f"| {fmt(ds.get('name'))} | `{fmt(src_str, 70)}` | {col_str} | "
                        f"`{fmt(ds.get('data_version'), 40)}` | `{ds.get('sha256_checksum') or 'N/A'}` |"
                    )
                lines.append("")

        # 2. Preprocessing Configuration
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

        # 3. Model Architecture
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

        # 4. Training Configuration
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

        # 5. Training History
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
                    lines.append(f"| {'Tamamlanan / Hedef Epok' if is_tr else 'Completed / Configured Epochs'} | {run.get('completed_epochs')} / {fmt(run.get('configured_epochs'))} |")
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
                            ep_lbl = f"{erow['epoch']} ★" if (best_ep is not None and str(erow["epoch"]) == str(best_ep)) else str(erow["epoch"])
                            vals = []
                            for mn in mnames:
                                v = erow.get(mn)
                                vals.append(f"{float(v):.6f}" if isinstance(v, (int, float)) else str(v if v is not None else "—"))
                            lines.append(f"| {ep_lbl} | " + " | ".join(vals) + " |")
                        lines.append("")

        # 6. Model Artifact
        if "model_artifact" in sec_num_map:
            lines.append(sec_heading("model_artifact"))
            lines.append("")
            art_sec = sections["model_artifact"]
            if not art_sec["applicable"]:
                lines.append(na_msg)
                lines.append("")
            else:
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
                for art in art_sec["artifacts"]:
                    lines.append(
                        f"| {fmt(art.get('name'))} | `{fmt(art.get('version'), 40)}` | "
                        f"`{fmt(art.get('weights_path'), 60)}` | {fmt_sz(art.get('weights_size_bytes'))} | "
                        f"`{art.get('weights_sha256') or 'N/A'}` | `{art.get('architecture_sha256') or 'N/A'}` |"
                    )
                lines.append("")

        # 7. Feature Extraction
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
                    lines.append("| Öznitelik ID | Kaynak Model | Katman | Boyut | Boyut (Bayt) | SHA-256 Checksum |")
                else:
                    lines.append("| Feature ID | Source Model | Layer | Shape | File Size | SHA-256 Checksum |")
                lines.append("|---|---|---|---|---:|---|")
                for fe in fe_sec["extractions"]:
                    shape_txt = f"{int(fe.get('sample_count') or 0):,} × {int(fe.get('feature_dim') or 0):,}"
                    lines.append(
                        f"| `{fe['feature_id']}` | {fmt(fe.get('source_model_name'))} | `{fmt(fe.get('layer_id'))}` | "
                        f"`{shape_txt}` | {fmt_sz(fe.get('file_size_bytes'))} | `{fe.get('sha256_checksum') or 'N/A'}` |"
                    )
                lines.append("")

        # 8. Dimensionality Reduction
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
                    lines.append(
                        f"| `{dr['clustering_id']}` | {meth} | {sc_txt} | "
                        f"{fmt(dr.get('input_dim'))} -> 2D({dr.get('n_components_2d')}) / 3D({dr.get('n_components_3d')}) | "
                        f"{ev2_txt} | {ev3_txt} |"
                    )
                lines.append("")

        # 9. Clustering Configuration
        if "clustering_configuration" in sec_num_map:
            lines.append(sec_heading("clustering_configuration"))
            lines.append("")
            cc_sec = sections["clustering_configuration"]
            if not cc_sec["applicable"]:
                lines.append(na_msg)
                lines.append("")
            else:
                cc_num = sec_num_map["clustering_configuration"]
                for idx, cl in enumerate(cc_sec["clusterings"], 1):
                    nr = cl.get("noise_records") or {}
                    inp = cl.get("input_data_ref") or {}
                    lines.append(f"### {cc_num}.{idx} {cl['name']} (`{cl['algorithm'].upper()}` · `{cl['run_kind']}`)")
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
                    lines.append(f"| {'Giriş Verisi' if is_tr else 'Input Data Reference'} | `{inp.get('source_type')}:{inp.get('source_id')}` (N={int(inp.get('num_samples') or 0):,}, D={fmt(inp.get('input_dim'))}) |")
                    lines.append(f"| {'Küme Sayısı' if is_tr else 'Number of Clusters'} | {fmt(cl.get('n_clusters'))} |")
                    lines.append(f"| {'Gürültü Kayıtları' if is_tr else 'Noise Records'} | {int(nr.get('noise_count') or 0):,} ({float(nr.get('noise_ratio') or 0) * 100:.2f}%) |")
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

        # 10. Evaluation
        if "evaluation" in sec_num_map:
            lines.append(sec_heading("evaluation"))
            lines.append("")
            ev_sec = sections["evaluation"]
            if not ev_sec["applicable"]:
                lines.append(na_msg)
                lines.append("")
            else:
                for te in ev_sec["training_evaluations"]:
                    lines.append(f"### {'Model Değerlendirmesi' if is_tr else 'Model Evaluation'} (`{te['training_run_id']}` · `{te['evaluated_on']}`)")
                    lines.append("")
                    lines.append(
                        next_table(
                            f"Model değerlendirme metrikleri ({te['evaluated_on']})."
                            if is_tr
                            else f"Supervised/reconstruction evaluation metrics ({te['evaluated_on']})."
                        )
                    )
                    lines.append("")
                    lines.append("| Metrik | Değer | Hesaplama Yöntemi |" if is_tr else "| Metric | Value | Calculation Method |")
                    lines.append("|---|---:|---|")
                    for mk, mv in (te.get("metrics") or {}).items():
                        lines.append(f"| `{mk}` | {fmt(mv)} | {fmt((te.get('metric_methods') or {}).get(mk, ''), 160)} |")
                    lines.append("")
                for ce in ev_sec["clustering_evaluations"]:
                    dref = ce.get("evaluation_dataset_ref") or {}
                    lines.append(f"### {'Kümeleme Değerlendirmesi' if is_tr else 'Clustering Quality Evaluation'} (`{ce['clustering_id']}` · `{ce['algorithm'].upper()}`)")
                    lines.append("")
                    lines.append(
                        next_table(
                            f"Kümeleme geçerlilik metrikleri (N={int(dref.get('num_samples') or 0):,})."
                            if is_tr
                            else f"Clustering validity indices (N={int(dref.get('num_samples') or 0):,})."
                        )
                    )
                    lines.append("")
                    lines.append("| Metrik | Değer | Hesaplama Yöntemi |" if is_tr else "| Metric | Value | Calculation Method |")
                    lines.append("|---|---:|---|")
                    for mk, mv in (ce.get("metrics") or {}).items():
                        lines.append(f"| `{mk}` | {fmt(mv)} | {fmt((ce.get('metric_methods') or {}).get(mk, ''), 160)} |")
                    lines.append("")

        # 11. Execution Environment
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

        return "\n".join(lines).strip() + "\n"
