import csv
import io
import json
import re
import shutil
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.config import DATASETS_DIR, FEATURES_DIR, MODELS_DIR
from app.core.database import ensure_default_project, get_db_connection, init_database
from app.main import app
from app.services.analysis_service import AnalysisService
from app.services.clustering_service import ClusteringService
from app.services.data_manager import DataManager
from app.services.feature_extraction import FeatureExtractor
from app.services.keras_model_builder import ClusteringLayer, KerasModelBuilder


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


def assert_no_nans_or_infs(data, path="root"):
    json_str = json.dumps(data, allow_nan=False)
    assert json_str is not None
    if isinstance(data, float):
        assert not np.isnan(data), f"Found NaN at {path}"
        assert not np.isinf(data), f"Found Inf at {path}"
    elif isinstance(data, dict):
        for k, v in data.items():
            assert_no_nans_or_infs(v, f"{path}.{k}")
    elif isinstance(data, (list, tuple)):
        for i, v in enumerate(data):
            assert_no_nans_or_infs(v, f"{path}[{i}]")


def _create_project(name="SubClusterTestProject") -> str:
    proj_id = f"proj-sub-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (proj_id, name, "Sub-clustering test project", now, now),
        )
        conn.commit()
    return proj_id


def _register_hierarchical_signal_dataset(proj_id: str, tmp_path: Path):
    """
    Creates a 60-sample signal dataset with 3 widely separated coarse clusters,
    each containing 2 clean internal sub-clusters (10 samples each), plus:
    - Custom sample IDs (SIG_00..SIG_59)
    - Split column (`source` -> `mode`, `isotope`, `voltage` export_only)
    - Extra metadata column (`operator`, export_only)
    - Distinct amplitude levels so waveform & metadata subset alignment bugs are caught immediately:
      - Band A (rows 0..19):  sub A0 ~ 10.0, sub A1 ~ 14.0  (mode=BKG, isotope=Cs137)
      - Band B (rows 20..39): sub B0 ~ 50.0, sub B1 ~ 56.0  (mode=SIG, isotope=Co60)
      - Band C (rows 40..59): sub C0 ~ 100.0, sub C1 ~ 108.0 (mode=CAL, isotope=Am241)
    """
    rng = np.random.default_rng(123)
    csv_path = tmp_path / f"hier_signals_{uuid.uuid4().hex[:6]}.csv"
    specs = [
        # (count, base_amp, mode, isotope, voltage, operator, label)
        (10, 10.0, "BKG", "Cs137", "5000V", "Alice", 0),
        (10, 14.0, "BKG", "Cs137", "5500V", "Alice", 1),
        (10, 50.0, "SIG", "Co60", "7000V", "Bob", 2),
        (10, 56.0, "SIG", "Co60", "7500V", "Bob", 3),
        (10, 100.0, "CAL", "Am241", "9000V", "Carol", 4),
        (10, 108.0, "CAL", "Am241", "9500V", "Carol", 5),
    ]

    seq_cols = [f"sig_{j}" for j in range(6)]
    row_idx = 0
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "operator"] + seq_cols + ["label"])
        for count, amp, mode, iso, volt, op, lbl in specs:
            for _ in range(count):
                vals = (amp + rng.normal(0.0, 0.15, size=len(seq_cols))).tolist()
                w.writerow([f"SIG_{row_idx:02d}", f"{mode}_{iso}_{volt}", op] + [round(v, 4) for v in vals] + [lbl])
                row_idx += 1

    schema_config = {
        "columns": {
            "id": {"role": "id", "type": "categorical"},
            "source": {"role": "ignore", "type": "categorical"},
            "mode": {"role": "export_only", "type": "categorical"},
            "isotope": {"role": "export_only", "type": "categorical"},
            "voltage": {"role": "export_only", "type": "numeric"},
            "operator": {"role": "export_only", "type": "categorical"},
            **{c: {"role": "input", "type": "sequence"} for c in seq_cols},
            "label": {"role": "output", "type": "categorical"},
        },
        "sequence_groups": [
            {"name": "ch0", "columns": seq_cols, "normalization": "none"}
        ],
        "sequence_normalization": "none",
        "column_splits": [
            {
                "source_col": "source",
                "delimiter": "_",
                "targets": [
                    {"name": "mode"},
                    {"name": "isotope"},
                    {"name": "voltage", "strip_suffix": "V"},
                ],
                "keep_source": False,
                "export_only": True,
            }
        ],
    }

    ds = DataManager.register_dataset(
        project_id=proj_id,
        name="HierarchicalSignals60",
        source_path=csv_path,
        has_header=True,
        schema_config=schema_config,
    )
    assert ds["row_count"] == 60
    return ds


def _find_cluster_for_sample(run_data: dict, input_id: str) -> int:
    for pt in run_data["points"]:
        if pt["input_id"] == input_id:
            return int(pt["cluster"])
    raise AssertionError(f"Sample {input_id} not found")


def _create_idec_model(proj_id: str, input_dim: int = 6, latent_dim: int = 4, n_clusters: int = 3) -> str:
    inp = keras.layers.Input(shape=(input_dim,), name="signal_input")
    h1 = keras.layers.Dense(8, activation="relu", name="enc_dense")(inp)
    latent = keras.layers.Dense(latent_dim, activation="relu", name="latent_space")(h1)
    clust_out = ClusteringLayer(n_clusters=n_clusters, name="clustering")(latent)
    recon_out = keras.layers.Dense(input_dim, activation="linear", name="decoder_out")(latent)
    model = keras.Model(inputs=inp, outputs=[clust_out, recon_out])
    model.compile(optimizer="adam", loss=["kld", "mse"])

    models_dir = MODELS_DIR / proj_id
    models_dir.mkdir(parents=True, exist_ok=True)
    model_id = str(uuid.uuid4())
    weights_path = models_dir / f"{model_id}.keras"
    model.save(str(weights_path))

    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO models (id, project_id, name, task_type, graph_json, weights_path, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (model_id, proj_id, "SubClusterIDEC", "idec_clustering", "{}", str(weights_path), now, now),
        )
        conn.commit()
    return model_id


def test_single_cluster_subclustering_waveforms_and_csv_alignment(tmp_path):
    """
    Verifies single-cluster sub-clustering on a non-zero-offset band (rows 20..39, amp ~50/56):
    - Exact lineage metadata & hierarchical cluster_label_map
    - Subset-safe waveform retrieval (mean amplitude ~50/56, NOT ~10 from rows 0..19!)
    - Subset-safe CSV export (exact aligned input_id, mode=SIG, isotope=Co60, operator=Bob, cluster_path, parent_cluster)
    - Standard root CSV headers remain unchanged (backward compatibility)
    """
    proj_id = _create_project("WaveCSVAlignProj")
    ds = _register_hierarchical_signal_dataset(proj_id, tmp_path)

    root = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds["id"],
        algorithm="kmeans",
        n_clusters=3,
        random_state=42,
    )
    assert_no_nans_or_infs(root)
    root_id = root["clustering_id"]
    assert root["run_kind"] == "standard"
    assert root["hierarchy_depth"] == 0

    # Standard root CSV must NOT add cluster_path / parent_cluster
    root_csv = ClusteringService.export_clustering_csv(root_id)
    root_df = pd.read_csv(io.StringIO(root_csv))
    assert "cluster_path" not in root_df.columns
    assert "parent_cluster" not in root_df.columns

    # Find the coarse cluster covering Band B (SIG_20..SIG_39, amplitude 50 & 56)
    band_b_cluster = _find_cluster_for_sample(root, "SIG_20")
    band_b_members = {p["input_id"] for p in root["points"] if p["cluster"] == band_b_cluster}
    assert band_b_members == {f"SIG_{i:02d}" for i in range(20, 40)}

    # Sub-cluster Band B into 2 sub-clusters
    sub = ClusteringService.run_subclustering(
        parent_clustering_id=root_id,
        parent_clusters=[band_b_cluster],
        algorithm="kmeans",
        n_clusters=2,
        random_state=42,
    )
    assert_no_nans_or_infs(sub)
    sub_id = sub["clustering_id"]
    assert sub["run_kind"] == "subcluster"
    assert sub["parent_clustering_id"] == root_id
    assert sub["root_clustering_id"] == root_id
    assert sub["parent_clusters"] == [band_b_cluster]
    assert sub["hierarchy_depth"] == 1
    assert sub["num_samples"] == 20
    assert sub["cluster_label_map"] == {"0": f"{band_b_cluster}.0", "1": f"{band_b_cluster}.1"}
    assert set(p["input_id"] for p in sub["points"]) == band_b_members
    assert all(p["parent_cluster"] == str(band_b_cluster) for p in sub["points"])
    assert set(p["source_row_index"] for p in sub["points"]) == set(range(20, 40))

    # Verify subset-safe waveform retrieval: BOTH sub-clusters must have amplitudes ~50 or ~56 (NOT ~10!)
    wf0 = ClusteringService.get_cluster_group_waveforms(sub_id, 0)
    wf1 = ClusteringService.get_cluster_group_waveforms(sub_id, 1)
    assert_no_nans_or_infs(wf0)
    assert_no_nans_or_infs(wf1)
    assert wf0["sample_count"] == 10
    assert wf1["sample_count"] == 10
    means = sorted([float(np.mean(wf0["mean"])), float(np.mean(wf1["mean"]))])
    assert means[0] == pytest.approx(50.0, abs=0.8)
    assert means[1] == pytest.approx(56.0, abs=0.8)
    # Rendered waveform sample_index must point to true root dataset row indices (20..39)
    all_wf_indices = {w["sample_index"] for w in wf0["waveforms"]} | {w["sample_index"] for w in wf1["waveforms"]}
    assert all_wf_indices == set(range(20, 40))

    # Verify subset-safe CSV export: extra & export_only columns must align strictly to SIG_20..SIG_39 (Co60/Bob/7000-7500)
    sub_csv = ClusteringService.export_clustering_csv(sub_id, extra_columns=["operator"])
    sub_df = pd.read_csv(io.StringIO(sub_csv), dtype={"cluster_path": str, "parent_cluster": str})
    assert len(sub_df) == 20
    assert {"input_id", "mode", "isotope", "voltage", "operator", "cluster_label", "cluster_path", "parent_cluster"}.issubset(
        set(sub_df.columns)
    )
    assert set(sub_df["input_id"]) == band_b_members
    assert set(sub_df["mode"]) == {"SIG"}
    assert set(sub_df["isotope"]) == {"Co60"}
    assert set(sub_df["operator"]) == {"Bob"}
    assert set(sub_df["voltage"].astype(int)) == {7000, 7500}
    assert set(sub_df["cluster_path"]) == {f"{band_b_cluster}.0", f"{band_b_cluster}.1"}
    assert set(sub_df["parent_cluster"].astype(str)) == {str(band_b_cluster)}


def test_recursive_multilevel_subclustering_and_tree(tmp_path):
    """
    Tests recursive Depth 0 -> Depth 1 -> Depth 2 -> Depth 3 sub-clustering,
    verifying composed source_row_indices, hierarchical labels (X.Y.Z), tree endpoint, and breadcrumbs.
    """
    client = TestClient(app)
    proj_id = _create_project("RecursiveTreeProj")
    ds = _register_hierarchical_signal_dataset(proj_id, tmp_path)

    root = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds["id"],
        algorithm="kmeans",
        n_clusters=3,
        random_state=42,
    )
    root_id = root["clustering_id"]
    c_band_c = _find_cluster_for_sample(root, "SIG_40")

    # Depth 1: split Band C (20 samples) into 2 sub-clusters (10 each)
    d1 = ClusteringService.run_subclustering(
        parent_clustering_id=root_id,
        parent_clusters=[c_band_c],
        algorithm="kmeans",
        n_clusters=2,
        random_state=42,
    )
    assert d1["hierarchy_depth"] == 1
    assert d1["num_samples"] == 20

    # Depth 2: split sub-cluster 0 of Depth 1 (10 samples) into 2 sub-sub-clusters
    d2 = ClusteringService.run_subclustering(
        parent_clustering_id=d1["clustering_id"],
        parent_clusters=[0],
        algorithm="kmeans",
        n_clusters=2,
        random_state=42,
    )
    assert d2["hierarchy_depth"] == 2
    assert d2["root_clustering_id"] == root_id
    assert d2["parent_clustering_id"] == d1["clustering_id"]
    assert d2["label_prefix"] == f"{c_band_c}.0"
    assert set(d2["cluster_label_map"].values()) == {f"{c_band_c}.0.0", f"{c_band_c}.0.1"}
    assert all(40 <= p["source_row_index"] <= 59 for p in d2["points"])

    # Depth 3: split largest sub-sub-cluster of Depth 2
    target_d2_c = max(d2["cluster_distribution"].items(), key=lambda kv: kv[1])[0]
    d3 = ClusteringService.run_subclustering(
        parent_clustering_id=d2["clustering_id"],
        parent_clusters=[target_d2_c],
        algorithm="kmeans",
        n_clusters=2,
        random_state=42,
    )
    assert d3["hierarchy_depth"] == 3
    assert d3["root_clustering_id"] == root_id
    assert d3["label_prefix"] == f"{c_band_c}.0.{target_d2_c}"

    # Verify GET /api/clustering/{id}/tree
    tree_resp = client.get(f"/api/clustering/{d3['clustering_id']}/tree")
    assert tree_resp.status_code == 200
    tree = tree_resp.json()
    assert tree["root_id"] == root_id
    assert tree["current_id"] == d3["clustering_id"]
    assert [a["clustering_id"] for a in tree["ancestors"]] == [
        root_id,
        d1["clustering_id"],
        d2["clustering_id"],
        d3["clustering_id"],
    ]
    # Walk nested tree structure
    n0 = tree["tree"]
    assert n0["id"] == root_id
    assert len(n0["children"]) == 1
    assert n0["children"][0]["id"] == d1["clustering_id"]
    assert n0["children"][0]["children"][0]["id"] == d2["clustering_id"]
    assert n0["children"][0]["children"][0]["children"][0]["id"] == d3["clustering_id"]


def test_multi_cluster_pooled_and_separate_batch_with_auto_merge(tmp_path):
    """
    Tests both multi-cluster modes:
    - split_mode='pooled': pools selected clusters into one combined sub-clustering ('A+B.0', 'A+B.1')
    - split_mode='separate' + auto_merge=True: splits each selected cluster independently AND auto-merges into full dataset!
    """
    proj_id = _create_project("MultiModeProj")
    ds = _register_hierarchical_signal_dataset(proj_id, tmp_path)

    root = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds["id"],
        algorithm="kmeans",
        n_clusters=3,
        random_state=42,
    )
    root_id = root["clustering_id"]
    c_a = _find_cluster_for_sample(root, "SIG_00")
    c_b = _find_cluster_for_sample(root, "SIG_20")
    c_c = _find_cluster_for_sample(root, "SIG_40")

    # 1. Pooled mode on [c_a, c_b] -> 40 samples combined
    pooled = ClusteringService.run_subclustering(
        parent_clustering_id=root_id,
        parent_clusters=[c_a, c_b],
        split_mode="pooled",
        algorithm="kmeans",
        n_clusters=2,
        random_state=42,
    )
    assert pooled["split_mode"] == "pooled"
    assert pooled["num_samples"] == 40
    assert pooled["label_prefix"] == f"{c_a}+{c_b}"
    assert set(pooled["cluster_label_map"].values()) == {f"{c_a}+{c_b}.0", f"{c_a}+{c_b}.1"}
    # Each point still tracks its exact parent cluster (either c_a or c_b)
    assert set(p["parent_cluster"] for p in pooled["points"]) == {str(c_a), str(c_b)}

    # 2. Separate mode on [c_a, c_c] with auto_merge=True -> 2 child runs + 1 full-dataset merged run (60 samples)
    sep = ClusteringService.run_subclustering(
        parent_clustering_id=root_id,
        parent_clusters=[c_a, c_c],
        split_mode="separate",
        auto_merge=True,
        algorithm="kmeans",
        n_clusters=2,
        random_state=42,
    )
    assert sep["split_mode"] == "separate"
    assert len(sep["child_clustering_ids"]) == 2
    assert sep["merged_clustering_id"] == sep["clustering_id"]
    assert sep["run_kind"] == "merged"
    assert sep["num_samples"] == 60
    assert set(sep["cluster_label_map"].values()) == {
        f"{c_a}.0",
        f"{c_a}.1",
        str(c_b),
        f"{c_c}.0",
        f"{c_c}.1",
    }
    assert sum(sep["cluster_distribution"].values()) == 60


def test_noise_cluster_subclustering_and_density_algos(tmp_path):
    """
    Tests re-clustering DBSCAN's Noise (-1) cluster with K-Means ('Noise.0', 'Noise.1')
    and running HDBSCAN/OPTICS as sub-clustering algorithms.
    """
    proj_id = _create_project("NoiseSubProj")
    rng = np.random.default_rng(7)
    dense = rng.normal(loc=0.0, scale=0.05, size=(20, 4))
    # Two separated outlier groups that DBSCAN with tight eps marks as noise (-1)
    noise_g1 = np.array([[10.0, 10.0, 10.0, 10.0], [10.5, 10.5, 10.5, 10.5], [11.0, 11.0, 11.0, 11.0]])
    noise_g2 = np.array([[-10.0, -10.0, -10.0, -10.0], [-10.5, -10.5, -10.5, -10.5], [-11.0, -11.0, -11.0, -11.0]])
    X = np.vstack([dense, noise_g1, noise_g2]).astype(np.float32)

    csv_path = tmp_path / "noise_sub.csv"
    pd.DataFrame(X).to_csv(csv_path, header=False, index=False)
    ds = DataManager.register_dataset(proj_id, "NoiseSubDS", csv_path)

    parent = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds["id"],
        algorithm="dbscan",
        eps=0.3,
        min_samples=5,
        standardize=False,
    )
    assert -1 in parent["cluster_distribution"]
    assert parent["cluster_distribution"][-1] == 6

    sub_noise = ClusteringService.run_subclustering(
        parent_clustering_id=parent["clustering_id"],
        parent_clusters=[-1],
        algorithm="kmeans",
        n_clusters=2,
        standardize=True,
    )
    assert_no_nans_or_infs(sub_noise)
    assert sub_noise["num_samples"] == 6
    assert sub_noise["label_prefix"] == "Noise"
    assert sub_noise["cluster_label_map"] == {"0": "Noise.0", "1": "Noise.1"}
    assert set(sub_noise["cluster_distribution"].values()) == {3}

    # HDBSCAN & OPTICS sub-clustering on dense cluster 0
    sub_hdb = ClusteringService.run_subclustering(
        parent_clustering_id=parent["clustering_id"],
        parent_clusters=[0],
        algorithm="hdbscan",
        min_cluster_size=4,
        min_samples=2,
    )
    assert_no_nans_or_infs(sub_hdb)
    assert sub_hdb["num_samples"] == 20

    sub_opt = ClusteringService.run_subclustering(
        parent_clustering_id=parent["clustering_id"],
        parent_clusters=[0],
        algorithm="optics",
        min_samples=4,
    )
    assert_no_nans_or_infs(sub_opt)
    assert sub_opt["num_samples"] == 20


def test_feature_spaces_parent_rep_idec_and_override(tmp_path):
    """
    Verifies:
    - feature_space='parent_representation' & 'source'
    - IDEC parent -> sub-clustering with feature_space='auto' (uses IDEC latent Z)
    - IDEC as sub-clustering algorithm (slices model inputs via source_row_indices!)
    - feature_space='override' with an alternate extracted feature set for the same dataset
    """
    proj_id = _create_project("FeatureSpaceProj")
    ds = _register_hierarchical_signal_dataset(proj_id, tmp_path)
    model_id = _create_idec_model(proj_id, input_dim=6, latent_dim=4, n_clusters=3)

    # 1. IDEC parent clustering
    idec_parent = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds["id"],
        algorithm="idec",
        model_id=model_id,
        n_clusters=3,
        epochs=1,
        pretrain_epochs=1,
        random_state=42,
    )
    assert_no_nans_or_infs(idec_parent)
    target_c = max(idec_parent["cluster_distribution"].items(), key=lambda kv: kv[1])[0]

    # Auto feature_space on IDEC parent must use parent's latent representation Z (dim=4)
    sub_latent = ClusteringService.run_subclustering(
        parent_clustering_id=idec_parent["clustering_id"],
        parent_clusters=[target_c],
        feature_space="auto",
        algorithm="kmeans",
        n_clusters=2,
        random_state=42,
    )
    assert sub_latent["feature_space_used"] == "parent_representation"
    assert sub_latent["feature_dim"] == 4

    # 2. IDEC as sub-clustering algorithm on a subset of a KMeans parent
    km_parent = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds["id"],
        algorithm="kmeans",
        n_clusters=3,
        random_state=42,
    )
    band_b_c = _find_cluster_for_sample(km_parent, "SIG_20")
    sub_idec = ClusteringService.run_subclustering(
        parent_clustering_id=km_parent["clustering_id"],
        parent_clusters=[band_b_c],
        algorithm="idec",
        model_id=model_id,
        n_clusters=2,
        epochs=1,
        pretrain_epochs=1,
        random_state=42,
    )
    assert_no_nans_or_infs(sub_idec)
    assert sub_idec["algorithm"] == "idec"
    assert sub_idec["num_samples"] == 20
    assert set(p["source_row_index"] for p in sub_idec["points"]) == set(range(20, 40))

    # 3. Override feature space using extracted features from the same dataset
    feat = FeatureExtractor.extract_features(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=ds["id"],
        layer_name="latent_space",
    )
    sub_ov = ClusteringService.run_subclustering(
        parent_clustering_id=km_parent["clustering_id"],
        parent_clusters=[band_b_c],
        feature_space="override",
        override_source_type="features",
        override_source_id=feat["feature_id"],
        algorithm="kmeans",
        n_clusters=2,
        random_state=42,
    )
    assert sub_ov["feature_space_used"] == "override"
    assert sub_ov["source_type"] == "features"
    assert sub_ov["source_id"] == feat["feature_id"]
    assert sub_ov["feature_dim"] == 4
    assert sub_ov["num_samples"] == 20

    # Reject override from a different dataset
    other_csv = tmp_path / "other_ds.csv"
    pd.DataFrame(np.random.randn(60, 6)).to_csv(other_csv, header=False, index=False)
    other_ds = DataManager.register_dataset(proj_id, "OtherDataset", other_csv)
    with pytest.raises(ValueError, match="different dataset"):
        ClusteringService.run_subclustering(
            parent_clustering_id=km_parent["clustering_id"],
            parent_clusters=[band_b_c],
            feature_space="override",
            override_source_type="dataset",
            override_source_id=other_ds["id"],
            algorithm="kmeans",
            n_clusters=2,
        )


def test_merge_subclusters_nested_conflict_and_reprojection(tmp_path):
    """
    Tests:
    - Merging sibling children AND nested grandchildren (auto-expanding intermediate ancestor)
    - Preserving parent's global 2D/3D projection when recompute_projection=False
    - Re-projecting sub-cluster and merged runs (PCA -> t-SNE -> UMAP -> PCA) without mutating lineage/labels
    - Conflict rejection when merging two competing splits of the same parent cluster
    - Auto-selecting latest non-overlapping children when child_clustering_ids=None
    """
    proj_id = _create_project("MergeReprojProj")
    ds = _register_hierarchical_signal_dataset(proj_id, tmp_path)

    root = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds["id"],
        algorithm="kmeans",
        n_clusters=3,
        random_state=42,
    )
    root_id = root["clustering_id"]
    c_a = _find_cluster_for_sample(root, "SIG_00")
    c_b = _find_cluster_for_sample(root, "SIG_20")
    c_c = _find_cluster_for_sample(root, "SIG_40")

    # Split c_a (depth 1), then split c_a.0 (depth 2)
    sub_a = ClusteringService.run_subclustering(
        parent_clustering_id=root_id,
        parent_clusters=[c_a],
        algorithm="kmeans",
        n_clusters=2,
        random_state=42,
    )
    sub_a0 = ClusteringService.run_subclustering(
        parent_clustering_id=sub_a["clustering_id"],
        parent_clusters=[0],
        algorithm="kmeans",
        n_clusters=2,
        random_state=42,
    )
    # Also split c_c (depth 1)
    sub_c = ClusteringService.run_subclustering(
        parent_clustering_id=root_id,
        parent_clusters=[c_c],
        algorithm="kmeans",
        n_clusters=2,
        random_state=42,
    )

    # Merge grandchild sub_a0 + sibling sub_c into root (preserving parent's global projection)
    merged = ClusteringService.merge_subclusters(
        base_clustering_id=root_id,
        child_clustering_ids=[sub_a0["clustering_id"], sub_c["clustering_id"]],
        recompute_projection=False,
    )
    assert_no_nans_or_infs(merged)
    assert merged["run_kind"] == "merged"
    assert merged["num_samples"] == 60
    assert merged["hierarchy_depth"] == 2
    expected_paths = {
        f"{c_a}.0.0",
        f"{c_a}.0.1",
        f"{c_a}.1",
        str(c_b),
        f"{c_c}.0",
        f"{c_c}.1",
    }
    assert set(merged["cluster_label_map"].values()) == expected_paths
    # Parent's global 2D/3D coordinates preserved verbatim
    root_coords = [(p["x_2d"], p["y_2d"], p["x_3d"], p["y_3d"], p["z_3d"]) for p in root["points"]]
    merged_coords = [(p["x_2d"], p["y_2d"], p["x_3d"], p["y_3d"], p["z_3d"]) for p in merged["points"]]
    assert merged_coords == root_coords

    # Re-project sub-cluster (PCA -> t-SNE -> UMAP -> PCA) preserving labels & lineage
    sub_orig_paths = [p["cluster_path"] for p in sub_a["points"]]
    sub_tsne = ClusteringService.reproject_clustering(
        sub_a["clustering_id"], reduction_method="tsne", tsne_perplexity=5.0, tsne_max_iter=260
    )
    assert sub_tsne["reduction_method"] == "tsne"
    assert sub_tsne["run_kind"] == "subcluster"
    assert [p["cluster_path"] for p in sub_tsne["points"]] == sub_orig_paths
    assert sub_tsne["cluster_label_map"] == sub_a["cluster_label_map"]

    # Re-project merged run to UMAP preserving merged paths
    merged_orig_paths = [p["cluster_path"] for p in merged["points"]]
    merged_umap = ClusteringService.reproject_clustering(
        merged["clustering_id"], reduction_method="umap", umap_n_neighbors=8, umap_min_dist=0.1
    )
    assert merged_umap["reduction_method"] == "umap"
    assert merged_umap["run_kind"] == "merged"
    assert [p["cluster_path"] for p in merged_umap["points"]] == merged_orig_paths

    # Create a competing split of c_a -> merging both sub_a and sub_a_alt MUST raise conflict error
    sub_a_alt = ClusteringService.run_subclustering(
        parent_clustering_id=root_id,
        parent_clusters=[c_a],
        algorithm="kmeans",
        n_clusters=3,
        random_state=99,
    )
    with pytest.raises(ValueError, match="Conflicting sub-clustering"):
        ClusteringService.merge_subclusters(
            base_clustering_id=root_id,
            child_clustering_ids=[sub_a["clustering_id"], sub_a_alt["clustering_id"]],
        )

    # Auto-merge with child_clustering_ids=None picks latest non-overlapping children (sub_a_alt + sub_c)
    auto_merged = ClusteringService.merge_subclusters(
        base_clustering_id=root_id,
        child_clustering_ids=None,
        recompute_projection=True,
        reduction_method="pca",
    )
    assert auto_merged["run_kind"] == "merged"
    assert auto_merged["num_samples"] == 60
    assert set(auto_merged["cluster_label_map"].values()) == {
        f"{c_a}.0",
        f"{c_a}.1",
        f"{c_a}.2",
        str(c_b),
        f"{c_c}.0",
        f"{c_c}.1",
    }


def test_cluster_analysis_pivot_and_parent_deletion_resilience(tmp_path):
    """
    Tests:
    - AnalysisService schema, rows, and pivot on subcluster (depth 1 & depth 2) and merged runs
    - Exposes cluster_path, parent_cluster, root_cluster (depth >= 2), and defaults to cluster_path
    - Exact sample_id/source_row_indices join with split export_only cols & signal stats
    - Deleting parent clustering run does NOT break child detail, reprojection, waveforms, CSV, or Analysis pivot
    """
    client = TestClient(app)
    proj_id = _create_project("AnalysisDelProj")
    ds = _register_hierarchical_signal_dataset(proj_id, tmp_path)

    root = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds["id"],
        algorithm="kmeans",
        n_clusters=3,
        random_state=42,
    )
    root_id = root["clustering_id"]
    c_b = _find_cluster_for_sample(root, "SIG_20")

    sub1 = ClusteringService.run_subclustering(
        parent_clustering_id=root_id,
        parent_clusters=[c_b],
        algorithm="kmeans",
        n_clusters=2,
        random_state=42,
    )
    sub1_id = sub1["clustering_id"]

    sub2 = ClusteringService.run_subclustering(
        parent_clustering_id=sub1_id,
        parent_clusters=[0],
        algorithm="kmeans",
        n_clusters=2,
        random_state=42,
    )
    sub2_id = sub2["clustering_id"]

    # Check schema & pivot on depth-2 sub-clustering
    s_resp = client.get(f"/api/analysis/clustering/{sub2_id}/schema")
    assert s_resp.status_code == 200
    schema = s_resp.json()
    assert schema["run_kind"] == "subcluster"
    assert schema["hierarchy_depth"] == 2
    assert schema["default_row_cols"] == ["cluster_path"]
    col_names = {c["name"] for c in schema["columns"]}
    assert {"cluster_label", "cluster_path", "parent_cluster", "root_cluster", "isotope", "mode", "voltage", "sig_mean"}.issubset(
        col_names
    )

    piv = AnalysisService.compute_pivot_table(
        sub2_id,
        row_cols=["root_cluster", "parent_cluster", "cluster_path"],
        col_col="isotope",
        value_col="sig_mean",
        agg="mean",
    )
    assert piv["total_rows"] == 10
    assert piv["col_keys"] == ["Co60"]
    assert 48.0 < piv["grand_total"]["value"] < 58.0

    # Delete parent (sub1) and root -> child sub2 must remain 100% functional and resilient!
    ClusteringService.delete_clustering(sub1_id)
    ClusteringService.delete_clustering(root_id)

    det_after = ClusteringService.get_clustering_detail(sub2_id)
    assert det_after["num_samples"] == 10
    assert any(b.get("deleted") is True for b in det_after["lineage_breadcrumbs"])

    wf_after = ClusteringService.get_cluster_group_waveforms(sub2_id, 0)
    assert wf_after["sample_count"] > 0

    csv_after = ClusteringService.export_clustering_csv(sub2_id)
    assert "cluster_path,parent_cluster" in csv_after

    reproj_after = ClusteringService.reproject_clustering(sub2_id, reduction_method="pca")
    assert reproj_after["num_samples"] == 10

    piv_after = AnalysisService.compute_pivot_table(sub2_id, row_cols=["cluster_path"], agg="count")
    assert piv_after["grand_total"]["count"] == 10


def test_subclustering_api_endpoints_errors_and_ui_assets(tmp_path):
    """
    Tests HTTP API routes, validation error responses (400/404), template rendering,
    and JS syntax validation for pca_visualizer.js, cluster_analysis.js, and clustering.html.
    """
    client = TestClient(app)
    proj_id = _create_project("ApiUiSubProj")
    ds = _register_hierarchical_signal_dataset(proj_id, tmp_path)

    run_resp = client.post(
        "/api/clustering/run",
        json={
            "source_type": "dataset",
            "source_id": ds["id"],
            "algorithm": "kmeans",
            "n_clusters": 3,
            "random_state": 42,
        },
    )
    assert run_resp.status_code == 200
    root_id = run_resp.json()["clustering_id"]

    # POST /api/clustering/{id}/subcluster
    sub_resp = client.post(
        f"/api/clustering/{root_id}/subcluster",
        json={
            "parent_clusters": [0],
            "split_mode": "pooled",
            "feature_space": "auto",
            "algorithm": "kmeans",
            "n_clusters": 2,
            "auto_merge": True,
        },
    )
    assert sub_resp.status_code == 200
    sub_data = sub_resp.json()
    assert sub_data["run_kind"] == "subcluster"
    assert sub_data["merged_clustering_id"] is not None
    assert sub_data["dataset_name"] == "HierarchicalSignals60"

    # List endpoint includes lineage fields & children counts
    list_resp = client.get(f"/api/clustering/list/{proj_id}")
    assert list_resp.status_code == 200
    runs_by_id = {r["id"]: r for r in list_resp.json()}
    assert runs_by_id[root_id]["subcluster_children_count"] == 1
    assert runs_by_id[sub_data["clustering_id"]]["run_kind"] == "subcluster"
    assert runs_by_id[sub_data["merged_clustering_id"]]["run_kind"] == "merged"

    # POST /api/clustering/{id}/merge_subclusters
    merge_resp = client.post(
        f"/api/clustering/{root_id}/merge_subclusters",
        json={"recompute_projection": False},
    )
    assert merge_resp.status_code == 200
    assert merge_resp.json()["run_kind"] == "merged"

    # Error handling: 404 nonexistent parent, 400 nonexistent cluster label, 400 bad split_mode
    r_404 = client.post(
        f"/api/clustering/missing-{uuid.uuid4().hex}/subcluster",
        json={"parent_clusters": [0], "algorithm": "kmeans", "n_clusters": 2},
    )
    assert r_404.status_code == 404

    r_bad_cluster = client.post(
        f"/api/clustering/{root_id}/subcluster",
        json={"parent_clusters": [999], "algorithm": "kmeans", "n_clusters": 2},
    )
    assert r_bad_cluster.status_code == 400

    r_bad_mode = client.post(
        f"/api/clustering/{root_id}/subcluster",
        json={"parent_clusters": [0], "split_mode": "invalid_mode", "algorithm": "kmeans", "n_clusters": 2},
    )
    assert r_bad_mode.status_code == 400

    r_bad_fs = client.post(
        f"/api/clustering/{root_id}/subcluster",
        json={"parent_clusters": [0], "feature_space": "bogus_space", "algorithm": "kmeans", "n_clusters": 2},
    )
    assert r_bad_fs.status_code == 400

    # Singleton cluster (< 2 samples): pooled raises 400; separate skips singleton and splits valid cluster
    sing_X = np.vstack([np.full((1, 4), -50.0), np.full((6, 4), 10.0) + np.arange(6)[:, None] * 0.1]).astype(np.float32)
    sing_csv = tmp_path / "singleton.csv"
    pd.DataFrame(sing_X).to_csv(sing_csv, header=False, index=False)
    sing_ds = DataManager.register_dataset(proj_id, "SingletonDS", sing_csv)
    sing_root = ClusteringService.run_clustering(
        project_id=proj_id, source_type="dataset", source_id=sing_ds["id"], algorithm="kmeans", n_clusters=2, random_state=42
    )
    singleton_c = next(c for c, cnt in sing_root["cluster_distribution"].items() if cnt == 1)
    valid_c = next(c for c, cnt in sing_root["cluster_distribution"].items() if cnt >= 2)
    r_sing = client.post(
        f"/api/clustering/{sing_root['clustering_id']}/subcluster",
        json={"parent_clusters": [singleton_c], "algorithm": "kmeans", "n_clusters": 2},
    )
    assert r_sing.status_code == 400

    r_sep_skip = client.post(
        f"/api/clustering/{sing_root['clustering_id']}/subcluster",
        json={"parent_clusters": [singleton_c, valid_c], "split_mode": "separate", "algorithm": "kmeans", "n_clusters": 2},
    )
    assert r_sep_skip.status_code == 200
    sep_skip_data = r_sep_skip.json()
    assert len(sep_skip_data["child_clustering_ids"]) == 1
    assert len(sep_skip_data["skipped_clusters"]) == 1
    assert sep_skip_data["skipped_clusters"][0]["cluster"] == singleton_c

    # UI Template checks
    cl_html = client.get("/clustering")
    assert cl_html.status_code == 200
    for marker in (
        "subcluster-studio-card",
        "subcluster-lineage-bar",
        "subcluster-split-mode",
        "subcluster-feature-space",
        "subcluster-auto-merge",
        "waveform-subcluster-btn",
        "merge-subclusters-btn",
        "executeSubClustering",
        "executeMergeSubClusters",
        "/subcluster",
        "/merge_subclusters",
        "/tree",
    ):
        assert marker in cl_html.text, f"Missing marker '{marker}' in clustering.html"

    # JS syntax checks with Node
    node_bin = shutil.which("node")
    assert node_bin, "Node.js is required for JS syntax validation"
    root_dir = Path(__file__).resolve().parents[1] / "app"
    for js_file in (
        root_dir / "static" / "js" / "pca_visualizer.js",
        root_dir / "static" / "js" / "cluster_analysis.js",
    ):
        chk = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True)
        assert chk.returncode == 0, f"Syntax error in {js_file}: {chk.stderr}"

    inline_scripts = re.findall(r"<script>([\s\S]*?)</script>", (root_dir / "templates" / "clustering.html").read_text(encoding="utf-8"))
    assert inline_scripts
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=True) as tf:
        tf.write("\n".join(inline_scripts))
        tf.flush()
        chk_inline = subprocess.run([node_bin, "--check", tf.name], capture_output=True, text=True)
        assert chk_inline.returncode == 0, f"Syntax error in clustering.html script: {chk_inline.stderr}"


def test_manual_and_micro_cluster_merge(setup_db, tmp_path):
    """Tests manual cluster merging, micro-cluster count < N shortcuts (combine/nearest/noise), validation, and UI markers."""
    from app.services.clustering_service import ClusteringService
    from app.services.data_manager import DataManager
    from app.main import app

    client = TestClient(app)
    proj_id = _create_project("ClusterMergeProject")

    # Build synthetic dataset with 2 large clusters (20 each) + 2 small micro-clusters (4 each)
    rng = np.random.default_rng(7)
    big_a = rng.normal(loc=0.0, scale=0.15, size=(20, 6))
    big_b = rng.normal(loc=10.0, scale=0.15, size=(20, 6))
    micro_a = rng.normal(loc=1.2, scale=0.1, size=(4, 6))   # close to big_a
    micro_b = rng.normal(loc=8.8, scale=0.1, size=(4, 6))   # close to big_b
    X = np.vstack([big_a, big_b, micro_a, micro_b]).astype(np.float32)

    csv_path = tmp_path / "micro_clusters.csv"
    pd.DataFrame(X).to_csv(csv_path, header=False, index=False)
    ds = DataManager.register_dataset(proj_id, "MicroDS", csv_path)

    base = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds["id"],
        algorithm="kmeans",
        n_clusters=4,
        random_state=42,
    )
    base_id = base["clustering_id"]
    base_dist = {int(k): int(v) for k, v in base["cluster_distribution"].items()}
    assert sum(base_dist.values()) == 48
    micro_ids = sorted(c for c, cnt in base_dist.items() if cnt < 10)
    large_ids = sorted(c for c, cnt in base_dist.items() if cnt >= 10)
    assert len(micro_ids) == 2
    assert len(large_ids) == 2

    # 1. Manual combine merge with custom label
    r_comb = client.post(
        f"/api/clustering/{base_id}/merge_clusters",
        json={
            "merge_groups": [micro_ids],
            "group_labels": ["SmallSignals"],
            "strategy": "combine",
            "name": "Manual micro combine",
        },
    )
    assert r_comb.status_code == 200, r_comb.text
    comb = r_comb.json()
    assert comb["run_kind"] == "merged"
    assert comb["parent_clustering_id"] == base_id
    assert len([k for k in comb["cluster_distribution"] if int(k) >= 0]) == 3
    assert sum(comb["cluster_distribution"].values()) == 48
    assert "SmallSignals" in (comb.get("cluster_label_map") or {}).values()
    assert comb["metrics"]["silhouette_score"] is not None

    # 2. Micro-cluster shortcut (min_cluster_size=10) with strategy='combine'
    r_micro_comb = client.post(
        f"/api/clustering/{base_id}/merge_clusters",
        json={"min_cluster_size": 10, "strategy": "combine"},
    )
    assert r_micro_comb.status_code == 200, r_micro_comb.text
    mc = r_micro_comb.json()
    assert len([k for k in mc["cluster_distribution"] if int(k) >= 0]) == 3
    assert sum(mc["cluster_distribution"].values()) == 48

    # 3. Micro-cluster shortcut (min_cluster_size=10) with strategy='nearest'
    r_nearest = client.post(
        f"/api/clustering/{base_id}/merge_clusters",
        json={"min_cluster_size": 10, "strategy": "nearest"},
    )
    assert r_nearest.status_code == 200, r_nearest.text
    nr = r_nearest.json()
    assert len([k for k in nr["cluster_distribution"] if int(k) >= 0]) == 2
    assert sorted(nr["cluster_distribution"].values()) == [24, 24]

    # 4. Micro-cluster shortcut (min_cluster_size=10) with strategy='noise'
    r_noise = client.post(
        f"/api/clustering/{base_id}/merge_clusters",
        json={"min_cluster_size": 10, "strategy": "noise"},
    )
    assert r_noise.status_code == 200, r_noise.text
    ns = r_noise.json()
    assert len([k for k in ns["cluster_distribution"] if int(k) >= 0]) == 2
    ns_dist = {int(k): int(v) for k, v in ns["cluster_distribution"].items()}
    assert ns_dist[-1] == 8
    assert sorted(v for k, v in ns_dist.items() if k >= 0) == [20, 20]

    # 5. Validation errors
    assert client.post(
        f"/api/clustering/{base_id}/merge_clusters",
        json={"merge_groups": [[micro_ids[0]]], "strategy": "combine"},
    ).status_code == 400
    assert client.post(
        f"/api/clustering/{base_id}/merge_clusters",
        json={"min_cluster_size": 2, "strategy": "combine"},
    ).status_code == 400
    assert client.post(
        f"/api/clustering/{base_id}/merge_clusters",
        json={"merge_groups": [[999, 1000]], "strategy": "combine"},
    ).status_code == 400

    # 6. Collapsible Cluster Studio & Merge UI markers
    cl_html = client.get("/clustering")
    assert cl_html.status_code == 200
    for marker in (
        "cluster-studio-body",
        "cluster-studio-toggle-btn",
        "toggleClusterStudio",
        "switchClusterStudioTab",
        "studio-panel-merge",
        "merge-micro-threshold",
        "selectMicroClustersForMerge",
        "merge-cluster-strategy",
        "executeMergeClusters",
        "/merge_clusters",
    ):
        assert marker in cl_html.text, f"Missing UI marker '{marker}'"
