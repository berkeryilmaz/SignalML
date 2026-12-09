import csv
import json
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.database import ensure_default_project, get_db_connection, init_database
from app.main import app
from app.services.analysis_service import AnalysisService, MISSING_LABEL
from app.services.clustering_service import ClusteringService
from app.services.data_manager import DataManager
from app.services.feature_extraction import FeatureExtractor
from app.services.keras_model_builder import KerasModelBuilder


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


def _create_project(name="AnalysisPivotTestProject") -> str:
    proj_id = f"proj-pivot-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (proj_id, name, "Pivot & analysis test project", now, now),
        )
        conn.commit()
    return proj_id


def _create_simple_model(proj_id: str, tmp_path: Path, seq_len: int = 4):
    graph = {
        "nodes": [
            {"id": "in1", "type": "input", "properties": {"shape": str(seq_len)}},
            {"id": "enc", "type": "dense", "properties": {"units": 3, "custom_name": "Latent"}},
            {"id": "out1", "type": "dense", "properties": {"units": 2}},
        ],
        "links": [
            ["l1", "in1", 0, "enc", 0],
            ["l2", "enc", 0, "out1", 0],
        ],
    }
    model, summary = KerasModelBuilder.build_model(graph)
    model_path = tmp_path / f"model_{uuid.uuid4().hex[:6]}.keras"
    model.save(str(model_path))
    model_id = f"model-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO models (id, project_id, name, task_type, graph_json, summary_json, weights_path, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_id,
                proj_id,
                "PivotTestModel",
                "classification",
                json.dumps(graph),
                json.dumps(summary),
                str(model_path),
                now,
                now,
            ),
        )
        conn.commit()
    return model_id, model.layers[1].name


def _register_rich_dataset(proj_id: str, tmp_path: Path):
    """
    Registers a dataset with:
    - dropped NaN row (missing_strategy='drop') to test alignment across dropped rows
    - column_splits -> mode, isotope, voltage (export_only)
    - export_only metadata column ('operator') including an explicit missing value
    - numeric metadata column ('temp_c') including a missing value
    - 4-point signal sequence (sig_0..sig_3) with normalization='none' for exact signal stat verification
    - ground_truth ('label')
    """
    csv_path = tmp_path / f"rich_pivot_{uuid.uuid4().hex[:6]}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "operator", "temp_c", "sig_0", "sig_1", "sig_2", "sig_3", "label"])
        # Distinct signal profiles so KMeans cleanly separates low vs high clusters
        w.writerow(["S_100", "BKG_Cs137_6000V", "Alice", "20.0", 1.0, 2.0, 3.0, 4.0, 0])
        w.writerow(["S_DROP", "SIG_Drop_1000V", "Nobody", "99.0", "", 2.0, 3.0, 4.0, 1])  # dropped!
        w.writerow(["S_101", "BKG_Am241_5000V", "Alice", "22.0", 1.5, 2.5, 3.5, 4.5, 0])
        w.writerow(["S_102", "SIG_Co60_8000V", "Bob", "30.0", 2.0, 3.0, 4.0, 5.0, 0])
        w.writerow(["S_103", "SIG_Eu152_7500V", "", "40.0", 100.0, 102.0, 104.0, 106.0, 1])  # missing operator
        w.writerow(["S_104", "BKG_Na22_10000V", "Bob", "", 101.0, 103.0, 105.0, 107.0, 1])  # missing temp_c
        w.writerow(["S_105", "SIG_Co60_9000V", "Carol", "50.0", -102.0, -104.0, -106.0, -108.0, 1])  # negative high peak_abs

    schema_config = {
        "columns": {
            "id": {"role": "id", "type": "categorical"},
            "source": {"role": "ignore", "type": "categorical"},
            "mode": {"role": "export_only", "type": "categorical"},
            "isotope": {"role": "export_only", "type": "categorical"},
            "voltage": {"role": "export_only", "type": "numeric"},
            "operator": {"role": "export_only", "type": "categorical"},
            "temp_c": {"role": "export_only", "type": "numeric"},
            "sig_0": {"role": "input", "type": "sequence"},
            "sig_1": {"role": "input", "type": "sequence"},
            "sig_2": {"role": "input", "type": "sequence"},
            "sig_3": {"role": "input", "type": "sequence"},
            "label": {"role": "output", "type": "categorical"},
        },
        "sequence_groups": [
            {"name": "channel_sig", "columns": ["sig_0", "sig_1", "sig_2", "sig_3"], "normalization": "none"}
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
                "keep_source": True,
                "export_only": True,
            }
        ],
    }

    ds = DataManager.register_dataset(
        project_id=proj_id,
        name="RichPivotDataset",
        source_path=csv_path,
        has_header=True,
        schema_config=schema_config,
        missing_strategy="drop",
    )
    assert ds["row_count"] == 6
    return ds


def test_exact_sample_id_alignment_dataset_features_and_reordered_npz(tmp_path):
    """
    Verifies 100% exact sample_id-aligned joining for:
    1) Dataset-based clustering (split cols, export_only cols, ignored source, ground_truth,
       projection coords, and exact signal stats sig_mean/sig_std(ddof=1)/sig_min/sig_max/sig_peak_abs/sig_rms).
    2) Feature-based clustering with sample_limit truncation.
    3) Reordered + subsetted + unmatched sample_ids in clustering .npz (proves join is strictly by sample_id,
       not positional index, and unmatched samples are never silently dropped).
    """
    proj_id = _create_project()
    ds = _register_rich_dataset(proj_id, tmp_path)
    ds_id = ds["id"]

    cl = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds_id,
        algorithm="kmeans",
        n_clusters=3,
        random_state=42,
    )
    cl_id = cl["clustering_id"]

    table = AnalysisService.get_clustering_analysis_table(cl_id)
    assert table["num_samples"] == 6
    assert table["dataset_name"] == "RichPivotDataset"

    rows_by_id = {r["sample_id"]: r for r in table["rows"]}
    assert list(rows_by_id.keys()) == ["S_100", "S_101", "S_102", "S_103", "S_104", "S_105"]

    # Check exact metadata & split columns alignment
    assert rows_by_id["S_100"]["mode"] == "BKG"
    assert rows_by_id["S_100"]["isotope"] == "Cs137"
    assert rows_by_id["S_100"]["voltage"] == pytest.approx(6000.0)
    assert rows_by_id["S_100"]["operator"] == "Alice"
    assert rows_by_id["S_100"]["temp_c"] == pytest.approx(20.0)
    assert rows_by_id["S_100"]["source"] == "BKG_Cs137_6000V"

    # Missing metadata preserved as None (never dropped!)
    assert rows_by_id["S_103"]["operator"] is None
    assert rows_by_id["S_104"]["temp_c"] is None

    # Exact signal summary statistics for S_100 = [1, 2, 3, 4] and S_105 = [-102, -104, -106, -108]
    s100_arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    assert rows_by_id["S_100"]["sig_mean"] == pytest.approx(float(np.mean(s100_arr)))
    assert rows_by_id["S_100"]["sig_std"] == pytest.approx(float(np.std(s100_arr, ddof=1)))
    assert rows_by_id["S_100"]["sig_min"] == pytest.approx(1.0)
    assert rows_by_id["S_100"]["sig_max"] == pytest.approx(4.0)
    assert rows_by_id["S_100"]["sig_peak_abs"] == pytest.approx(4.0)
    assert rows_by_id["S_100"]["sig_rms"] == pytest.approx(float(np.sqrt(np.mean(s100_arr ** 2))))

    s105_arr = np.array([-102.0, -104.0, -106.0, -108.0], dtype=np.float64)
    assert rows_by_id["S_105"]["sig_mean"] == pytest.approx(-105.0)
    assert rows_by_id["S_105"]["sig_std"] == pytest.approx(float(np.std(s105_arr, ddof=1)))
    assert rows_by_id["S_105"]["sig_min"] == pytest.approx(-108.0)
    assert rows_by_id["S_105"]["sig_max"] == pytest.approx(-102.0)
    assert rows_by_id["S_105"]["sig_peak_abs"] == pytest.approx(108.0)
    assert rows_by_id["S_105"]["sig_rms"] == pytest.approx(float(np.sqrt(np.mean(s105_arr ** 2))))

    # Projection coords present and finite
    for col in ("proj_x", "proj_y", "proj_z", "confidence", "uncertainty"):
        assert col in table["numeric_columns"]
        assert rows_by_id["S_100"][col] is not None

    # 2) Feature-based clustering with sample_limit=4
    model_id, layer_name = _create_simple_model(proj_id, tmp_path, seq_len=4)
    feat = FeatureExtractor.extract_features(
        project_id=proj_id,
        model_id=model_id,
        dataset_id=ds_id,
        layer_name=layer_name,
        sample_limit=4,
    )
    cl_feat = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="features",
        source_id=feat["feature_id"],
        algorithm="kmeans",
        n_clusters=2,
        random_state=42,
    )
    feat_table = AnalysisService.get_clustering_analysis_table(cl_feat["clustering_id"])
    assert feat_table["num_samples"] == 4
    assert [r["sample_id"] for r in feat_table["rows"]] == ["S_100", "S_101", "S_102", "S_103"]
    assert [r["isotope"] for r in feat_table["rows"]] == ["Cs137", "Am241", "Co60", "Eu152"]
    assert feat_table["rows"][0]["sig_mean"] == pytest.approx(2.5)
    assert feat_table["rows"][3]["sig_mean"] == pytest.approx(103.0)

    # 3) Deliberately create a clustering .npz with REORDERED sample_ids + an unmatched sample_id
    reordered_id = f"cl-reordered-{uuid.uuid4().hex[:8]}"
    reordered_npz = tmp_path / f"{reordered_id}.npz"
    np.savez_compressed(
        str(reordered_npz),
        cluster_labels=np.array([2, 0, 1, 2], dtype=int),
        sample_ids=np.array(["S_105", "S_100", "S_UNMATCHED", "S_102"], dtype=str),
        confidence=np.array([0.9, 0.8, 0.7, 0.95], dtype=np.float64),
        uncertainty=np.array([0.1, 0.2, 0.3, 0.05], dtype=np.float64),
        pca_2d=np.zeros((4, 2), dtype=np.float32),
        pca_3d=np.zeros((4, 3), dtype=np.float32),
    )
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO clusterings (id, project_id, source_type, source_id, algorithm, params_json, result_path, pca_path, metrics_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (reordered_id, proj_id, "dataset", ds_id, "kmeans", "{}", str(reordered_npz), str(reordered_npz), "{}", now),
        )
        conn.commit()

    rt = AnalysisService.get_clustering_analysis_table(reordered_id)
    assert rt["num_samples"] == 4  # never drops S_UNMATCHED!
    assert [r["sample_id"] for r in rt["rows"]] == ["S_105", "S_100", "S_UNMATCHED", "S_102"]
    assert rt["rows"][0]["isotope"] == "Co60"
    assert rt["rows"][0]["voltage"] == pytest.approx(9000.0)
    assert rt["rows"][0]["sig_peak_abs"] == pytest.approx(108.0)
    assert rt["rows"][1]["isotope"] == "Cs137"
    assert rt["rows"][1]["sig_mean"] == pytest.approx(2.5)
    # Unmatched row has None for dataset columns, never silently misaligned or dropped
    assert rt["rows"][2]["isotope"] is None
    assert rt["rows"][2]["voltage"] is None
    assert rt["rows"][2]["sig_mean"] is None
    assert rt["rows"][3]["isotope"] == "Co60"
    assert rt["rows"][3]["voltage"] == pytest.approx(8000.0)


def test_pivot_multi_column_grouping_crosstab_totals_percentages_and_ddof1(tmp_path):
    """
    Tests deterministic multi-column grouping, 2D cross-tab totals & percentages
    (count, pct_total, pct_row, pct_col), numeric aggregations with ddof=1
    (including n=1 -> None, n=0 -> None, and exact pooled row/col/grand totals),
    and explicit '(Missing)' handling + filtering.
    """
    proj_id = _create_project()
    ds = _register_rich_dataset(proj_id, tmp_path)
    ds_id = ds["id"]

    # Create a deterministic clustering assignment over the 6 surviving samples:
    # S_100: cluster=0, mode=BKG, operator=Alice,     voltage=6000, temp_c=20,   conf=0.90, unc=0.10
    # S_101: cluster=0, mode=BKG, operator=Alice,     voltage=5000, temp_c=22,   conf=0.80, unc=0.20
    # S_102: cluster=0, mode=SIG, operator=Bob,       voltage=8000, temp_c=30,   conf=0.70, unc=0.30
    # S_103: cluster=1, mode=SIG, operator=(Missing), voltage=7500, temp_c=40,   conf=0.95, unc=0.05
    # S_104: cluster=1, mode=BKG, operator=Bob,       voltage=10000,temp_c=None, conf=0.85, unc=0.15
    # S_105: cluster=1, mode=SIG, operator=Carol,     voltage=9000, temp_c=50,   conf=0.75, unc=0.25
    cl_id = f"cl-det-{uuid.uuid4().hex[:8]}"
    cl_npz = tmp_path / f"{cl_id}.npz"
    np.savez_compressed(
        str(cl_npz),
        cluster_labels=np.array([0, 0, 0, 1, 1, 1], dtype=int),
        sample_ids=np.array(["S_100", "S_101", "S_102", "S_103", "S_104", "S_105"], dtype=str),
        confidence=np.array([0.90, 0.80, 0.70, 0.95, 0.85, 0.75], dtype=np.float64),
        uncertainty=np.array([0.10, 0.20, 0.30, 0.05, 0.15, 0.25], dtype=np.float64),
        pca_2d=np.zeros((6, 2), dtype=np.float32),
        pca_3d=np.zeros((6, 3), dtype=np.float32),
        ground_truth=np.array([0, 0, 0, 1, 1, 1], dtype=int),
    )
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO clusterings (id, project_id, source_type, source_id, algorithm, params_json, result_path, pca_path, metrics_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (cl_id, proj_id, "dataset", ds_id, "kmeans", "{}", str(cl_npz), str(cl_npz), "{}", now),
        )
        conn.commit()

    # 1. Default summary pivot (row_cols=['cluster_label'], agg='count')
    p_def = AnalysisService.compute_pivot_table(cl_id, row_cols=["cluster_label"])
    assert p_def["total_rows"] == 6
    assert len(p_def["rows"]) == 2
    assert p_def["rows"][0]["row_keys"] == {"cluster_label": "0"}
    assert p_def["rows"][0]["count"] == 3
    assert p_def["rows"][0]["pct_total"] == pytest.approx(50.0)
    assert p_def["rows"][0]["mean_confidence"] == pytest.approx(0.80)
    assert p_def["rows"][0]["mean_uncertainty"] == pytest.approx(0.20)
    assert p_def["rows"][1]["mean_confidence"] == pytest.approx(0.85)
    assert p_def["grand_total"]["count"] == 6
    assert p_def["grand_total"]["pct_total"] == pytest.approx(100.0)
    assert p_def["grand_total"]["mean_confidence"] == pytest.approx(0.825)

    # 2. Multi-column row grouping including missing operator -> explicit "(Missing)"
    p_multi = AnalysisService.compute_pivot_table(
        cl_id,
        row_cols=["cluster_label", "operator"],
        agg="count",
    )
    row_key_tuples = [(r["row_keys"]["cluster_label"], r["row_keys"]["operator"], r["count"]) for r in p_multi["rows"]]
    assert ("1", MISSING_LABEL, 1) in row_key_tuples
    assert sum(r["count"] for r in p_multi["rows"]) == 6  # no sample dropped!
    # Verify "(Missing)" sorts last within cluster 1
    c1_ops = [r["row_keys"]["operator"] for r in p_multi["rows"] if r["row_keys"]["cluster_label"] == "1"]
    assert c1_ops[-1] == MISSING_LABEL

    # 3. Cross-tab count, pct_total, pct_row, pct_col (cluster_label x mode)
    # Cluster 0: BKG=2, SIG=1 (row total=3)
    # Cluster 1: BKG=1, SIG=2 (row total=3)
    # Col totals: BKG=3, SIG=3, Grand=6
    p_cnt = AnalysisService.compute_pivot_table(cl_id, row_cols=["cluster_label"], col_col="mode", agg="count")
    assert p_cnt["is_crosstab"] is True
    assert p_cnt["col_keys"] == ["BKG", "SIG"]
    assert p_cnt["rows"][0]["cells"] == {"BKG": 2, "SIG": 1}
    assert p_cnt["rows"][0]["row_total"] == 3
    assert p_cnt["rows"][1]["cells"] == {"BKG": 1, "SIG": 2}
    assert p_cnt["rows"][1]["row_total"] == 3
    assert p_cnt["col_totals"] == {"BKG": 3, "SIG": 3}
    assert p_cnt["grand_total"]["value"] == 6

    p_ptot = AnalysisService.compute_pivot_table(cl_id, row_cols=["cluster_label"], col_col="mode", agg="pct_total")
    assert p_ptot["rows"][0]["cells"]["BKG"] == pytest.approx(100.0 * 2 / 6)
    assert p_ptot["rows"][0]["cells"]["SIG"] == pytest.approx(100.0 * 1 / 6)
    assert p_ptot["rows"][0]["row_total"] == pytest.approx(50.0)
    assert p_ptot["col_totals"]["BKG"] == pytest.approx(50.0)
    assert p_ptot["grand_total"]["value"] == pytest.approx(100.0)

    p_prow = AnalysisService.compute_pivot_table(cl_id, row_cols=["cluster_label"], col_col="mode", agg="pct_row")
    assert p_prow["rows"][0]["cells"]["BKG"] == pytest.approx(100.0 * 2 / 3)
    assert p_prow["rows"][0]["cells"]["SIG"] == pytest.approx(100.0 * 1 / 3)
    assert p_prow["rows"][0]["row_total"] == pytest.approx(100.0)
    assert p_prow["col_totals"]["BKG"] == pytest.approx(50.0)
    assert p_prow["grand_total"]["value"] == pytest.approx(100.0)

    p_pcol = AnalysisService.compute_pivot_table(cl_id, row_cols=["cluster_label"], col_col="mode", agg="pct_col")
    assert p_pcol["rows"][0]["cells"]["BKG"] == pytest.approx(100.0 * 2 / 3)
    assert p_pcol["rows"][1]["cells"]["BKG"] == pytest.approx(100.0 * 1 / 3)
    assert p_pcol["col_totals"]["BKG"] == pytest.approx(100.0)
    assert p_pcol["rows"][0]["row_total"] == pytest.approx(50.0)

    # 4. Numeric cross-tab with sample std (ddof=1), n=1 -> None, missing numeric -> None, and POOLED totals
    # temp_c values:
    #   Cluster 0 & BKG: [20, 22] -> mean=21, std(ddof=1)=sqrt(2)
    #   Cluster 0 & SIG: [30]     -> mean=30, std=None (n=1 < 2!)
    #   Cluster 1 & BKG: [None]   -> mean=None, std=None (n_valid=0)
    #   Cluster 1 & SIG: [40, 50] -> mean=45, std(ddof=1)=sqrt(50)
    #   Cluster 0 pooled: [20, 22, 30] -> mean=24.0 (NOT (21+30)/2 = 25.5!)
    #   Grand pooled: [20, 22, 30, 40, 50] -> mean=32.4, std(ddof=1)
    p_mean = AnalysisService.compute_pivot_table(
        cl_id, row_cols=["cluster_label"], col_col="mode", value_col="temp_c", agg="mean"
    )
    assert p_mean["rows"][0]["cells"]["BKG"] == pytest.approx(21.0)
    assert p_mean["rows"][0]["cells"]["SIG"] == pytest.approx(30.0)
    assert p_mean["rows"][0]["row_total"] == pytest.approx(24.0)  # Exact pooled mean!
    assert p_mean["rows"][1]["cells"]["BKG"] is None  # Missing temp_c
    assert p_mean["rows"][1]["cells"]["SIG"] == pytest.approx(45.0)
    assert p_mean["rows"][1]["row_total"] == pytest.approx(45.0)
    assert p_mean["col_totals"]["BKG"] == pytest.approx(21.0)
    assert p_mean["col_totals"]["SIG"] == pytest.approx(40.0)  # (30+40+50)/3
    assert p_mean["grand_total"]["value"] == pytest.approx(32.4)

    p_std = AnalysisService.compute_pivot_table(
        cl_id, row_cols=["cluster_label"], col_col="mode", value_col="temp_c", agg="std"
    )
    assert p_std["rows"][0]["cells"]["BKG"] == pytest.approx(float(np.std([20.0, 22.0], ddof=1)))
    assert p_std["rows"][0]["cells"]["SIG"] is None  # n == 1 -> None
    assert p_std["rows"][0]["row_total"] == pytest.approx(float(np.std([20.0, 22.0, 30.0], ddof=1)))
    assert p_std["rows"][1]["cells"]["BKG"] is None  # n == 0 -> None
    assert p_std["rows"][1]["cells"]["SIG"] == pytest.approx(float(np.std([40.0, 50.0], ddof=1)))
    assert p_std["grand_total"]["value"] == pytest.approx(float(np.std([20.0, 22.0, 30.0, 40.0, 50.0], ddof=1)))

    # 5. Additional numeric aggs: median, min, max, sum
    p_med = AnalysisService.compute_pivot_table(cl_id, row_cols=["cluster_label"], value_col="voltage", agg="median")
    assert p_med["rows"][0]["value"] == pytest.approx(6000.0)  # median([5000, 6000, 8000])
    assert p_med["rows"][1]["value"] == pytest.approx(9000.0)  # median([7500, 9000, 10000])

    p_sum = AnalysisService.compute_pivot_table(cl_id, row_cols=["cluster_label"], value_col="voltage", agg="sum")
    assert p_sum["rows"][0]["value"] == pytest.approx(19000.0)
    assert p_sum["grand_total"]["value"] == pytest.approx(45500.0)

    p_min = AnalysisService.compute_pivot_table(cl_id, row_cols=["cluster_label"], value_col="voltage", agg="min")
    assert p_min["rows"][0]["value"] == pytest.approx(5000.0)
    p_max = AnalysisService.compute_pivot_table(cl_id, row_cols=["cluster_label"], value_col="voltage", agg="max")
    assert p_max["rows"][1]["value"] == pytest.approx(10000.0)

    # 6. Filtering including filtering explicitly for "(Missing)"
    p_filt = AnalysisService.compute_pivot_table(
        cl_id,
        row_cols=["cluster_label"],
        filters={"operator": [MISSING_LABEL, "Alice"]},
    )
    assert p_filt["total_unfiltered_rows"] == 6
    assert p_filt["total_rows"] == 3  # S_100 (Alice), S_101 (Alice), S_103 ((Missing))
    assert p_filt["rows"][0]["count"] == 2
    assert p_filt["rows"][1]["count"] == 1


def test_analysis_api_routes_and_page_rendering(tmp_path):
    """
    Integration tests for:
    - GET /cluster-analysis (HTML page + nav link)
    - GET /api/analysis/clusterings/{project_id}
    - GET /api/analysis/clustering/{clustering_id}/schema
    - GET /api/analysis/clustering/{clustering_id}/rows
    - POST /api/analysis/clustering/{clustering_id}/pivot
    - Error handling (404 / 400)
    """
    client = TestClient(app)
    proj_id = _create_project()
    ds = _register_rich_dataset(proj_id, tmp_path)

    cl = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds["id"],
        algorithm="kmeans",
        n_clusters=2,
        random_state=42,
    )
    cl_id = cl["clustering_id"]

    # HTML page route + nav item in Analysis menu
    r_page = client.get("/cluster-analysis")
    assert r_page.status_code == 200
    assert "Pivot &amp; Charts" in r_page.text
    assert "/static/js/cluster_analysis.js" in r_page.text
    assert "ca-add-chart-btn" in r_page.text

    # Enriched clustering runs list
    r_list = client.get(f"/api/analysis/clusterings/{proj_id}")
    assert r_list.status_code == 200
    runs = r_list.json()
    assert len(runs) == 1
    assert runs[0]["id"] == cl_id
    assert runs[0]["dataset_name"] == "RichPivotDataset"
    assert runs[0]["num_samples"] == 6

    # Schema endpoint
    r_schema = client.get(f"/api/analysis/clustering/{cl_id}/schema")
    assert r_schema.status_code == 200
    schema = r_schema.json()
    assert schema["num_samples"] == 6
    assert schema["dataset_name"] == "RichPivotDataset"
    col_names = {c["name"] for c in schema["columns"]}
    for expected in (
        "sample_id",
        "cluster_label",
        "ground_truth",
        "mode",
        "isotope",
        "voltage",
        "operator",
        "temp_c",
        "confidence",
        "uncertainty",
        "sig_mean",
        "sig_std",
        "sig_min",
        "sig_max",
        "sig_peak_abs",
        "sig_rms",
        "proj_x",
        "proj_y",
        "proj_z",
    ):
        assert expected in col_names
    assert "voltage" in schema["numeric_columns"]
    assert "sig_rms" in schema["numeric_columns"]
    assert "cluster_label" in schema["categorical_columns"]
    assert "operator" in schema["categorical_columns"]

    # Rows endpoint (full + pagination + column projection)
    r_rows = client.get(f"/api/analysis/clustering/{cl_id}/rows")
    assert r_rows.status_code == 200
    rows_body = r_rows.json()
    assert rows_body["total_rows"] == 6
    assert len(rows_body["rows"]) == 6

    r_rows_proj = client.get(
        f"/api/analysis/clustering/{cl_id}/rows?limit=2&offset=1&columns=sample_id,cluster_label,sig_rms"
    )
    assert r_rows_proj.status_code == 200
    proj_body = r_rows_proj.json()
    assert proj_body["total_rows"] == 6
    assert len(proj_body["rows"]) == 2
    assert proj_body["columns"] == ["sample_id", "cluster_label", "sig_rms"]
    assert proj_body["rows"][0]["sample_id"] == "S_101"

    # Pivot POST endpoint
    r_piv = client.post(
        f"/api/analysis/clustering/{cl_id}/pivot",
        json={
            "row_cols": ["cluster_label", "mode"],
            "col_col": "operator",
            "value_col": "sig_rms",
            "agg": "mean",
        },
    )
    assert r_piv.status_code == 200
    piv_body = r_piv.json()
    assert piv_body["is_crosstab"] is True
    assert piv_body["total_rows"] == 6
    assert MISSING_LABEL in piv_body["col_keys"]
    assert piv_body["grand_total"]["value"] is not None

    # Validation & 404 errors
    r_404 = client.get("/api/analysis/clustering/nonexistent-id-123/schema")
    assert r_404.status_code == 404

    r_bad_col = client.post(
        f"/api/analysis/clustering/{cl_id}/pivot",
        json={"row_cols": ["does_not_exist"], "agg": "count"},
    )
    assert r_bad_col.status_code == 400

    r_missing_vcol = client.post(
        f"/api/analysis/clustering/{cl_id}/pivot",
        json={"row_cols": ["cluster_label"], "agg": "mean"},
    )
    assert r_missing_vcol.status_code == 400


def test_edge_cases_noise_empty_filter_tabular_and_deleted_dataset(tmp_path):
    """
    Verifies academic edge cases:
    - Noise cluster label (-1) preserved and grouped cleanly
    - Filter matching zero samples returns clean empty pivot without ZeroDivisionError
    - Pure tabular dataset exposes named numeric columns alongside signal stats
    - Feature-based clustering appears with dataset_name & layer_id in /api/analysis/clusterings/{proj_id}
    - Deleted source dataset still allows analyzing saved clustering columns gracefully
    """
    client = TestClient(app)
    proj_id = _create_project("EdgeCasePivotProj")

    # Pure tabular CSV (no sequence prefix family)
    tab_csv = tmp_path / "tabular_only.csv"
    with open(tab_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "region", "pressure", "humidity", "label"])
        w.writerow(["T1", "North", 101.2, 45.0, 0])
        w.writerow(["T2", "North", 101.8, 48.0, 0])
        w.writerow(["T3", "South", 99.1, 70.0, 1])
        w.writerow(["T4", "South", 98.7, 72.0, 1])

    ds_tab = DataManager.register_dataset(
        project_id=proj_id,
        name="TabularMetrics",
        source_path=tab_csv,
        has_header=True,
        label_col="label",
    )

    cl_noise_id = f"cl-noise-{uuid.uuid4().hex[:8]}"
    cl_noise_npz = tmp_path / f"{cl_noise_id}.npz"
    np.savez_compressed(
        str(cl_noise_npz),
        cluster_labels=np.array([-1, 0, 0, 1], dtype=int),
        sample_ids=np.array(["T1", "T2", "T3", "T4"], dtype=str),
        confidence=np.array([0.5, 0.9, 0.85, 0.95], dtype=np.float64),
        uncertainty=np.array([0.5, 0.1, 0.15, 0.05], dtype=np.float64),
        pca_2d=np.zeros((4, 2), dtype=np.float32),
        pca_3d=np.zeros((4, 3), dtype=np.float32),
    )
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO clusterings (id, project_id, source_type, source_id, algorithm, params_json, result_path, pca_path, metrics_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (cl_noise_id, proj_id, "dataset", ds_tab["id"], "dbscan", "{}", str(cl_noise_npz), str(cl_noise_npz), "{}", now),
        )
        conn.commit()

    tbl = AnalysisService.get_clustering_analysis_table(cl_noise_id)
    assert "pressure" in tbl["numeric_columns"]
    assert "humidity" in tbl["numeric_columns"]
    assert "region" in tbl["categorical_columns"]
    assert tbl["rows"][0]["cluster_label"] == -1
    assert tbl["rows"][0]["pressure"] == pytest.approx(101.2, abs=1e-4)

    # Empty filter result -> clean 0 counts, no division by zero
    p_empty = AnalysisService.compute_pivot_table(
        cl_noise_id,
        row_cols=["cluster_label"],
        col_col="region",
        agg="pct_row",
        filters={"region": ["NonExistentRegion"]},
    )
    assert p_empty["total_rows"] == 0
    assert p_empty["rows"] == []
    assert p_empty["grand_total"]["count"] == 0

    # Feature-based clustering enriched list
    model_id, layer_name = _create_simple_model(proj_id, tmp_path, seq_len=2)
    feat = FeatureExtractor.extract_features(proj_id, model_id, ds_tab["id"], layer_name)
    cl_feat = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="features",
        source_id=feat["feature_id"],
        algorithm="kmeans",
        n_clusters=2,
        random_state=42,
    )
    r_runs = client.get(f"/api/analysis/clusterings/{proj_id}")
    assert r_runs.status_code == 200
    feat_entry = next(r for r in r_runs.json() if r["id"] == cl_feat["clustering_id"])
    assert feat_entry["dataset_name"] == "TabularMetrics"
    assert layer_name in feat_entry["source_name"]
    assert feat_entry["num_samples"] == 4

    # Delete source dataset -> analysis still works gracefully on clustering columns
    DataManager.delete_dataset(ds_tab["id"])
    r_deleted_schema = client.get(f"/api/analysis/clustering/{cl_noise_id}/schema")
    assert r_deleted_schema.status_code == 200
    assert r_deleted_schema.json()["num_samples"] == 4

    r_deleted_piv = client.post(
        f"/api/analysis/clustering/{cl_noise_id}/pivot",
        json={"row_cols": ["cluster_label"], "agg": "count"},
    )
    assert r_deleted_piv.status_code == 200
    assert r_deleted_piv.json()["grand_total"]["count"] == 4


def test_custom_chart_multi_group_series_js_syntax_and_logic():
    """Verifies multi-column Group / Color By (Series) JS syntax, UI controls, and composite key ordering."""
    import shutil
    import subprocess
    from pathlib import Path

    node_bin = shutil.which("node")
    assert node_bin, "Node.js is required for JS syntax and behavior checks"

    js_path = Path(__file__).resolve().parents[1] / "app" / "static" / "js" / "cluster_analysis.js"
    html_path = Path(__file__).resolve().parents[1] / "app" / "templates" / "cluster_analysis.html"

    syntax = subprocess.run([node_bin, "--check", str(js_path)], capture_output=True, text=True)
    assert syntax.returncode == 0, f"JS syntax error: {syntax.stderr}"

    js_text = js_path.read_text(encoding="utf-8")
    html_text = html_path.read_text(encoding="utf-8")

    for marker in (
        'data-action="add-group-col"',
        'data-action="clear-group-cols"',
        'data-group-action="move-left"',
        'data-group-action="move-right"',
        'data-group-action="remove"',
        "normalizeGroupCols",
        "getCompositeGroupKey",
        "displayCompositeGroupKey",
        "compareCompositeGroupKeys",
        "formatGroupColsLabel",
    ):
        assert marker in js_text, f"Missing marker {marker} in cluster_analysis.js"

    assert ".ca-chart-group-control" in html_text

    # Execute actual composite-key & natural-ordering logic extracted from cluster_analysis.js in Node
    node_script = f"""
    const fs = require('fs');
    const src = fs.readFileSync({json.dumps(str(js_path))}, 'utf8');
    const extractFn = (name) => {{
        const rx = new RegExp(`function ${{name}}\\\\([\\\\s\\\\S]*?\\\\n    \\\\}}`);
        const m = src.match(rx);
        if (!m) throw new Error('Missing function: ' + name);
        return m[0];
    }};
    const MISSING_LABEL = "(Missing)";
    const GROUP_SEP = "\\u001f";
    const MISSING_STRINGS = new Set(["", "nan", "none", "null", "na", "n/a", "<na>"]);
    const state = {{
        colMap: {{
            cluster_label: {{ label: "Cluster" }},
            voltage: {{ label: "Voltage" }},
            status: {{ label: "Status" }}
        }}
    }};
    eval([
        extractFn('isMissing'),
        extractFn('toFiniteNumber'),
        extractFn('formatGroupKey'),
        extractFn('naturalCompare'),
        extractFn('displayCategoryValue'),
        extractFn('getColLabel'),
        extractFn('normalizeGroupCols'),
        extractFn('getCompositeGroupKey'),
        extractFn('displayCompositeGroupKey'),
        extractFn('compareCompositeGroupKeys'),
        extractFn('formatGroupColsLabel')
    ].join('\\n'));

    const cols = normalizeGroupCols(['cluster_label', 'voltage', 'cluster_label', '  ']);
    if (JSON.stringify(cols) !== JSON.stringify(['cluster_label', 'voltage'])) {{
        throw new Error('normalizeGroupCols failed: ' + JSON.stringify(cols));
    }}
    const k1 = getCompositeGroupKey({{ cluster_label: 0, voltage: '10V' }}, cols);
    const k2 = getCompositeGroupKey({{ cluster_label: 0, voltage: '2V' }}, cols);
    const kMiss = getCompositeGroupKey({{ cluster_label: 1, voltage: null }}, cols);
    const kLiteralDot = getCompositeGroupKey({{ cluster_label: -1, voltage: 'A · B' }}, cols);

    if (displayCompositeGroupKey(cols, k1) !== 'Cluster 0 · 10V') throw new Error('display k1 failed');
    if (displayCompositeGroupKey(cols, kMiss) !== 'Cluster 1 · (Missing)') throw new Error('display kMiss failed');
    if (displayCompositeGroupKey(cols, kLiteralDot) !== 'Noise (-1) · A · B') throw new Error('display kLiteralDot failed');

    const sorted = [kMiss, k1, k2, kLiteralDot].sort(compareCompositeGroupKeys);
    // Natural compare: -1 < 0 < 1, and 2V vs 10V ('10V' vs '2V' string compare -> '10V' < '2V', numeric voltages 2 < 10)
    if (sorted[0] !== kLiteralDot || sorted[3] !== kMiss) {{
        throw new Error('Unexpected sort order: ' + JSON.stringify(sorted));
    }}
    if (formatGroupColsLabel(cols) !== 'Cluster · Voltage') {{
        throw new Error('formatGroupColsLabel failed');
    }}
    console.log('MULTI_GROUP_OK');
    """
    res = subprocess.run([node_bin, "-e", node_script], capture_output=True, text=True)
    assert res.returncode == 0, f"Node logic check failed: {res.stderr}"
    assert "MULTI_GROUP_OK" in res.stdout


def test_pivot_exclude_filters_unit_and_api(tmp_path):
    """
    Unit and API tests for optional `exclude_filters` in pivot table computation:
    - Excluding specific clusters (including noise cluster '-1' and integer values)
    - Excluding specific samples via 'sample_id' and metadata columns ('isotope', 'operator', MISSING_LABEL)
    - Combining `filters` and `exclude_filters` together
    - Unknown column in `exclude_filters` raising ValueError / returning HTTP 400
    - Excluding all rows returning clean empty result (total_rows == 0, rows == [])
    - Backwards compatibility when `exclude_filters` is omitted, None, or empty
    """
    client = TestClient(app)
    proj_id = _create_project("ExcludeFiltersPivotProj")
    ds = _register_rich_dataset(proj_id, tmp_path)
    ds_id = ds["id"]

    # Deterministic clustering with noise (-1), cluster 0, and cluster 1:
    # S_100: cluster=-1, mode=BKG, isotope=Cs137, operator=Alice,     voltage=6000,  temp_c=20
    # S_101: cluster=0,  mode=BKG, isotope=Am241, operator=Alice,     voltage=5000,  temp_c=22
    # S_102: cluster=0,  mode=SIG, isotope=Co60,  operator=Bob,       voltage=8000,  temp_c=30
    # S_103: cluster=1,  mode=SIG, isotope=Eu152, operator=(Missing), voltage=7500,  temp_c=40
    # S_104: cluster=1,  mode=BKG, isotope=Na22,  operator=Bob,       voltage=10000, temp_c=None
    # S_105: cluster=1,  mode=SIG, isotope=Co60,  operator=Carol,     voltage=9000,  temp_c=50
    cl_id = f"cl-excl-{uuid.uuid4().hex[:8]}"
    cl_npz = tmp_path / f"{cl_id}.npz"
    np.savez_compressed(
        str(cl_npz),
        cluster_labels=np.array([-1, 0, 0, 1, 1, 1], dtype=int),
        sample_ids=np.array(["S_100", "S_101", "S_102", "S_103", "S_104", "S_105"], dtype=str),
        confidence=np.array([0.50, 0.80, 0.70, 0.95, 0.85, 0.75], dtype=np.float64),
        uncertainty=np.array([0.50, 0.20, 0.30, 0.05, 0.15, 0.25], dtype=np.float64),
        pca_2d=np.zeros((6, 2), dtype=np.float32),
        pca_3d=np.zeros((6, 3), dtype=np.float32),
        ground_truth=np.array([0, 0, 0, 1, 1, 1], dtype=int),
    )
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO clusterings (id, project_id, source_type, source_id, algorithm, params_json, result_path, pca_path, metrics_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (cl_id, proj_id, "dataset", ds_id, "dbscan", "{}", str(cl_npz), str(cl_npz), "{}", now),
        )
        conn.commit()

    # 1. Backwards compatibility: omitted / None / empty exclude_filters
    p_none = AnalysisService.compute_pivot_table(cl_id, row_cols=["cluster_label"])
    assert p_none["total_rows"] == 6
    assert p_none["total_unfiltered_rows"] == 6
    assert p_none["filters"] == {}
    assert p_none["exclude_filters"] == {}

    p_empty_dict = AnalysisService.compute_pivot_table(
        cl_id, row_cols=["cluster_label"], exclude_filters={"cluster_label": []}
    )
    assert p_empty_dict["total_rows"] == 6
    assert p_empty_dict["exclude_filters"] == {}

    # 2. Exclude specific clusters: noise (-1) and cluster "1"
    p_excl_noise = AnalysisService.compute_pivot_table(
        cl_id,
        row_cols=["cluster_label"],
        exclude_filters={"cluster_label": [-1]},
    )
    assert p_excl_noise["total_unfiltered_rows"] == 6
    assert p_excl_noise["total_rows"] == 5
    assert p_excl_noise["exclude_filters"] == {"cluster_label": ["-1"]}
    assert [r["row_keys"]["cluster_label"] for r in p_excl_noise["rows"]] == ["0", "1"]

    p_excl_c1 = AnalysisService.compute_pivot_table(
        cl_id,
        row_cols=["cluster_label"],
        exclude_filters={"cluster_label": ["1"]},
    )
    assert p_excl_c1["total_rows"] == 3
    assert [r["row_keys"]["cluster_label"] for r in p_excl_c1["rows"]] == ["-1", "0"]

    # 3. Exclude specific measurements via sample_id and metadata columns (isotope, operator, MISSING_LABEL)
    p_excl_meta = AnalysisService.compute_pivot_table(
        cl_id,
        row_cols=["cluster_label"],
        exclude_filters={
            "sample_id": ["S_101"],
            "isotope": ["Co60"],
            "operator": [MISSING_LABEL],
        },
    )
    # Excluded: S_101 (sample_id), S_102 & S_105 (Co60), S_103 (MISSING_LABEL)
    # Remaining: S_100 (cluster -1) and S_104 (cluster 1)
    assert p_excl_meta["total_unfiltered_rows"] == 6
    assert p_excl_meta["total_rows"] == 2
    assert p_excl_meta["exclude_filters"] == {
        "sample_id": ["S_101"],
        "isotope": ["Co60"],
        "operator": [MISSING_LABEL],
    }
    assert [(r["row_keys"]["cluster_label"], r["count"]) for r in p_excl_meta["rows"]] == [
        ("-1", 1),
        ("1", 1),
    ]

    # 4. Combine filters (include) and exclude_filters together
    # Include mode=SIG -> S_102 (c=0, Co60, Bob), S_103 (c=1, Eu152, Missing), S_105 (c=1, Co60, Carol)
    # Exclude operator=MISSING_LABEL and sample_id=S_105 -> only S_102 remains (cluster 0, voltage=8000)
    p_combo = AnalysisService.compute_pivot_table(
        cl_id,
        row_cols=["cluster_label"],
        value_col="voltage",
        agg="mean",
        filters={"mode": ["SIG"]},
        exclude_filters={"operator": [None], "sample_id": ["S_105"]},
    )
    assert p_combo["total_unfiltered_rows"] == 6
    assert p_combo["total_rows"] == 1
    assert p_combo["filters"] == {"mode": ["SIG"]}
    assert p_combo["exclude_filters"] == {"operator": [MISSING_LABEL], "sample_id": ["S_105"]}
    assert len(p_combo["rows"]) == 1
    assert p_combo["rows"][0]["row_keys"] == {"cluster_label": "0"}
    assert p_combo["rows"][0]["value"] == pytest.approx(8000.0)

    # 5. Unknown column in exclude_filters raises ValueError (unit) and returns HTTP 400 (API)
    with pytest.raises(ValueError, match="Unknown exclude filter column: 'nonexistent_col'"):
        AnalysisService.compute_pivot_table(
            cl_id,
            row_cols=["cluster_label"],
            exclude_filters={"nonexistent_col": ["foo"]},
        )

    r_bad_excl = client.post(
        f"/api/analysis/clustering/{cl_id}/pivot",
        json={
            "row_cols": ["cluster_label"],
            "exclude_filters": {"nonexistent_col": ["foo"]},
        },
    )
    assert r_bad_excl.status_code == 400
    assert "Unknown exclude filter column" in r_bad_excl.json()["detail"]

    # 6. Excluding all rows returns clean empty pivot (1D and 2D crosstab)
    p_all_excl_1d = AnalysisService.compute_pivot_table(
        cl_id,
        row_cols=["cluster_label"],
        agg="count",
        exclude_filters={"mode": ["BKG", "SIG"]},
    )
    assert p_all_excl_1d["total_unfiltered_rows"] == 6
    assert p_all_excl_1d["total_rows"] == 0
    assert p_all_excl_1d["rows"] == []
    assert p_all_excl_1d["grand_total"]["count"] == 0

    p_all_excl_2d = AnalysisService.compute_pivot_table(
        cl_id,
        row_cols=["cluster_label"],
        col_col="mode",
        agg="pct_row",
        exclude_filters={"cluster_label": ["-1", "0", "1"]},
    )
    assert p_all_excl_2d["total_rows"] == 0
    assert p_all_excl_2d["rows"] == []
    assert p_all_excl_2d["col_keys"] == []
    assert p_all_excl_2d["grand_total"]["count"] == 0

    # 7. API POST endpoint with filters + exclude_filters
    r_api = client.post(
        f"/api/analysis/clustering/{cl_id}/pivot",
        json={
            "row_cols": ["cluster_label"],
            "col_col": "mode",
            "agg": "count",
            "filters": {"cluster_label": ["0", "1"]},
            "exclude_filters": {"operator": ["Bob", MISSING_LABEL]},
        },
    )
    assert r_api.status_code == 200
    body = r_api.json()
    # Cluster 0 & 1 without Bob (S_102, S_104) or Missing (S_103) -> S_101 (c=0, BKG) & S_105 (c=1, SIG)
    assert body["total_unfiltered_rows"] == 6
    assert body["total_rows"] == 2
    assert body["filters"] == {"cluster_label": ["0", "1"]}
    assert body["exclude_filters"] == {"operator": ["Bob", MISSING_LABEL]}
    assert body["rows"][0]["row_keys"] == {"cluster_label": "0"}
    assert body["rows"][0]["cells"] == {"BKG": 1, "SIG": 0}
    assert body["rows"][1]["row_keys"] == {"cluster_label": "1"}
    assert body["rows"][1]["cells"] == {"BKG": 0, "SIG": 1}
    assert body["grand_total"]["count"] == 2



