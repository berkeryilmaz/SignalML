import csv
import io
import json
import shutil
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.signal import savgol_filter

from app.core.database import ensure_default_project, get_db_connection, init_database
from app.main import app
from app.services.analysis_service import AnalysisService, MISSING_LABEL
from app.services.clustering_service import ClusteringService
from app.services.data_manager import DataManager


ROOT_DIR = Path(__file__).resolve().parents[2]
CLUSTERING_HTML = ROOT_DIR / "backend" / "app" / "templates" / "clustering.html"
CHART_EXPORT_JS = ROOT_DIR / "backend" / "app" / "static" / "js" / "chart_export.js"


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


def _create_project(name: str = "WaveformFilterTestProject") -> str:
    proj_id = f"proj-wff-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (proj_id, name, "Cluster waveform filter test project", now, now),
        )
        conn.commit()
    return proj_id


def _register_waveform_dataset(tmp_path: Path, proj_id: str, seq_len: int = 15):
    """
    Creates an 8-sample deterministic signal dataset with:
    - Custom sample IDs (WF_0..WF_7)
    - Split column (`source` -> `mode`, `isotope` export_only)
    - Extra export_only metadata column `operator` (with an explicit missing value on WF_5)
    - `seq_len`-point signal sequence with normalization='none' for exact numeric checks
    Cluster layout (assigned deterministically below):
    - Cluster 0 (size 2): WF_0, WF_1  (low amplitude ~1..2)
    - Cluster 1 (size 5): WF_2..WF_6  (high amplitude ~10..20, unequal size vs Cluster 0!)
    - Cluster 2 (size 1): WF_7        (negative amplitude ~-5)
    """
    seq_cols = [f"sig_{j}" for j in range(seq_len)]
    rows = [
        # (id, source, operator, base_offset, slope, label)
        ("WF_0", "BKG_Cs137", "Alice", 1.0, 0.1, 0),
        ("WF_1", "SIG_Cs137", "Bob", 3.0, 0.2, 0),
        ("WF_2", "BKG_Co60", "Alice", 10.0, 0.5, 1),
        ("WF_3", "BKG_Co60", "Alice", 12.0, 0.6, 1),
        ("WF_4", "SIG_Co60", "Bob", 14.0, 0.4, 1),
        ("WF_5", "SIG_Eu152", "", 16.0, 0.3, 1),       # missing operator!
        ("WF_6", "BKG_Eu152", "Carol", 18.0, 0.7, 1),
        ("WF_7", "CAL_Am241", "Carol", -5.0, -0.2, 2),
    ]

    csv_path = tmp_path / f"wf_filter_{uuid.uuid4().hex[:6]}.csv"
    signals_by_id = {}
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "operator"] + seq_cols + ["label"])
        t = np.arange(seq_len, dtype=np.float64)
        for sid, src, op, base, slope, lbl in rows:
            # Add deterministic non-linear wiggle so Savitzky-Golay smoothing differs from raw
            sig = base + slope * t + 0.5 * np.sin(0.8 * t + base)
            signals_by_id[sid] = sig
            w.writerow([sid, src, op] + [f"{v:.6f}" for v in sig] + [lbl])

    schema_config = {
        "columns": {
            "id": {"role": "id", "type": "categorical"},
            "source": {"role": "ignore", "type": "categorical"},
            "mode": {"role": "export_only", "type": "categorical"},
            "isotope": {"role": "export_only", "type": "categorical"},
            "operator": {"role": "export_only", "type": "categorical"},
            **{c: {"role": "input", "type": "sequence"} for c in seq_cols},
            "label": {"role": "output", "type": "categorical"},
        },
        "sequence_groups": [
            {"name": "ch0", "columns": seq_cols, "normalization": "none"},
        ],
        "sequence_normalization": "none",
        "column_splits": [
            {
                "source_col": "source",
                "delimiter": "_",
                "targets": [{"name": "mode"}, {"name": "isotope"}],
                "keep_source": True,
                "export_only": True,
            }
        ],
    }

    ds = DataManager.register_dataset(
        project_id=proj_id,
        name="WaveformFilterDS",
        source_path=csv_path,
        has_header=True,
        schema_config=schema_config,
    )
    assert ds["row_count"] == 8

    # Reload exact stored float32/float64 array so assertions match stored values exactly
    data_matrix, _, _ = DataManager.load_dataset_arrays(ds["id"])
    return ds, np.asarray(data_matrix, dtype=np.float64)


def _create_deterministic_clustering(tmp_path: Path, proj_id: str, ds_id: str) -> str:
    """Inserts a deterministic clustering run with unequal cluster sizes (2, 5, 1)."""
    cl_id = f"cl-wff-{uuid.uuid4().hex[:8]}"
    cl_npz = tmp_path / f"{cl_id}.npz"
    labels = np.array([0, 0, 1, 1, 1, 1, 1, 2], dtype=np.int64)
    sample_ids = np.array([f"WF_{i}" for i in range(8)], dtype=str)
    np.savez_compressed(
        str(cl_npz),
        cluster_labels=labels,
        sample_ids=sample_ids,
        confidence=np.full(8, 0.9, dtype=np.float64),
        uncertainty=np.full(8, 0.1, dtype=np.float64),
        pca_2d=np.zeros((8, 2), dtype=np.float32),
        pca_3d=np.zeros((8, 3), dtype=np.float32),
        ground_truth=np.array([0, 0, 1, 1, 1, 1, 1, 2], dtype=np.int64),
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
    return cl_id


def test_filter_clustering_rows_include_exclude_missing_and_pivot_consistency(tmp_path):
    proj_id = _create_project()
    ds, _ = _register_waveform_dataset(tmp_path, proj_id)
    cl_id = _create_deterministic_clustering(tmp_path, proj_id, ds["id"])

    # Include filter only
    res_inc = AnalysisService.filter_clustering_rows(cl_id, filters={"mode": ["BKG"]})
    assert res_inc["sample_ids"] == ["WF_0", "WF_2", "WF_3", "WF_6"]
    assert res_inc["filtered_count"] == 4
    assert res_inc["total_unfiltered"] == 8

    # Exclude filter only
    res_exc = AnalysisService.filter_clustering_rows(
        cl_id, exclude_filters={"sample_id": ["WF_0", "WF_7"]}
    )
    assert res_exc["sample_ids"] == ["WF_1", "WF_2", "WF_3", "WF_4", "WF_5", "WF_6"]
    assert res_exc["filtered_count"] == 6

    # Combined include + exclude
    res_comb = AnalysisService.filter_clustering_rows(
        cl_id,
        filters={"mode": ["BKG", "SIG"]},
        exclude_filters={"operator": ["Bob"]},
    )
    # BKG+SIG = WF_0..WF_6; exclude Bob (WF_1, WF_4) -> WF_0, WF_2, WF_3, WF_5, WF_6
    assert res_comb["sample_ids"] == ["WF_0", "WF_2", "WF_3", "WF_5", "WF_6"]

    # Explicit "(Missing)" inclusion & exclusion
    res_miss_inc = AnalysisService.filter_clustering_rows(cl_id, filters={"operator": [MISSING_LABEL]})
    assert res_miss_inc["sample_ids"] == ["WF_5"]
    res_miss_exc = AnalysisService.filter_clustering_rows(
        cl_id, exclude_filters={"operator": [MISSING_LABEL]}
    )
    assert "WF_5" not in res_miss_exc["sample_ids"]
    assert res_miss_exc["filtered_count"] == 7

    # Exact row count consistency with compute_pivot_table
    pivot = AnalysisService.compute_pivot_table(
        cl_id,
        row_cols=["cluster_label"],
        agg="count",
        filters={"mode": ["BKG", "SIG"]},
        exclude_filters={"operator": ["Bob", MISSING_LABEL]},
    )
    filt_sync = AnalysisService.filter_clustering_rows(
        cl_id,
        filters={"mode": ["BKG", "SIG"]},
        exclude_filters={"operator": ["Bob", MISSING_LABEL]},
    )
    assert filt_sync["filtered_count"] == pivot["grand_total"]["count"]
    assert filt_sync["total_unfiltered"] == pivot["total_unfiltered_rows"]

    # Unknown filter column raises ValueError
    with pytest.raises(ValueError, match="Unknown filter column"):
        AnalysisService.filter_clustering_rows(cl_id, filters={"nonexistent_col": ["x"]})
    with pytest.raises(ValueError, match="Unknown exclude filter column"):
        AnalysisService.filter_clustering_rows(cl_id, exclude_filters={"nonexistent_col": ["x"]})


def test_get_filtered_cluster_waveforms_overlay_pooled_filters_and_empty_match(tmp_path):
    proj_id = _create_project()
    ds, data_mat = _register_waveform_dataset(tmp_path, proj_id, seq_len=15)
    cl_id = _create_deterministic_clustering(tmp_path, proj_id, ds["id"])

    # 1. Single-cluster overlay matches legacy get_cluster_group_waveforms
    legacy = ClusteringService.get_cluster_group_waveforms(cl_id, cluster_label=1)
    overlay_single = ClusteringService.get_filtered_cluster_waveforms(
        cl_id, cluster_labels=[1], mode="overlay"
    )
    assert overlay_single["matched_sample_count"] == legacy["sample_count"] == 5
    assert len(overlay_single["groups"]) == 1
    g1 = overlay_single["groups"][0]
    assert np.allclose(g1["mean"], legacy["mean"])
    assert np.allclose(g1["std"], legacy["std"])
    assert np.allclose(g1["min"], legacy["min"])
    assert np.allclose(g1["max"], legacy["max"])
    assert g1["stats"] == pytest.approx(legacy["stats"])

    # 2. Multi-cluster overlay mode returns distinct groups with exact per-cluster mean & sample_count
    overlay_multi = ClusteringService.get_filtered_cluster_waveforms(
        cl_id, cluster_labels=[0, 1], mode="overlay"
    )
    assert overlay_multi["mode"] == "overlay"
    assert overlay_multi["pooled"] is None
    assert overlay_multi["matched_sample_count"] == 7
    assert [g["cluster_label"] for g in overlay_multi["groups"]] == [0, 1]
    assert overlay_multi["groups"][0]["sample_count"] == 2
    assert overlay_multi["groups"][1]["sample_count"] == 5
    assert np.allclose(overlay_multi["groups"][0]["mean"], np.mean(data_mat[[0, 1]], axis=0))
    assert np.allclose(overlay_multi["groups"][1]["mean"], np.mean(data_mat[[2, 3, 4, 5, 6]], axis=0))

    # 3. Multi-cluster pooled mode with UNEQUAL cluster sizes (2 vs 5):
    # pooled mean must equal np.mean(all_selected_raw_signals, axis=0), NOT unweighted avg of cluster means!
    pooled_res = ClusteringService.get_filtered_cluster_waveforms(
        cl_id, cluster_labels=[0, 1], mode="pooled"
    )
    assert pooled_res["mode"] == "pooled"
    assert pooled_res["matched_sample_count"] == 7
    assert pooled_res["pooled"] is not None
    assert len(pooled_res["groups"]) == 1
    assert pooled_res["pooled"]["sample_count"] == 7

    expected_pooled_mean = np.mean(data_mat[[0, 1, 2, 3, 4, 5, 6]], axis=0)
    unweighted_cluster_avg = 0.5 * (
        np.mean(data_mat[[0, 1]], axis=0) + np.mean(data_mat[[2, 3, 4, 5, 6]], axis=0)
    )
    assert np.allclose(pooled_res["pooled"]["mean"], expected_pooled_mean)
    assert not np.allclose(pooled_res["pooled"]["mean"], unweighted_cluster_avg)

    # 4. Metadata/extra column include + sample_id exclude in both overlay and pooled modes;
    # cluster_counts_filtered must report filtered counts for ALL clusters (including unselected cluster 2).
    for mode_name in ("overlay", "pooled"):
        filt_res = ClusteringService.get_filtered_cluster_waveforms(
            cl_id,
            cluster_labels=[0, 1],
            mode=mode_name,
            filters={"operator": ["Alice", "Carol"]},
            exclude_filters={"sample_id": ["WF_0"]},
        )
        # Operator Alice/Carol excluding WF_0 -> WF_2 (c1, Alice), WF_3 (c1, Alice), WF_6 (c1, Carol), WF_7 (c2, Carol)
        # Cluster 0 has 0 after filter; Cluster 1 has 3; Cluster 2 (unselected) has 1!
        assert filt_res["cluster_counts_total"] == {"0": 2, "1": 5, "2": 1}
        assert filt_res["cluster_counts_filtered"] == {"0": 0, "1": 3, "2": 1}
        assert filt_res["matched_sample_count"] == 3
        expected_c1_filt_mean = np.mean(data_mat[[2, 3, 6]], axis=0)
        assert np.allclose(filt_res["groups"][0]["mean"], expected_c1_filt_mean)
        if mode_name == "pooled":
            assert np.allclose(filt_res["pooled"]["mean"], expected_c1_filt_mean)

    # 5. Zero-match filter combination returns empty result without raising
    empty_res = ClusteringService.get_filtered_cluster_waveforms(
        cl_id,
        cluster_labels=[0],
        mode="overlay",
        filters={"operator": ["Carol"]},  # Carol only in clusters 1 & 2
    )
    assert empty_res["matched_sample_count"] == 0
    assert empty_res["groups"] == []
    assert empty_res["pooled"] is None


def test_subclustering_waveforms_with_filters_and_smoothing(tmp_path):
    proj_id = _create_project("SubclusterFilterProj")
    ds, data_mat = _register_waveform_dataset(tmp_path, proj_id, seq_len=15)
    root_cl_id = _create_deterministic_clustering(tmp_path, proj_id, ds["id"])

    # Sub-cluster ONLY Cluster 1 (dataset rows 2..6: WF_2..WF_6) into 2 sub-clusters
    sub = ClusteringService.run_subclustering(
        parent_clustering_id=root_cl_id,
        parent_clusters=[1],
        algorithm="kmeans",
        n_clusters=2,
        random_state=42,
    )
    sub_id = sub["clustering_id"]
    assert sub["num_samples"] == 5
    assert set(p["source_row_index"] for p in sub["points"]) == set(range(2, 7))

    # Verify subcluster overlay & pooled with column filter (mode="BKG" -> WF_2, WF_3, WF_6 -> dataset rows 2, 3, 6)
    sub_overlay = ClusteringService.get_filtered_cluster_waveforms(
        sub_id, mode="overlay", filters={"mode": ["BKG"]}
    )
    assert sub_overlay["total_samples"] == 5
    assert sub_overlay["matched_sample_count"] == 3
    returned_sids = sorted(
        wf["sample_id"] for g in sub_overlay["groups"] for wf in g["waveforms"]
    )
    assert returned_sids == ["WF_2", "WF_3", "WF_6"]

    sub_pooled = ClusteringService.get_filtered_cluster_waveforms(
        sub_id, mode="pooled", filters={"mode": ["BKG"]}
    )
    assert sub_pooled["matched_sample_count"] == 3
    assert np.allclose(sub_pooled["pooled"]["mean"], np.mean(data_mat[[2, 3, 6]], axis=0))

    # Server-side smoothing: savgol, moving_avg, gaussian
    for sm in ("savgol", "moving_avg", "gaussian"):
        sm_res = ClusteringService.get_filtered_cluster_waveforms(
            sub_id,
            mode="pooled",
            smooth_method=sm,
            smooth_window=5,
            smooth_polyorder=2,
        )
        g = sm_res["groups"][0]
        assert sm_res["smoothing"] == {"method": sm, "window": 5, "polyorder": 2}
        assert g["smoothed_mean"] is not None
        assert g["smoothed_upper_std"] is not None
        assert g["smoothed_lower_std"] is not None
        assert len(g["smoothed_mean"]) == 15

        if sm == "savgol":
            expected_sg = savgol_filter(np.asarray(g["mean"], dtype=np.float64), window_length=5, polyorder=2, mode="mirror")
            assert np.allclose(g["smoothed_mean"], expected_sg)

    # Invalid mode & invalid smooth_method raise ValueError
    with pytest.raises(ValueError, match="Unsupported waveform mode"):
        ClusteringService.get_filtered_cluster_waveforms(root_cl_id, mode="invalid_mode")
    with pytest.raises(ValueError, match="Unsupported smoothing method"):
        ClusteringService.get_filtered_cluster_waveforms(root_cl_id, smooth_method="invalid_smooth")


def test_cluster_waveform_http_api_query_export_csv_and_legacy(tmp_path):
    client = TestClient(app)
    proj_id = _create_project("HTTPWaveformProj")
    ds, data_mat = _register_waveform_dataset(tmp_path, proj_id, seq_len=15)
    cl_id = _create_deterministic_clustering(tmp_path, proj_id, ds["id"])

    # 1. Legacy GET endpoint still works unchanged
    r_leg = client.get(f"/api/clustering/group_waveforms/{cl_id}/1")
    assert r_leg.status_code == 200
    leg_data = r_leg.json()
    assert leg_data["cluster_label"] == 1
    assert leg_data["sample_count"] == 5

    # 2. POST /query overlay + filters
    r_q_ov = client.post(
        f"/api/clustering/group_waveforms/{cl_id}/query",
        json={
            "cluster_labels": [0, 1],
            "mode": "overlay",
            "filters": {"mode": ["BKG"]},
            "exclude_filters": {"sample_id": ["WF_0"]},
        },
    )
    assert r_q_ov.status_code == 200
    q_ov = r_q_ov.json()
    assert q_ov["matched_sample_count"] == 3  # WF_2, WF_3, WF_6 (all in cluster 1)
    assert q_ov["cluster_counts_filtered"] == {"0": 0, "1": 3, "2": 0}

    # 3. POST /query pooled
    r_q_pool = client.post(
        f"/api/clustering/group_waveforms/{cl_id}/query",
        json={"cluster_labels": [0, 1], "mode": "pooled"},
    )
    assert r_q_pool.status_code == 200
    q_pool = r_q_pool.json()
    assert q_pool["pooled"] is not None
    assert q_pool["pooled"]["sample_count"] == 7
    assert np.allclose(q_pool["pooled"]["mean"], np.mean(data_mat[:7], axis=0))

    # 4. POST /query empty match returns 200 with matched_sample_count=0
    r_q_empty = client.post(
        f"/api/clustering/group_waveforms/{cl_id}/query",
        json={"cluster_labels": [0], "filters": {"isotope": ["Am241"]}},
    )
    assert r_q_empty.status_code == 200
    assert r_q_empty.json()["matched_sample_count"] == 0
    assert r_q_empty.json()["groups"] == []

    # 5. Error status codes: 404 unknown clustering_id, 400 unknown filter col / invalid mode
    r_404 = client.post(
        "/api/clustering/group_waveforms/nonexistent-cl-id/query",
        json={"mode": "overlay"},
    )
    assert r_404.status_code == 404

    r_400_col = client.post(
        f"/api/clustering/group_waveforms/{cl_id}/query",
        json={"filters": {"no_such_col": ["foo"]}},
    )
    assert r_400_col.status_code == 400

    r_400_mode = client.post(
        f"/api/clustering/group_waveforms/{cl_id}/query",
        json={"mode": "bad_mode"},
    )
    assert r_400_mode.status_code == 400

    # 6. POST /export_csv single-group unsmoothed
    r_csv_single = client.post(
        f"/api/clustering/group_waveforms/{cl_id}/export_csv",
        json={"cluster_labels": [0], "mode": "overlay"},
    )
    assert r_csv_single.status_code == 200
    assert "text/csv" in r_csv_single.headers.get("content-type", "")
    rows_single = list(csv.reader(io.StringIO(r_csv_single.text)))
    assert rows_single[0] == ["x", "mean", "std", "upper_std", "lower_std", "min", "max"]
    assert len(rows_single) == 1 + 15  # full resolution: 15 sequence points
    c0_mean = np.mean(data_mat[[0, 1]], axis=0)
    assert float(rows_single[1][1]) == pytest.approx(c0_mean[0], abs=1e-5)

    # 7. POST /export_csv multi-group with smooth_method="savgol"
    r_csv_multi = client.post(
        f"/api/clustering/group_waveforms/{cl_id}/export_csv",
        json={
            "cluster_labels": [0, 1],
            "mode": "overlay",
            "smooth_method": "savgol",
            "smooth_window": 5,
            "smooth_polyorder": 2,
        },
    )
    assert r_csv_multi.status_code == 200
    rows_multi = list(csv.reader(io.StringIO(r_csv_multi.text)))
    expected_multi_headers = [
        "x",
        "cluster_0_mean", "cluster_0_std", "cluster_0_upper_std", "cluster_0_lower_std",
        "cluster_0_min", "cluster_0_max",
        "cluster_0_smoothed_mean", "cluster_0_smoothed_upper_std", "cluster_0_smoothed_lower_std",
        "cluster_1_mean", "cluster_1_std", "cluster_1_upper_std", "cluster_1_lower_std",
        "cluster_1_min", "cluster_1_max",
        "cluster_1_smoothed_mean", "cluster_1_smoothed_upper_std", "cluster_1_smoothed_lower_std",
    ]
    assert rows_multi[0] == expected_multi_headers
    assert len(rows_multi) == 1 + 15
    c0_sg = savgol_filter(c0_mean, window_length=5, polyorder=2, mode="mirror")
    assert float(rows_multi[1][7]) == pytest.approx(c0_sg[0], abs=1e-5)

    # 8. POST /export_csv zero-match selection returns 400
    r_csv_empty = client.post(
        f"/api/clustering/group_waveforms/{cl_id}/export_csv",
        json={"cluster_labels": [0], "filters": {"isotope": ["Am241"]}},
    )
    assert r_csv_empty.status_code == 400


def test_clustering_html_ids_and_chart_export_multi_group_node():
    html = CLUSTERING_HTML.read_text(encoding="utf-8")

    new_ids = [
        "wf-toggle-filter-btn",
        "wf-filter-count-badge",
        "wf-export-csv-btn",
        "wf-mode-overlay",
        "wf-mode-pooled",
        "wf-select-all-clusters-btn",
        "wf-active-filters-bar",
        "wf-filter-panel",
        "wf-filter-col-select",
        "wf-filter-search-input",
        "wf-filter-apply-btn",
        "wf-filter-values-list",
    ]
    legacy_ids = [
        "cluster-smooth-method",
        "cluster-smooth-window",
        "cluster-smooth-polyorder",
        "cluster-smooth-show-raw",
        "toggle-std-band",
        "toggle-faded-lines",
    ]
    for elem_id in new_ids + legacy_ids:
        assert f'id="{elem_id}"' in html, f"Missing element id='{elem_id}' in clustering.html"

    node = shutil.which("node")
    assert node is not None, "node binary is required for chart_export.js runtime test"

    node_script = r"""
const fs = require("fs");
const vm = require("vm");

function deepMerge(...objs) {
    const out = {};
    for (const src of objs) {
        if (!src || typeof src !== "object") continue;
        for (const [k, v] of Object.entries(src)) {
            if (Array.isArray(v)) {
                out[k] = v.map(item => (item && typeof item === "object" && !Array.isArray(item) ? deepMerge(item) : item));
            } else if (v && typeof v === "object") {
                out[k] = deepMerge(out[k] && typeof out[k] === "object" && !Array.isArray(out[k]) ? out[k] : {}, v);
            } else {
                out[k] = v;
            }
        }
    }
    return out;
}

function makeEl(tag) {
    return {
        tagName: tag.toUpperCase(),
        nodeType: 1,
        nodeName: tag.toLowerCase(),
        style: {},
        children: [],
        classList: { add: () => {}, remove: () => {}, contains: () => false, toggle: () => {} },
        setAttribute: () => {},
        getAttribute: () => null,
        hasAttribute: () => false,
        appendChild: (c) => c,
        addEventListener: () => {},
        querySelector: () => null,
        querySelectorAll: () => []
    };
}

const mockWindow = {
    SignalML: { getThemePalette: () => ({ surface1: "#111113", textPrimary: "#edeef0" }) },
    devicePixelRatio: 2,
    getComputedStyle: () => ({ backgroundColor: "transparent", position: "relative", display: "block" }),
    Highcharts: {
        Chart: function () {},
        charts: [],
        merge: deepMerge,
        setOptions: () => {},
        addEvent: () => {}
    },
    document: {
        readyState: "complete",
        documentElement: makeEl("html"),
        body: makeEl("body"),
        createElement: makeEl,
        createElementNS: (_ns, tag) => makeEl(tag),
        getElementById: () => null,
        addEventListener: () => {}
    },
    MutationObserver: class { observe() {} disconnect() {} }
};
mockWindow.window = mockWindow;

vm.runInNewContext(fs.readFileSync(process.argv[1], "utf8"), mockWindow);
const CE = mockWindow.SignalML.ChartExport;

function mkSeries(opts) {
    return {
        type: opts.type || "line",
        name: opts.name,
        color: opts.color,
        visible: true,
        userOptions: opts,
        options: opts
    };
}

function makeChart(groups) {
    const series = [];
    for (const g of groups) {
        series.push(mkSeries({
            name: g.label + " +1\u03c3", type: "line", color: g.color,
            data: [[0, g.base + 1], [1, g.base + 2]],
            custom: { academicRole: "std_upper", academicGroupKey: g.key }
        }));
        series.push(mkSeries({
            name: g.label + " -1\u03c3", type: "line", color: g.color,
            data: [[0, g.base - 1], [1, g.base]],
            custom: { academicRole: "std_lower", academicGroupKey: g.key }
        }));
        series.push(mkSeries({
            name: g.label + " Mean", type: "line", color: g.color,
            data: [[0, g.base], [1, g.base + 1]],
            custom: { academicRole: "mean", academicGroupKey: g.key }
        }));
    }
    return {
        userOptions: { chart: { type: "line" }, xAxis: [{}], yAxis: [{}] },
        xAxis: [{ userOptions: {} }],
        yAxis: [{ userOptions: {} }],
        series
    };
}

const exportCfg = {
    title: "Waveform", subtitle: "", xLabel: "Index", yLabel: "Amp",
    legend: "bottom", font: "serif", fontPt: 9, palette: "okabe", frame: true, grid: true
};

// Multi-group (2 clusters)
const multiClone = CE.buildCloneOptions(
    makeChart([
        { key: "cluster_0", label: "Cluster 0", color: "#3b82f6", base: 1 },
        { key: "cluster_1", label: "Cluster 1", color: "#10b981", base: 10 }
    ]),
    exportCfg, 600, 400
);

// Single-cluster
const singleClone = CE.buildCloneOptions(
    makeChart([
        { key: "cluster_0", label: "Cluster 0", color: "#3b82f6", base: 1 }
    ]),
    exportCfg, 600, 400
);

const multiMeans = multiClone.series.filter(s => s.custom && s.custom.academicRole === "mean");
const singleMeans = singleClone.series.filter(s => s.custom && s.custom.academicRole === "mean");

console.log(JSON.stringify({
    pal0: CE.PALETTES.okabe.colors[0],
    pal1: CE.PALETTES.okabe.colors[1],
    multiMeanColors: multiMeans.map(s => s.color),
    multiBandCount: (multiClone._academicStdBands || []).length,
    multiBandFills: (multiClone._academicStdBands || []).map(b => b.fill),
    singleMeanColors: singleMeans.map(s => s.color),
    singleBandCount: (singleClone._academicStdBands || []).length,
    singleBandFills: (singleClone._academicStdBands || []).map(b => b.fill)
}));
"""

    proc = subprocess.run(
        [node, "-e", node_script, str(CHART_EXPORT_JS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    out = json.loads(proc.stdout.strip())

    assert out["multiMeanColors"] == [out["pal0"], out["pal1"]]
    assert out["multiBandCount"] == 2
    assert out["multiBandFills"] == [out["pal0"], out["pal1"]]
    assert out["singleMeanColors"] == [out["pal0"]]
    assert out["singleBandCount"] == 1
    assert out["singleBandFills"] == [out["pal0"]]
