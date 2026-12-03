import csv
import io
import json
import re
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.core.database import ensure_default_project, get_db_connection, init_database
from app.main import app
from app.services.data_manager import DataManager


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


@pytest.fixture
def client():
    return TestClient(app)


def _create_project(name: str = "InspectSplitProject") -> str:
    proj_id = f"proj-inspect-split-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (proj_id, name, "Inspect & split registered dataset tests", now, now),
        )
        conn.commit()
    return proj_id


def _register_rich_csv_dataset(tmp_path: Path, proj_id: str) -> tuple[str, Path, np.ndarray]:
    csv_path = tmp_path / "rich_signals.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["patient_id", "source", "batch_note", "operator", "s0", "s1", "s2", "s3", "diagnosis"])
        w.writerow(["PAT_001", "BKG_Cs137_6000V", "runA", "Alice", 1.5, 2.5, 3.5, 4.5, "Healthy"])
        w.writerow(["PAT_002", "SIG_Co60_5500V", "runB", "Bob", 10.0, 20.0, 30.0, 40.0, "Anomaly"])
        w.writerow(["PAT_003", "CALIB_Eu152_10.5kV", "runA", "Carol", -2.0, 0.0, 2.0, 4.0, "Healthy"])
        w.writerow(["PAT_004", "SIG_Na22_7200V", "runC", "Dave", 5.0, 6.0, 7.0, 8.0, "Anomaly"])

    schema_config = {
        "columns": {
            "patient_id": {"role": "id", "type": "categorical"},
            "source": {"role": "ignore", "type": "categorical"},
            "batch_note": {"role": "ignore", "type": "categorical"},
            "operator": {"role": "export_only", "type": "categorical"},
            "s0": {"role": "input", "type": "sequence"},
            "s1": {"role": "input", "type": "sequence"},
            "s2": {"role": "input", "type": "sequence"},
            "s3": {"role": "input", "type": "sequence"},
            "diagnosis": {"role": "output", "type": "categorical"},
        },
        "sequence_groups": [
            {"name": "channel_s", "columns": ["s0", "s1", "s2", "s3"], "normalization": "none"}
        ],
        "sequence_normalization": "none",
        "default_numeric_scaler": "none",
        "default_categorical_encoder": "none",
    }

    res = DataManager.register_dataset(
        project_id=proj_id,
        name="Rich Inspect Dataset",
        source_path=csv_path,
        has_header=True,
        schema_config=schema_config,
    )
    ds_id = res["id"]
    rec = DataManager.get_dataset(ds_id)
    npz_path = Path(rec["file_path"])
    expected_data = np.array(
        [
            [1.5, 2.5, 3.5, 4.5],
            [10.0, 20.0, 30.0, 40.0],
            [-2.0, 0.0, 2.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
        ],
        dtype=np.float32,
    )
    return ds_id, npz_path, expected_data


def test_preview_includes_all_original_extra_export_only_label_and_signal_columns(client, tmp_path):
    """
    1. Registering CSV with ID, metadata/excluded, export_only, label, and signal columns ->
       GET /api/data/preview/{dataset_id} includes ALL original/extra/export-only/label/signal
       columns & values while summary_stats and sample_waveforms stay strictly numeric.
    """
    proj_id = _create_project("PreviewAllCols")
    ds_id, _, expected_data = _register_rich_csv_dataset(tmp_path, proj_id)

    resp = client.get(f"/api/data/preview/{ds_id}?offset=0&max_rows=10")
    assert resp.status_code == 200
    body = resp.json()

    # Numeric signal matrix dimensions preserved strictly
    assert body["row_count"] == 4
    assert body["col_count"] == 4
    assert body["num_cols"] == 4
    assert body["total_cols"] == 4
    assert body["signal_columns"] == ["s0", "s1", "s2", "s3"]
    assert body["export_only_columns"] == ["operator"]
    assert set(["source", "batch_note", "operator", "diagnosis"]).issubset(set(body["extra_columns"]))

    # Full table columns include ID, extra/metadata, export-only, label, and signal columns
    cols = body["columns"]
    for expected_col in ("patient_id", "source", "batch_note", "operator", "diagnosis", "s0", "s1", "s2", "s3"):
        assert expected_col in cols

    # Every preview row matches columns length & values 1-to-1
    assert len(body["preview_rows"]) == 4
    for row in body["preview_rows"]:
        assert len(row) == len(cols)

    row0 = dict(zip(cols, body["preview_rows"][0]))
    assert row0["patient_id"] == "PAT_001"
    assert row0["source"] == "BKG_Cs137_6000V"
    assert row0["batch_note"] == "runA"
    assert row0["operator"] == "Alice"
    assert row0["diagnosis"] == "Healthy"
    assert row0["s0"] == pytest.approx(1.5)
    assert row0["s3"] == pytest.approx(4.5)

    row2 = dict(zip(cols, body["preview_rows"][2]))
    assert row2["patient_id"] == "PAT_003"
    assert row2["source"] == "CALIB_Eu152_10.5kV"
    assert row2["s0"] == pytest.approx(-2.0)

    # summary_stats and sample_waveforms strictly computed from numeric signal matrix only
    assert body["summary_stats"]["min"] == pytest.approx(float(np.min(expected_data)))
    assert body["summary_stats"]["max"] == pytest.approx(float(np.max(expected_data)))
    assert body["summary_stats"]["mean"] == pytest.approx(float(np.mean(expected_data)), rel=1e-4)
    assert body["summary_stats"]["std"] == pytest.approx(float(np.std(expected_data)), rel=1e-4)

    assert len(body["sample_waveforms"]) == 4
    assert body["sample_waveforms"][0]["x"] == [0, 1, 2, 3]
    assert body["sample_waveforms"][0]["y"] == pytest.approx([1.5, 2.5, 3.5, 4.5])
    assert body["sample_waveforms"][1]["y"] == pytest.approx([10.0, 20.0, 30.0, 40.0])

    # column_schema includes every table column with accurate role, locked flag, and sample_values
    schema_map = {item["name"]: item for item in body["column_schema"]}
    assert set(schema_map.keys()) == set(cols)
    assert schema_map["patient_id"]["inferred_role"] == "id"
    assert schema_map["patient_id"]["locked"] is True
    assert schema_map["diagnosis"]["inferred_role"] == "output"
    assert schema_map["diagnosis"]["locked"] is True
    assert schema_map["s0"]["inferred_role"] == "input"
    assert schema_map["s0"]["inferred_type"] == "sequence"
    assert schema_map["s0"]["locked"] is True
    assert schema_map["operator"]["inferred_role"] == "export_only"
    assert schema_map["operator"]["locked"] is False
    assert schema_map["source"]["inferred_role"] == "ignore"
    assert schema_map["source"]["locked"] is False
    assert "BKG_Cs137_6000V" in schema_map["source"]["sample_values"]


def test_preview_legacy_npz_sample_id_and_label_without_extra_json(client, tmp_path):
    """
    Verifies get_preview handles legacy datasets without extra_columns_json or id_col metadata,
    including non-trivial sample_ids under 'sample_id' and labels under 'label'.
    """
    proj_id = _create_project("LegacyPreview")
    ds_id = str(uuid.uuid4())
    npz_path = tmp_path / f"{ds_id}.npz"
    data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    sample_ids = np.array(["EXT_10", "EXT_20", "EXT_30"], dtype=str)
    labels = np.array([0, 1, 0], dtype=np.int32)
    np.savez_compressed(str(npz_path), data=data, sample_ids=sample_ids, labels=labels)

    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO datasets (id, project_id, name, file_path, file_format, row_count, col_count, has_header, label_col, created_at, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ds_id, proj_id, "Legacy NPZ", str(npz_path), "npz", 3, 2, 1, None, now, json.dumps({"columns": ["x0", "x1"]})),
        )
        conn.commit()

    resp = client.get(f"/api/data/preview/{ds_id}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["col_count"] == 2
    assert body["signal_columns"] == ["x0", "x1"]
    assert body["columns"] == ["sample_id", "label", "x0", "x1"]
    assert body["preview_rows"][0] == ["EXT_10", 0, 1.0, 2.0]
    assert body["preview_rows"][2] == ["EXT_30", 0, 5.0, 6.0]
    assert body["sample_waveforms"][1]["y"] == pytest.approx([3.0, 4.0])


def test_split_columns_post_preserves_ml_arrays_bit_for_bit_and_persists(client, tmp_path):
    """
    2. POST /api/data/{dataset_id}/split_columns (delimiter, strip_suffix, extract_number,
       export_only, keep_source) preserves data, sample_ids, labels, and all extra .npz keys
       bit-for-bit, persists to .npz + SQLite metadata_json, and shows in get_extra_columns,
       CSV export, and get_preview.
    """
    proj_id = _create_project("SplitRegistered")
    ds_id, npz_path, expected_data = _register_rich_csv_dataset(tmp_path, proj_id)

    # Inject synthetic auxiliary ML arrays (seq_data, tabular_data, split_indices) to prove ALL .npz keys survive untouched
    with np.load(str(npz_path), allow_pickle=False) as orig:
        saved = {k: orig[k].copy() for k in orig.files}
    orig_data = saved["data"].copy()
    orig_sample_ids = saved["sample_ids"].copy()
    orig_labels = saved["labels"].copy()
    orig_x_seq = saved["X_seq"].copy()
    seq_data_sentinel = np.arange(16, dtype=np.float32).reshape(4, 4)
    tabular_data_sentinel = np.arange(8, dtype=np.float32).reshape(4, 2)
    split_indices_sentinel = np.array([0, 1, 2, 3], dtype=np.int32)
    saved["seq_data"] = seq_data_sentinel
    saved["tabular_data"] = tabular_data_sentinel
    saved["split_indices"] = split_indices_sentinel
    np.savez_compressed(str(npz_path), **saved)

    # Rule 1: delimiter="_", strip_suffix="V", extract_number=True, export_only=True, keep_source=True
    split_payload = {
        "source_col": "source",
        "delimiter": "_",
        "use_regex": False,
        "targets": [
            {"name": "mode", "strip_suffix": "", "extract_number": False},
            {"name": "isotope", "strip_suffix": "", "extract_number": False},
            {"name": "voltage_num", "strip_suffix": "V", "extract_number": True},
        ],
        "keep_source": True,
        "export_only": True,
    }
    resp = client.post(f"/api/data/{ds_id}/split_columns", json=split_payload)
    assert resp.status_code == 200
    body = resp.json()

    assert body["col_count"] == 4
    assert body["signal_columns"] == ["s0", "s1", "s2", "s3"]
    assert body["applied_rule"]["created_columns"] == ["mode", "isotope", "voltage_num"]
    assert len(body["column_splits"]) == 1
    assert set(["operator", "mode", "isotope", "voltage_num"]).issubset(set(body["export_only_columns"]))

    cols = body["columns"]
    row0 = dict(zip(cols, body["preview_rows"][0]))
    row2 = dict(zip(cols, body["preview_rows"][2]))
    assert row0["source"] == "BKG_Cs137_6000V"
    assert row0["mode"] == "BKG"
    assert row0["isotope"] == "Cs137"
    assert row0["voltage_num"] == "6000"
    assert row2["mode"] == "CALIB"
    assert row2["isotope"] == "Eu152"
    assert row2["voltage_num"] == "10.5"

    # Bit-for-bit verification of every ML/auxiliary array in .npz
    with np.load(str(npz_path), allow_pickle=False) as after:
        assert np.array_equal(after["data"], orig_data)
        assert np.array_equal(after["sample_ids"], orig_sample_ids)
        assert np.array_equal(after["labels"], orig_labels)
        assert np.array_equal(after["X_seq"], orig_x_seq)
        assert np.array_equal(after["seq_data"], seq_data_sentinel)
        assert np.array_equal(after["tabular_data"], tabular_data_sentinel)
        assert np.array_equal(after["split_indices"], split_indices_sentinel)

    # Persisted in SQLite metadata_json without changing row_count or col_count
    rec = DataManager.get_dataset(ds_id)
    assert rec["row_count"] == 4
    assert rec["col_count"] == 4
    assert len(rec["metadata"]["column_splits"]) == 1
    assert "mode" in rec["metadata"]["extra_columns"]
    assert "voltage_num" in rec["metadata"]["export_only_columns"]

    # Shows in get_extra_columns & GET /api/data/{ds_id}/extra_columns
    extra_dict = DataManager.get_extra_columns(ds_id)
    assert extra_dict["mode"] == ["BKG", "SIG", "CALIB", "SIG"]
    assert extra_dict["isotope"] == ["Cs137", "Co60", "Eu152", "Na22"]
    assert extra_dict["voltage_num"] == ["6000", "5500", "10.5", "7200"]

    extra_api = client.get(f"/api/data/{ds_id}/extra_columns")
    assert extra_api.status_code == 200
    assert "voltage_num" in extra_api.json()["extra_columns"]

    # Shows automatically in CSV export (export_only passthrough)
    csv_resp = client.get(f"/api/data/{ds_id}/export_csv")
    assert csv_resp.status_code == 200
    csv_rows = list(csv.reader(io.StringIO(csv_resp.text)))
    header = csv_rows[0]
    assert header[:5] == ["input_id", "operator", "mode", "isotope", "voltage_num"]
    assert csv_rows[1][:5] == ["PAT_001", "Alice", "BKG", "Cs137", "6000"]
    assert csv_rows[3][:5] == ["PAT_003", "Carol", "CALIB", "Eu152", "10.5"]

    # Shows in get_preview directly
    fresh_preview = DataManager.get_preview(ds_id)
    assert "voltage_num" in fresh_preview["columns"]
    assert fresh_preview["sample_waveforms"][0]["y"] == pytest.approx([1.5, 2.5, 3.5, 4.5])

    # Rule 2: keep_source=False on an extra column ('batch_note') removes 'batch_note' while keeping ML data intact
    resp2 = client.post(
        f"/api/data/{ds_id}/split_columns",
        json={
            "source_col": "batch_note",
            "delimiter": "run",
            "targets": [{"name": "batch_empty"}, {"name": "batch_letter", "strip_suffix": ""}],
            "keep_source": False,
            "export_only": False,
        },
    )
    assert resp2.status_code == 200
    body2 = resp2.json()
    assert "batch_note" not in body2["columns"]
    assert "batch_letter" in body2["columns"]
    assert "batch_letter" not in body2["export_only_columns"]
    b_idx = body2["columns"].index("batch_letter")
    assert [r[b_idx] for r in body2["preview_rows"]] == ["A", "B", "A", "C"]

    # Rule 3: keep_source=False on protected ID column ('patient_id') MUST NOT drop patient_id or mutate sample_ids
    resp3 = client.post(
        f"/api/data/{ds_id}/split_columns",
        json={
            "source_col": "patient_id",
            "delimiter": "_",
            "targets": [{"name": "id_prefix"}, {"name": "id_num", "extract_number": True}],
            "keep_source": False,
            "export_only": True,
        },
    )
    assert resp3.status_code == 200
    body3 = resp3.json()
    assert "patient_id" in body3["columns"]
    assert "id_prefix" in body3["columns"]
    assert "id_num" in body3["columns"]
    assert DataManager.load_sample_ids(ds_id) == ["PAT_001", "PAT_002", "PAT_003", "PAT_004"]
    with np.load(str(npz_path), allow_pickle=False) as after3:
        assert np.array_equal(after3["data"], expected_data)
        assert np.array_equal(after3["sample_ids"], orig_sample_ids)


def test_delete_split_column_removes_generated_and_protects_chained_sources(client, tmp_path):
    """
    3. DELETE /api/data/{dataset_id}/split_columns/{idx} removes generated columns cleanly
       while keeping data untouched and protecting columns still used by other remaining rules.
    """
    proj_id = _create_project("DeleteSplit")
    ds_id, npz_path, expected_data = _register_rich_csv_dataset(tmp_path, proj_id)

    # Apply split rule #0: source -> [mode, isotope, voltage_raw]
    r0 = client.post(
        f"/api/data/{ds_id}/split_columns",
        json={
            "source_col": "source",
            "delimiter": "_",
            "targets": [{"name": "mode"}, {"name": "isotope"}, {"name": "voltage_raw"}],
            "keep_source": True,
            "export_only": True,
        },
    )
    assert r0.status_code == 200

    # Apply chained split rule #1 using 'voltage_raw' as source_col -> [voltage_val]
    r1 = client.post(
        f"/api/data/{ds_id}/split_columns",
        json={
            "source_col": "voltage_raw",
            "delimiter": "",
            "targets": [{"name": "voltage_val", "extract_number": True}],
            "keep_source": True,
            "export_only": True,
        },
    )
    assert r1.status_code == 200
    assert len(r1.json()["column_splits"]) == 2

    # Delete rule #0: mode & isotope are removed, but voltage_raw is protected because rule #1 still references it!
    del0 = client.delete(f"/api/data/{ds_id}/split_columns/0")
    assert del0.status_code == 200
    b0 = del0.json()
    assert len(b0["column_splits"]) == 1
    assert "mode" not in b0["columns"]
    assert "isotope" not in b0["columns"]
    assert "voltage_raw" in b0["columns"]
    assert "voltage_val" in b0["columns"]

    # Delete remaining rule #0 (the chained voltage_raw -> voltage_val rule)
    del1 = client.delete(f"/api/data/{ds_id}/split_columns/0")
    assert del1.status_code == 200
    b1 = del1.json()
    assert b1["column_splits"] == []
    assert "voltage_val" not in b1["columns"]
    assert "voltage_val" not in b1["export_only_columns"]

    # Signal matrix untouched
    with np.load(str(npz_path), allow_pickle=False) as npz:
        assert np.array_equal(npz["data"], expected_data)

    # Out-of-range split_idx returns 400
    bad_del = client.delete(f"/api/data/{ds_id}/split_columns/5")
    assert bad_del.status_code == 400


def test_patch_extra_column_role_toggles_and_rejects_locked_columns(client, tmp_path):
    """
    4. PATCH /api/data/{dataset_id}/extra_columns toggles export_only <-> ignore
       and rejects locked signal/id/label columns.
    """
    proj_id = _create_project("PatchRole")
    ds_id, npz_path, expected_data = _register_rich_csv_dataset(tmp_path, proj_id)

    # Initially: operator is export_only, source is ignore
    p0 = client.get(f"/api/data/preview/{ds_id}").json()
    assert p0["export_only_columns"] == ["operator"]

    # Toggle 'source' ignore -> export_only
    r_on = client.patch(
        f"/api/data/{ds_id}/extra_columns",
        json={"column_name": "source", "role": "export_only"},
    )
    assert r_on.status_code == 200
    b_on = r_on.json()
    assert b_on["export_only_columns"] == ["operator", "source"]
    s_map = {c["name"]: c for c in b_on["column_schema"]}
    assert s_map["source"]["inferred_role"] == "export_only"
    assert DataManager.get_export_only_columns(ds_id) == ["operator", "source"]

    # Verify CSV export now includes 'source' automatically
    csv_on = client.get(f"/api/data/{ds_id}/export_csv")
    assert csv_on.status_code == 200
    header_on = next(csv.reader(io.StringIO(csv_on.text)))
    assert "source" in header_on

    # Toggle 'operator' export_only -> ignore
    r_off = client.patch(
        f"/api/data/{ds_id}/extra_columns",
        json={"column_name": "operator", "role": "ignore"},
    )
    assert r_off.status_code == 200
    b_off = r_off.json()
    assert b_off["export_only_columns"] == ["source"]
    s_map_off = {c["name"]: c for c in b_off["column_schema"]}
    assert s_map_off["operator"]["inferred_role"] == "ignore"

    # Reject locked signal, label, and ID columns
    for locked_col in ("s0", "patient_id", "diagnosis"):
        r_bad = client.patch(
            f"/api/data/{ds_id}/extra_columns",
            json={"column_name": locked_col, "role": "export_only"},
        )
        assert r_bad.status_code == 400
        assert "locked" in r_bad.json()["detail"].lower()

    # Reject invalid role and unknown column
    r_bad_role = client.patch(
        f"/api/data/{ds_id}/extra_columns",
        json={"column_name": "source", "role": "input"},
    )
    assert r_bad_role.status_code == 400

    r_unknown = client.patch(
        f"/api/data/{ds_id}/extra_columns",
        json={"column_name": "nonexistent_col", "role": "export_only"},
    )
    assert r_unknown.status_code == 400

    # Numeric signal matrix strictly untouched
    with np.load(str(npz_path), allow_pickle=False) as npz:
        assert np.array_equal(npz["data"], expected_data)


def test_error_handling_invalid_regex_missing_source_and_404(client, tmp_path):
    """
    5. Invalid regex / missing source col / empty targets / 404 dataset handling.
    """
    proj_id = _create_project("SplitErrors")
    ds_id, _, _ = _register_rich_csv_dataset(tmp_path, proj_id)

    # Invalid regex -> 400
    r_rx = client.post(
        f"/api/data/{ds_id}/split_columns",
        json={
            "source_col": "source",
            "delimiter": "[unclosed_regex",
            "use_regex": True,
            "targets": [{"name": "part1"}],
        },
    )
    assert r_rx.status_code == 400
    assert "regex" in r_rx.json()["detail"].lower()

    # Missing source column -> 400
    r_missing = client.post(
        f"/api/data/{ds_id}/split_columns",
        json={
            "source_col": "does_not_exist",
            "delimiter": "_",
            "targets": [{"name": "part1"}],
        },
    )
    assert r_missing.status_code == 400
    assert "not found" in r_missing.json()["detail"].lower()

    # Empty targets -> 400
    r_empty = client.post(
        f"/api/data/{ds_id}/split_columns",
        json={
            "source_col": "source",
            "delimiter": "_",
            "targets": [{"name": "   "}],
        },
    )
    assert r_empty.status_code == 400

    # Non-existent dataset -> 404 across all three new endpoints
    missing_id = "dataset-does-not-exist-999"
    assert client.post(
        f"/api/data/{missing_id}/split_columns",
        json={"source_col": "source", "delimiter": "_", "targets": [{"name": "p1"}]},
    ).status_code == 404
    assert client.delete(f"/api/data/{missing_id}/split_columns/0").status_code == 404
    assert client.patch(
        f"/api/data/{missing_id}/extra_columns",
        json={"column_name": "source", "role": "export_only"},
    ).status_code == 404


def test_data_manager_inline_script_syntax_and_inspect_controls(client):
    """
    6. Validates inline <script> syntax in data_manager.html via `node --check`
       and verifies Inspect Mode schema/split UI hooks are rendered.
    """
    template_path = Path(__file__).resolve().parents[1] / "app" / "templates" / "data_manager.html"
    html_raw = template_path.read_text(encoding="utf-8")
    scripts = re.findall(r"<script[^>]*>(.*?)</script>", html_raw, re.S)
    assert len(scripts) >= 1

    for idx, script_body in enumerate(scripts):
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
            tf.write(script_body)
            js_path = Path(tf.name)
        try:
            proc = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True)
            assert proc.returncode == 0, f"Inline script #{idx} failed node --check:\n{proc.stderr}"
        finally:
            if js_path.exists():
                js_path.unlink()

    res = client.get("/data-manager")
    assert res.status_code == 200
    rendered = res.text
    assert 'id="seq-grouping-bar"' in rendered
    assert 'id="schema-mode-hint"' in rendered
    assert "/split_columns" in rendered
    assert "/extra_columns" in rendered
    assert "column-mgmt-panel" not in rendered
    assert "btn-toggle-columns-pane" not in rendered
    assert 'id="btn-auto-exclude-ids"' in rendered
    assert 'id="btn-enable-all-cols"' in rendered
    assert "autoExcludeIdsBtn.disabled = isDatasetMode" in rendered
    assert "enableAllColsBtn.disabled = isDatasetMode" in rendered


def test_post_clustering_split_columns_visible_in_analysis_pivot_inspect_and_export(client, tmp_path):
    """
    7. Cross-feature integration test:
       Register dataset -> run clustering -> split a column AFTER clustering via
       POST /api/data/{dataset_id}/split_columns -> verify newly split columns are
       immediately visible & groupable in:
         - AnalysisService.get_clustering_analysis_table
         - AnalysisService.compute_pivot_table & POST /api/analysis/clustering/{id}/pivot
         - Data Manager Inspect (GET /api/data/preview/{dataset_id})
         - CSV Export (GET /api/data/{dataset_id}/export_csv)
    """
    from app.services.analysis_service import AnalysisService
    from app.services.clustering_service import ClusteringService

    proj_id = _create_project("CrossFeatureSplitPivot")
    ds_id, npz_path, expected_data = _register_rich_csv_dataset(tmp_path, proj_id)

    # 1. Run clustering BEFORE splitting `source`
    cl = ClusteringService.run_clustering(
        project_id=proj_id,
        source_type="dataset",
        source_id=ds_id,
        algorithm="kmeans",
        n_clusters=2,
        random_state=42,
    )
    cl_id = cl["clustering_id"]

    table_before = AnalysisService.get_clustering_analysis_table(cl_id)
    cols_before = {c["name"] for c in table_before["columns"]}
    assert "mode" not in cols_before
    assert "isotope" not in cols_before
    assert "voltage_num" not in cols_before

    # 2. Split `source` AFTER clustering on the registered dataset
    split_resp = client.post(
        f"/api/data/{ds_id}/split_columns",
        json={
            "source_col": "source",
            "delimiter": "_",
            "targets": [
                {"name": "mode"},
                {"name": "isotope"},
                {"name": "voltage_num", "extract_number": True},
            ],
            "keep_source": True,
            "export_only": True,
        },
    )
    assert split_resp.status_code == 200
    split_body = split_resp.json()
    assert set(["mode", "isotope", "voltage_num"]).issubset(set(split_body["export_only_columns"]))

    # 3. Verify Data Manager Inspect immediately shows newly split columns with aligned values
    prev_resp = client.get(f"/api/data/preview/{ds_id}?offset=0&max_rows=10")
    assert prev_resp.status_code == 200
    prev_body = prev_resp.json()
    for col in ("mode", "isotope", "voltage_num"):
        assert col in prev_body["columns"]
        assert col in prev_body["export_only_columns"]
    prev_by_id = {
        dict(zip(prev_body["columns"], row))["patient_id"]: dict(zip(prev_body["columns"], row))
        for row in prev_body["preview_rows"]
    }
    assert prev_by_id["PAT_001"]["mode"] == "BKG"
    assert prev_by_id["PAT_001"]["isotope"] == "Cs137"
    assert float(prev_by_id["PAT_001"]["voltage_num"]) == pytest.approx(6000.0)
    assert prev_by_id["PAT_002"]["mode"] == "SIG"
    assert prev_by_id["PAT_003"]["mode"] == "CALIB"
    assert float(prev_by_id["PAT_003"]["voltage_num"]) == pytest.approx(10.5)
    assert prev_by_id["PAT_004"]["mode"] == "SIG"

    # 4. Verify CSV Export immediately includes the split columns aligned per sample_id
    exp_resp = client.get(f"/api/data/{ds_id}/export_csv")
    assert exp_resp.status_code == 200
    exp_rows = list(csv.DictReader(io.StringIO(exp_resp.text)))
    assert len(exp_rows) == 4
    exp_by_id = {r["input_id"]: r for r in exp_rows}
    assert exp_by_id["PAT_001"]["mode"] == "BKG"
    assert exp_by_id["PAT_001"]["isotope"] == "Cs137"
    assert float(exp_by_id["PAT_001"]["voltage_num"]) == pytest.approx(6000.0)
    assert exp_by_id["PAT_004"]["mode"] == "SIG"
    assert exp_by_id["PAT_004"]["isotope"] == "Na22"
    assert float(exp_by_id["PAT_004"]["voltage_num"]) == pytest.approx(7200.0)

    # 5. Verify AnalysisService.get_clustering_analysis_table immediately exposes the split columns
    table_after = AnalysisService.get_clustering_analysis_table(cl_id)
    cols_after = {c["name"] for c in table_after["columns"]}
    assert {"mode", "isotope", "voltage_num"}.issubset(cols_after)
    assert table_after["num_samples"] == 4
    rows_by_id = {r["sample_id"]: r for r in table_after["rows"]}
    assert rows_by_id["PAT_001"]["mode"] == "BKG"
    assert rows_by_id["PAT_001"]["isotope"] == "Cs137"
    assert float(rows_by_id["PAT_001"]["voltage_num"]) == pytest.approx(6000.0)
    assert rows_by_id["PAT_002"]["mode"] == "SIG"
    assert rows_by_id["PAT_002"]["isotope"] == "Co60"
    assert float(rows_by_id["PAT_002"]["voltage_num"]) == pytest.approx(5500.0)
    assert rows_by_id["PAT_003"]["mode"] == "CALIB"
    assert float(rows_by_id["PAT_003"]["voltage_num"]) == pytest.approx(10.5)
    assert rows_by_id["PAT_004"]["mode"] == "SIG"
    assert float(rows_by_id["PAT_004"]["voltage_num"]) == pytest.approx(7200.0)

    # 6. Verify AnalysisService.compute_pivot_table groups & aggregates on newly split columns
    pivot_cnt = AnalysisService.compute_pivot_table(
        cl_id,
        row_cols=["mode"],
        col_col="cluster_label",
        agg="count",
    )
    assert pivot_cnt["is_crosstab"] is True
    assert pivot_cnt["grand_total"]["value"] == 4
    row_totals_by_mode = {r["row_keys"]["mode"]: r["row_total"] for r in pivot_cnt["rows"]}
    assert row_totals_by_mode == {"BKG": 1, "CALIB": 1, "SIG": 2}

    pivot_mean = AnalysisService.compute_pivot_table(
        cl_id,
        row_cols=["mode"],
        value_col="voltage_num",
        agg="mean",
    )
    means_by_mode = {r["row_keys"]["mode"]: r["value"] for r in pivot_mean["rows"]}
    assert means_by_mode["BKG"] == pytest.approx(6000.0)
    assert means_by_mode["CALIB"] == pytest.approx(10.5)
    assert means_by_mode["SIG"] == pytest.approx(6350.0)

    # Also verify HTTP Pivot endpoint works seamlessly on the newly split column
    http_pivot = client.post(
        f"/api/analysis/clustering/{cl_id}/pivot",
        json={"row_cols": ["cluster_label"], "col_col": "mode", "agg": "count"},
    )
    assert http_pivot.status_code == 200
    http_body = http_pivot.json()
    assert http_body["col_totals"] == {"BKG": 1, "CALIB": 1, "SIG": 2}
    assert http_body["grand_total"]["value"] == 4

    # Signal matrix strictly untouched throughout
    with np.load(str(npz_path), allow_pickle=False) as npz:
        assert np.array_equal(npz["data"], expected_data)
