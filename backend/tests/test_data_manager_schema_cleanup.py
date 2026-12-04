import csv
import io
import json
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.services.data_manager import DataManager


def test_data_manager_omits_redundant_column_exclusion_panel():
    """
    Verifies Data Manager HTML removes the redundant Column Exclusion panel and
    Filter Columns toggle while preserving Schema Inspector and its bulk helpers.
    """
    client = TestClient(app)
    res = client.get("/data-manager")
    assert res.status_code == 200
    html = res.text

    # Redundant Column Exclusion panel, button, and dead JS must be removed
    for removed in (
        "column-mgmt-panel",
        "btn-toggle-columns-pane",
        "column-chips-container",
        "col-search-input",
        "btn-invert-cols",
        "toggleColumnPanel",
        "renderColumnChips",
        "invertColumnSelection",
        "showAllChipCols",
        ">Filter Columns<",
    ):
        assert removed not in html, f"Expected removed token {removed!r} to be absent"

    # Schema Inspector and exclusion counter must be preserved
    assert 'id="btn-toggle-schema-pane"' in html
    assert 'id="schema-inspector-panel"' in html
    assert 'id="schema-table"' in html
    assert 'id="schema-tbody"' in html
    assert 'id="schema-col-search"' in html
    assert 'id="reg-exclude-count"' in html

    # Quick bulk helpers must live inside Schema Inspector panel
    panel_start = html.index('id="schema-inspector-panel"')
    table_start = html.index('id="schema-table-wrap"')
    inspector_header_section = html[panel_start:table_start]
    assert 'id="btn-auto-exclude-ids"' in inspector_header_section
    assert 'id="btn-enable-all-cols"' in inspector_header_section
    assert "Auto-disable ID columns" in inspector_header_section
    assert "Enable all" in inspector_header_section

    # All 5 Schema Inspector roles must remain available
    for role_val in ('value="input"', 'value="output"', 'value="id"', 'value="export_only"', 'value="ignore"'):
        assert role_val in html


def test_data_manager_inline_script_syntax_and_dom_ids():
    """
    Verifies every inline <script> on /data-manager has valid JS syntax and
    every static document.getElementById(...) references an existing element ID.
    """
    client = TestClient(app)
    res = client.get("/data-manager")
    assert res.status_code == 200
    html = res.text

    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S)
    assert len(scripts) >= 1

    # Verify all static getElementById(...) targets exist in rendered HTML
    html_ids = set(re.findall(r"""\bid=["']([^"']+)["']""", html))
    referenced_ids = set()
    for sc in scripts:
        for m in re.finditer(r"""document\.getElementById\(\s*["']([^"']+)["']\s*\)""", sc):
            referenced_ids.add(m.group(1))

    missing_ids = sorted(referenced_ids - html_ids)
    assert missing_ids == [], f"JS references missing DOM IDs: {missing_ids}"

    # Verify JS syntax via node --check when node is available
    node_bin = shutil.which("node")
    if node_bin:
        for idx, sc in enumerate(scripts):
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=True) as tmp:
                tmp.write(sc)
                tmp.flush()
                proc = subprocess.run([node_bin, "--check", tmp.name], capture_output=True, text=True)
                assert proc.returncode == 0, f"JS syntax error in inline script #{idx}: {proc.stderr}"


def test_register_dataset_with_schema_inspector_exclusions_and_export_only(tmp_path):
    """
    Verifies /api/data/register works end-to-end when driven purely by Schema Inspector
    roles (id, ignore, export_only, input/sequence, output) and exclude_cols.
    """
    csv_path = tmp_path / "schema_inspector_exclusion.csv"
    df = pd.DataFrame(
        {
            "sample_id": ["S_01", "S_02", "S_03", "S_04"],
            "dropped_meta": ["junk_a", "junk_b", "junk_c", "junk_d"],
            "export_meta": ["EXP_1", "EXP_2", "EXP_3", "EXP_4"],
            "s0": [1.0, 4.0, 7.0, 10.0],
            "s1": [2.0, 5.0, 8.0, 11.0],
            "s2": [3.0, 6.0, 9.0, 12.0],
            "label": [0, 1, 0, 1],
        }
    )
    df.to_csv(csv_path, index=False)

    schema_config = {
        "columns": {
            "sample_id": {"role": "id", "type": "categorical", "scaler": "none", "encoder": "none"},
            "dropped_meta": {"role": "ignore", "type": "categorical", "scaler": "none", "encoder": "none"},
            "export_meta": {"role": "export_only", "type": "categorical", "scaler": "none", "encoder": "none"},
            "s0": {"role": "input", "type": "sequence", "scaler": "none", "encoder": "none"},
            "s1": {"role": "input", "type": "sequence", "scaler": "none", "encoder": "none"},
            "s2": {"role": "input", "type": "sequence", "scaler": "none", "encoder": "none"},
            "label": {"role": "output", "type": "categorical", "scaler": "none", "encoder": "none"},
        },
        "sequence_groups": [
            {
                "name": "channel_s",
                "channel_name": "s",
                "prefix": "s",
                "pattern": "s0-s2",
                "columns": ["s0", "s1", "s2"],
                "count": 3,
                "normalization": "none",
            }
        ],
        "sequence_stack_mode": "multichannel",
        "sequence_normalization": "none",
        "default_numeric_scaler": "none",
        "default_categorical_encoder": "none",
        "column_splits": [],
    }

    client = TestClient(app)
    resp = client.post(
        "/api/data/register",
        data={
            "project_id": "test-proj-schema-cleanup",
            "name": "Schema Inspector Excluded Dataset",
            "file_path": str(csv_path),
            "delimiter": ",",
            "has_header": "true",
            "transpose": "false",
            "label_col": "label",
            "exclude_cols": json.dumps(["sample_id", "dropped_meta"]),
            "missing_strategy": "zero",
            "schema_config": json.dumps(schema_config),
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    ds_id = body["id"]

    assert body["row_count"] == 4
    assert body["col_count"] == 3

    tensors = DataManager.load_dataset_tensors(ds_id)
    assert tensors["X_seq"].shape == (4, 3, 1)
    assert tensors["X_tabular"] is None
    assert tensors["sample_ids"].tolist() == ["S_01", "S_02", "S_03", "S_04"]
    assert tensors["labels"].tolist() == [0, 1, 0, 1]
    np.testing.assert_allclose(tensors["X_seq"][0, :, 0], [1.0, 2.0, 3.0])

    assert DataManager.get_export_only_columns(ds_id) == ["export_meta"]

    export_resp = client.get(f"/api/data/{ds_id}/export_csv")
    assert export_resp.status_code == 200
    rows = list(csv.reader(io.StringIO(export_resp.text)))
    assert rows[0] == ["input_id", "export_meta", "s0", "s1", "s2", "label"]
    assert rows[1][:2] == ["S_01", "EXP_1"]
    assert "dropped_meta" not in rows[0]
