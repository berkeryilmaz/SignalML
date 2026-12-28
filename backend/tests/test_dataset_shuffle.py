"""
Comprehensive tests for N-times Dataset Shuffling across:
  1. Pure NumPy shuffle_utils (full, within_groups, block, preserve_head/tail, avoid_identity, determinism, edge cases)
  2. DataManager.shuffle_dataset & REST API POST /api/data/{id}/shuffle (2D & 3D X_seq, sample_ids, extra_columns, source_row_indices)
  3. Chained lineage disambiguation (raw->split->shuffle, raw->shuffle->split, raw->balance->shuffle, raw->shuffle->shuffle),
     LineageService Research Flow DAG, and 1:1 raw signal alignment after clustering a shuffled dataset
  4. Visual Workflow Engine & Node Catalog `shuffle_dataset` node (2D/3D, extra_columns, composed source_row_indices)
  5. MCP `shuffle_dataset` tool invocation
  6. UI/template markers, DESIGN.md compliance checks, and JS syntax checks (`node --check`)
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import anyio
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core import config as core_config
from app.core import database as core_db
from app.main import app
from app.mcp.server import create_mcp_server
from app.services import data_manager as dm_mod
from app.services.data_manager import DataManager
from app.services.lineage_service import LineageService
from app.services.node_engine import NODE_CATALOG
from app.services.shuffle_utils import (
    VALID_SHUFFLE_MODES,
    apply_permutation_to_array,
    compute_shuffle_permutation,
)
from app.services.workflow_engine import WorkflowEngine


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    db_path = tmp_path / "test_shuffle.db"
    datasets_dir = tmp_path / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(core_config, "DATABASE_PATH", db_path, raising=False)
    monkeypatch.setattr(core_db, "DATABASE_PATH", db_path, raising=False)
    monkeypatch.setattr(core_config, "DATASETS_DIR", datasets_dir, raising=False)
    monkeypatch.setattr(dm_mod, "DATASETS_DIR", datasets_dir, raising=False)
    core_db.init_database()
    core_db.ensure_default_project()
    return tmp_path


def _insert_synthetic_dataset(
    project_id: str,
    name: str,
    arrays: dict,
    sample_ids: list[str],
    extra_cols: dict[str, list[str]] | None = None,
    export_only_cols: list[str] | None = None,
    extra_meta: dict | None = None,
) -> tuple[str, Path]:
    ds_id = str(uuid.uuid4())
    dest_dir = core_config.DATASETS_DIR / project_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    npz_path = dest_dir / f"{ds_id}.npz"

    payload = dict(arrays)
    payload["sample_ids"] = np.array(sample_ids, dtype=str)
    if extra_cols:
        payload["extra_columns_json"] = np.array(json.dumps(extra_cols))
    eo = list(export_only_cols or [])
    payload["export_only_columns_json"] = np.array(json.dumps(eo))
    np.savez_compressed(str(npz_path), **payload)

    primary = arrays.get("data")
    if primary is None:
        primary = arrays.get("X_seq")
    if primary is None:
        primary = arrays.get("X_tabular")
    n_rows = int(primary.shape[0])
    n_cols = int(primary.shape[1]) if primary.ndim >= 2 else 1

    meta = {
        "row_count": n_rows,
        "num_rows": n_rows,
        "col_count": n_cols,
        "num_cols": n_cols,
        "export_only_columns": eo,
        "original_filename": f"{name}.csv",
    }
    if extra_cols:
        meta["extra_columns"] = list(extra_cols.keys())
    if "X_seq" in arrays:
        meta["seq_shape"] = list(arrays["X_seq"].shape)
    if extra_meta:
        meta.update(extra_meta)

    with core_db.get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO datasets (
                id, project_id, name, file_path, file_format,
                row_count, col_count, has_header, label_col,
                created_at, metadata_json
            ) VALUES (?, ?, ?, ?, 'npz', ?, ?, 1, 'label', '2026-01-01T00:00:00+00:00', ?)
            """,
            (ds_id, project_id, name, str(npz_path), n_rows, n_cols, json.dumps(meta)),
        )
        conn.commit()
    return ds_id, npz_path


def _create_project(name: str = "Shuffle Test Project") -> str:
    proj_id = f"proj-{uuid.uuid4().hex[:8]}"
    with core_db.get_db_connection() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, created_at, updated_at) "
            "VALUES (?, ?, 'test', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')",
            (proj_id, name),
        )
        conn.commit()
    return proj_id


async def _call_tool(mcp_server, name: str, arguments: dict | None = None):
    res = await mcp_server.call_tool(name, arguments or {})
    if isinstance(res, tuple) and len(res) == 2:
        content_blocks, structured = res
        if isinstance(structured, dict) and "result" in structured and len(structured) == 1:
            return structured["result"]
        if structured is not None:
            return structured
        res = content_blocks
    if isinstance(res, list) and res and hasattr(res[0], "text"):
        return json.loads(res[0].text)
    return res


# ---------------------------------------------------------------------------
# 1. Pure NumPy shuffle_utils tests
# ---------------------------------------------------------------------------
def test_shuffle_utils_full_determinism_and_n_shuffles():
    assert VALID_SHUFFLE_MODES == ("full", "within_groups", "block")

    r1_a = compute_shuffle_permutation(25, n_shuffles=1, seed=42, mode="full")
    r1_b = compute_shuffle_permutation(25, n_shuffles=1, seed=42, mode="full")
    assert np.array_equal(r1_a["permutation"], r1_b["permutation"])
    assert r1_a["permutation"].dtype == np.int64
    assert r1_a["block_size"] is None
    assert r1_a["group_count"] is None
    assert set(r1_a["permutation"].tolist()) == set(range(25))

    # Verify n=5 matches 5 sequential passes on one RNG stream and differs from n=1
    r5 = compute_shuffle_permutation(25, n_shuffles=5, seed=42, mode="full")
    assert not np.array_equal(r1_a["permutation"], r5["permutation"])

    rng = np.random.default_rng(42)
    expected = np.arange(25, dtype=np.int64)
    for _ in range(5):
        expected = expected[rng.permutation(25)]
    assert np.array_equal(r5["permutation"], expected)

    # Diagnostics
    disp = np.abs(r5["permutation"] - np.arange(25, dtype=np.int64))
    assert r5["moved_count"] == int(np.sum(disp != 0))
    assert r5["fixed_points"] == 25 - r5["moved_count"]
    assert r5["displacement_mean"] == round(float(np.mean(disp)), 4)
    assert r5["is_identity"] == (r5["moved_count"] == 0)
    assert r5["n_shuffles"] == 5
    assert r5["seed"] == 42
    assert r5["mode"] == "full"
    assert r5["n_samples"] == 25


def test_shuffle_utils_within_groups_and_block_and_preserve():
    groups = ["A", "B", "A", "B", "C", "A", "B", "C", "A", "C"]
    # within_groups without shuffling group order keeps exact group position pattern
    rw = compute_shuffle_permutation(
        len(groups),
        n_shuffles=5,
        seed=7,
        mode="within_groups",
        group_keys=groups,
        shuffle_group_order=False,
    )
    perm_w = rw["permutation"]
    assert [groups[i] for i in perm_w] == groups
    assert rw["group_count"] == 3
    assert set(perm_w.tolist()) == set(range(len(groups)))

    # within_groups with shuffle_group_order groups identical keys contiguously
    rw_ord = compute_shuffle_permutation(
        len(groups),
        n_shuffles=3,
        seed=7,
        mode="within_groups",
        group_keys=groups,
        shuffle_group_order=True,
    )
    reordered_groups = [groups[i] for i in rw_ord["permutation"]]
    transitions = sum(1 for i in range(1, len(reordered_groups)) if reordered_groups[i] != reordered_groups[i - 1])
    assert transitions == 2  # 3 contiguous groups -> 2 boundaries

    # block mode without within-block shuffling keeps contiguous block slices intact
    rb = compute_shuffle_permutation(
        11, n_shuffles=4, seed=99, mode="block", block_size=4, shuffle_within_blocks=False
    )
    assert rb["block_size"] == 4
    expected_blocks = {(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10)}
    seen_blocks = set()
    pos = 0
    perm_b = rb["permutation"].tolist()
    while pos < len(perm_b):
        matched = next((blk for blk in expected_blocks if tuple(perm_b[pos : pos + len(blk)]) == blk), None)
        assert matched is not None
        seen_blocks.add(matched)
        pos += len(matched)
    assert seen_blocks == expected_blocks

    # block mode with shuffle_within_blocks permutes inside blocks too
    rb_in = compute_shuffle_permutation(
        12, n_shuffles=3, seed=11, mode="block", block_size=4, shuffle_within_blocks=True
    )
    assert set(rb_in["permutation"].tolist()) == set(range(12))
    assert not np.array_equal(rb_in["permutation"], np.arange(12))

    # preserve_head and preserve_tail
    rp = compute_shuffle_permutation(20, n_shuffles=5, seed=123, preserve_head=3, preserve_tail=4)
    assert np.array_equal(rp["permutation"][:3], np.array([0, 1, 2]))
    assert np.array_equal(rp["permutation"][-4:], np.array([16, 17, 18, 19]))
    assert set(rp["permutation"][3:-4].tolist()) == set(range(3, 16))
    assert rp["preserve_head"] == 3
    assert rp["preserve_tail"] == 4


def test_shuffle_utils_avoid_identity_and_edge_cases():
    # Find a seed that gives identity for n_samples=2, n_shuffles=1
    id_seed = next(
        s for s in range(50)
        if compute_shuffle_permutation(2, n_shuffles=1, seed=s, avoid_identity=False)["is_identity"]
    )
    res_no_id = compute_shuffle_permutation(2, n_shuffles=1, seed=id_seed, avoid_identity=True)
    assert not res_no_id["is_identity"]
    assert np.array_equal(res_no_id["permutation"], np.array([1, 0]))

    # Singleton groups cannot avoid identity -> terminates cleanly
    single = compute_shuffle_permutation(
        3, n_shuffles=1, seed=5, mode="within_groups", group_keys=["a", "b", "c"], avoid_identity=True
    )
    assert single["is_identity"] is True

    # n_samples = 0 and 1
    z = compute_shuffle_permutation(0, n_shuffles=3, seed=1)
    assert len(z["permutation"]) == 0 and z["is_identity"] is True and z["displacement_mean"] == 0.0
    one = compute_shuffle_permutation(1, n_shuffles=3, seed=1)
    assert np.array_equal(one["permutation"], np.array([0])) and one["is_identity"] is True

    # Validation errors
    with pytest.raises(ValueError):
        compute_shuffle_permutation(-1)
    with pytest.raises(ValueError):
        compute_shuffle_permutation(5, n_shuffles=0)
    with pytest.raises(ValueError):
        compute_shuffle_permutation(5, n_shuffles=10001)
    with pytest.raises(ValueError):
        compute_shuffle_permutation(5, mode="invalid_mode")
    with pytest.raises(ValueError):
        compute_shuffle_permutation(5, block_size=1)
    with pytest.raises(ValueError):
        compute_shuffle_permutation(5, preserve_head=3, preserve_tail=3)
    with pytest.raises(ValueError):
        compute_shuffle_permutation(5, mode="within_groups", group_keys=None)
    with pytest.raises(ValueError):
        compute_shuffle_permutation(5, mode="within_groups", group_keys=["a", "b"])

    # apply_permutation_to_array for 1D, 2D, 3D
    p = np.array([2, 0, 1], dtype=np.int64)
    a1 = np.array([10, 20, 30])
    a2 = np.arange(12).reshape(3, 4)
    a3 = np.arange(24).reshape(3, 4, 2)
    assert np.array_equal(apply_permutation_to_array(a1, p), np.array([30, 10, 20]))
    assert np.array_equal(apply_permutation_to_array(a2, p), a2[p])
    assert np.array_equal(apply_permutation_to_array(a3, p), a3[p])
    with pytest.raises(ValueError):
        apply_permutation_to_array(a1, np.array([0, 1]))


# ---------------------------------------------------------------------------
# 2. REST API + 2D/3D .npz + metadata alignment
# ---------------------------------------------------------------------------
def test_rest_api_shuffle_2d_and_3d_alignment(isolated_env):
    proj_id = _create_project()
    n, t, c = 18, 6, 3
    rng = np.random.default_rng(10)
    X_2d = np.arange(n * t, dtype=np.float32).reshape(n, t)
    labels = np.array([i % 3 for i in range(n)], dtype=np.int64)
    sids = [f"S{i:03d}" for i in range(n)]
    extra_cols = {
        "batch": [f"B{i // 6}" for i in range(n)],
        "tag": [f"tag_{i}" for i in range(n)],
    }

    ds_2d, _ = _insert_synthetic_dataset(
        proj_id,
        "raw_2d",
        {"data": X_2d, "labels": labels},
        sample_ids=sids,
        extra_cols=extra_cols,
        export_only_cols=["batch"],
        extra_meta={"original_dataset_id": "fake-upstream-should-strip"},
    )

    client = TestClient(app)

    # Full 5x shuffle
    resp = client.post(
        f"/api/data/{ds_2d}/shuffle",
        json={"n_shuffles": 5, "seed": 42, "mode": "full", "preserve_head": 1, "preserve_tail": 1},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    shuf_id = body["id"]
    assert body["name"] == "raw_2d_shuffled_5x"
    assert body["shuffle_info"]["n_shuffles"] == 5
    assert body["shuffle_info"]["source_dataset_id"] == ds_2d
    assert body["metadata"]["derived_from_kind"] == "shuffled"
    assert "original_dataset_id" not in body["metadata"]
    assert DataManager.resolve_dataset_chain(shuf_id) == [shuf_id]

    with np.load(body["file_path"], allow_pickle=False) as npz:
        sri = npz["source_row_indices"]
        assert sri.dtype == np.int64
        assert sri[0] == 0 and sri[-1] == n - 1
        assert np.array_equal(npz["data"], X_2d[sri])
        assert np.array_equal(npz["labels"], labels[sri])
        loaded_sids = [str(x) for x in npz["sample_ids"]]
        assert loaded_sids == [sids[int(i)] for i in sri]
        loaded_extra = json.loads(str(npz["extra_columns_json"].item()))
        assert loaded_extra["batch"] == [extra_cols["batch"][int(i)] for i in sri]
        assert loaded_extra["tag"] == [extra_cols["tag"][int(i)] for i in sri]
        assert json.loads(str(npz["export_only_columns_json"].item())) == ["batch"]

    # within_groups via extra column
    resp_grp = client.post(
        f"/api/data/{ds_2d}/shuffle",
        json={"n_shuffles": 3, "seed": 12, "mode": "within_groups", "group_by": "batch"},
    )
    assert resp_grp.status_code == 200, resp_grp.text
    grp_extra = DataManager.load_extra_columns(resp_grp.json()["id"])
    assert grp_extra["batch"] == extra_cols["batch"]

    # Missing group_by column -> 400
    assert client.post(
        f"/api/data/{ds_2d}/shuffle",
        json={"mode": "within_groups", "group_by": "nonexistent"},
    ).status_code == 400

    # Invalid request -> 422
    assert client.post(f"/api/data/{ds_2d}/shuffle", json={"n_shuffles": 0}).status_code == 422
    assert client.post(f"/api/data/{ds_2d}/shuffle", json={"mode": "bogus"}).status_code == 422
    assert client.post(f"/api/data/{ds_2d}/shuffle", json={"block_size": 1}).status_code == 422

    # Missing dataset -> 404
    assert client.post("/api/data/missing-id/shuffle", json={"n_shuffles": 1}).status_code == 404

    # 3D X_seq dataset
    X_3d = rng.normal(size=(n, t, c)).astype(np.float32)
    ds_3d, _ = _insert_synthetic_dataset(
        proj_id,
        "raw_3d",
        {"X_seq": X_3d, "labels": labels},
        sample_ids=sids,
        extra_cols=extra_cols,
    )
    resp_3d = client.post(
        f"/api/data/{ds_3d}/shuffle",
        json={"n_shuffles": 3, "seed": 21, "mode": "block", "block_size": 6, "shuffle_within_blocks": True},
    )
    assert resp_3d.status_code == 200, resp_3d.text
    with np.load(resp_3d.json()["file_path"], allow_pickle=False) as npz:
        sri3 = npz["source_row_indices"]
        assert npz["X_seq"].shape == (n, t, c)
        assert np.array_equal(npz["X_seq"], X_3d[sri3])
        assert np.array_equal(npz["labels"], labels[sri3])
        assert [str(x) for x in npz["sample_ids"]] == [sids[int(i)] for i in sri3]


# ---------------------------------------------------------------------------
# 3. Chained lineage + Research Flow + 1:1 raw alignment
# ---------------------------------------------------------------------------
def test_chained_lineage_research_flow_and_raw_alignment(isolated_env):
    proj_id = _create_project("Lineage Shuffle Project")
    n, t = 24, 8
    X = (np.arange(n * t, dtype=np.float32).reshape(n, t) / 10.0)
    labels = np.array([i % 2 for i in range(n)], dtype=np.int64)
    sids = [f"RAW_{i:03d}" for i in range(n)]
    extra = {"source_grp": [f"G{i % 3}" for i in range(n)]}

    raw_id, _ = _insert_synthetic_dataset(
        proj_id, "raw_root", {"data": X, "labels": labels}, sample_ids=sids, extra_cols=extra
    )

    # Chain 1: raw -> split -> shuffle
    spl_res = DataManager.split_dataset(raw_id, test_size=0.25, val_size=0.0, seed=42, shuffle=True)
    train_id = spl_res["splits"]["train"]["id"]
    spl_shf = DataManager.shuffle_dataset(train_id, n_shuffles=5, seed=7)
    lin1 = DataManager.resolve_full_dataset_lineage(spl_shf["id"])
    assert [e["dataset_id"] for e in lin1] == [raw_id, train_id, spl_shf["id"]]
    assert [e["kind"] for e in lin1] == ["raw_dataset", "split", "shuffled"]

    # Chain 2: raw -> shuffle -> split
    shf_first = DataManager.shuffle_dataset(raw_id, n_shuffles=3, seed=9)
    spl_after = DataManager.split_dataset(shf_first["id"], test_size=0.25, val_size=0.0, seed=5)
    spl_after_tr = spl_after["splits"]["train"]["id"]
    lin2 = DataManager.resolve_full_dataset_lineage(spl_after_tr)
    assert [e["dataset_id"] for e in lin2] == [raw_id, shf_first["id"], spl_after_tr]
    assert [e["kind"] for e in lin2] == ["raw_dataset", "shuffled", "split"]

    # Chain 3: raw -> balance -> shuffle
    bal = DataManager.balance_dataset(raw_id, balance_columns=["label"], strategy="undersample", seed=11)
    bal_shf = DataManager.shuffle_dataset(bal["id"], n_shuffles=2, seed=13)
    lin3 = DataManager.resolve_full_dataset_lineage(bal_shf["id"])
    assert [e["dataset_id"] for e in lin3] == [raw_id, bal["id"], bal_shf["id"]]
    assert [e["kind"] for e in lin3] == ["raw_dataset", "balanced", "shuffled"]

    # Chain 4: raw -> shuffle -> shuffle
    shf_chain = DataManager.shuffle_dataset(shf_first["id"], n_shuffles=4, seed=17)
    lin4 = DataManager.resolve_full_dataset_lineage(shf_chain["id"])
    assert [e["dataset_id"] for e in lin4] == [raw_id, shf_first["id"], shf_chain["id"]]
    assert [e["kind"] for e in lin4] == ["raw_dataset", "shuffled", "shuffled"]

    # Research Flow DAG check
    flow = LineageService.get_project_research_flow(proj_id)
    node_by_id = {nd["id"]: nd for nd in flow["nodes"]}
    shf_node = node_by_id[f"dataset:{spl_shf['id']}"]
    assert shf_node["node_kind"] == "shuffle"
    assert shf_node["stage"] == 2
    assert "Shuffle: 5x" in shf_node["subtitle"]
    assert any(
        e["source"] == f"dataset:{train_id}"
        and e["target"] == f"dataset:{spl_shf['id']}"
        and e["label"] == "shuffle"
        for e in flow["edges"]
    )
    ent_lin = LineageService.get_entity_lineage("dataset", spl_shf["id"])
    assert "Permuted sample order 5 time(s)" in ent_lin["methods_markdown"]

    # 1:1 raw alignment check after clustering on raw -> split -> shuffle
    clust_id = str(uuid.uuid4())
    clust_path = core_config.DATASETS_DIR.parent / f"clust_{clust_id}.npz"
    clust_dir = core_config.STORAGE_DIR / "clustering" / proj_id
    clust_dir.mkdir(parents=True, exist_ok=True)
    clust_path = clust_dir / f"{clust_id}.npz"
    n_active = spl_shf["row_count"]
    np.savez_compressed(
        str(clust_path),
        cluster_labels=np.array([i % 2 for i in range(n_active)], dtype=np.int32),
        coords=np.zeros((n_active, 2), dtype=np.float32),
    )
    with core_db.get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO clusterings (
                id, project_id, source_type, source_id, algorithm,
                params_json, metrics_json, result_path, created_at
            ) VALUES (?, ?, 'dataset', ?, 'kmeans', '{}', '{"n_clusters": 2}', ?, '2026-01-01T00:00:00+00:00')
            """,
            (clust_id, proj_id, spl_shf["id"], str(clust_path)),
        )
        conn.commit()

    aligned = LineageService.align_clustering_to_dataset(clust_id, target_dataset_id=raw_id)
    assert aligned["alignment_stats"]["matched_count"] == n_active
    assert aligned["alignment_stats"]["synthetic_count"] == 0
    for i, sid in enumerate(aligned["sample_ids"]):
        raw_idx = sids.index(sid)
        assert np.allclose(aligned["aligned_signals"][i], X[raw_idx], atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Workflow Engine & Node Catalog
# ---------------------------------------------------------------------------
def test_workflow_shuffle_dataset_node(isolated_env):
    assert "shuffle_dataset" in NODE_CATALOG
    assert NODE_CATALOG["shuffle_dataset"]["category"] == "Data & I/O"

    proj_id = _create_project("WF Shuffle Project")
    n, t, c = 15, 5, 2
    X_3d = np.arange(n * t * c, dtype=np.float32).reshape(n, t, c)
    labels = np.array([i % 3 for i in range(n)], dtype=np.int64)
    sids = [f"WF_{i:02d}" for i in range(n)]
    extra = {"grp": [f"G{i % 3}" for i in range(n)]}

    ds_id, _ = _insert_synthetic_dataset(
        proj_id, "wf_raw_3d", {"data": X_3d, "X_seq": X_3d, "labels": labels}, sample_ids=sids, extra_cols=extra
    )

    graph = {
        "nodes": [
            {"id": "1", "type": "data_source", "properties": {"dataset_id": ds_id}},
            {"id": "2", "type": "csv_parser", "properties": {"has_header": True}},
            {
                "id": "3",
                "type": "shuffle_dataset",
                "properties": {"n_shuffles": 5, "seed": 42, "mode": "within_groups", "group_by": "grp"},
            },
            {
                "id": "4",
                "type": "shuffle_dataset",
                "properties": {"n_shuffles": 2, "seed": 7, "mode": "block", "block_size": 5},
            },
        ],
        "links": [
            ["l1", "1", 0, "2", 0],
            ["l2", "2", 0, "3", 0],
            ["l3", "2", 1, "3", 1],
            ["l4", "3", 0, "4", 0],
            ["l5", "3", 1, "4", 1],
        ],
    }

    res = WorkflowEngine.execute_workflow(proj_id, graph)
    assert res["success"] is True, res
    nodes_status = res["node_results"]
    assert nodes_status["3"]["status"] == "success"
    assert nodes_status["3"]["metrics"]["n_shuffles"] == 5
    assert nodes_status["3"]["metrics"]["mode"] == "within_groups"
    assert nodes_status["3"]["metrics"]["group_count"] == 3
    assert nodes_status["3"]["metrics"]["output_shape"] == [n, t, c]
    assert nodes_status["4"]["status"] == "success"
    assert nodes_status["4"]["metrics"]["n_shuffles"] == 2
    assert nodes_status["4"]["metrics"]["mode"] == "block"
    assert nodes_status["4"]["metrics"]["block_size"] == 5
    assert nodes_status["4"]["metrics"]["output_shape"] == [n, t, c]


# ---------------------------------------------------------------------------
# 5. MCP shuffle_dataset tool
# ---------------------------------------------------------------------------
def test_mcp_shuffle_dataset_tool(isolated_env):
    proj_id = _create_project("MCP Shuffle Project")
    n, t = 12, 4
    X = np.arange(n * t, dtype=np.float32).reshape(n, t)
    labels = np.array([i % 2 for i in range(n)], dtype=np.int64)
    sids = [f"M{i:02d}" for i in range(n)]
    ds_id, _ = _insert_synthetic_dataset(
        proj_id, "mcp_src", {"data": X, "labels": labels}, sample_ids=sids
    )

    async def _run():
        mcp = create_mcp_server()
        out = await _call_tool(
            mcp,
            "shuffle_dataset",
            {
                "dataset_id": ds_id,
                "n_shuffles": 5,
                "seed": 42,
                "mode": "full",
                "avoid_identity": True,
                "name": "mcp_shuffled_custom",
            },
        )
        assert out["name"] == "mcp_shuffled_custom"
        assert out["shuffle_info"]["n_shuffles"] == 5
        assert out["shuffle_info"]["source_dataset_id"] == ds_id
        assert out["row_count"] == n
        with np.load(out["file_path"], allow_pickle=False) as npz:
            sri = npz["source_row_indices"]
            assert np.array_equal(npz["data"], X[sri])
            assert np.array_equal(npz["labels"], labels[sri])

    anyio.run(_run)


# ---------------------------------------------------------------------------
# 6. UI markers & JS syntax check
# ---------------------------------------------------------------------------
def test_ui_markers_and_js_syntax():
    root = Path(__file__).resolve().parent.parent / "app"
    dm_html = (root / "templates" / "data_manager.html").read_text(encoding="utf-8")
    wb_html = (root / "templates" / "workflow_builder.html").read_text(encoding="utf-8")
    tr_html = (root / "templates" / "training.html").read_text(encoding="utf-8")
    wf_js = (root / "static" / "js" / "workflow_editor.js").read_text(encoding="utf-8")
    rf_js = (root / "static" / "js" / "research_flow.js").read_text(encoding="utf-8")

    # Data Manager modal and actions
    assert 'id="shuffle-dataset-modal"' in dm_html
    assert 'data-ds-action="shuffle"' in dm_html
    assert 'window.openShuffleDatasetModal = openShuffleDatasetModal;' in dm_html
    assert 'data-shuffle-preset="1"' in dm_html
    assert 'data-shuffle-preset="3"' in dm_html
    assert 'data-shuffle-preset="5"' in dm_html
    assert 'data-shuffle-preset="10"' in dm_html
    assert 'closeModal("shuffle-dataset-modal");' in dm_html
    assert '"shuffle-dataset-modal"' in dm_html

    # Workflow Builder & Research Flow & Training
    assert "addWfNode('shuffle_dataset')" in wb_html
    assert '"shuffle_dataset"' in wf_js
    assert 'nodeType === "shuffle_dataset"' in wf_js
    assert 'shuffle: "#12a594"' in rf_js
    assert "Shuffle" in rf_js
    assert "shuffle_info" in tr_html

    # Zero emoji check inside newly added shuffle modal block
    modal_start = dm_html.index('id="shuffle-dataset-modal"')
    modal_end = dm_html.index('id="rename-dataset-modal"')
    modal_snippet = dm_html[modal_start:modal_end]
    assert not re.search(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", modal_snippet)

    node_bin = shutil.which("node")
    if node_bin:
        for js_path in (root / "static" / "js" / "workflow_editor.js", root / "static" / "js" / "research_flow.js"):
            proc = subprocess.run([node_bin, "--check", str(js_path)], capture_output=True, text=True)
            assert proc.returncode == 0, f"node --check failed on {js_path}: {proc.stderr}"

        for html_name, html_text in (("data_manager.html", dm_html), ("training.html", tr_html)):
            scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html_text, flags=re.S | re.I)
            assert scripts, f"No inline scripts found in {html_name}"
            for idx, body in enumerate(scripts):
                # Replace Jinja expressions if any appear inside inline script blocks
                cleaned = re.sub(r"\{\{.*?\}\}", "null", body)
                cleaned = re.sub(r"\{%.*?%\}", "", cleaned)
                with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=True) as tf:
                    tf.write(cleaned)
                    tf.flush()
                    proc = subprocess.run([node_bin, "--check", tf.name], capture_output=True, text=True)
                    assert proc.returncode == 0, f"node --check failed on {html_name} script#{idx}: {proc.stderr}"
