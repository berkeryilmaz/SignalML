import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core.database import init_database, ensure_default_project, get_db_connection
from app.services.data_manager import DataManager
from app.services.feature_extraction import FeatureExtractor
from app.services.keras_model_builder import KerasModelBuilder
from app.services.signal_processing import build_signal_channels, resolve_channel_count
from app.services.training_service import TrainingService
from app.services.workflow_engine import WorkflowEngine
from app.services import workflow_model_ops as model_ops


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


def _wait_for_job(job_id: str, timeout: float = 60.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = TrainingService.get_job(job_id)
        if job and job.status in ("completed", "failed", "stopped"):
            return job
        time.sleep(0.1)
    raise AssertionError(f"Training job {job_id} did not finish within {timeout}s")


def _make_multichannel_data(n_samples: int = 24, seq_len: int = 32, n_ch: int = 3, seed: int = 42):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, seq_len, dtype=np.float32)
    X = np.zeros((n_samples, seq_len, n_ch), dtype=np.float32)
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples - n_samples // 2), dtype=np.int32)
    for i in range(n_samples):
        cls = y[i]
        phase = rng.uniform(-0.2, 0.2)
        X[i, :, 0] = (1.5 if cls == 1 else -1.5) + np.sin(t + phase) + 0.1 * rng.standard_normal(seq_len)
        X[i, :, 1] = (2.0 if cls == 1 else 0.5) * np.cos(2.0 * t + phase) + 0.1 * rng.standard_normal(seq_len)
        X[i, :, 2] = (0.3 if cls == 0 else 1.8) + 0.2 * np.sin(3.0 * t) + 0.1 * rng.standard_normal(seq_len)
    return X, y


def _save_model_in_db(project_id: str, name: str, graph: dict, task_type: str, tmp_path: Path, loss=None):
    model, summary = KerasModelBuilder.build_model(graph)
    compiled = KerasModelBuilder.compile_model(
        model,
        optimizer="adam",
        learning_rate=0.01,
        loss=loss,
        task_type=task_type,
    )
    model_id = f"mc-test-{name.lower().replace(' ', '-')}-{int(time.time() * 1000)}"
    weights_path = tmp_path / f"{model_id}.keras"
    compiled.save(str(weights_path))
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO models (
                id, project_id, name, task_type, graph_json, summary_json,
                weights_path, trainable_params, non_trainable_params, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
            """,
            (
                model_id,
                project_id,
                name,
                task_type,
                json.dumps(graph),
                json.dumps(summary),
                str(weights_path),
                int(summary["trainable_params"]),
                int(summary["non_trainable_params"]),
            ),
        )
        conn.commit()
    return model_id, compiled, summary


def test_resolve_channel_count_and_build_signal_channels():
    assert resolve_channel_count(None, raw_channels=3) == 1
    assert resolve_channel_count(["raw"], raw_channels=3) == 1
    assert resolve_channel_count(["raw_all"], raw_channels=3) == 3
    assert resolve_channel_count(["raw_all", "raw_all:derivative_1"], raw_channels=4) == 8
    assert resolve_channel_count(["raw_all", "ch:1:derivative_2", "rolling_std"], raw_channels=3) == 5

    X, _ = _make_multichannel_data(n_samples=6, seq_len=32, n_ch=3)
    X_dirty = X.copy()
    X_dirty[0, 3, 1] = np.nan
    X_dirty[1, 5, 2] = np.inf
    X_dirty[2, 7, 0] = -np.inf

    # raw_all cleans NaN/Inf across all channels and normalizes every channel when enabled
    norm_all = build_signal_channels(X_dirty, channels=["raw_all"], normalize_channels=True)
    assert norm_all.shape == (6, 32, 3)
    assert np.isfinite(norm_all).all()
    for c in range(3):
        ch_means = np.mean(norm_all[:, :, c], axis=1)
        ch_stds = np.std(norm_all[:, :, c], axis=1)
        assert np.allclose(ch_means, 0.0, atol=1e-4)
        assert np.allclose(ch_stds, 1.0, atol=1e-3)

    # raw keeps channel 0 backward compatibility
    raw_only = build_signal_channels(X, channels=["raw"])
    assert raw_only.shape == (6, 32, 1)
    assert np.allclose(raw_only[:, :, 0], X[:, :, 0])

    # group:<name> exact + case-insensitive, ch:<idx>, channel:<idx>, channel_<idx>, per-channel derivations
    names = ["SensorA", "SensorB", "SensorC"]
    out = build_signal_channels(
        X,
        channels=[
            "group:SensorA",
            "group:sensorb:derivative_1",
            "ch:2",
            "channel:1",
            "channel_2:derivative_2",
            "rolling_std",
            "rolling_sigma",
            "envelope_rms",
            "rolling_mean",
            "fft_magnitude",
            "region_mask",
        ],
        channel_names=names,
    )
    assert out.shape == (6, 32, 11)
    assert np.allclose(out[:, :, 0], X[:, :, 0])
    assert np.allclose(out[:, :, 1], np.gradient(X[:, :, 1], axis=1), atol=1e-5)
    assert np.allclose(out[:, :, 2], X[:, :, 2])
    assert np.allclose(out[:, :, 3], X[:, :, 1])
    assert np.allclose(out[:, :, 4], np.gradient(np.gradient(X[:, :, 2], axis=1), axis=1), atol=1e-5)
    assert np.allclose(out[:, :, 5], out[:, :, 6], atol=1e-6)
    assert np.isfinite(out).all()

    # raw_all:derivative_1 expands to C derivative channels
    d1_all = build_signal_channels(X, channels=["raw_all:derivative_1"])
    assert d1_all.shape == (6, 32, 3)
    for c in range(3):
        assert np.allclose(d1_all[:, :, c], np.gradient(X[:, :, c], axis=1), atol=1e-5)

    # Error handling for unknown group and out-of-bounds index
    with pytest.raises(ValueError, match="Unknown channel group"):
        build_signal_channels(X, channels=["group:missing"], channel_names=names)
    with pytest.raises(ValueError, match="out of bounds"):
        build_signal_channels(X, channels=["ch:5"])


def test_register_3d_npy_npz_and_io_schema(tmp_path):
    proj = ensure_default_project()
    proj_id = proj["id"]
    X, y = _make_multichannel_data(n_samples=16, seq_len=32, n_ch=3)

    # 1. NPY without schema_config
    npy_path = tmp_path / "mc_raw.npy"
    np.save(str(npy_path), X)
    rec_npy = DataManager.register_dataset(project_id=proj_id, name="MC NPY Raw", source_path=npy_path)
    assert rec_npy["row_count"] == 16
    assert rec_npy["col_count"] == 32
    rec_npy_full = DataManager.get_dataset(rec_npy["id"])
    with np.load(rec_npy_full["file_path"], allow_pickle=False) as npz:
        assert "X_seq" in npz and npz["X_seq"].shape == (16, 32, 3)
        assert "data" in npz and npz["data"].shape == (16, 32)
        assert np.allclose(npz["data"], X[:, :, 0])
    meta_npy = rec_npy["metadata"]
    assert meta_npy["seq_length"] == 32
    assert meta_npy["seq_channels"] == 3
    assert meta_npy["sequence_group_names"] == ["ch_0", "ch_1", "ch_2"]

    # 2. NPZ with both data (2D) and X_seq (3D) + labels -> load_raw_data prefers X_seq
    npz_path = tmp_path / "mc_labeled.npz"
    np.savez_compressed(str(npz_path), data=X[:, :, 0], X_seq=X, labels=y)
    loaded, loaded_y, _ = DataManager.load_raw_data(npz_path)
    assert loaded.shape == (16, 32, 3)
    assert loaded_y is not None and len(loaded_y) == 16

    # 3. NPZ WITH schema_config must NOT expand 3D into 4D
    schema_cfg = {"sequence_normalization": "none"}
    rec_npz_sc = DataManager.register_dataset(
        project_id=proj_id,
        name="MC NPZ Schema",
        source_path=npz_path,
        schema_config=schema_cfg,
    )
    assert rec_npz_sc["row_count"] == 16
    assert rec_npz_sc["col_count"] == 32
    rec_npz_full = DataManager.get_dataset(rec_npz_sc["id"])
    with np.load(rec_npz_full["file_path"], allow_pickle=False) as npz:
        assert npz["X_seq"].shape == (16, 32, 3)
        assert npz["data"].shape == (16, 32)

    # 4. io_schema for multi-channel dataset
    schema = DataManager.get_dataset_io_schema(rec_npz_sc["id"])
    assert schema["raw_channels"] == 3
    assert schema["seq_len"] == 32
    assert schema["channel_names"] == ["ch_0", "ch_1", "ch_2"]
    assert schema["recommended_channels"] == ["raw_all"]
    ch_entries = schema["available_signal_channels"]
    assert ch_entries[0]["id"] == "raw_all"
    assert ch_entries[0]["kind"] == "dataset_all"
    assert ch_entries[0]["channel_count"] == 3
    ds_entries = [c for c in ch_entries if c.get("kind") == "dataset"]
    derived_entries = [c for c in ch_entries if c.get("kind") == "derived"]
    assert [c["id"] for c in ds_entries] == ["ch:0", "ch:1", "ch:2"]
    assert len(derived_entries) == 7

    # 5. Backward compatibility: 1-channel dataset keeps exact 7 entries
    npy_1d = tmp_path / "sc_raw.npy"
    np.save(str(npy_1d), X[:, :, 0])
    rec_1ch = DataManager.register_dataset(project_id=proj_id, name="SC NPY", source_path=npy_1d)
    schema_1ch = DataManager.get_dataset_io_schema(rec_1ch["id"])
    assert schema_1ch["raw_channels"] == 1
    assert schema_1ch["recommended_channels"] == ["raw"]
    assert len(schema_1ch["available_signal_channels"]) == 7


def test_multichannel_end_to_end_training_predict_eval_extract_and_export(tmp_path):
    proj = ensure_default_project()
    proj_id = proj["id"]
    X, y = _make_multichannel_data(n_samples=24, seq_len=32, n_ch=3)

    npz_path = tmp_path / "mc_e2e.npz"
    np.savez_compressed(str(npz_path), X_seq=X, labels=y)
    ds_rec = DataManager.register_dataset(project_id=proj_id, name="MC E2E Dataset", source_path=npz_path)
    ds_id = ds_rec["id"]

    # KerasModelBuilder resolves raw_all from DataManager even when shape says (32, 1)
    raw_all_graph = {
        "nodes": [
            {"id": "1", "type": "keras/input", "properties": {"shape": "32, 1", "channels": "raw_all", "dataset_id": ds_id}},
            {"id": "2", "type": "keras/conv1d", "properties": {"filters": 8, "kernel_size": 3, "activation": "relu", "padding": "same"}},
            {"id": "3", "type": "keras/globalaveragepooling1d", "properties": {}},
            {"id": "4", "type": "keras/dense", "properties": {"units": 2, "activation": "softmax"}},
            {"id": "5", "type": "keras/output", "properties": {"activation": "softmax"}},
        ],
        "links": [
            [1, "1", 0, "2", 0, "Tensor"],
            [2, "2", 0, "3", 0, "Tensor"],
            [3, "3", 0, "4", 0, "Tensor"],
            [4, "4", 0, "5", 0, "Tensor"],
        ],
    }
    cls_model_id, cls_model, cls_summary = _save_model_in_db(
        proj_id, "MC CNN Classifier", raw_all_graph, "classification", tmp_path, loss="sparse_categorical_crossentropy"
    )
    assert cls_model.input_shape == (None, 32, 3)

    # prepare_model_inputs auto-promotes channels=['raw'] -> ['raw_all'] when expected_ch == base_channels
    cls_model._input_configs = [{"channels": ["raw"], "normalize_channels": True}]
    X_prep, y_prep, _ = TrainingService.prepare_model_inputs(cls_model, ds_id, model_record={"task_type": "classification"})
    assert X_prep.shape == (24, 32, 3)
    assert np.allclose(np.mean(X_prep[:, :, 2], axis=1), 0.0, atol=1e-4)
    assert y_prep.shape == (24,)

    # Mismatch error when produced > 1 and != expected_ch
    bad_graph = {
        "nodes": [
            {"id": "1", "type": "keras/input", "properties": {"shape": "32, 2", "channels": "raw_all"}},
            {"id": "2", "type": "keras/globalaveragepooling1d", "properties": {}},
            {"id": "3", "type": "keras/dense", "properties": {"units": 2, "activation": "softmax"}},
        ],
        "links": [[1, "1", 0, "2", 0, "Tensor"], [2, "2", 0, "3", 0, "Tensor"]],
    }
    bad_model, _ = KerasModelBuilder.build_model(bad_graph)
    with pytest.raises(ValueError, match="produced 3 channel"):
        TrainingService.prepare_model_inputs(bad_model, ds_id)

    # Reset input config back to raw_all and train CNN classifier
    cls_model._input_configs = cls_summary["input_configs"]
    job_cls = TrainingService.start_training(
        project_id=proj_id,
        model_id=cls_model_id,
        dataset_id=ds_id,
        config={"epochs": 2, "batch_size": 8, "val_split": 0.25, "shuffle": True, "seed": 42},
    )
    job_cls = _wait_for_job(job_cls.job_id)
    assert job_cls.status == "completed", job_cls.error_message
    assert job_cls.evaluation is not None

    # Batch predictions & evaluation via API (and explicit check of _load_model_and_dataset_inputs 3D fallback)
    client = TestClient(app)
    pred_resp = client.get(f"/api/training/predict_batch_csv/{cls_model_id}/{ds_id}")
    assert pred_resp.status_code == 200, pred_resp.text
    csv_lines = [l for l in pred_resp.text.strip().splitlines() if l.strip()]
    assert len(csv_lines) == 25  # header + 24 samples

    from app.api import models as api_models
    from unittest.mock import patch
    with patch.object(TrainingService, "prepare_model_inputs", side_effect=RuntimeError("force fallback")):
        _, X_fb, _, _, _, _ = api_models._load_model_and_dataset_inputs(cls_model_id, ds_id)
        assert X_fb.shape == (24, 32, 3)
        assert np.allclose(X_fb, X)

    # Feature extraction overrides stale dataset_id on 'keras/input'
    gap_layer = next(l["layer_name"] if "layer_name" in l else l.get("name", "") for l in cls_summary["layers"] if "global" in l["layer_type"].lower())
    feat_res = FeatureExtractor.extract_features(
        project_id=proj_id,
        model_id=cls_model_id,
        dataset_id=ds_id,
        layer_name=gap_layer,
        batch_size=8,
    )
    assert feat_res["feature_dim"] == 8
    assert feat_res["sample_count"] == 24

    # Multi-channel Autoencoder training + target_channels='input_signal' check
    ae_graph = {
        "nodes": [
            {"id": "1", "type": "keras/input", "properties": {"shape": "32, 3", "channels": "raw_all"}},
            {"id": "2", "type": "keras/conv1d", "properties": {"filters": 8, "kernel_size": 3, "activation": "relu", "padding": "same"}},
            {"id": "3", "type": "keras/conv1d", "properties": {"filters": 3, "kernel_size": 3, "activation": "linear", "padding": "same"}},
            {"id": "4", "type": "keras/output", "properties": {"activation": "linear", "target_source": "reconstruction"}},
        ],
        "links": [
            [1, "1", 0, "2", 0, "Tensor"],
            [2, "2", 0, "3", 0, "Tensor"],
            [3, "3", 0, "4", 0, "Tensor"],
        ],
    }
    ae_model_id, ae_model, ae_summary = _save_model_in_db(
        proj_id, "MC Conv AE", ae_graph, "reconstruction", tmp_path, loss="mse"
    )
    # Verify target_source == 'input_signal' with target_channels
    ae_model._output_configs = [{"target_source": "input_signal", "target_channels": "raw_all"}]
    _, y_ae_sig, _ = TrainingService.prepare_model_inputs(ae_model, ds_id, model_record={"task_type": "reconstruction"})
    assert y_ae_sig.shape == (24, 32, 3)

    ae_model._output_configs = ae_summary["output_configs"]
    job_ae = TrainingService.start_training(
        project_id=proj_id,
        model_id=ae_model_id,
        dataset_id=ds_id,
        config={"epochs": 2, "batch_size": 8, "val_split": 0.25, "seed": 42},
    )
    job_ae = _wait_for_job(job_ae.job_id)
    assert job_ae.status == "completed", job_ae.error_message

    # Multi-channel IDEC training (dual output: ClusteringLayer + (32, 3) reconstruction)
    idec_graph = {
        "nodes": [
            {"id": "1", "type": "keras/input", "properties": {"shape": "32, 3", "channels": "raw_all"}},
            {"id": "2", "type": "keras/conv1d", "properties": {"filters": 8, "kernel_size": 3, "activation": "relu", "padding": "same"}},
            {"id": "3", "type": "keras/flatten", "properties": {}},
            {"id": "4", "type": "keras/dense", "properties": {"units": 8, "activation": "linear"}},
            {"id": "5", "type": "keras/clustering", "properties": {"n_clusters": 2, "alpha": 1.0}},
            {"id": "6", "type": "keras/output", "properties": {"activation": "linear"}},
            {"id": "7", "type": "keras/dense", "properties": {"units": 96, "activation": "linear"}},
            {"id": "8", "type": "keras/reshape", "properties": {"target_shape": "32, 3"}},
            {"id": "9", "type": "keras/output", "properties": {"activation": "linear"}},
        ],
        "links": [
            [1, "1", 0, "2", 0, "Tensor"],
            [2, "2", 0, "3", 0, "Tensor"],
            [3, "3", 0, "4", 0, "Tensor"],
            [4, "4", 0, "5", 0, "Tensor"],
            [5, "5", 0, "6", 0, "Tensor"],
            [6, "4", 0, "7", 0, "Tensor"],
            [7, "7", 0, "8", 0, "Tensor"],
            [8, "8", 0, "9", 0, "Tensor"],
        ],
    }
    idec_model_id, _, _ = _save_model_in_db(
        proj_id, "MC IDEC", idec_graph, "idec_clustering", tmp_path
    )
    job_idec = TrainingService.start_training(
        project_id=proj_id,
        model_id=idec_model_id,
        dataset_id=ds_id,
        config={
            "epochs": 2,
            "pretrain_epochs": 1,
            "batch_size": 8,
            "val_split": 0.25,
            "n_clusters": 2,
            "update_interval": 1,
            "seed": 42,
        },
    )
    job_idec = _wait_for_job(job_idec.job_id)
    assert job_idec.status == "completed", job_idec.error_message
    assert job_idec.evaluation["task_type"] == "idec_clustering"

    # Exported Python code syntax & embedded build_signal_channels runtime check
    exported_code = KerasModelBuilder.generate_functional_python_code(
        raw_all_graph, model_name="MC_Exported", task_type="classification"
    )
    assert "shape=(32, 3)" in exported_code
    compile(exported_code, "exported_mc.py", "exec")

    # Execute just the embedded build_signal_channels definition
    start = exported_code.index("def build_signal_channels(")
    end = exported_code.index("\ndef load_and_preprocess_dataset(")
    ns = {"np": np}
    exec(exported_code[start:end], ns)
    exp_out = ns["build_signal_channels"](
        X,
        channels=["raw_all", "ch:1:derivative_1", "group:c:rolling_std", "envelope_rms", "rolling_mean", "fft_magnitude"],
        normalize_channels=True,
        channel_names=["a", "b", "c"],
    )
    assert exp_out.shape == (24, 32, 8)
    assert np.isfinite(exp_out).all()


def test_workflow_3d_multichannel_preservation(tmp_path):
    proj = ensure_default_project()
    proj_id = proj["id"]
    X, y = _make_multichannel_data(n_samples=20, seq_len=32, n_ch=3)

    # persist_signal_dataset preserves X_seq and seq metadata
    saved = model_ops.persist_signal_dataset(
        project_id=proj_id,
        data=X,
        name="WF MC Source",
        labels=y,
        extra_metadata={"sequence_group_names": ["acc", "gyro", "mag"]},
    )
    ds_id = saved["dataset_id"]
    with np.load(saved["file_path"], allow_pickle=False) as npz:
        assert npz["X_seq"].shape == (20, 32, 3)
        assert npz["data"].shape == (20, 32)

    # build_preset_graph honors input_channels
    ae_graph = model_ops.build_preset_graph("autoencoder_1d", input_len=32, input_channels=3)
    ae_model, _ = KerasModelBuilder.build_model(ae_graph)
    assert ae_model.input_shape == (None, 32, 3)
    assert ae_model.output_shape == (None, 32, 3)

    cls_graph = model_ops.build_preset_graph("cnn1d_classifier", input_len=32, n_classes=2, input_channels=3)
    cls_model, _ = KerasModelBuilder.build_model(cls_graph)
    assert cls_model.input_shape == (None, 32, 3)

    # prepare_model_input honors input_configs + channel_names
    cls_model._input_configs = [{"channels": ["group:acc", "group:gyro", "group:mag"], "normalize_channels": False}]
    X_wf, notes = model_ops.prepare_model_input(cls_model, X, channel_names=["acc", "gyro", "mag"])
    assert X_wf.shape == (20, 32, 3)
    assert np.allclose(X_wf, X)
    assert notes

    # End-to-end Workflow DAG: DataSource -> CSVParser -> TrainModel(cnn1d_classifier) -> Predict -> FeatureExtractor
    wf_graph = {
        "nodes": [
            {"id": "1", "type": "data_source", "properties": {"dataset_id": ds_id}},
            {"id": "2", "type": "csv_parser", "properties": {}},
            {
                "id": "3",
                "type": "model_train",
                "properties": {
                    "architecture": "cnn1d_classifier",
                    "epochs": 2,
                    "batch_size": 8,
                    "validation_split": 0.2,
                },
            },
            {"id": "4", "type": "model_predict", "properties": {"batch_size": 8}},
            {"id": "5", "type": "feature_extractor", "properties": {"layer_name": "auto", "save_features": False}},
        ],
        "links": [
            [1, "1", 0, "2", 0, "Dataset"],
            [2, "2", 0, "3", 0, "Signals"],
            [3, "2", 1, "3", 1, "Labels"],
            [4, "3", 0, "4", 0, "Model"],
            [5, "2", 0, "4", 1, "Signals"],
            [6, "3", 0, "5", 0, "Model"],
            [7, "2", 0, "5", 1, "Signals"],
        ],
    }
    res = WorkflowEngine.execute_workflow(project_id=proj_id, graph_data=wf_graph)
    assert res["success"] is True, res
    by_id = {str(k): v for k, v in res["node_results"].items()}
    assert by_id["1"]["metrics"]["channels"] == 3
    assert by_id["4"]["metrics"]["input_shape"] == [20, 32, 3]


def test_nn_editor_multichannel_wizard_and_helper_via_node():
    repo_root = Path(__file__).resolve().parents[2]
    js_path = repo_root / "backend" / "app" / "static" / "js" / "nn_editor.js"
    node_script = f"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync({json.dumps(str(js_path))}, 'utf8');

function makeNode(type) {{
    return {{
        type,
        title: type,
        pos: [0, 0],
        size: [140, 60],
        properties: {{}},
        inputs: [{{ name: 'in', link: null }}],
        outputs: [{{ name: 'out', links: [] }}],
        connect(slot, target, tSlot) {{
            this._connections = this._connections || [];
            this._connections.push({{ slot, target: target.type, tSlot }});
        }}
    }};
}}

function LGraphNode() {{}}
const sandbox = {{
    window: {{}},
    document: {{ getElementById: () => null, querySelectorAll: () => [] }},
    console,
    setTimeout: () => 0,
    clearTimeout: () => {{}},
    LGraphNode,
    LiteGraph: {{
        createNode: makeNode,
        registerNodeType: () => {{}},
        clearRegisteredTypes: () => {{}},
        LGraphNode,
        LGraph: function() {{ this._nodes = []; this.clear = () => {{ this._nodes = []; }}; this.add = (n) => {{ this._nodes.push(n); }}; }},
    }},
}};
vm.runInNewContext(code, sandbox);
const NNEditor = sandbox.window.NNEditor;
if (NNEditor.computeExpandedChannelCount(['raw'], 3) !== 1) throw new Error('raw failed');
if (NNEditor.computeExpandedChannelCount(['raw_all'], 3) !== 3) throw new Error('raw_all failed');
if (NNEditor.computeExpandedChannelCount(['raw_all', 'raw_all:derivative_1'], 3) !== 6) throw new Error('raw_all+d1 failed');
if (NNEditor.computeExpandedChannelCount('raw_all,ch:1:derivative_2,rolling_std', 4) !== 6) throw new Error('csv string failed');

const editor = Object.create(NNEditor.prototype);
editor.graph = new sandbox.LiteGraph.LGraph();
editor.datasetContext = {{ raw_channels: 3, seq_len: 64 }};
editor.validateGraph = () => {{}};

const templates = [
    'conv_ae', 'dense_ae', 'cnn_classifier', 'bilstm', 'transformer_1d',
    'idec_cnn', 'idec_dense', 'hybrid_cnn_tabular', 'lstm_ae', 'unet_1d'
];
for (const tpl of templates) {{
    editor.generateArchitecture(tpl, {{ seqLen: 64, baseFilters: 16, latentDim: 8, numClasses: 3, inputChannels: 'raw_all', rawChannels: 3 }});
    const inputs = editor.graph._nodes.filter(n => n.type === 'keras/input');
    if (inputs.length === 0) throw new Error(tpl + ': no input node');
    if (inputs[0].properties.shape !== '64, 3') throw new Error(tpl + ': expected input shape 64, 3 got ' + inputs[0].properties.shape);
    if (inputs[0].properties.channels !== 'raw_all') throw new Error(tpl + ': expected channels raw_all got ' + inputs[0].properties.channels);

    if (tpl === 'conv_ae' || tpl === 'idec_cnn') {{
        const recon = editor.graph._nodes.find(n => (n.title || '').includes('Reconstructed Waveform'));
        if (!recon || recon.properties.filters !== 3) throw new Error(tpl + ': recon filters != 3');
    }}
    if (tpl === 'dense_ae' || tpl === 'idec_dense') {{
        const reconD = editor.graph._nodes.find(n => (n.title || '').includes('Reconstruct'));
        if (!reconD || reconD.properties.units !== 192) throw new Error(tpl + ': recon dense units != 192');
        const resh = editor.graph._nodes.find(n => n.type === 'keras/reshape');
        if (!resh || resh.properties.target_shape !== '64, 3') throw new Error(tpl + ': reshape != 64, 3');
    }}
    if (tpl === 'lstm_ae') {{
        const td = editor.graph._nodes.find(n => n.type === 'keras/timedistributed');
        if (!td || td.properties.units !== 3) throw new Error(tpl + ': timedistributed units != 3');
    }}
}}
console.log('ALL_WIZARD_TEMPLATES_OK');
"""
    proc = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "ALL_WIZARD_TEMPLATES_OK" in proc.stdout
