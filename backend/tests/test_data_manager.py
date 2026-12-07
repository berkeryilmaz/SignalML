import pytest
import json
import io
import zipfile
import numpy as np
import pandas as pd
from pathlib import Path

from app.core.security import extract_zip_safely, SecurityError, resolve_safe_path
from app.services.data_manager import DataManager


def test_csv_and_txt_loading(tmp_path):
    # 1. Create a dummy CSV file (row-based signals)
    csv_file = tmp_path / "test_signals.csv"
    raw_data = np.random.randn(10, 100).astype(np.float32)
    pd.DataFrame(raw_data).to_csv(csv_file, header=False, index=False)

    data, labels, cols = DataManager.load_raw_data(csv_file, delimiter=",", has_header=False)
    assert data.shape == (10, 100)
    assert labels is None
    assert len(cols) == 100
    assert np.allclose(data, raw_data, atol=1e-5)

    # 2. Create a tab-separated TXT file with header and label column
    txt_file = tmp_path / "test_signals.txt"
    df = pd.DataFrame(raw_data)
    df["label"] = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    df.to_csv(txt_file, sep="\t", header=True, index=False)

    data_txt, labels_txt, cols_txt = DataManager.load_raw_data(
        txt_file, delimiter="\t", has_header=True, label_col="label"
    )
    assert data_txt.shape == (10, 100)
    assert labels_txt is not None
    assert len(labels_txt) == 10
    assert labels_txt[1] == 1


def test_npy_npz_loading(tmp_path):
    # NPY
    npy_file = tmp_path / "test.npy"
    arr = np.ones((5, 50), dtype=np.float32) * 3.14
    np.save(npy_file, arr)

    loaded_npy, _, _ = DataManager.load_raw_data(npy_file)
    assert loaded_npy.shape == (5, 50)
    assert np.isclose(loaded_npy[0, 0], 3.14)

    # NPZ with labels
    npz_file = tmp_path / "test.npz"
    np.savez(npz_file, data=arr, labels=np.array([1, 2, 3, 4, 5]))
    loaded_npz, loaded_labels, _ = DataManager.load_raw_data(npz_file)
    assert loaded_npz.shape == (5, 50)
    assert len(loaded_labels) == 5


def test_zip_safety_and_extraction(tmp_path):
    # 1. Valid ZIP
    zip_path = tmp_path / "valid.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("signals/data1.csv", "1,2,3\n4,5,6")
        zf.writestr("signals/data2.csv", "7,8,9\n10,11,12")

    extract_dir = tmp_path / "extracted_valid"
    extracted = extract_zip_safely(zip_path, extract_dir)
    assert len(extracted) == 2
    assert (extract_dir / "signals/data1.csv").exists()

    # 2. Path Traversal ZIP (Zip Slip)
    bad_zip_path = tmp_path / "malicious.zip"
    with zipfile.ZipFile(bad_zip_path, "w") as zf:
        zf.writestr("../../etc/passwd", "root:x:0:0")

    with pytest.raises(SecurityError):
        extract_zip_safely(bad_zip_path, tmp_path / "extracted_bad")


def test_register_and_preview_dataset(tmp_path):
    csv_file = tmp_path / "register_test.csv"
    raw = np.arange(40, dtype=np.float32).reshape(4, 10)
    pd.DataFrame(raw).to_csv(csv_file, header=False, index=False)

    proj_id = "test-proj-dm"
    res = DataManager.register_dataset(
        project_id=proj_id,
        name="Registered Signals",
        source_path=csv_file,
        has_header=False
    )
    assert res["row_count"] == 4
    assert res["col_count"] == 10

    # Preview
    preview = DataManager.get_preview(res["id"], max_rows=2)
    assert len(preview["preview_rows"]) == 2
    assert preview["col_count"] == 10
    assert preview["summary_stats"]["max"] == 39.0


def test_semicolon_and_comma_decimal_loading(tmp_path):
    # Test European/Turkish CSV with semicolon delimiter and comma decimal points
    csv_file = tmp_path / "turkish_format.csv"
    content = "sig1;sig2;sig3\n1,25;2,50;3,75\n4,10;5,20;6,30\n"
    csv_file.write_text(content, encoding="utf-8")

    # Delimiter detection
    delim = DataManager.detect_delimiter(csv_file)
    assert delim == ";"

    # Loading with auto-detected/semicolon delimiter and comma decimal
    data, labels, cols = DataManager.load_raw_data(csv_file, delimiter=";", has_header=True)
    assert data.shape == (2, 3)
    assert cols == ["sig1", "sig2", "sig3"]
    assert np.isclose(data[0, 0], 1.25)
    assert np.isclose(data[0, 1], 2.50)
    assert np.isclose(data[1, 2], 6.30)


def test_transpose_single_column_signal(tmp_path):
    # Test 1D column signal transposed to row
    csv_file = tmp_path / "single_column.csv"
    values = [float(i) for i in range(100)]
    content = "\n".join(str(v) for v in values)
    csv_file.write_text(content, encoding="utf-8")

    data, labels, cols = DataManager.load_raw_data(csv_file, has_header=False, transpose=True)
    assert data.shape == (1, 100)
    assert np.isclose(data[0, 0], 0.0)
    assert np.isclose(data[0, 99], 99.0)


def test_nan_and_inf_safety_in_data_loading(tmp_path):
    csv_file = tmp_path / "nan_inf.csv"
    content = "1.0,NaN,3.0\n4.0,inf,-inf\n"
    csv_file.write_text(content, encoding="utf-8")

    data, labels, cols = DataManager.load_raw_data(csv_file, delimiter=",", has_header=False)
    assert data.shape == (2, 3)
    assert np.all(np.isfinite(data))
    assert np.isclose(data[0, 1], 0.0)  # NaN converted to 0.0
    assert np.isclose(data[1, 1], 0.0)  # inf converted to 0.0
    assert np.isclose(data[1, 2], 0.0)  # -inf converted to 0.0


def test_resolve_sequence_columns():
    cols = ["id", "age", "gender"] + [f"s{i}" for i in range(1, 101)] + ["target"]
    
    # 1. Wildcard pattern
    assert DataManager.resolve_sequence_columns(cols, "s*") == [f"s{i}" for i in range(1, 101)]
    assert DataManager.resolve_sequence_columns(["sig_0", "sig_1", "other"], "sig_*") == ["sig_0", "sig_1"]

    # 2. Range pattern s1-s100
    res_range = DataManager.resolve_sequence_columns(cols, "s1-s10")
    assert res_range == [f"s{i}" for i in range(1, 11)]

    # Range pattern sample_0-sample_511
    sample_cols = [f"sample_{i}" for i in range(20)]
    assert DataManager.resolve_sequence_columns(sample_cols, "sample_5-sample_10") == [f"sample_{i}" for i in range(5, 11)]

    # 3. Index range 0-511
    idx_cols = [f"col_{c}" for c in ("A", "B", "C", "D", "E")]
    assert DataManager.resolve_sequence_columns(idx_cols, "1-3") == ["col_B", "col_C", "col_D"]

    # 4. Regex pattern ^s\d+$
    regex_res = DataManager.resolve_sequence_columns(["s1", "s2", "s3", "status", "s999"], r"^s\d+$")
    assert regex_res == ["s1", "s2", "s3", "s999"]

    # 5. Comma-separated list
    assert DataManager.resolve_sequence_columns(cols, "s1, s5, s10") == ["s1", "s5", "s10"]

    # 6. Invalid / empty pattern
    assert DataManager.resolve_sequence_columns(cols, "") == []
    assert DataManager.resolve_sequence_columns(cols, "nonexistent*") == []


def test_preview_raw_file_schema_and_suggested_groups(tmp_path):
    csv_file = tmp_path / "multimodal_preview.csv"
    df = pd.DataFrame({
        "patient_id": [f"PID_{i:03d}" for i in range(20)],
        "age": np.random.randint(20, 80, size=20),
        "gender": ["M", "F"] * 10,
        "s1": np.random.randn(20),
        "s2": np.random.randn(20),
        "s3": np.random.randn(20),
        "s4": np.random.randn(20),
        "diagnosis": ["Healthy", "Arrhythmia"] * 10
    })
    df.to_csv(csv_file, index=False)

    preview = DataManager.preview_raw_file(csv_file, has_header=True)
    assert preview["total_rows"] == 20
    assert "suggested_sequence_groups" in preview
    assert len(preview["suggested_sequence_groups"]) >= 1

    group = preview["suggested_sequence_groups"][0]
    assert group["prefix"] == "s"
    assert group["pattern"] == "s1-s4"
    assert group["count"] == 4

    assert "column_schema" in preview
    schema_map = {item["name"]: item for item in preview["column_schema"]}
    assert schema_map["patient_id"]["inferred_role"] == "id"
    assert schema_map["patient_id"]["unique_count"] == 20
    assert len(schema_map["patient_id"]["sample_values"]) > 0

    assert schema_map["age"]["inferred_type"] == "numeric"
    assert schema_map["age"]["inferred_role"] == "input"

    assert schema_map["gender"]["inferred_type"] == "categorical"
    assert schema_map["gender"]["inferred_role"] == "input"

    assert schema_map["s1"]["inferred_type"] == "sequence"
    assert schema_map["s1"]["inferred_role"] == "input"

    assert schema_map["diagnosis"]["inferred_role"] == "output"
    assert schema_map["diagnosis"]["inferred_type"] == "categorical"


def test_register_dataset_with_schema_config_and_input_ids(tmp_path):
    csv_file = tmp_path / "sensor_data.csv"
    num_samples = 30
    df = pd.DataFrame({
        "sensor_id": [f"DEVICE_{i:04d}" for i in range(num_samples)],
        "temp": np.linspace(20.0, 35.0, num_samples, dtype=np.float32),
        "location": ["Zone_A", "Zone_B", "Zone_C"] * 10,
        "sig_1": np.sin(np.linspace(0, np.pi, num_samples)),
        "sig_2": np.cos(np.linspace(0, np.pi, num_samples)),
        "sig_3": np.sin(np.linspace(0, 2*np.pi, num_samples)),
        "anomaly": [0, 1] * 15
    })
    df.to_csv(csv_file, index=False)

    schema_config = {
        "columns": {
            "sensor_id": {"role": "id", "type": "categorical"},
            "temp": {"role": "input", "type": "numeric", "scaler": "standard"},
            "location": {"role": "input", "type": "categorical", "encoder": "onehot"},
            "sig_1": {"role": "input", "type": "sequence"},
            "sig_2": {"role": "input", "type": "sequence"},
            "sig_3": {"role": "input", "type": "sequence"},
            "anomaly": {"role": "output", "type": "categorical"}
        },
        "sequence_groups": [
            {
                "name": "vibration_signal",
                "pattern": "sig_1-sig_3",
                "normalization": "row_zscore"
            }
        ]
    }

    proj_id = "test-proj-schema"
    res = DataManager.register_dataset(
        project_id=proj_id,
        name="MultiModal Sensor Dataset",
        source_path=csv_file,
        has_header=True,
        schema_config=schema_config
    )

    dataset_id = res["id"]

    # 1. Input ID Traceability verification
    loaded_ids = DataManager.load_sample_ids(dataset_id)
    assert len(loaded_ids) == num_samples
    assert loaded_ids[0] == "DEVICE_0000"
    assert loaded_ids[5] == "DEVICE_0005"

    # 2. Multi-Modal Tensors verification
    tensors = DataManager.load_dataset_tensors(dataset_id)
    assert tensors["sample_ids"] is not None
    assert len(tensors["sample_ids"]) == num_samples

    # X_seq 3D Tensor: (batch_size, seq_len, 1)
    X_seq = tensors["X_seq"]
    assert X_seq is not None
    assert X_seq.shape == (num_samples, 3, 1)
    # Check row-wise z-score normalization on X_seq
    row0 = X_seq[0, :, 0]
    assert np.isclose(np.mean(row0), 0.0, atol=1e-4)
    assert np.isclose(np.std(row0), 1.0, atol=1e-3)

    # X_tabular 2D Tensor: temp (1 col) + location onehot (3 cols) = 4 cols
    X_tabular = tensors["X_tabular"]
    assert X_tabular is not None
    assert X_tabular.shape == (num_samples, 4)

    # y and labels: classification with 2 classes
    assert tensors["y"] is not None
    assert len(tensors["y"]) == num_samples
    assert tensors["labels"] is not None

    # Metadata & Pipeline State
    metadata = res["metadata"]
    assert metadata["has_sequence"] is True
    assert metadata["has_tabular"] is True
    assert metadata["task_type"] == "classification"
    assert metadata["recommended_activation"] == "softmax"
    assert metadata["recommended_loss"] == "sparse_categorical_crossentropy"
    assert metadata["recommended_metrics"] == ["accuracy"]

    pipeline_state = metadata["pipeline_state"]
    assert "numeric_stats" in pipeline_state
    assert "temp" in pipeline_state["numeric_stats"]
    assert "categorical_vocabs" in pipeline_state
    assert "location" in pipeline_state["categorical_vocabs"]
    assert pipeline_state["categorical_vocabs"]["location"]["vocab"] == ["Zone_A", "Zone_B", "Zone_C"]


def test_regression_output_and_crud(tmp_path):
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)

    csv_file = tmp_path / "regression_data.csv"
    num_samples = 15
    df = pd.DataFrame({
        "uid": [f"ID_{i}" for i in range(num_samples)],
        "s1": np.linspace(1.0, 10.0, num_samples),
        "s2": np.linspace(2.0, 20.0, num_samples),
        "target_amp": np.linspace(100.0, 500.0, num_samples)
    })
    df.to_csv(csv_file, index=False)

    schema_config = {
        "columns": {
            "uid": {"role": "id", "type": "categorical"},
            "s1": {"role": "input", "type": "sequence"},
            "s2": {"role": "input", "type": "sequence"},
            "target_amp": {"role": "output", "type": "numeric"}
        },
        "sequence_normalization": "global_minmax"
    }

    proj_id = "test-proj-crud"
    reg_res = client.post("/api/data/register", data={
        "project_id": proj_id,
        "name": "Regression Test",
        "file_path": str(csv_file),
        "has_header": "true",
        "schema_config": json.dumps(schema_config)
    })
    assert reg_res.status_code == 200
    ds = reg_res.json()
    ds_id = ds["id"]
    assert ds["metadata"]["task_type"] == "regression"
    assert ds["metadata"]["recommended_activation"] == "linear"
    assert ds["metadata"]["recommended_loss"] == "mse"

    # Test GET /api/data/{dataset_id}/sample_ids
    ids_res = client.get(f"/api/data/{ds_id}/sample_ids")
    assert ids_res.status_code == 200
    assert ids_res.json() == [f"ID_{i}" for i in range(num_samples)]

    # Test PUT /api/data/{dataset_id} (Rename)
    put_res = client.put(f"/api/data/{ds_id}", json={
        "name": "Renamed Regression Dataset"
    })
    assert put_res.status_code == 200
    assert put_res.json()["name"] == "Renamed Regression Dataset"

    # Test DELETE /api/data/{dataset_id}
    del_res = client.delete(f"/api/data/{ds_id}")
    assert del_res.status_code == 200
    assert del_res.json()["status"] == "deleted"

    # Confirm 404 after delete
    preview_res = client.get(f"/api/data/preview/{ds_id}")
    assert preview_res.status_code == 404


def test_multi_prefix_sequence_grouping_and_3d_tensor(tmp_path):
    """
    Verifies multi-prefix sequence grouping for multi-channel 1D-CNN (s0..s15, a_0..a_15, dvdt_0..dvdt_15).
    - DataManager.detect_sequence_groups detects the 3 families even if interleaved.
    - DataManager.register_dataset produces a 3D tensor X_seq of shape (N, 16, 3).
    - DataManager.get_dataset_io_schema reports sequence_groups and channel groups.
    """
    n_samples = 8
    seq_len = 16

    # Create columns: interleaved s0, a_0, dvdt_0, s1, a_1, dvdt_1...
    columns = []
    data_dict = {}
    for i in range(seq_len):
        s_col = f"s{i}"
        a_col = f"a_{i}"
        d_col = f"dvdt_{i}"
        columns.extend([s_col, a_col, d_col])
        data_dict[s_col] = np.sin(np.linspace(0, 1, n_samples) + i * 0.1).astype(np.float32)
        data_dict[a_col] = np.cos(np.linspace(0, 1, n_samples) + i * 0.1).astype(np.float32)
        data_dict[d_col] = np.full(n_samples, float(i * 0.5), dtype=np.float32)

    df = pd.DataFrame(data_dict, columns=columns)
    csv_file = tmp_path / "multichannel_signals.csv"
    df.to_csv(csv_file, index=False)

    # 1. Verify detect_sequence_groups
    detected_groups = DataManager.detect_sequence_groups(columns)
    assert len(detected_groups) == 3

    names = [g["name"] for g in detected_groups]
    ch_names = [g["channel_name"] for g in detected_groups]
    prefixes = [g["prefix"] for g in detected_groups]
    patterns = [g["pattern"] for g in detected_groups]

    assert names == ["channel_s", "channel_a", "channel_dvdt"]
    assert ch_names == ["s", "a", "dvdt"]
    assert prefixes == ["s", "a_", "dvdt_"]
    assert patterns == ["s0-s15", "a_0-a_15", "dvdt_0-dvdt_15"]
    for g in detected_groups:
        assert g["count"] == 16
        assert len(g["columns"]) == 16

    # 2. Register dataset with schema_config containing the detected sequence groups
    schema_config = {
        "sequence_groups": detected_groups,
        "sequence_stack_mode": "multichannel",
        "sequence_normalization": "none"
    }

    proj_id = "test-proj-multichannel"
    res = DataManager.register_dataset(
        project_id=proj_id,
        name="Multi-Channel 3D Dataset",
        source_path=csv_file,
        has_header=True,
        schema_config=schema_config
    )
    assert res["id"] is not None
    dataset_id = res["id"]

    # Verify saved .npz
    npz_data, labels, record = DataManager.load_dataset_arrays(dataset_id)
    assert npz_data.shape == (n_samples, seq_len)  # 2D data = X_seq[:, :, 0]

    dest_file = Path(record["file_path"])
    with np.load(str(dest_file), allow_pickle=False) as npz:
        assert "X_seq" in npz
        X_seq = npz["X_seq"]
        assert X_seq.ndim == 3
        assert X_seq.shape == (n_samples, seq_len, 3)

    pipeline_state = record["metadata"]["pipeline_state"]
    assert pipeline_state["seq_len"] == seq_len
    assert pipeline_state["seq_channels"] == 3
    assert pipeline_state["sequence_group_names"] == ["s", "a", "dvdt"]

    # 3. Verify get_dataset_io_schema
    io_schema = DataManager.get_dataset_io_schema(dataset_id)
    assert io_schema["seq_len"] == seq_len
    assert io_schema["raw_channels"] == 3
    assert len(io_schema["sequence_groups"]) == 3
    assert [sg["channel_name"] for sg in io_schema["sequence_groups"]] == ["s", "a", "dvdt"]

    avail_channel_ids = [ch["id"] for ch in io_schema["available_signal_channels"]]
    assert "group:s" in avail_channel_ids
    assert "group:a" in avail_channel_ids
    assert "group:dvdt" in avail_channel_ids


def test_dataset_row_counts_and_num_rows_consistency(tmp_path):
    """
    Verifies that row counts (num_rows, row_count, total_rows) are strictly
    consistent across registration, retrieval, updating, preview, and listing.
    """
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    csv_file = tmp_path / "row_counts_test.csv"
    n_rows = 12
    n_cols = 5
    arr = np.arange(n_rows * n_cols, dtype=np.float32).reshape(n_rows, n_cols)
    pd.DataFrame(arr, columns=[f"s_{i}" for i in range(n_cols)]).to_csv(csv_file, index=False)

    proj_id = "test-proj-rowcounts"

    # 1. Register dataset
    res = DataManager.register_dataset(
        project_id=proj_id,
        name="Row Counts Dataset",
        source_path=csv_file,
        has_header=True
    )
    dataset_id = res["id"]
    assert res["row_count"] == n_rows
    assert res["num_rows"] == n_rows
    assert res["total_rows"] == n_rows
    assert res["col_count"] == n_cols
    assert res["num_cols"] == n_cols

    # 2. Get dataset record
    rec = DataManager.get_dataset(dataset_id)
    assert rec["row_count"] == n_rows
    assert rec["num_rows"] == n_rows
    assert rec["total_rows"] == n_rows
    assert rec["col_count"] == n_cols
    assert rec["num_cols"] == n_cols

    # 3. Get preview
    preview = DataManager.get_preview(dataset_id, max_rows=5)
    assert preview["row_count"] == n_rows
    assert preview["num_rows"] == n_rows
    assert preview["total_rows"] == n_rows
    assert preview["col_count"] == n_cols
    assert preview["num_cols"] == n_cols
    assert len(preview["preview_rows"]) == 5

    # 4. Preview raw file
    raw_prev = DataManager.preview_raw_file(csv_file, has_header=True)
    assert raw_prev["row_count"] == n_rows
    assert raw_prev["num_rows"] == n_rows
    assert raw_prev["total_rows"] == n_rows
    assert raw_prev["col_count"] == n_cols
    assert raw_prev["num_cols"] == n_cols

    # 5. Update dataset row count
    updated = DataManager.update_dataset(dataset_id, row_count=20, col_count=n_cols)
    assert updated["row_count"] == 20
    assert updated["num_rows"] == 20
    assert updated["total_rows"] == 20

    # 6. List project datasets via API
    list_res = client.get(f"/api/data/list/{proj_id}")
    assert list_res.status_code == 200
    datasets = list_res.json()
    assert len(datasets) >= 1
    ds_entry = next(d for d in datasets if d["id"] == dataset_id)
    assert ds_entry["row_count"] == 20
    assert ds_entry["num_rows"] == 20
    assert ds_entry["total_rows"] == 20
    assert ds_entry["col_count"] == n_cols
    assert ds_entry["num_cols"] == n_cols


def test_missing_value_strategy_and_split_config(tmp_path):
    """
    Verifies that missing value strategy (e.g. drop) updates row counts properly,
    and train-test-val split configuration is stored in dataset metadata.
    """
    csv_file = tmp_path / "missing_and_split.csv"
    data = [
        [1.0, 2.0, 3.0],
        [4.0, float("nan"), 6.0],  # NaN row
        [7.0, 8.0, 9.0],
        [float("nan"), 11.0, 12.0],  # NaN row
        [13.0, 14.0, 15.0],
        [16.0, 17.0, 18.0],
    ]
    pd.DataFrame(data, columns=["ch1", "ch2", "ch3"]).to_csv(csv_file, index=False)

    proj_id = "test-proj-missing"
    res = DataManager.register_dataset(
        project_id=proj_id,
        name="Missing Dropped Dataset",
        source_path=csv_file,
        has_header=True,
        missing_strategy="drop",
        split_config="70_15_15"
    )

    # 2 rows with NaN were dropped: 6 -> 4 rows
    assert res["row_count"] == 4
    assert res["num_rows"] == 4
    assert res["total_rows"] == 4
    assert res["metadata"]["missing_strategy"] == "drop"
    assert res["metadata"]["split_config"] == {"train": 0.70, "val": 0.15, "test": 0.15}

    rec = DataManager.get_dataset(res["id"])
    assert rec["row_count"] == 4
    assert rec["num_rows"] == 4


def test_raw_signal_preservation_without_scaling(tmp_path):
    """
    Verifies that Data Manager keeps raw signal amplitudes intact when registered
    with default normalization='none' and scaler='none' (no accidental scaling).
    """
    csv_file = tmp_path / "raw_signals.csv"
    raw_amplitudes = np.array([
        [100.5, 250.0, 500.25],
        [-50.2, 0.0, 120.8]
    ], dtype=np.float32)
    pd.DataFrame(raw_amplitudes, columns=["s0", "s1", "s2"]).to_csv(csv_file, index=False)

    schema_config = {
        "sequence_groups": [
            {
                "name": "channel_s",
                "pattern": "s0-s2",
                "normalization": "none"
            }
        ],
        "columns": {
            "s0": {"role": "input", "type": "sequence", "scaler": "none"},
            "s1": {"role": "input", "type": "sequence", "scaler": "none"},
            "s2": {"role": "input", "type": "sequence", "scaler": "none"},
        },
        "sequence_normalization": "none",
        "default_numeric_scaler": "none",
        "default_categorical_encoder": "none"
    }

    proj_id = "test-proj-raw-amp"
    res = DataManager.register_dataset(
        project_id=proj_id,
        name="Raw Amplitudes",
        source_path=csv_file,
        has_header=True,
        schema_config=schema_config
    )

    data, labels, record = DataManager.load_dataset_arrays(res["id"])
    # Exact raw amplitudes should be preserved
    assert np.allclose(data, raw_amplitudes, atol=1e-5)
    assert np.isclose(data[0, 0], 100.5)
    assert np.isclose(data[0, 2], 500.25)
    assert np.isclose(data[1, 0], -50.2)


def test_headerless_csv_raw_preview_exclusion_and_schema_registration(tmp_path):
    """
    Verifies headerless CSV (has_header=False) consistency across preview_raw_file and register_dataset:
    - preview_raw_file excludes integer-indexed string columns (e.g. '0') cleanly.
    - register_dataset with schema_config resolves both '0' and 'sample_0' aliases for
      columns, exclude_cols, and sequence_groups.
    """
    csv_file = tmp_path / "headerless_multimodal.csv"
    rows = [
        [1001, 10.0, 20.0, 30.0, 0],
        [1002, 11.0, 21.0, 31.0, 1],
        [1003, 12.0, 22.0, 32.0, 0],
        [1004, 13.0, 23.0, 33.0, 1],
    ]
    pd.DataFrame(rows).to_csv(csv_file, header=False, index=False)

    # 1. Raw preview with exclusion of column "0" (integer column index as string)
    raw_prev = DataManager.preview_raw_file(
        csv_file,
        has_header=False,
        exclude_cols=["0"],
        label_col="4",
    )
    assert raw_prev["all_columns"] == ["0", "1", "2", "3", "4"]
    assert raw_prev["active_columns"] == ["1", "2", "3"]
    assert raw_prev["total_cols"] == 3
    assert len(raw_prev["preview_rows"]) == 4
    assert len(raw_prev["preview_rows"][0]) == 3
    assert raw_prev["preview_rows"][0] == [10.0, 20.0, 30.0]

    # 2. Register with schema_config using numeric string column keys ("0", "1", ..., "4")
    schema_config = {
        "columns": {
            "0": {"role": "id", "type": "categorical"},
            "1": {"role": "input", "type": "sequence"},
            "2": {"role": "input", "type": "sequence"},
            "3": {"role": "input", "type": "sequence"},
            "4": {"role": "output", "type": "categorical"},
        },
        "sequence_groups": [
            {"name": "channel_indexed", "columns": ["1", "2", "3"], "normalization": "none"}
        ],
        "sequence_normalization": "none",
    }
    res = DataManager.register_dataset(
        project_id="test-proj-headerless",
        name="Headerless Schema Dataset",
        source_path=csv_file,
        has_header=False,
        exclude_cols=["0"],
        schema_config=schema_config,
    )
    assert res["row_count"] == 4
    assert res["col_count"] == 3
    tensors = DataManager.load_dataset_tensors(res["id"])
    assert tensors["X_seq"].shape == (4, 3, 1)
    assert np.allclose(tensors["X_seq"][0, :, 0], [10.0, 20.0, 30.0])
    assert tensors["sample_ids"].tolist() == ["1001", "1002", "1003", "1004"]
    assert tensors["y"].tolist() == [0, 1, 0, 1]

    # 3. Also verify "sample_0" style aliases resolve cleanly
    schema_config_sample = {
        "columns": {
            "sample_0": {"role": "ignore", "type": "numeric"},
            "sample_1": {"role": "input", "type": "sequence"},
            "sample_2": {"role": "input", "type": "sequence"},
            "sample_3": {"role": "input", "type": "sequence"},
            "sample_4": {"role": "output", "type": "categorical"},
        },
        "sequence_groups": [
            {"name": "channel_sample", "columns": ["sample_1", "sample_2", "sample_3"], "normalization": "none"}
        ],
        "sequence_normalization": "none",
    }
    res2 = DataManager.register_dataset(
        project_id="test-proj-headerless",
        name="Headerless Sample Alias Dataset",
        source_path=csv_file,
        has_header=False,
        schema_config=schema_config_sample,
    )
    tensors2 = DataManager.load_dataset_tensors(res2["id"])
    assert tensors2["X_seq"].shape == (4, 3, 1)
    assert np.allclose(tensors2["X_seq"][1, :, 0], [11.0, 21.0, 31.0])


def test_missing_strategy_mean_and_ffill_with_schema_config(tmp_path):
    """
    Verifies missing_strategy='mean' and 'ffill' in schema_config registration path
    for both tabular and sequence blocks.
    """
    csv_file = tmp_path / "missing_mean_ffill.csv"
    df = pd.DataFrame({
        "tab": [10.0, np.nan, 30.0, 40.0],
        "s0": [1.0, np.nan, 5.0, 7.0],
        "s1": [2.0, 4.0, np.nan, 8.0],
        "s2": [np.nan, 6.0, 12.0, np.nan],
    })
    df.to_csv(csv_file, index=False)

    schema_config = {
        "columns": {
            "tab": {"role": "input", "type": "numeric", "scaler": "none"},
            "s0": {"role": "input", "type": "sequence"},
            "s1": {"role": "input", "type": "sequence"},
            "s2": {"role": "input", "type": "sequence"},
        },
        "sequence_groups": [
            {"name": "channel_s", "columns": ["s0", "s1", "s2"], "normalization": "none"}
        ],
        "sequence_normalization": "none",
        "default_numeric_scaler": "none",
    }

    # 1. Mean imputation
    res_mean = DataManager.register_dataset(
        project_id="test-proj-impute",
        name="Mean Imputed",
        source_path=csv_file,
        has_header=True,
        missing_strategy="mean",
        schema_config=schema_config,
    )
    t_mean = DataManager.load_dataset_tensors(res_mean["id"])
    # tab mean = (10+30+40)/3 = 26.6667
    assert np.isclose(t_mean["X_tabular"][1, 0], 80.0 / 3.0, atol=1e-4)
    # s0 mean = (1+5+7)/3 = 13/3, s1 mean = (2+4+8)/3 = 14/3, s2 mean = (6+12)/2 = 9.0
    assert np.isclose(t_mean["X_seq"][1, 0, 0], 13.0 / 3.0, atol=1e-4)
    assert np.isclose(t_mean["X_seq"][2, 1, 0], 14.0 / 3.0, atol=1e-4)
    assert np.isclose(t_mean["X_seq"][0, 2, 0], 9.0, atol=1e-4)
    assert np.isclose(t_mean["X_seq"][3, 2, 0], 9.0, atol=1e-4)

    # 2. Forward fill (+ backfill for leading NaNs)
    res_ffill = DataManager.register_dataset(
        project_id="test-proj-impute",
        name="FFill Imputed",
        source_path=csv_file,
        has_header=True,
        missing_strategy="ffill",
        schema_config=schema_config,
    )
    t_ffill = DataManager.load_dataset_tensors(res_ffill["id"])
    # tab: [10, NaN, 30, 40] -> [10, 10, 30, 40]
    assert np.isclose(t_ffill["X_tabular"][1, 0], 10.0)
    # s0: [1, NaN, 5, 7] -> [1, 1, 5, 7]
    assert np.isclose(t_ffill["X_seq"][1, 0, 0], 1.0)
    # s1: [2, 4, NaN, 8] -> [2, 4, 4, 8]
    assert np.isclose(t_ffill["X_seq"][2, 1, 0], 4.0)
    # s2: [NaN, 6, 12, NaN] -> bfill leading -> 6.0, ffill trailing -> 12.0
    assert np.isclose(t_ffill["X_seq"][0, 2, 0], 6.0)
    assert np.isclose(t_ffill["X_seq"][3, 2, 0], 12.0)


def test_json_and_jsonl_and_bin_preview_and_registration(tmp_path):
    """
    Verifies .json, .jsonl, and .bin raw preview and dataset registration.
    """
    # 1. JSON file
    json_file = tmp_path / "signals.json"
    records = [
        {"id": "J1", "s0": 1.0, "s1": 2.0, "s2": 3.0, "label": 0},
        {"id": "J2", "s0": 4.0, "s1": 5.0, "s2": 6.0, "label": 1},
        {"id": "J3", "s0": 7.0, "s1": 8.0, "s2": 9.0, "label": 0},
    ]
    json_file.write_text(json.dumps(records), encoding="utf-8")

    raw_prev = DataManager.preview_raw_file(json_file, has_header=False)
    assert raw_prev["total_rows"] == 3
    assert raw_prev["all_columns"] == ["id", "s0", "s1", "s2", "label"]

    schema_config = {
        "columns": {
            "id": {"role": "id", "type": "categorical"},
            "s0": {"role": "input", "type": "sequence"},
            "s1": {"role": "input", "type": "sequence"},
            "s2": {"role": "input", "type": "sequence"},
            "label": {"role": "output", "type": "categorical"},
        },
        "sequence_groups": [{"name": "channel_s", "columns": ["s0", "s1", "s2"], "normalization": "none"}],
        "sequence_normalization": "none",
    }
    res_json = DataManager.register_dataset(
        project_id="test-proj-json",
        name="JSON Signals",
        source_path=json_file,
        has_header=False,
        schema_config=schema_config,
    )
    assert res_json["row_count"] == 3
    assert res_json["col_count"] == 3
    t_json = DataManager.load_dataset_tensors(res_json["id"])
    assert t_json["sample_ids"].tolist() == ["J1", "J2", "J3"]
    assert np.allclose(t_json["X_seq"][1, :, 0], [4.0, 5.0, 6.0])

    # 2. JSONL file
    jsonl_file = tmp_path / "signals.jsonl"
    jsonl_file.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    raw_jsonl = DataManager.preview_raw_file(jsonl_file)
    assert raw_jsonl["total_rows"] == 3

    # 3. Valid float32 .bin and invalid-length .bin
    bin_file = tmp_path / "signal.bin"
    arr = np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float32)
    arr.tofile(bin_file)
    raw_bin = DataManager.preview_raw_file(bin_file)
    assert raw_bin["total_rows"] == 1
    assert raw_bin["total_cols"] == 4
    assert np.allclose(raw_bin["preview_rows"][0], [1.5, 2.5, 3.5, 4.5])

    bad_bin = tmp_path / "bad.bin"
    bad_bin.write_bytes(b"abc")  # 3 bytes, not divisible by 4
    with pytest.raises(ValueError, match="divisible by 4"):
        DataManager.preview_raw_file(bad_bin)


def test_get_preview_column_alignment_matches_preview_rows_width(tmp_path):
    """
    Verifies DataManager.get_preview() aligns columns strictly to data.shape[1]
    even when metadata stores pre-drop raw columns (with id/extra/output columns).
    """
    csv_file = tmp_path / "pre_drop_alignment.csv"
    df = pd.DataFrame({
        "patient_id": ["P1", "P2", "P3"],
        "meta_note": ["A", "B", "C"],
        "s0": [1.0, 2.0, 3.0],
        "s1": [4.0, 5.0, 6.0],
        "s2": [7.0, 8.0, 9.0],
        "target": [0, 1, 0],
    })
    df.to_csv(csv_file, index=False)

    schema_config = {
        "columns": {
            "patient_id": {"role": "id", "type": "categorical"},
            "meta_note": {"role": "ignore", "type": "categorical"},
            "s0": {"role": "input", "type": "sequence"},
            "s1": {"role": "input", "type": "sequence"},
            "s2": {"role": "input", "type": "sequence"},
            "target": {"role": "output", "type": "categorical"},
        },
        "sequence_groups": [{"name": "channel_s", "columns": ["s0", "s1", "s2"], "normalization": "none"}],
        "sequence_normalization": "none",
    }
    res = DataManager.register_dataset(
        project_id="test-proj-align",
        name="Column Alignment Test",
        source_path=csv_file,
        has_header=True,
        schema_config=schema_config,
    )

    preview = DataManager.get_preview(res["id"], max_rows=3)
    assert preview["col_count"] == 3
    assert preview["signal_columns"] == ["s0", "s1", "s2"]
    assert preview["columns"] == ["patient_id", "meta_note", "target", "s0", "s1", "s2"]
    for row in preview["preview_rows"]:
        assert len(row) == len(preview["columns"])

    # Also test fallback when metadata["columns"] has arbitrary mismatched length without sequence_groups
    DataManager.update_dataset(
        res["id"],
        metadata={"columns": ["raw_a", "raw_b", "raw_c", "raw_d", "raw_e"], "has_sequence": False, "pipeline_state": {}},
    )
    preview_fallback = DataManager.get_preview(res["id"], max_rows=3)
    assert preview_fallback["col_count"] == 3
    assert preview_fallback["signal_columns"] == ["col_0", "col_1", "col_2"]
    assert len(preview_fallback["columns"]) == len(preview_fallback["preview_rows"][0])
    assert preview_fallback["columns"][-3:] == ["col_0", "col_1", "col_2"]


def test_resolve_sequence_columns_digits_in_prefix():
    """
    Verifies range regex in resolve_sequence_columns supports digits inside the prefix (e.g. ch1_0-ch1_15).
    """
    cols = ["id"] + [f"ch1_{i}" for i in range(16)] + [f"ch2_{i}" for i in range(16)] + ["label"]
    res1 = DataManager.resolve_sequence_columns(cols, "ch1_0-ch1_15")
    assert res1 == [f"ch1_{i}" for i in range(16)]

    res2 = DataManager.resolve_sequence_columns(cols, "ch2_4-ch2_7")
    assert res2 == [f"ch2_{i}" for i in range(4, 8)]

    res_multi = DataManager.resolve_sequence_columns(cols, "ch1_0-ch1_2, ch2_0-ch2_2")
    assert res_multi == ["ch1_0", "ch1_1", "ch1_2", "ch2_0", "ch2_1", "ch2_2"]


def test_comma_decimal_does_not_corrupt_nan_values(tmp_path):
    """
    Verifies preview_raw_file preserves NaNs (does not stringify NaN to 'nan')
    while converting valid numeric comma-decimal entries like '1,25'.
    """
    csv_file = tmp_path / "comma_nan.csv"
    csv_file.write_text("cat;val\nA;1,25\n;2,50\nB;\n", encoding="utf-8")

    prev = DataManager.preview_raw_file(csv_file, delimiter=";", has_header=True)
    assert prev["preview_rows"][0] == ["A", "1.25"]
    assert prev["preview_rows"][1] == [None, "2.50"]
    assert prev["preview_rows"][2] == ["B", None]
    schema_map = {c["name"]: c for c in prev["column_schema"]}
    assert schema_map["cat"]["unique_count"] == 2
    assert "nan" not in [str(v).lower() for v in schema_map["cat"]["sample_values"]]
    assert schema_map["val"]["inferred_type"] == "numeric"


def test_upload_sanitizes_filename_and_enforces_max_size(tmp_path, monkeypatch):
    """
    Verifies /api/data/upload sanitizes path traversal filenames, allows unlimited size when MAX_UPLOAD_SIZE==0,
    and still enforces an explicit positive MAX_UPLOAD_SIZE.
    """
    from fastapi.testclient import TestClient
    from app.main import app
    import app.api.data as data_api

    client = TestClient(app)

    # 0. Default MAX_UPLOAD_SIZE is unlimited (0)
    assert data_api.MAX_UPLOAD_SIZE == 0

    # 1. Path traversal filename gets sanitized to basename (and succeeds when MAX_UPLOAD_SIZE == 0)
    res = client.post(
        "/api/data/upload",
        data={"project_id": "test-proj-upload"},
        files={"file": ("../../evil/../../signals.csv", b"1,2,3\n4,5,6\n", "text/csv")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["filename"] == "signals.csv"
    assert Path(body["temp_path"]).name == "signals.csv"

    # 2. Explicit positive MAX_UPLOAD_SIZE is still enforced
    monkeypatch.setattr(data_api, "MAX_UPLOAD_SIZE", 10)
    res_big = client.post(
        "/api/data/upload",
        data={"project_id": "test-proj-upload"},
        files={"file": ("too_big.csv", b"01234567890123456789", "text/csv")},
    )
    assert res_big.status_code == 413
    assert "exceeds maximum upload size" in res_big.json()["detail"].lower()


def test_data_manager_template_cleanup_and_controls():
    """
    Verifies Data Manager HTML decluttering and bugfix markup rendered cleanly.
    """
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    res = client.get("/data-manager")
    assert res.status_code == 200
    html = res.text

    # Removed clutter & dead elements
    assert "SignalML Workflow Guide" not in html
    assert "reg-auto-cnn-btn" not in html
    assert "Preview &amp; Filter Columns" not in html
    assert "column-mgmt-panel" not in html
    assert "btn-toggle-columns-pane" not in html
    assert "reg-split" not in html
    assert "useSequenceSuggestion" not in html
    for bad_cls in ("bg-subtle", "btn-accent", "align-items-center", "py-0", "opacity-75"):
        assert bad_cls not in html

    # Expected elements & fixes
    assert 'id="zip-extracted-list"' in html
    assert 'id="dataset-info-bar"' in html
    assert 'id="btn-autogroup-all-channels"' in html
    assert 'id="rename-dataset-modal"' in html
    assert 'id="delete-dataset-modal"' in html
    assert 'value="&#9;"' in html
    assert '<option value="categorical"' in html
    assert 'id="schema-inspector-panel" class="tile mb-4 is-hidden"' in html
    assert 'id="btn-auto-exclude-ids"' in html
    assert 'id="btn-enable-all-cols"' in html
    assert 'value="export_only"' in html
    assert 'id="btn-toggle-split-builder"' in html
    assert 'id="split-builder-panel"' in html
    assert 'id="active-splits-bar"' in html
    assert '/export_csv' in html


def test_apply_column_splits_rules_and_edge_cases():
    """
    Tests DataManager.apply_column_splits for strip_suffix, extract_number, strip_prefix,
    short/missing parts, NaN handling, keep_source=False, regex, new_columns shorthand,
    unique/existing column names, and strict row index preservation.
    """
    df = pd.DataFrame(
        {
            "id": ["R1", "R2", "R3", "R4"],
            "source": ["BKG_Cs137_6000V", "SIG_Co60", None, "CALIB_Eu152_10.5kV"],
            "s0": [1.0, 2.0, 3.0, 4.0],
        },
        index=[10, 20, 30, 40],
    )

    # 1. strip_suffix="V" with keep_source=True
    rules_suffix = [
        {
            "source_col": "source",
            "delimiter": "_",
            "targets": [
                {"name": "type", "strip_suffix": "", "strip_prefix": "", "extract_number": False},
                {"name": "isotope", "strip_suffix": "", "strip_prefix": "", "extract_number": False},
                {"name": "voltage", "strip_suffix": "V", "strip_prefix": "", "extract_number": False},
            ],
            "keep_source": True,
            "export_only": True,
        }
    ]
    out_df, created, export_only = DataManager.apply_column_splits(df, rules_suffix)
    assert created == ["type", "isotope", "voltage"]
    assert export_only == ["type", "isotope", "voltage"]
    assert list(out_df.index) == [10, 20, 30, 40]
    assert list(out_df.columns) == ["id", "source", "type", "isotope", "voltage", "s0"]
    assert out_df["type"].tolist() == ["BKG", "SIG", "", "CALIB"]
    assert out_df["isotope"].tolist() == ["Cs137", "Co60", "", "Eu152"]
    assert out_df["voltage"].tolist() == ["6000", "", "", "10.5k"]

    # 2. extract_number=True with keep_source=False and strip_prefix
    rules_num = [
        {
            "source_col": "source",
            "delimiter": "_",
            "targets": [
                {"name": "type", "strip_prefix": ""},
                {"name": "isotope", "strip_prefix": ""},
                {"name": "voltage", "extract_number": True},
            ],
            "keep_source": False,
            "export_only": True,
        }
    ]
    out_df2, created2, export_only2 = DataManager.apply_column_splits(df, rules_num)
    assert "source" not in out_df2.columns
    assert list(out_df2.columns) == ["id", "type", "isotope", "voltage", "s0"]
    assert out_df2["voltage"].tolist() == ["6000", "", "", "10.5"]

    # 3. new_columns shorthand, use_regex=True, and existing/duplicate column names
    df_dup = pd.DataFrame({"type": ["existing"], "tag": ["A-B_C"]})
    out_dup, created_dup, export_only_dup = DataManager.apply_column_splits(
        df_dup,
        [
            {
                "source_col": "tag",
                "delimiter": r"[_-]",
                "use_regex": True,
                "new_columns": ["type", "mid", "end"],
                "export_only": False,
            }
        ],
    )
    assert created_dup == ["type_1", "mid", "end"]
    assert export_only_dup == []
    assert out_dup["type"].tolist() == ["existing"]
    assert out_dup["type_1"].tolist() == ["A"]
    assert out_dup["mid"].tolist() == ["B"]
    assert out_dup["end"].tolist() == ["C"]


def test_preview_raw_file_with_column_splits_and_api(tmp_path):
    """
    Tests preview_raw_file and POST /api/data/preview_raw with column_splits,
    verifying inferred_role='export_only' and live split values in preview_rows.
    """
    from fastapi.testclient import TestClient
    from app.main import app

    csv_path = tmp_path / "split_preview.csv"
    csv_path.write_text(
        "id,source,s0,s1,label\n"
        "R1,BKG_Cs137_6000V,1.0,2.0,0\n"
        "R2,SIG_Co60_5500V,3.0,4.0,1\n",
        encoding="utf-8",
    )

    splits = [
        {
            "source_col": "source",
            "delimiter": "_",
            "targets": [
                {"name": "type"},
                {"name": "isotope"},
                {"name": "voltage", "strip_suffix": "V"},
            ],
            "keep_source": True,
            "export_only": True,
        }
    ]

    prev = DataManager.preview_raw_file(csv_path, has_header=True, column_splits=splits)
    assert prev["split_columns"] == ["type", "isotope", "voltage"]
    assert prev["export_only_columns"] == ["type", "isotope", "voltage"]
    schema_map = {c["name"]: c for c in prev["column_schema"]}
    assert schema_map["type"]["inferred_role"] == "export_only"
    assert schema_map["isotope"]["inferred_role"] == "export_only"
    assert schema_map["voltage"]["inferred_role"] == "export_only"
    assert schema_map["id"]["inferred_role"] == "id"
    assert schema_map["label"]["inferred_role"] == "output"

    # Split values must be visible in preview_rows aligned with active_columns
    active_cols = prev["active_columns"]
    assert prev["preview_rows"][0][active_cols.index("type")] == "BKG"
    assert prev["preview_rows"][0][active_cols.index("isotope")] == "Cs137"
    assert prev["preview_rows"][0][active_cols.index("voltage")] == "6000"

    # Also test via FastAPI /api/data/preview_raw
    client = TestClient(app)
    resp = client.post(
        "/api/data/preview_raw",
        json={
            "file_path": str(csv_path),
            "delimiter": ",",
            "has_header": True,
            "column_splits": splits,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["split_columns"] == ["type", "isotope", "voltage"]
    assert body["export_only_columns"] == ["type", "isotope", "voltage"]


def test_register_dataset_column_splits_missing_drop_and_export_csv(tmp_path):
    """
    Tests register_dataset (Path B) with column_splits + missing_strategy='drop':
    - export_only split columns never enter data / X_seq / X_tabular / labels
    - NaN row drops remove identical indices from data, sample_ids, and split columns
    - get_export_only_columns() returns ['type', 'isotope', 'voltage']
    - GET /api/data/{ds_id}/export_csv automatically includes split columns aligned 1-to-1
    """
    import csv as _csv
    from fastapi.testclient import TestClient
    from app.main import app

    csv_path = tmp_path / "split_reg_drop.csv"
    csv_path.write_text(
        "id,source,s0,s1,s2,label\n"
        "ROW_1,BKG_Cs137_6000V,1.0,2.0,3.0,0\n"
        "ROW_2,SIG_Co60_5500V,,5.0,6.0,1\n"
        "ROW_3,BKG_Na22_7000V,7.0,8.0,9.0,0\n"
        "ROW_4,,10.0,11.0,12.0,1\n"
        "ROW_5,SIG_Eu152_10.5kV,13.0,,15.0,1\n",
        encoding="utf-8",
    )

    column_splits = [
        {
            "source_col": "source",
            "delimiter": "_",
            "targets": [
                {"name": "type"},
                {"name": "isotope"},
                {"name": "voltage", "extract_number": True},
            ],
            "keep_source": True,
            "export_only": True,
        }
    ]
    schema_config = {
        "columns": {
            "id": {"role": "id", "type": "categorical"},
            "source": {"role": "ignore", "type": "categorical"},
            "type": {"role": "export_only", "type": "categorical"},
            "isotope": {"role": "export_only", "type": "categorical"},
            "voltage": {"role": "export_only", "type": "numeric"},
            "s0": {"role": "input", "type": "sequence"},
            "s1": {"role": "input", "type": "sequence"},
            "s2": {"role": "input", "type": "sequence"},
            "label": {"role": "output", "type": "categorical"},
        },
        "sequence_groups": [{"name": "channel_s", "columns": ["s0", "s1", "s2"], "normalization": "none"}],
        "sequence_normalization": "none",
        "column_splits": column_splits,
    }

    res = DataManager.register_dataset(
        project_id="test-proj-split-b",
        name="Split Drop Dataset",
        source_path=csv_path,
        has_header=True,
        schema_config=schema_config,
        missing_strategy="drop",
    )
    ds_id = res["id"]

    # ROW_2 and ROW_5 dropped (NaN in s0/s1); ROW_4 kept despite empty source/split cols!
    assert res["row_count"] == 3
    assert res["col_count"] == 3

    tensors = DataManager.load_dataset_tensors(ds_id)
    assert tensors["data"].shape == (3, 3)
    assert tensors["X_seq"].shape == (3, 3, 1)
    assert tensors["X_tabular"] is None
    assert tensors["sample_ids"].tolist() == ["ROW_1", "ROW_3", "ROW_4"]
    assert tensors["labels"].tolist() == [0, 0, 1]
    np.testing.assert_allclose(tensors["data"][:, 0], [1.0, 7.0, 10.0])

    assert DataManager.get_export_only_columns(ds_id) == ["type", "isotope", "voltage"]

    # Check GET /api/data/{ds_id}/export_csv includes export_only cols automatically
    client = TestClient(app)
    csv_resp = client.get(f"/api/data/{ds_id}/export_csv")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]

    rows = list(_csv.reader(io.StringIO(csv_resp.text)))
    assert rows[0] == ["input_id", "type", "isotope", "voltage", "s0", "s1", "s2", "label"]
    assert len(rows) == 4
    assert rows[1][:4] == ["ROW_1", "BKG", "Cs137", "6000"]
    assert float(rows[1][4]) == pytest.approx(1.0)
    assert rows[2][:4] == ["ROW_3", "BKG", "Na22", "7000"]
    assert float(rows[2][4]) == pytest.approx(7.0)
    assert rows[3][:4] == ["ROW_4", "", "", ""]
    assert float(rows[3][4]) == pytest.approx(10.0)

    # Extra cols deduplicates already-included export_only col and adds 'source'
    csv_resp2 = client.get(f"/api/data/{ds_id}/export_csv?extra_cols=source,type")
    assert csv_resp2.status_code == 200
    rows2 = list(_csv.reader(io.StringIO(csv_resp2.text)))
    assert rows2[0] == ["input_id", "type", "isotope", "voltage", "source", "s0", "s1", "s2", "label"]
    assert rows2[1][:5] == ["ROW_1", "BKG", "Cs137", "6000", "BKG_Cs137_6000V"]


def test_register_dataset_path_a_column_splits_and_lineage_resolve(tmp_path):
    """
    Tests Path A (no schema_config) registration via POST /api/data/register with column_splits,
    plus lineage resolution in get_export_only_columns and resolve_export_columns.
    """
    import csv as _csv
    import uuid
    from datetime import datetime, timezone
    from fastapi.testclient import TestClient
    from app.core.database import get_db_connection
    from app.main import app

    csv_path = tmp_path / "split_path_a.csv"
    csv_path.write_text(
        "id,source,s0,s1,label\n"
        "A1,BKG_Cs137_6000V,1.0,2.0,0\n"
        "A2,SIG_Co60_5500V,,4.0,1\n"
        "A3,CALIB_Na22_7000V,5.0,6.0,0\n",
        encoding="utf-8",
    )

    splits = [
        {
            "source_col": "source",
            "delimiter": "_",
            "targets": [
                {"name": "type"},
                {"name": "isotope"},
                {"name": "voltage", "strip_suffix": "V"},
            ],
            "keep_source": True,
            "export_only": True,
        }
    ]

    client = TestClient(app)
    reg_resp = client.post(
        "/api/data/register",
        data={
            "project_id": "test-proj-split-a",
            "name": "PathA Split",
            "file_path": str(csv_path),
            "delimiter": ",",
            "has_header": "true",
            "label_col": "label",
            "missing_strategy": "drop",
            "column_splits": json.dumps(splits),
        },
    )
    assert reg_resp.status_code == 200
    reg_body = reg_resp.json()
    ds_id = reg_body["id"]

    assert reg_body["row_count"] == 2
    assert reg_body["col_count"] == 2  # s0, s1 only; NOT source/type/isotope/voltage
    assert DataManager.get_export_only_columns(ds_id) == ["type", "isotope", "voltage"]

    # Create a derived child dataset pointing to ds_id via original_dataset_id
    child_id = str(uuid.uuid4())
    child_npz = tmp_path / f"{child_id}.npz"
    np.savez_compressed(str(child_npz), data=np.array([[10.0, 20.0], [50.0, 60.0]], dtype=np.float32))
    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute(
            """
            INSERT INTO datasets (id, project_id, name, file_path, file_format, row_count, col_count, has_header, label_col, created_at, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                child_id,
                "test-proj-split-a",
                "Child Derived",
                str(child_npz),
                "npz",
                2,
                2,
                1,
                "label",
                now,
                json.dumps({"original_dataset_id": ds_id}),
            ),
        )
        conn.commit()

    # Lineage walk resolves parent's export_only columns
    assert DataManager.get_export_only_columns(child_id) == ["type", "isotope", "voltage"]

    # resolve_export_columns reads from feature_npz_path first and fills missing from parent dataset
    feat_npz = tmp_path / "feat.npz"
    np.savez_compressed(
        str(feat_npz),
        extra_columns_json=np.array(json.dumps({"type": ["BKG_OVERRIDE", "CALIB_OVERRIDE"]})),
    )
    cols_out, dict_out = DataManager.resolve_export_columns(
        dataset_id=child_id,
        requested_extra_cols=["source"],
        expected_count=2,
        feature_npz_path=feat_npz,
    )
    assert cols_out == ["type", "isotope", "voltage", "source"]
    assert dict_out["type"] == ["BKG_OVERRIDE", "CALIB_OVERRIDE"]
    assert dict_out["isotope"] == ["Cs137", "Na22"]
    assert dict_out["voltage"] == ["6000", "7000"]
    assert dict_out["source"] == ["BKG_Cs137_6000V", "CALIB_Na22_7000V"]

    # Direct CSV export on Path A dataset
    csv_resp = client.get(f"/api/data/{ds_id}/export_csv")
    assert csv_resp.status_code == 200
    rows = list(_csv.reader(io.StringIO(csv_resp.text)))
    assert rows[0] == ["input_id", "type", "isotope", "voltage", "s0", "s1", "label"]
    assert rows[1][:4] == ["A1", "BKG", "Cs137", "6000"]
    assert rows[2][:4] == ["A3", "CALIB", "Na22", "7000"]






