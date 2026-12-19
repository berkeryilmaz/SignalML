import pytest
import io
import numpy as np
import pandas as pd

from app.services.signal_processing import (
    first_n,
    last_n,
    pad_signals,
    truncate_signals,
    to_fixed_length,
    align_starts,
    align_ends,
    peak_window,
    peak_asymmetric_window,
    normalize_minmax,
    normalize_zscore,
    normalize_l1,
    normalize_l2,
    transpose_signals,
    subtract_median,
    subtract_mode,
    subtract_gaussian_peak,
    reverse_signals,
    scale_min,
    scale_max,
    handle_missing,
    export_signals,
    run_pipeline,
    run_pipeline_with_indices
)


def test_first_n_and_last_n():
    signals = np.arange(50, dtype=np.float32).reshape(5, 10)
    
    # First 4
    f4 = first_n(signals, 4)
    assert f4.shape == (5, 4)
    assert np.array_equal(f4[0], [0, 1, 2, 3])

    # Last 3
    l3 = last_n(signals, 3)
    assert l3.shape == (5, 3)
    assert np.array_equal(l3[0], [7, 8, 9])


def test_pad_and_truncate():
    signals = np.ones((4, 10), dtype=np.float32)

    # Padding with constant
    padded = pad_signals(signals, target_length=15, mode="constant", constant_values=0.0)
    assert padded.shape == (4, 15)
    assert np.all(padded[:, 10:] == 0.0)

    # Edge padding
    signals[0, -1] = 5.0
    padded_edge = pad_signals(signals, target_length=12, mode="edge")
    assert padded_edge[0, 11] == 5.0

    # Truncation
    trunc_end = truncate_signals(signals, target_length=6, position="end")
    assert trunc_end.shape == (4, 6)

    trunc_start = truncate_signals(signals, target_length=4, position="start")
    assert trunc_start.shape == (4, 4)

    # To Fixed Length
    fixed_up = to_fixed_length(signals, target_length=20)
    assert fixed_up.shape == (4, 20)

    fixed_down = to_fixed_length(signals, target_length=5)
    assert fixed_down.shape == (4, 5)


def test_align_starts_and_ends():
    # Signal with delayed onset at index 4
    signals = np.zeros((2, 20), dtype=np.float32)
    signals[0, 4:10] = [1.0, 2.0, 3.0, 4.0, 2.0, 1.0]
    signals[1, 7:15] = [2.0, 4.0, 6.0, 8.0, 4.0, 2.0, 1.0, 0.5]

    aligned_starts = align_starts(signals, threshold_ratio=0.1)
    # The first significant non-zero point should now be at index 0
    assert aligned_starts[0, 0] >= 0.4
    assert aligned_starts[1, 0] >= 0.8

    aligned_ends = align_ends(signals, threshold_ratio=0.1)
    # The last significant point should be placed near the end
    assert aligned_ends[0, -1] != 0.0 or aligned_ends[0, -2] != 0.0


def test_peak_windowing():
    # Signal with peak at index 15
    signals = np.zeros((3, 40), dtype=np.float32)
    signals[0, 15] = 10.0
    signals[1, 25] = 15.0
    signals[2, 5] = 8.0

    # Asymmetric window: M=4 left, K=6 right -> window length is 4 + 6 + 1 = 11
    asym = peak_asymmetric_window(signals, left_m=4, right_k=6, mode="max_abs")
    assert asym.shape == (3, 11)
    # In every row, peak must be at index left_m = 4
    assert asym[0, 4] == 10.0
    assert asym[1, 4] == 15.0
    assert asym[2, 4] == 8.0

    # Symmetric window: size 21
    sym = peak_window(signals, window_size=21)
    assert sym.shape == (3, 21)


def test_normalization_and_missing_values():
    signals = np.array([
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [10.0, 20.0, 30.0, 40.0, 50.0]
    ], dtype=np.float32)

    # Min-Max
    mm = normalize_minmax(signals, feature_range=(0.0, 1.0), per_signal=True)
    assert np.isclose(mm[0, 0], 0.0)
    assert np.isclose(mm[0, -1], 1.0)
    assert np.isclose(mm[1, 0], 0.0)
    assert np.isclose(mm[1, -1], 1.0)

    # Z-Score
    zs = normalize_zscore(signals, per_signal=True)
    assert np.isclose(np.mean(zs[0]), 0.0, atol=1e-5)
    assert np.isclose(np.std(zs[0]), 1.0, atol=1e-5)

    # Median Baseline Subtraction (per signal)
    med_sig = subtract_median(signals, per_signal=True)
    assert np.allclose(med_sig[0], [-2.0, -1.0, 0.0, 1.0, 2.0])
    assert np.allclose(med_sig[1], [-20.0, -10.0, 0.0, 10.0, 20.0])
    assert np.allclose(np.median(med_sig, axis=1), [0.0, 0.0])

    # Median Baseline Subtraction via run_pipeline
    piped = run_pipeline(signals, [{"name": "subtract_median", "params": {"per_signal": True}}])
    assert np.allclose(piped, med_sig)

    # Mode Baseline Subtraction (most frequent value = 4.2, even with wide asymmetric pulse)
    pulse_sig = np.full((1, 200), 4.2, dtype=np.float32)
    pulse_sig[0, 100:180] = np.linspace(5.0, 25.0, 80, dtype=np.float32)
    mode_corrected = subtract_mode(pulse_sig, bins=100, per_signal=True)
    assert np.allclose(mode_corrected[0, :100], 0.0, atol=1e-4)

    # Histogram + Gaussian Fit Peak Baseline Subtraction (noisy baseline around -3.5 + large pulse)
    rng = np.random.default_rng(42)
    noisy_sig = rng.normal(loc=-3.5, scale=0.08, size=(1, 500)).astype(np.float32)
    noisy_sig[0, 350:480] += np.linspace(2.0, 15.0, 130, dtype=np.float32)
    gauss_corrected = subtract_gaussian_peak(noisy_sig, bins=80, fit_window_bins=5, per_signal=True)
    # The baseline region [0:350] should now be centered near 0.0 (within ~0.05)
    assert abs(float(np.mean(gauss_corrected[0, :350]))) < 0.05

    piped_mode = run_pipeline(pulse_sig, [{"name": "subtract_mode", "params": {"bins": 100, "per_signal": True}}])
    assert np.allclose(piped_mode[0, :100], 0.0, atol=1e-4)

    piped_gauss = run_pipeline(noisy_sig, [{"name": "subtract_gaussian_peak", "params": {"bins": 80, "fit_window_bins": 5, "per_signal": True}}])
    assert abs(float(np.mean(piped_gauss[0, :350]))) < 0.05

    # Reverse Filter (polarity, time, both)
    rev_src = np.array([[0.0, -2.0, 4.0]], dtype=np.float32)
    assert np.allclose(reverse_signals(rev_src, mode="polarity"), [[0.0, 2.0, -4.0]])
    assert np.allclose(reverse_signals(rev_src, mode="time"), [[4.0, -2.0, 0.0]])
    assert np.allclose(reverse_signals(rev_src, mode="both"), [[-4.0, 2.0, 0.0]])

    # Min Scaler & Max Scaler (preserving 0 baseline)
    base_zero_sig = np.array([[0.0, -4.0, 0.0, 8.0]], dtype=np.float32)
    s_min_abs = scale_min(base_zero_sig, mode="divide_abs_min", per_signal=True)
    assert np.allclose(s_min_abs, [[0.0, -1.0, 0.0, 2.0]])
    s_min_div = scale_min(base_zero_sig, mode="divide_min", per_signal=True)
    assert np.allclose(s_min_div, [[0.0, 1.0, 0.0, -2.0]])
    s_min_sub = scale_min(base_zero_sig, mode="subtract_min", per_signal=True)
    assert np.allclose(s_min_sub, [[4.0, 0.0, 4.0, 12.0]])

    s_max = scale_max(base_zero_sig, mode="divide_max", per_signal=True)
    assert np.allclose(s_max, [[0.0, -0.5, 0.0, 1.0]])
    s_max_abs = scale_max(np.array([[0.0, -10.0, 5.0]], dtype=np.float32), mode="divide_max_abs", per_signal=True)
    assert np.allclose(s_max_abs, [[0.0, -1.0, 0.5]])

    # Chained pipeline: Gaussian/Median baseline -> Reverse polarity -> Max scaler
    chained = run_pipeline(
        np.array([[5.0, 5.0, 5.0, 1.0, 5.0]], dtype=np.float32),
        [
            {"name": "subtract_median", "params": {"per_signal": True}},
            {"name": "reverse_signals", "params": {"mode": "polarity"}},
            {"name": "scale_max", "params": {"mode": "divide_max", "per_signal": True}}
        ]
    )
    assert np.allclose(chained, [[0.0, 0.0, 0.0, 1.0, 0.0]])

    # Missing values
    dirty = np.array([[1.0, np.nan, 3.0, 4.0, np.inf]], dtype=np.float32)
    clean = handle_missing(dirty, strategy="interpolate")
    assert not np.isnan(clean).any()
    assert np.isclose(clean[0, 1], 2.0)  # interpolated between 1.0 and 3.0


def test_exact_n_signals_export():
    signals = np.random.randn(8, 200).astype(np.float32)
    labels = np.array([0, 1, 0, 1, 0, 1, 0, 1])

    # Export to exact 256 samples per row in CSV
    target_N = 256
    content_bytes, mime, verif = export_signals(
        signals=signals,
        labels=labels,
        output_format="csv",
        target_length=target_N,
        separate_labels=False
    )

    assert verif["num_rows"] == 8
    assert verif["num_cols"] == target_N
    assert mime == "text/csv"

    # Read back CSV and check columns: 256 data columns + 1 label column = 257 columns
    df = pd.read_csv(io.BytesIO(content_bytes), header=None)
    assert df.shape == (8, target_N + 1)
    # Check that there is NO extraneous index column
    # The first row first value should be a float close to signals[0, 0]
    assert isinstance(df.iloc[0, 0], (float, np.floating))

    # Export to NPY
    npy_bytes, _, _ = export_signals(signals, output_format="npy", target_length=target_N)
    loaded_npy = np.load(io.BytesIO(npy_bytes))
    assert loaded_npy.shape == (8, target_N)


def test_export_signals_with_ids_and_extra_columns():
    """
    Tests export_signals service directly when include_id=True and extra_columns_dict is provided.
    """
    signals = np.array([
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0]
    ], dtype=np.float32)
    labels = np.array([0, 1, 0])
    sample_ids = ["101", "102", "103"]
    extra_cols = {"Source": ["alpha", "beta", "gamma"], "Batch": ["B1", "B2", "B1"]}

    # 1. Export with include_id and extra_columns
    csv_bytes, mime, verif = export_signals(
        signals=signals,
        labels=labels,
        output_format="csv",
        include_id=True,
        sample_ids=sample_ids,
        extra_columns_dict=extra_cols
    )
    assert mime == "text/csv"
    assert verif["include_id"] is True
    assert verif["extra_columns"] == ["Source", "Batch"]

    df = pd.read_csv(io.BytesIO(csv_bytes))
    # Expected columns: id, Source, Batch, s0, s1, s2, s3, label
    assert list(df.columns) == ["id", "Source", "Batch", "s0", "s1", "s2", "s3", "label"]
    assert [str(v) for v in df["id"].tolist()] == ["101", "102", "103"]
    assert df["Source"].tolist() == ["alpha", "beta", "gamma"]
    assert df["Batch"].tolist() == ["B1", "B2", "B1"]
    assert df["s0"].tolist() == [1.0, 5.0, 9.0]
    assert df["label"].tolist() == [0, 1, 0]

    # 2. Export with only include_id (no extra columns)
    csv_id_only, _, _ = export_signals(
        signals=signals,
        labels=labels,
        output_format="csv",
        include_id=True,
        sample_ids=sample_ids
    )
    df_id_only = pd.read_csv(io.BytesIO(csv_id_only))
    assert list(df_id_only.columns) == ["id", "s0", "s1", "s2", "s3", "label"]
    assert [str(v) for v in df_id_only["id"].tolist()] == ["101", "102", "103"]


def test_signal_processing_pipeline_and_api_export_with_non_zero_ids(tmp_path):
    """
    Verifies that:
    1. A dataset with real non-zero IDs (e.g. 1, 2, 3, 4, 5) and extra column 'Source'
       retains its real sample IDs (dtype=str, not object) and extra columns after apply_and_save_pipeline.
    2. POST /api/signals/export with include_id=True and extra_columns=['Source'] exports CSV
       starting at '1' (not '0'), with header: id, Source, s0, s1, ...
    3. POST /api/signals/export without include_id exports pure signal columns with no header.
    """
    import csv
    import json
    from fastapi.testclient import TestClient
    from app.main import app
    from app.core.database import ensure_default_project, get_db_connection
    from app.services.data_manager import DataManager
    from app.schemas.signal import SignalProcessRequest, PipelineStep
    from app.api.signals import apply_and_save_pipeline

    client = TestClient(app)
    proj = ensure_default_project()
    proj_id = proj["id"]

    # 1. Create dataset CSV with non-zero IDs starting at 1, extra column Source, and signals
    csv_file = tmp_path / "signals_with_meta.csv"
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "Source", "sig_0", "sig_1", "sig_2", "sig_3"])
        writer.writerow(["1", "SensorA", 10.0, 20.0, 30.0, 40.0])
        writer.writerow(["2", "SensorB", 15.0, 25.0, 35.0, 45.0])
        writer.writerow(["3", "SensorA", 12.0, 22.0, 32.0, 42.0])
        writer.writerow(["4", "SensorC", 18.0, 28.0, 38.0, 48.0])
        writer.writerow(["5", "SensorB", 14.0, 24.0, 34.0, 44.0])

    ds = DataManager.register_dataset(
        project_id=proj_id,
        name="Source Signal DS",
        source_path=csv_file,
        has_header=True
    )
    ds_id = ds["id"]

    # Verify DataManager extracts real IDs starting at 1
    sids = DataManager.load_sample_ids(ds_id)
    assert sids == ["1", "2", "3", "4", "5"]
    assert DataManager.get_available_extra_columns(ds_id) == ["Source"]

    # 2. apply_and_save_pipeline
    req = SignalProcessRequest(
        dataset_id=ds_id,
        pipeline=[PipelineStep(name="to_fixed_length", params={"target_length": 6})],
        save_as_new_dataset=True,
        new_dataset_name="Processed Signal DS"
    )
    save_res = apply_and_save_pipeline(req)
    new_ds_id = save_res["new_dataset_id"]

    # Check new dataset in DB and .npz
    new_rec = DataManager.get_dataset(new_ds_id)
    assert new_rec is not None
    with np.load(new_rec["file_path"], allow_pickle=False) as npz:
        assert "sample_ids" in npz
        proc_sids = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in npz["sample_ids"]]
        # sample_ids MUST start at 1, NOT 0!
        assert proc_sids == ["1", "2", "3", "4", "5"]
        assert npz["sample_ids"].dtype.kind in ("U", "S")  # string, NEVER object!
        assert "extra_columns_json" in npz
        extra_parsed = json.loads(str(npz["extra_columns_json"].item()))
        assert extra_parsed["Source"] == ["SensorA", "SensorB", "SensorA", "SensorC", "SensorB"]

    # Verify lineage resolution via DataManager
    assert DataManager.load_sample_ids(new_ds_id) == ["1", "2", "3", "4", "5"]
    assert DataManager.get_available_extra_columns(new_ds_id) == ["Source"]

    # 3. Test POST /api/signals/export with include_id=True and extra_columns=["Source"]
    resp_export = client.post("/api/signals/export", json={
        "dataset_id": new_ds_id,
        "target_length": 6,
        "output_format": "csv",
        "include_id": True,
        "extra_columns": ["Source"]
    })
    assert resp_export.status_code == 200
    df_exported = pd.read_csv(io.StringIO(resp_export.text))
    assert list(df_exported.columns) == ["id", "Source", "s0", "s1", "s2", "s3", "s4", "s5"]
    assert [str(v) for v in df_exported["id"].tolist()] == ["1", "2", "3", "4", "5"]
    assert df_exported["Source"].tolist() == ["SensorA", "SensorB", "SensorA", "SensorC", "SensorB"]

    # 4. Test POST /api/signals/export without include_id or extra_columns (backward compatibility)
    resp_compat = client.post("/api/signals/export", json={
        "dataset_id": new_ds_id,
        "target_length": 6,
        "output_format": "csv"
    })
    assert resp_compat.status_code == 200
    df_compat = pd.read_csv(io.StringIO(resp_compat.text), header=None)
    assert df_compat.shape == (5, 6)
    # Check that there is no header text row
    assert isinstance(df_compat.iloc[0, 0], (float, np.floating))


def test_transpose_signals_and_pipeline_indices():
    # Direct transpose_signals on 2D and 1D arrays
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    xt = transpose_signals(x)
    assert xt.shape == (4, 3)
    assert xt.dtype == np.float32
    assert xt.flags["C_CONTIGUOUS"]
    assert np.array_equal(xt, x.T)

    x1d = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    xt1d = transpose_signals(x1d)
    assert xt1d.shape == (3, 1)
    assert np.array_equal(xt1d, x1d.reshape(1, -1).T)

    # Single odd transpose via aliases invalidates kept_indices -> empty array
    for alias in ("transpose", "transpose_signals", "t"):
        out, kept = run_pipeline_with_indices(x, [{"name": alias, "params": {}}])
        assert out.shape == (4, 3)
        assert np.array_equal(out, x.T)
        assert kept.size == 0

    # Even number of transposes preserves kept_indices
    even_steps = [
        {"name": "transpose", "params": {}},
        {"name": "normalize_zscore", "params": {"scope": "row"}},
        {"name": "transpose", "params": {}},
    ]
    out_even, kept_even = run_pipeline_with_indices(x, even_steps)
    assert out_even.shape == (3, 4)
    assert np.array_equal(kept_even, np.array([0, 1, 2]))

    # Length-changing op while transposed invalidates kept_indices even after transposing back
    # (3, 4) -> transpose (4, 3) -> first_n(2) (4, 2) -> transpose (2, 4)
    len_change_steps = [
        {"name": "transpose", "params": {}},
        {"name": "first_n", "params": {"n": 2}},
        {"name": "transpose", "params": {}},
    ]
    out_len, kept_len = run_pipeline_with_indices(x, len_change_steps)
    assert out_len.shape == (2, 4)
    assert kept_len.size == 0

    # Even when final shape happens to match original row count, length-changing op while transposed invalidates kept_indices
    # (3, 4) -> transpose (4, 3) -> to_fixed_length(3) (4, 3) -> transpose (3, 4)
    same_shape_steps = [
        {"name": "transpose", "params": {}},
        {"name": "to_fixed_length", "params": {"target_length": 3}},
        {"name": "transpose", "params": {}},
    ]
    out_same, kept_same = run_pipeline_with_indices(x, same_shape_steps)
    assert out_same.shape == (3, 4)
    assert kept_same.size == 0


def test_normalize_zscore_scopes_and_constant_safety():
    # Column 2 is constant (std=0) to verify zero-std safety
    x = np.array([
        [1.0, 10.0, 5.0],
        [2.0, 20.0, 5.0],
        [3.0, 30.0, 5.0],
        [4.0, 40.0, 5.0],
    ], dtype=np.float32)

    # Row scope + per_signal=True backward compatibility
    z_row = normalize_zscore(x, scope="row")
    z_per_sig_true = normalize_zscore(x, per_signal=True)
    assert np.allclose(z_row, z_per_sig_true)
    assert np.allclose(np.mean(z_row, axis=1), 0.0, atol=1e-6)
    assert np.allclose(np.std(z_row, axis=1), 1.0, atol=1e-6)

    # Column scope (and axis=0 / scope="axis0")
    z_col = normalize_zscore(x, scope="column")
    assert np.allclose(z_col, normalize_zscore(x, scope=0))
    assert np.allclose(z_col, normalize_zscore(x, scope="axis0"))
    assert np.all(np.isfinite(z_col))
    assert np.allclose(np.mean(z_col[:, :2], axis=0), 0.0, atol=1e-6)
    assert np.allclose(np.std(z_col[:, :2], axis=0), 1.0, atol=1e-6)
    # Constant column yields 0s (no NaN/Inf)
    assert np.allclose(z_col[:, 2], 0.0)

    # Global scope + per_signal=False backward compatibility
    z_global = normalize_zscore(x, scope="global")
    z_per_sig_false = normalize_zscore(x, per_signal=False)
    assert np.allclose(z_global, z_per_sig_false)
    assert np.isclose(np.mean(z_global), 0.0, atol=1e-6)
    assert np.isclose(np.std(z_global), 1.0, atol=1e-6)

    # Constant row safety
    const_row = np.array([[3.0, 3.0, 3.0], [1.0, 2.0, 3.0]], dtype=np.float32)
    z_const = normalize_zscore(const_row, scope="row")
    assert np.all(np.isfinite(z_const))
    assert np.allclose(z_const[0], 0.0)


def test_normalize_minmax_scopes_and_custom_range():
    # Column 2 is constant (max - min == 0)
    x = np.array([
        [0.0, 10.0, 7.0],
        [5.0, 30.0, 7.0],
        [10.0, 50.0, 7.0],
    ], dtype=np.float32)

    # Row scope
    mm_row = normalize_minmax(x, feature_range=(0.0, 1.0), scope="row")
    assert np.allclose(mm_row, normalize_minmax(x, feature_range=(0.0, 1.0), per_signal=True))
    assert np.allclose(np.min(mm_row, axis=1), 0.0)
    assert np.allclose(np.max(mm_row, axis=1), 1.0)

    # Column scope with custom feature_range=(-1, 1)
    mm_col = normalize_minmax(x, feature_range=(-1.0, 1.0), scope="column")
    assert np.all(np.isfinite(mm_col))
    assert np.allclose(mm_col[:, 0], [-1.0, 0.0, 1.0])
    assert np.allclose(mm_col[:, 1], [-1.0, 0.0, 1.0])
    # Constant column safely maps to feature_range lower bound (-1.0) without NaN/Inf
    assert np.allclose(mm_col[:, 2], -1.0)

    # Global scope + per_signal=False backward compatibility
    mm_global = normalize_minmax(x, feature_range=(-1.0, 1.0), scope="global")
    mm_false = normalize_minmax(x, feature_range=(-1.0, 1.0), per_signal=False)
    assert np.allclose(mm_global, mm_false)
    assert np.isclose(np.min(mm_global), -1.0)
    assert np.isclose(np.max(mm_global), 1.0)


def test_normalize_l1_and_l2_scopes_aliases_and_zero_safety():
    x = np.array([
        [3.0, -4.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 2.0, 0.0],
    ], dtype=np.float32)

    # L1 row, column, global
    l1_row = normalize_l1(x, scope="row")
    assert np.all(np.isfinite(l1_row))
    assert np.isclose(np.sum(np.abs(l1_row[0])), 1.0, atol=1e-6)
    assert np.allclose(l1_row[1], 0.0)  # zero-row safety
    assert np.isclose(np.sum(np.abs(l1_row[2])), 1.0, atol=1e-6)

    l1_col = normalize_l1(x, scope="column")
    assert np.all(np.isfinite(l1_col))
    assert np.allclose(np.sum(np.abs(l1_col[:, :2]), axis=0), 1.0, atol=1e-6)
    assert np.allclose(l1_col[:, 2], 0.0)  # zero-column safety

    l1_global = normalize_l1(x, scope="global")
    assert np.allclose(l1_global, normalize_l1(x, per_signal=False))
    assert np.isclose(np.sum(np.abs(l1_global)), 1.0, atol=1e-6)

    # L2 row, column, global
    l2_row = normalize_l2(x, scope="row")
    assert np.all(np.isfinite(l2_row))
    assert np.isclose(np.linalg.norm(l2_row[0]), 1.0, atol=1e-6)
    assert np.allclose(l2_row[0], [0.6, -0.8, 0.0], atol=1e-6)
    assert np.allclose(l2_row[1], 0.0)  # zero-row safety
    assert np.isclose(np.linalg.norm(l2_row[2]), 1.0, atol=1e-6)

    l2_col = normalize_l2(x, scope="column")
    assert np.all(np.isfinite(l2_col))
    assert np.allclose(np.linalg.norm(l2_col[:, :2], axis=0), 1.0, atol=1e-6)
    assert np.allclose(l2_col[:, 2], 0.0)  # zero-column safety

    l2_global = normalize_l2(x, scope="global")
    assert np.allclose(l2_global, normalize_l2(x, per_signal=False))
    assert np.isclose(np.linalg.norm(l2_global), 1.0, atol=1e-6)

    # Pipeline aliases and axis parameter variants
    for alias in ("normalize_l1", "l1", "l1_norm", "l1_normalize"):
        assert np.allclose(
            run_pipeline(x, [{"name": alias, "params": {"scope": "column"}}]),
            l1_col,
        )
        assert np.allclose(
            run_pipeline(x, [{"name": alias, "params": {"axis": 0}}]),
            l1_col,
        )

    for alias in ("normalize_l2", "l2", "l2_norm", "l2_normalize"):
        assert np.allclose(
            run_pipeline(x, [{"name": alias, "params": {"axis": "column"}}]),
            l2_col,
        )
        assert np.allclose(
            run_pipeline(x, [{"name": alias, "params": {"axis": 0}}]),
            l2_col,
        )


def test_scale_min_and_scale_max_column_scope():
    x = np.array([
        [0.0, -4.0, 2.0],
        [-2.0, 8.0, 6.0],
        [4.0, 0.0, 4.0],
    ], dtype=np.float32)

    # scale_min with scope="column"
    s_abs_min = scale_min(x, mode="divide_abs_min", scope="column")
    # col mins: -2, -4, 2 -> |min|: 2, 4, 2
    assert np.allclose(s_abs_min[:, 0], [0.0, -1.0, 2.0])
    assert np.allclose(s_abs_min[:, 1], [-1.0, 2.0, 0.0])
    assert np.allclose(s_abs_min[:, 2], [1.0, 3.0, 2.0])

    s_div_min = scale_min(x, mode="divide_min", scope="column")
    # col mins: -2, -4, 2
    assert np.allclose(s_div_min[:, 0], [0.0, 1.0, -2.0])
    assert np.allclose(s_div_min[:, 1], [1.0, -2.0, 0.0])
    assert np.allclose(s_div_min[:, 2], [1.0, 3.0, 2.0])

    s_sub_min = scale_min(x, mode="subtract_min", scope="column")
    assert np.allclose(s_sub_min[:, 0], [2.0, 0.0, 6.0])
    assert np.allclose(s_sub_min[:, 1], [0.0, 12.0, 4.0])
    assert np.allclose(s_sub_min[:, 2], [0.0, 4.0, 2.0])

    # scale_max with scope="column"
    s_div_max = scale_max(x, mode="divide_max", scope="column")
    # col maxs: 4, 8, 6
    assert np.allclose(s_div_max[:, 0], [0.0, -0.5, 1.0])
    assert np.allclose(s_div_max[:, 1], [-0.5, 1.0, 0.0])
    assert np.allclose(s_div_max[:, 2], [2.0 / 6.0, 1.0, 4.0 / 6.0])

    x_neg_peak = np.array([
        [0.0, -10.0],
        [5.0, 4.0],
    ], dtype=np.float32)
    s_max_abs = scale_max(x_neg_peak, mode="divide_max_abs", scope="column")
    # col max(|x|): 5, 10
    assert np.allclose(s_max_abs[:, 0], [0.0, 1.0])
    assert np.allclose(s_max_abs[:, 1], [-1.0, 0.4])

    # Pipeline execution with scope="column"
    assert np.allclose(
        run_pipeline(x, [{"name": "scale_min", "params": {"mode": "divide_abs_min", "scope": "column"}}]),
        s_abs_min,
    )
    assert np.allclose(
        run_pipeline(x, [{"name": "scale_max", "params": {"mode": "divide_max", "scope": "column"}}]),
        s_div_max,
    )


def test_transpose_row_norm_transpose_matches_column_norm():
    rng = np.random.default_rng(123)
    x = rng.normal(loc=10.0, scale=3.5, size=(7, 5)).astype(np.float32)

    t_zscore_t = run_pipeline(x, [
        {"name": "transpose", "params": {}},
        {"name": "normalize_zscore", "params": {"scope": "row"}},
        {"name": "transpose", "params": {}},
    ])
    col_zscore = normalize_zscore(x, scope="column")
    assert np.allclose(t_zscore_t, col_zscore, atol=1e-6)

    t_minmax_t = run_pipeline(x, [
        {"name": "transpose", "params": {}},
        {"name": "normalize_minmax", "params": {"min": -1.0, "max": 1.0, "scope": "row"}},
        {"name": "transpose", "params": {}},
    ])
    col_minmax = normalize_minmax(x, feature_range=(-1.0, 1.0), scope="column")
    assert np.allclose(t_minmax_t, col_minmax, atol=1e-6)

    t_l2_t = run_pipeline(x, [
        {"name": "transpose", "params": {}},
        {"name": "normalize_l2", "params": {"scope": "row"}},
        {"name": "transpose", "params": {}},
    ])
    col_l2 = normalize_l2(x, scope="column")
    assert np.allclose(t_l2_t, col_l2, atol=1e-6)


def test_invalid_scope_raises_value_error():
    x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    for fn in (normalize_zscore, normalize_minmax, normalize_l1, normalize_l2, scale_min, scale_max):
        with pytest.raises(ValueError):
            fn(x, scope="invalid_scope")
        with pytest.raises(ValueError):
            fn(x, scope=2)


def test_api_process_preview_column_scope_and_transpose(tmp_path):
    from fastapi.testclient import TestClient
    from app.main import app
    from app.core.database import ensure_default_project
    from app.services.data_manager import DataManager

    client = TestClient(app)
    proj_id = ensure_default_project()["id"]

    # 1. 5x4 dataset where rows 3 and 4 strongly shift column statistics vs first 3 rows
    full_mat = np.array([
        [1.0, 10.0, 100.0, 0.0],
        [2.0, 20.0, 200.0, 0.0],
        [3.0, 30.0, 300.0, 0.0],
        [100.0, -50.0, 400.0, 10.0],
        [200.0, -100.0, 500.0, 20.0],
    ], dtype=np.float32)
    csv_5x4 = tmp_path / "col_scope_5x4.csv"
    pd.DataFrame(full_mat, columns=["f0", "f1", "f2", "f3"]).to_csv(csv_5x4, index=False)
    ds_5x4 = DataManager.register_dataset(
        project_id=proj_id,
        name="Col Scope 5x4",
        source_path=csv_5x4,
        has_header=True,
    )

    resp = client.post("/api/signals/process_preview", json={
        "dataset_id": ds_5x4["id"],
        "pipeline": [{"name": "normalize_zscore", "params": {"scope": "column"}}],
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["original_shape"] == [5, 4]
    assert body["processed_shape"] == [5, 4]
    assert body["preview_count"] == 3

    expected_full = normalize_zscore(full_mat, scope="column")
    first_3_only = normalize_zscore(full_mat[:3], scope="column")
    for i in range(3):
        proc_y = np.array(body["results"][i]["processed"]["y"], dtype=np.float32)
        assert np.allclose(proc_y, expected_full[i], atol=1e-5)
        assert not np.allclose(proc_y, first_3_only[i], atol=1e-2)

    # 2. (5, 2) matrix with transpose -> fewer than 3 rows after transpose; must not raise IndexError
    mat_5x2 = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
        [7.0, 8.0],
        [9.0, 10.0],
    ], dtype=np.float32)
    csv_5x2 = tmp_path / "narrow_5x2.csv"
    pd.DataFrame(mat_5x2, columns=["c0", "c1"]).to_csv(csv_5x2, index=False)
    ds_5x2 = DataManager.register_dataset(
        project_id=proj_id,
        name="Narrow 5x2",
        source_path=csv_5x2,
        has_header=True,
    )

    resp_t = client.post("/api/signals/process_preview", json={
        "dataset_id": ds_5x2["id"],
        "pipeline": [{"name": "transpose", "params": {}}],
    })
    assert resp_t.status_code == 200
    body_t = resp_t.json()
    assert body_t["original_shape"] == [5, 2]
    assert body_t["processed_shape"] == [2, 5]
    assert body_t["preview_count"] == 2
    assert np.allclose(body_t["results"][0]["processed"]["y"], mat_5x2.T[0])
    assert np.allclose(body_t["results"][1]["processed"]["y"], mat_5x2.T[1])


def test_api_apply_and_save_odd_transpose_drops_misaligned_labels(tmp_path):
    from fastapi.testclient import TestClient
    from app.main import app
    from app.core.database import ensure_default_project
    from app.services.data_manager import DataManager

    client = TestClient(app)
    proj_id = ensure_default_project()["id"]

    # Square 4x4 dataset with labels, sample IDs, and extra column
    mat_4x4 = np.arange(16, dtype=np.float32).reshape(4, 4)
    df = pd.DataFrame({
        "id": ["10", "20", "30", "40"],
        "Source": ["A", "B", "C", "D"],
        "f0": mat_4x4[:, 0],
        "f1": mat_4x4[:, 1],
        "f2": mat_4x4[:, 2],
        "f3": mat_4x4[:, 3],
        "label": [0, 1, 2, 3],
    })
    csv_4x4 = tmp_path / "square_4x4_labeled.csv"
    df.to_csv(csv_4x4, index=False)
    ds_4x4 = DataManager.register_dataset(
        project_id=proj_id,
        name="Square 4x4 Labeled",
        source_path=csv_4x4,
        has_header=True,
        label_col="label",
    )

    # Odd transpose on square (4, 4) matrix: shape stays (4, 4), but rows are now features, not samples
    resp_odd = client.post("/api/signals/apply_and_save", json={
        "dataset_id": ds_4x4["id"],
        "pipeline": [{"name": "transpose", "params": {}}],
        "save_as_new_dataset": True,
        "new_dataset_name": "Square 4x4 Transposed",
    })
    assert resp_odd.status_code == 200
    odd_res = resp_odd.json()
    assert odd_res["row_count"] == 4
    assert odd_res["col_count"] == 4

    odd_rec = DataManager.get_dataset(odd_res["new_dataset_id"])
    assert odd_rec is not None
    with np.load(odd_rec["file_path"], allow_pickle=False) as npz:
        assert np.allclose(npz["data"], mat_4x4.T)
        assert "labels" not in npz
        assert "sample_ids" not in npz
        assert "extra_columns_json" not in npz

    loaded_data, loaded_labels, _ = DataManager.load_dataset_arrays(odd_res["new_dataset_id"])
    assert np.allclose(loaded_data, mat_4x4.T)
    assert loaded_labels is None

    # Even transpose on same dataset restores sample-axis identity -> labels & metadata preserved
    resp_even = client.post("/api/signals/apply_and_save", json={
        "dataset_id": ds_4x4["id"],
        "pipeline": [
            {"name": "transpose", "params": {}},
            {"name": "normalize_zscore", "params": {"scope": "row"}},
            {"name": "transpose", "params": {}},
        ],
        "save_as_new_dataset": True,
        "new_dataset_name": "Square 4x4 Column ZScore Restored",
    })
    assert resp_even.status_code == 200
    even_id = resp_even.json()["new_dataset_id"]
    even_data, even_labels, _ = DataManager.load_dataset_arrays(even_id)
    assert np.allclose(even_data, normalize_zscore(mat_4x4, scope="column"), atol=1e-5)
    assert even_labels is not None
    assert np.array_equal(even_labels, np.array([0, 1, 2, 3]))
    assert DataManager.load_sample_ids(even_id) == ["10", "20", "30", "40"]


def test_signal_processing_ui_all_steps_have_editable_params():
    """
    Verifies that every transformation step in #add-step-select of signal_processing.html
    renders editable input/select controls (never falling through to static read-only JSON)
    except parameterless 'transpose', and that parameter updates mutate pipelineSteps cleanly.
    """
    import json
    import re
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    assert node is not None, "node binary is required for JS verification"

    tpl_path = Path(__file__).resolve().parents[1] / "app" / "templates" / "signal_processing.html"
    html = tpl_path.read_text(encoding="utf-8")

    # Extract all option values inside #add-step-select
    sel_match = re.search(r'<select id="add-step-select"[^>]*>(.*?)</select>', html, re.S)
    assert sel_match is not None
    step_values = re.findall(r'<option value="([^"]+)"', sel_match.group(1))
    assert len(step_values) >= 20

    # Extract inline <script> block
    script_match = re.search(r'{%\s*block scripts\s*%}.*?<script>(.*?)</script>', html, re.S)
    assert script_match is not None
    inline_js = script_match.group(1)

    harness = r"""
const vm = require("vm");
const inlineJs = process.argv[1];
const stepValues = JSON.parse(process.argv[2]);

const elements = {};
function makeEl(id) {
    if (!elements[id]) {
        elements[id] = {
            id,
            value: "",
            innerHTML: "",
            checked: false,
            classList: { add() {}, remove() {} },
            onclick: null,
            onchange: null
        };
    }
    return elements[id];
}

const sandbox = {
    document: {
        getElementById: makeEl,
        querySelectorAll: () => [],
        addEventListener: () => {}
    },
    window: {},
    SignalML: {
        currentProjectId: "default",
        icon: () => "",
        toast: () => {},
        safeJson: async (r) => r,
        getThemePalette: () => ({ textMuted: "#888", accent: "#09f" })
    },
    Highcharts: { chart: () => ({ series: [], addSeries() {}, redraw() {} }) },
    console
};

const ctx = vm.createContext(sandbox);
vm.runInContext(inlineJs, ctx);

// Clear initial steps and add every step from #add-step-select
vm.runInContext("pipelineSteps = [];", ctx);
const missingControls = [];

for (const stepName of stepValues) {
    makeEl("add-step-select").value = stepName;
    makeEl("add-step-btn").onclick();
    const idx = vm.runInContext("pipelineSteps.length - 1", ctx);
    const rendered = vm.runInContext(`renderStepParams(pipelineSteps[${idx}], ${idx})`, ctx);
    if (stepName === "transpose") {
        if (!rendered.includes("Swaps rows and columns")) {
            missingControls.push({ stepName, reason: "missing transpose hint" });
        }
        continue;
    }
    const hasControl = rendered.includes("<input") || rendered.includes("<select");
    const isJsonFallback = rendered.includes("mono text-micro text-muted break-all");
    if (!hasControl || isJsonFallback) {
        missingControls.push({ stepName, rendered });
    }
}

// Verify parameter mutation for previously uneditable steps
vm.runInContext(`
    pipelineSteps = [
        { name: "to_fixed_length", params: { target_length: 512, pad_mode: "constant", pad_value: 0.0, truncate_pos: "end" } },
        { name: "first_n", params: { n: 256 } },
        { name: "align_starts", params: { threshold_ratio: 0.1 } },
        { name: "peak_asymmetric_window", params: { left_m: 100, right_k: 200, mode: "max_abs" } },
        { name: "peak_window", params: { window_size: 256, mode: "max_abs" } },
        { name: "slice", params: { start: 0, stop: null, stride: 1 } },
        { name: "handle_missing", params: { strategy: "interpolate", fill_value: 0.0 } }
    ];
    updateStepParam(0, "target_length", parseIntInput("1024", 512, 1));
    updateStepParam(0, "pad_mode", "edge");
    updateStepParam(0, "truncate_pos", "center");
    updateStepParamSilent(1, "n", parseIntInput("128", 256, 1));
    updateStepParam(2, "threshold_ratio", parseFloatInput("0.25", 0.1, 0, 1));
    updateStepParam(3, "left_m", parseIntInput("50", 100, 0));
    updateStepParam(3, "right_k", parseIntInput("150", 200, 0));
    updateStepParam(3, "mode", "max");
    updateStepParam(4, "window_size", parseIntInput("128", 256, 1));
    updateStepParam(5, "start", parseIntInput("10", 0));
    updateStepParam(5, "stop", parseNullableIntInput("200"));
    updateStepParam(5, "stride", parseIntInput("2", 1, 1));
    updateStepParam(6, "strategy", "fill_value");
    updateStepParam(6, "fill_value", parseFloatInput("-1.5", 0.0));
`, ctx);

const mutated = JSON.parse(JSON.stringify(vm.runInContext("pipelineSteps", ctx)));
// Also verify clearing slice.stop produces null
vm.runInContext('updateStepParam(5, "stop", parseNullableIntInput(""));', ctx);
const clearedStop = vm.runInContext("pipelineSteps[5].params.stop", ctx);

// Verify step reordering (moveStep & reorderStep)
vm.runInContext(`
    moveStep(0, 1); // swaps index 0 (to_fixed_length) and 1 (first_n)
    moveStep(0, -1); // out-of-bounds no-op
    reorderStep(2, 0); // moves index 2 (align_starts) to index 0
`, ctx);
const reorderedNames = vm.runInContext("pipelineSteps.map(s => s.name)", ctx);

console.log(JSON.stringify({ missingControls, mutated, clearedStop, reorderedNames }));
"""

    proc = subprocess.run(
        [node, "-e", harness, inline_js, json.dumps(step_values)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    res = json.loads(proc.stdout.strip())
    assert res["missingControls"] == [], f"Steps missing editable controls: {res['missingControls']}"
    m = res["mutated"]
    assert m[0]["params"]["target_length"] == 1024
    assert m[0]["params"]["pad_mode"] == "edge"
    assert m[0]["params"]["truncate_pos"] == "center"
    assert m[1]["params"]["n"] == 128
    assert m[2]["params"]["threshold_ratio"] == pytest.approx(0.25)
    assert m[3]["params"] == {"left_m": 50, "right_k": 150, "mode": "max"}
    assert m[4]["params"]["window_size"] == 128
    assert m[5]["params"]["start"] == 10
    assert m[5]["params"]["stride"] == 2
    assert res["clearedStop"] is None
    assert m[6]["params"] == {"strategy": "fill_value", "fill_value": -1.5}
    assert res["reorderedNames"][:3] == ["align_starts", "first_n", "to_fixed_length"]


def test_savgol_filter_service_and_pipeline():
    from app.services.signal_processing import savgol_filter

    t = np.linspace(0.0, 2.0 * np.pi, 200, dtype=np.float32)
    clean_pulse = np.exp(-0.5 * ((t - np.pi) / 0.4) ** 2).astype(np.float32)
    rng = np.random.default_rng(123)
    noisy = (clean_pulse[None, :] + rng.normal(0.0, 0.08, size=(2, 200))).astype(np.float32)

    smoothed = savgol_filter(noisy, window_length=15, polyorder=3, deriv=0, mode="interp")
    assert smoothed.shape == noisy.shape
    assert smoothed.dtype == np.float32

    # High-frequency RMSE against clean pulse must drop substantially
    raw_rmse = float(np.sqrt(np.mean((noisy - clean_pulse[None, :]) ** 2)))
    smooth_rmse = float(np.sqrt(np.mean((smoothed - clean_pulse[None, :]) ** 2)))
    assert smooth_rmse < raw_rmse * 0.65

    # Even window length auto-adjusted to odd, polyorder clamped safely
    even_win = savgol_filter(noisy, window_length=10, polyorder=99)
    assert even_win.shape == noisy.shape
    assert np.all(np.isfinite(even_win))

    # Very short signal (< 3 points) handled safely
    short_sig = np.array([[1.0, 2.0]], dtype=np.float32)
    assert np.allclose(savgol_filter(short_sig, window_length=11, polyorder=3), short_sig)

    # First derivative mode produces finite antisymmetric output around symmetric peak
    d1 = savgol_filter(clean_pulse[None, :], window_length=11, polyorder=3, deriv=1)
    assert d1.shape == (1, 200)
    assert float(np.max(d1)) > 0.0 and float(np.min(d1)) < 0.0

    # Pipeline aliases work identically
    for alias in ("savgol_filter", "savgol", "savitzky_golay", "savgol_smooth"):
        out = run_pipeline(noisy, [{"name": alias, "params": {"window_length": 15, "polyorder": 3}}])
        assert np.allclose(out, smoothed, atol=1e-5)


def test_cluster_waveform_js_smoothing_controls_and_savgol_accuracy():
    """
    Verifies that clustering.html includes the smoothing controls and that its pure-JS
    Savitzky-Golay implementation matches scipy.signal.savgol_filter on interior points.
    """
    import json
    import re
    import shutil
    import subprocess
    from pathlib import Path
    from scipy.signal import savgol_filter as scipy_savgol

    node = shutil.which("node")
    assert node is not None

    tpl_path = Path(__file__).resolve().parents[1] / "app" / "templates" / "clustering.html"
    html = tpl_path.read_text(encoding="utf-8")
    for token in [
        'id="cluster-smooth-method"',
        'id="cluster-smooth-window"',
        'id="cluster-smooth-polyorder"',
        'id="cluster-smooth-show-raw"',
        "computeSavGolCoeffs",
        "smoothArray1D",
        "onClusterSmoothChange",
    ]:
        assert token in html, f"Missing expected smoothing token in clustering.html: {token}"

    # Extract computeSavGolCoeffs + smoothArray1D from clustering.html
    m_start = html.find("function computeSavGolCoeffs(")
    m_end = html.find("function getClusterSmoothConfig(")
    assert m_start != -1 and m_end != -1 and m_end > m_start
    js_helpers = html[m_start:m_end]

    t = np.linspace(0.0, 2.0 * np.pi, 80, dtype=np.float64)
    rng = np.random.default_rng(7)
    signal = (np.sin(t) + rng.normal(0.0, 0.15, size=80)).tolist()

    script = r"""
const vm = require("vm");
const helpers = process.argv[1];
const signal = JSON.parse(process.argv[2]);
const ctx = vm.createContext({ Math, Array, Number, console });
vm.runInContext(helpers, ctx);
const sg = vm.runInContext(`smoothArray1D(${JSON.stringify(signal)}, "savgol", 11, 3)`, ctx);
const ma = vm.runInContext(`smoothArray1D(${JSON.stringify(signal)}, "moving_avg", 9, 3)`, ctx);
const gs = vm.runInContext(`smoothArray1D(${JSON.stringify(signal)}, "gaussian", 11, 3)`, ctx);
console.log(JSON.stringify({ sg, ma, gs }));
"""
    proc = subprocess.run(
        [node, "-e", script, js_helpers, json.dumps(signal)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    out = json.loads(proc.stdout.strip())
    sg_js = np.asarray(out["sg"], dtype=np.float64)
    sg_scipy = scipy_savgol(np.asarray(signal, dtype=np.float64), window_length=11, polyorder=3, mode="mirror")

    # Interior points must match SciPy's Savitzky-Golay filter to floating-point precision
    assert np.allclose(sg_js[6:-6], sg_scipy[6:-6], atol=1e-9)
    # Moving average and Gaussian must reduce noise variance
    raw_diff_std = float(np.std(np.diff(signal)))
    assert float(np.std(np.diff(out["ma"]))) < raw_diff_std * 0.5
    assert float(np.std(np.diff(out["gs"]))) < raw_diff_std * 0.5


def test_moving_average_median_and_gaussian_filters_service_and_pipeline():
    from app.services.signal_processing import (
        moving_average_filter,
        moving_median_filter,
        gaussian_smooth_filter,
    )

    t = np.linspace(0.0, 2.0 * np.pi, 120, dtype=np.float32)
    clean = np.sin(t).astype(np.float32)
    rng = np.random.default_rng(99)
    noisy = (clean[None, :] + rng.normal(0.0, 0.12, size=(2, 120))).astype(np.float32)
    raw_rmse = float(np.sqrt(np.mean((noisy - clean[None, :]) ** 2)))

    # Moving average reduces noise and works via pipeline aliases
    ma = moving_average_filter(noisy, window_size=9, mode="nearest")
    assert ma.shape == noisy.shape and ma.dtype == np.float32
    assert float(np.sqrt(np.mean((ma - clean[None, :]) ** 2))) < raw_rmse * 0.6
    for alias in ("moving_average", "moving_mean", "moving_avg"):
        out = run_pipeline(noisy, [{"name": alias, "params": {"window_size": 9, "mode": "nearest"}}])
        assert np.allclose(out, ma, atol=1e-5)

    # Moving median eliminates single-sample impulse spikes
    spiky = np.zeros((1, 50), dtype=np.float32)
    spiky[0, 25] = 100.0
    mm = moving_median_filter(spiky, window_size=5, mode="nearest")
    assert mm.shape == spiky.shape and mm.dtype == np.float32
    assert float(np.max(np.abs(mm))) == 0.0
    for alias in ("moving_median", "median_filter"):
        out = run_pipeline(spiky, [{"name": alias, "params": {"window_size": 5}}])
        assert np.allclose(out, mm, atol=1e-5)

    # Gaussian smoothing reduces noise and handles sigma <= 0 safely
    gs = gaussian_smooth_filter(noisy, sigma=2.0, truncate=4.0, mode="nearest")
    assert gs.shape == noisy.shape and gs.dtype == np.float32
    assert float(np.sqrt(np.mean((gs - clean[None, :]) ** 2))) < raw_rmse * 0.6
    assert np.allclose(gaussian_smooth_filter(noisy, sigma=0.0), noisy)
    for alias in ("gaussian_filter", "gaussian_smooth"):
        out = run_pipeline(noisy, [{"name": alias, "params": {"sigma": 2.0, "truncate": 4.0}}])
        assert np.allclose(out, gs, atol=1e-5)


def test_round_precision_service_and_pipeline():
    from app.services.signal_processing import round_precision

    x = np.array([[1.23456, -2.7891, 0.0, 1234.56]], dtype=np.float32)

    r2 = round_precision(x, decimals=2, mode="round")
    assert r2.dtype == np.float32
    assert np.allclose(r2, [[1.23, -2.79, 0.0, 1234.56]], atol=1e-4)

    fl1 = round_precision(x, decimals=1, mode="floor")
    assert np.allclose(fl1, [[1.2, -2.8, 0.0, 1234.5]], atol=1e-4)

    ce1 = round_precision(x, decimals=1, mode="ceil")
    assert np.allclose(ce1, [[1.3, -2.7, 0.0, 1234.6]], atol=1e-4)

    tr1 = round_precision(x, decimals=1, mode="trunc")
    assert np.allclose(tr1, [[1.2, -2.7, 0.0, 1234.5]], atol=1e-4)

    sig3 = round_precision(x, decimals=3, mode="significant")
    assert np.allclose(sig3, [[1.23, -2.79, 0.0, 1230.0]], atol=1e-3)

    # Pipeline aliases work identically
    for alias in ("round_precision", "precision", "round", "round_decimals"):
        out = run_pipeline(x, [{"name": alias, "params": {"decimals": 2, "mode": "round"}}])
        assert np.allclose(out, r2, atol=1e-5)


def test_api_process_preview_round_precision_no_float32_noise(tmp_path):
    """Verifies /api/signals/process_preview returns clean decimals (e.g. 1.23, not 1.2300000190734863)."""
    import csv
    from fastapi.testclient import TestClient
    from app.main import app
    from app.core.database import ensure_default_project
    from app.services.data_manager import DataManager

    client = TestClient(app)
    proj = ensure_default_project()

    csv_file = tmp_path / "prec_preview.csv"
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["s0", "s1", "s2", "s3"])
        w.writerow([1.23456, -2.7891, 0.12345, 3.9999])
        w.writerow([0.10001, 0.20002, 0.30003, 0.40004])

    ds = DataManager.register_dataset(
        project_id=proj["id"],
        name="Precision Preview DS",
        source_path=csv_file,
        has_header=True,
    )

    resp = client.post("/api/signals/process_preview", json={
        "dataset_id": ds["id"],
        "pipeline": [{"name": "round_precision", "params": {"decimals": 2, "mode": "round"}}],
    })
    assert resp.status_code == 200
    body = resp.json()
    proc_y = body["results"][0]["processed"]["y"]
    assert proc_y == [1.23, -2.79, 0.12, 4.0]
    assert [str(v) for v in proc_y] == ["1.23", "-2.79", "0.12", "4.0"]


def test_saved_signal_pipelines_crud_api():
    """Tests saving, listing, loading, updating, and deleting preprocessing pipelines."""
    from fastapi.testclient import TestClient
    from app.main import app
    from app.core.database import ensure_default_project, init_database

    init_database()
    proj = ensure_default_project()
    proj_id = proj["id"]
    client = TestClient(app)

    steps_v1 = [
        {"name": "subtract_median", "params": {"per_signal": True}},
        {"name": "savgol_filter", "params": {"window_length": 11, "polyorder": 3, "deriv": 0, "mode": "interp"}},
        {"name": "round_precision", "params": {"decimals": 3, "mode": "round"}},
    ]

    # 1. Create
    r_create = client.post("/api/signals/pipelines", json={
        "project_id": proj_id,
        "name": "Denoise & Round v1",
        "description": "Test preset",
        "steps": steps_v1,
    })
    assert r_create.status_code == 200
    created = r_create.json()
    pid = created["id"]
    assert created["name"] == "Denoise & Round v1"
    assert created["step_count"] == 3
    assert created["steps"] == steps_v1

    # 2. List
    r_list = client.get(f"/api/signals/pipelines/{proj_id}")
    assert r_list.status_code == 200
    listed = r_list.json()
    assert any(p["id"] == pid and p["step_count"] == 3 for p in listed)

    # 3. Detail
    r_det = client.get(f"/api/signals/pipelines/detail/{pid}")
    assert r_det.status_code == 200
    assert r_det.json()["steps"] == steps_v1

    # 4. Update (same name upserts cleanly)
    steps_v2 = steps_v1[:2]
    r_upd = client.post("/api/signals/pipelines", json={
        "project_id": proj_id,
        "name": "Denoise & Round v1",
        "steps": steps_v2,
    })
    assert r_upd.status_code == 200
    assert r_upd.json()["id"] == pid
    assert r_upd.json()["step_count"] == 2

    # 5. Delete
    r_del = client.delete(f"/api/signals/pipelines/{pid}")
    assert r_del.status_code == 200
    assert r_del.json()["status"] == "deleted"

    # 6. Verify 404 after delete
    r_gone = client.get(f"/api/signals/pipelines/detail/{pid}")
    assert r_gone.status_code == 404


def test_api_process_preview_sample_navigation_and_edge_cases(tmp_path, monkeypatch):
    """
    Tests multi-signal preview navigation in POST /api/signals/process_preview:
    - Default backward-compat preview_count == 3 with metadata enrichment
    - Arbitrary sample_indices (order-preserving dedup + cap at 25) and sample_index
    - 400 on out-of-bounds sample_index / sample_indices
    - needs_full=True exact row indexing (column-scope zscore and handle_missing drop)
    - Odd transpose out-of-range safety (processed=None, row_mapping_changed=True)
    """
    from fastapi.testclient import TestClient
    from app.main import app
    from app.core.database import ensure_default_project
    from app.services.data_manager import DataManager

    client = TestClient(app)
    proj_id = ensure_default_project()["id"]

    # 30x4 dataset with explicit IDs and labels
    n_rows = 30
    mat = np.arange(n_rows * 4, dtype=np.float32).reshape(n_rows, 4)
    mat[28] = np.array([500.0, -200.0, 100.0, 25.0], dtype=np.float32)
    mat[29] = np.array([1000.0, -400.0, 200.0, 50.0], dtype=np.float32)
    df = pd.DataFrame(mat, columns=["f0", "f1", "f2", "f3"])
    df.insert(0, "id", [f"S_{100 + i}" for i in range(n_rows)])
    df["label"] = [i % 3 for i in range(n_rows)]
    csv_path = tmp_path / "nav_30x4.csv"
    df.to_csv(csv_path, index=False)

    ds = DataManager.register_dataset(
        project_id=proj_id,
        name="Nav 30x4",
        source_path=csv_path,
        has_header=True,
        label_col="label",
    )
    ds_id = ds["id"]

    # 1. Default backward-compatible preview_count == 3 + metadata
    r_def = client.post("/api/signals/process_preview", json={
        "dataset_id": ds_id,
        "pipeline": [{"name": "subtract_mean", "params": {"per_signal": True}}],
    })
    assert r_def.status_code == 200
    b_def = r_def.json()
    assert b_def["preview_count"] == 3
    assert b_def["total_samples"] == n_rows
    assert b_def["processed_total_samples"] == n_rows
    assert b_def["row_mapping_changed"] is False
    assert b_def["num_channels"] == 1
    assert b_def["channel_index"] == 0
    assert [r["sample_index"] for r in b_def["results"]] == [0, 1, 2]
    assert [r["sample_id"] for r in b_def["results"]] == ["S_100", "S_101", "S_102"]
    assert [r["label"] for r in b_def["results"]] == [0, 1, 2]

    # 2. Single sample_index
    r_single = client.post("/api/signals/process_preview", json={
        "dataset_id": ds_id,
        "pipeline": [],
        "sample_index": 29,
    })
    assert r_single.status_code == 200
    b_single = r_single.json()
    assert b_single["preview_count"] == 1
    assert b_single["results"][0]["sample_index"] == 29
    assert b_single["results"][0]["sample_id"] == "S_129"
    assert b_single["results"][0]["label"] == 2
    assert np.allclose(b_single["results"][0]["original"]["y"], mat[29])
    assert np.allclose(b_single["results"][0]["processed"]["y"], mat[29])

    # 3. sample_indices deduplication (preserving order) & cap at 25
    r_dedup = client.post("/api/signals/process_preview", json={
        "dataset_id": ds_id,
        "pipeline": [],
        "sample_indices": [15, 3, 15, 29, 3],
    })
    assert r_dedup.status_code == 200
    assert [r["sample_index"] for r in r_dedup.json()["results"]] == [15, 3, 29]

    r_cap = client.post("/api/signals/process_preview", json={
        "dataset_id": ds_id,
        "pipeline": [],
        "sample_indices": list(range(30)),
    })
    assert r_cap.status_code == 200
    b_cap = r_cap.json()
    assert b_cap["preview_count"] == 25
    assert [r["sample_index"] for r in b_cap["results"]] == list(range(25))

    # 4. Out-of-bounds indices -> 400
    assert client.post("/api/signals/process_preview", json={
        "dataset_id": ds_id, "pipeline": [], "sample_index": 30
    }).status_code == 400
    assert client.post("/api/signals/process_preview", json={
        "dataset_id": ds_id, "pipeline": [], "sample_indices": [0, 30]
    }).status_code == 400
    assert client.post("/api/signals/process_preview", json={
        "dataset_id": ds_id, "pipeline": [], "sample_indices": [-1]
    }).status_code == 400

    # 5. needs_full=True exact row indexing (column-scope z-score on rows 28 and 29)
    r_col = client.post("/api/signals/process_preview", json={
        "dataset_id": ds_id,
        "pipeline": [{"name": "normalize_zscore", "params": {"scope": "column"}}],
        "sample_indices": [28, 29],
    })
    assert r_col.status_code == 200
    b_col = r_col.json()
    expected_col = normalize_zscore(mat, scope="column")
    assert b_col["row_mapping_changed"] is False
    assert b_col["processed_total_samples"] == n_rows
    assert np.allclose(b_col["results"][0]["processed"]["y"], expected_col[28], atol=1e-5)
    assert np.allclose(b_col["results"][1]["processed"]["y"], expected_col[29], atol=1e-5)

    # 6. needs_full=True with handle_missing(strategy="drop")
    orig_loader = DataManager.load_dataset_arrays
    with monkeypatch.context() as mp:
        def _loader_with_nan(target_ds_id: str):
            arr, lbls, rec = orig_loader(target_ds_id)
            if target_ds_id == ds_id:
                arr = arr.copy()
                arr[1, 2] = np.nan
            return arr, lbls, rec

        mp.setattr(DataManager, "load_dataset_arrays", staticmethod(_loader_with_nan))
        r_drop = client.post("/api/signals/process_preview", json={
            "dataset_id": ds_id,
            "pipeline": [{"name": "handle_missing", "params": {"strategy": "drop"}}],
            "sample_indices": [0, 1, 2],
        })
        assert r_drop.status_code == 200
        b_drop = r_drop.json()
        assert b_drop["processed_total_samples"] == n_rows - 1
        assert b_drop["row_mapping_changed"] is False
        assert b_drop["results"][0]["dropped"] is False
        assert np.allclose(b_drop["results"][0]["processed"]["y"], mat[0])
        assert b_drop["results"][1]["dropped"] is True
        assert b_drop["results"][1]["processed"] is None
        assert b_drop["results"][2]["dropped"] is False
        assert np.allclose(b_drop["results"][2]["processed"]["y"], mat[2])

    # 7. Odd transpose out-of-range safety (5x2 -> 2x5, request sample_indices=[0, 4])
    mat_5x2 = np.arange(10, dtype=np.float32).reshape(5, 2)
    csv_5x2 = tmp_path / "transpose_5x2.csv"
    pd.DataFrame(mat_5x2, columns=["c0", "c1"]).to_csv(csv_5x2, index=False)
    ds_5x2 = DataManager.register_dataset(
        project_id=proj_id,
        name="Transpose 5x2",
        source_path=csv_5x2,
        has_header=True,
    )
    r_tr = client.post("/api/signals/process_preview", json={
        "dataset_id": ds_5x2["id"],
        "pipeline": [{"name": "transpose", "params": {}}],
        "sample_indices": [0, 4],
    })
    assert r_tr.status_code == 200
    b_tr = r_tr.json()
    assert b_tr["preview_count"] == 2
    assert b_tr["processed_total_samples"] == 2
    assert b_tr["row_mapping_changed"] is True
    assert np.allclose(b_tr["results"][0]["processed"]["y"], mat_5x2.T[0])
    assert b_tr["results"][1]["processed"] is None
    assert np.allclose(b_tr["results"][1]["original"]["y"], mat_5x2[4])


def test_api_process_preview_multichannel_and_mcp(tmp_path):
    """Tests 3D multi-channel (X_seq and 3D data) channel_index selection & MCP preview_signal_pipeline."""
    import asyncio
    import json
    from datetime import datetime, timezone
    from fastapi.testclient import TestClient
    from app.main import app
    from app.core.database import ensure_default_project, get_db_connection
    from app.mcp.server import create_mcp_server

    client = TestClient(app)
    proj_id = ensure_default_project()["id"]

    # Create a multi-channel .npz dataset in tmp_path with X_seq (4, 6, 3) and 2D data = ch 0
    x_seq = np.zeros((4, 6, 3), dtype=np.float32)
    for i in range(4):
        x_seq[i, :, 0] = 10.0 + i
        x_seq[i, :, 1] = 20.0 + i
        x_seq[i, :, 2] = 30.0 + i
    labels = np.array([0, 1, 0, 1], dtype=np.int64)
    sample_ids = np.array(["MC_0", "MC_1", "MC_2", "MC_3"], dtype=str)

    ds_id = "test_mc_preview_xseq"
    ds_3d_id = "test_mc_preview_3d_data"
    npz_path = tmp_path / f"{ds_id}.npz"
    npz_3d_path = tmp_path / f"{ds_3d_id}.npz"
    np.savez_compressed(
        str(npz_path),
        data=x_seq[:, :, 0],
        X_seq=x_seq,
        labels=labels,
        sample_ids=sample_ids,
    )
    np.savez_compressed(str(npz_3d_path), data=x_seq, labels=labels, sample_ids=sample_ids)

    now = datetime.now(timezone.utc).isoformat()
    with get_db_connection() as conn:
        conn.execute("DELETE FROM datasets WHERE id IN (?, ?)", (ds_id, ds_3d_id))
        conn.execute(
            """
            INSERT INTO datasets (
                id, project_id, name, file_path, file_format,
                row_count, col_count, has_header, label_col, created_at, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ds_id, proj_id, "MC Preview XSeq", str(npz_path), "npz", 4, 6, 0, "label", now, "{}"),
        )
        conn.execute(
            """
            INSERT INTO datasets (
                id, project_id, name, file_path, file_format,
                row_count, col_count, has_header, label_col, created_at, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ds_3d_id, proj_id, "MC Preview 3D Data", str(npz_3d_path), "npz", 4, 6, 0, "label", now, "{}"),
        )
        conn.commit()

    try:
        # Channel 1 on sample_index=2
        r_ch1 = client.post("/api/signals/process_preview", json={
            "dataset_id": ds_id,
            "pipeline": [],
            "sample_index": 2,
            "channel_index": 1,
        })
        assert r_ch1.status_code == 200
        b_ch1 = r_ch1.json()
        assert b_ch1["num_channels"] == 3
        assert b_ch1["channel_index"] == 1
        assert b_ch1["results"][0]["sample_id"] == "MC_2"
        assert b_ch1["results"][0]["label"] == 0
        assert np.allclose(b_ch1["results"][0]["original"]["y"], x_seq[2, :, 1])

        # Out-of-bounds channel_index -> 400
        r_ch_bad = client.post("/api/signals/process_preview", json={
            "dataset_id": ds_id,
            "pipeline": [],
            "channel_index": 3,
        })
        assert r_ch_bad.status_code == 400

        # 3D data array directly in .npz (no X_seq)
        r_3d = client.post("/api/signals/process_preview", json={
            "dataset_id": ds_3d_id,
            "pipeline": [],
            "sample_indices": [3],
            "channel_index": 2,
        })
        assert r_3d.status_code == 200
        b_3d = r_3d.json()
        assert b_3d["num_channels"] == 3
        assert b_3d["channel_index"] == 2
        assert np.allclose(b_3d["results"][0]["original"]["y"], x_seq[3, :, 2])

        # MCP preview_signal_pipeline forwards sample_indices, sample_index, channel_index
        async def _run_mcp():
            mcp = create_mcp_server()
            res = await mcp.call_tool("preview_signal_pipeline", {
                "dataset_id": ds_id,
                "pipeline": [],
                "sample_indices": [1, 3],
                "channel_index": 2,
            })
            if isinstance(res, tuple) and len(res) == 2:
                content_blocks, structured = res
                if isinstance(structured, dict) and "result" in structured and len(structured) == 1:
                    return structured["result"]
                if structured is not None:
                    return structured
                res = content_blocks
            return json.loads(res[0].text)

        mcp_out = asyncio.run(_run_mcp())
        assert mcp_out["num_channels"] == 3
        assert mcp_out["channel_index"] == 2
        assert [r["sample_index"] for r in mcp_out["results"]] == [1, 3]
        assert np.allclose(mcp_out["results"][0]["original"]["y"], x_seq[1, :, 2])
        assert np.allclose(mcp_out["results"][1]["original"]["y"], x_seq[3, :, 2])
    finally:
        with get_db_connection() as conn:
            conn.execute("DELETE FROM datasets WHERE id IN (?, ?)", (ds_id, ds_3d_id))
            conn.commit()


def test_signal_processing_ui_preview_navigation_wiring():
    """
    Verifies signal_processing.html preview navigation controls, zero emojis,
    and Node vm wiring for sample navigation, channel switching, and stale reqSeq guard.
    """
    import json
    import re
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    assert node is not None

    tpl_path = Path(__file__).resolve().parents[1] / "app" / "templates" / "signal_processing.html"
    html = tpl_path.read_text(encoding="utf-8")

    for token in (
        'id="preview-nav-toolbar"',
        'id="preview-prev-btn"',
        'id="preview-sample-input"',
        'id="preview-total-label"',
        'id="preview-next-btn"',
        'id="preview-random-btn"',
        'id="preview-channel-select"',
        'id="preview-sample-meta"',
    ):
        assert token in html, f"Missing preview navigation token: {token}"

    # Verify zero emojis (non-ASCII surrogate / pictograph ranges)
    assert not re.search(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", html)

    script_match = re.search(r'{%\s*block scripts\s*%}.*?<script>(.*?)</script>', html, re.S)
    assert script_match is not None
    inline_js = script_match.group(1)

    harness = r"""
const vm = require("vm");
const inlineJs = process.argv[1];
const elements = {};
function makeEl(id) {
    if (!elements[id]) {
        elements[id] = {
            id,
            value: "",
            innerHTML: "",
            textContent: "",
            checked: false,
            disabled: false,
            options: [],
            classList: {
                _set: new Set(),
                add(c) { this._set.add(c); },
                remove(c) { this._set.delete(c); }
            },
            onclick: null,
            onchange: null,
            onkeydown: null
        };
    }
    return elements[id];
}

const fetchCalls = [];
const chartSeries = [];
const sandbox = {
    document: {
        getElementById: makeEl,
        querySelectorAll: () => [],
        addEventListener: () => {}
    },
    window: {},
    fetch: async (url, opts) => {
        const body = JSON.parse(opts.body);
        fetchCalls.push({ url, body });
        const idx = body.sample_indices[0];
        const ch = body.channel_index || 0;
        return {
            ok: true,
            statusText: "OK",
            _json: {
                dataset_id: body.dataset_id,
                preview_count: 1,
                total_samples: 5,
                processed_total_samples: 5,
                row_mapping_changed: false,
                num_channels: 2,
                channel_index: ch,
                original_shape: [5, 4],
                processed_shape: [5, 4],
                results: [{
                    sample_index: idx,
                    sample_id: `ID_${idx}`,
                    label: idx % 2,
                    dropped: false,
                    original: { length: 4, y: [1, 2, 3, 4], min: 1, max: 4 },
                    processed: idx === 4 ? null : { length: 4, y: [0, 1, 2, 3], min: 0, max: 3 }
                }]
            }
        };
    },
    SignalML: {
        currentProjectId: "default",
        icon: () => "",
        toast: () => {},
        safeJson: async (r) => r._json,
        getThemePalette: () => ({ textMuted: "#888", accent: "#09f" })
    },
    Highcharts: {
        chart: () => ({
            series: chartSeries,
            addSeries(s) { chartSeries.push({ ...s, remove() { chartSeries.length = 0; } }); },
            redraw() {}
        })
    },
    console
};

const ctx = vm.createContext(sandbox);
vm.runInContext(inlineJs, ctx);

(async () => {
    makeEl("proc-dataset-select").value = "ds-1";
    vm.runInContext("comparisonChart = Highcharts.chart('comparison-chart', {});", ctx);
    await vm.runInContext("previewPipeline()", ctx);

    // Navigate next -> index 1
    await makeEl("preview-next-btn").onclick();
    // Jump via input -> 1-based "5" -> index 4 (where processed === null)
    makeEl("preview-sample-input").value = "5";
    await makeEl("preview-sample-input").onchange({ target: makeEl("preview-sample-input") });
    // Switch channel -> 1
    makeEl("preview-channel-select").value = "1";
    await makeEl("preview-channel-select").onchange({ target: makeEl("preview-channel-select") });

    // Wait a tick for async fetches
    await new Promise(r => setTimeout(r, 20));
    const state = JSON.parse(JSON.stringify(vm.runInContext("previewState", ctx)));
    const metaHtml = makeEl("preview-sample-meta").innerHTML;
    const totalLbl = makeEl("preview-total-label").textContent;
    console.log(JSON.stringify({ state, fetchCalls, metaHtml, totalLbl, seriesLen: chartSeries.length }));
})();
"""
    proc = subprocess.run(
        [node, "-e", harness, inline_js],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    out = json.loads(proc.stdout.strip())
    assert out["state"]["currentIndex"] == 4
    assert out["state"]["totalSamples"] == 5
    assert out["state"]["numChannels"] == 2
    assert out["state"]["channelIndex"] == 1
    assert out["totalLbl"] == "5"
    assert [c["body"]["sample_indices"] for c in out["fetchCalls"]] == [[0], [1], [4], [4]]
    assert out["fetchCalls"][-1]["body"]["channel_index"] == 1
    assert "ID_4" in out["metaHtml"]
    assert "No processed output" in out["metaHtml"]
    # Only original series rendered when processed === null (never crashes)
    assert out["seriesLen"] == 1
