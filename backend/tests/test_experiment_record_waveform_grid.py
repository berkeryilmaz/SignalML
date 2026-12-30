"""
Tests for Experiment Record Mean Signal Waveforms by Cluster:
  - Overlay vs Grid layout + user-selectable columns (1..12) + Shared Y-axis toggle
  - ReportLab vector chart generation (overlay, grid, multi-page chunked grid drawings)
  - Experiment Record PDF API endpoint query params & validation
  - Frontend HTML/JS control hooks and query param forwarding
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from app.core.database import ensure_default_project, init_database
from app.main import app
from app.services.reporting import pdf_charts, pdf_components
from tests.test_research_flow_lineage import _build_full_multistage_pipeline


@pytest.fixture(autouse=True)
def setup_db():
    init_database()
    ensure_default_project()


def _make_profiles_info(n_clusters: int = 4, signal_length: int = 24) -> Dict[str, Any]:
    profiles: List[Dict[str, Any]] = []
    for cid in range(n_clusters):
        # Give each cluster a distinct amplitude scale to test shared_y vs per-cluster Y
        scale = 1.0 + cid * 10.0
        wf = [scale * (0.5 + (i / max(1, signal_length - 1))) for i in range(signal_length)]
        med_wf = [v * 0.9 for v in wf]
        mode_wf = [v * 0.8 for v in wf]
        std_wf = [0.15 * scale for _ in range(signal_length)]
        profiles.append(
            {
                "cluster_id": cid,
                "label": f"Cluster {cid}",
                "sample_count": 15 + cid * 5,
                "mean_waveform": wf,
                "median_waveform": med_wf,
                "mode_waveform": mode_wf,
                "std_waveform": std_wf,
                "mean_val": sum(wf) / len(wf),
                "mean_val_std": 0.1 * scale,
                "rms_mean": scale,
                "rms_std": 0.05 * scale,
                "peak_abs_mean": max(abs(v) for v in wf),
                "peak_abs_std": 0.05 * scale,
                "min_val": min(wf),
                "max_val": max(wf),
                "peak_index": signal_length - 1,
            }
        )
    return {
        "available": True,
        "signal_source_name": "SyntheticRawSignals",
        "is_root_raw": True,
        "signal_length": signal_length,
        "x_axis_indices": list(range(signal_length)),
        "profiles": profiles,
    }


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) >= 1
    return "\n".join((p.extract_text() or "") for p in reader.pages)


def _extract_drawing_strings(drawing: Any) -> List[str]:
    out: List[str] = []
    for elem in getattr(drawing, "contents", []) or []:
        txt = getattr(elem, "text", None)
        if isinstance(txt, str):
            out.append(txt)
    return out


def test_cluster_waveforms_chart_overlay_vs_grid_and_shared_y():
    profiles_info = _make_profiles_info(n_clusters=6)

    d_overlay = pdf_charts.build_cluster_mean_waveforms_chart(
        profiles_info,
        max_width=pdf_components.CONTENT_WIDTH,
        lang="en",
        layout="overlay",
    )
    assert d_overlay is not None
    assert d_overlay.width == pytest.approx(pdf_components.CONTENT_WIDTH)
    assert d_overlay.height >= 180.0

    d_grid_shared = pdf_charts.build_cluster_mean_waveforms_chart(
        profiles_info,
        max_width=pdf_components.CONTENT_WIDTH,
        lang="en",
        layout="grid",
        grid_cols=3,
        shared_y=True,
    )
    assert d_grid_shared is not None
    assert d_grid_shared.width == pytest.approx(pdf_components.CONTENT_WIDTH)
    assert d_grid_shared.height > 0

    d_grid_unshared = pdf_charts.build_cluster_mean_waveforms_chart(
        profiles_info,
        max_width=pdf_components.CONTENT_WIDTH,
        lang="en",
        layout="grid",
        grid_cols=3,
        shared_y=False,
    )
    assert d_grid_unshared is not None
    assert d_grid_unshared.width == pytest.approx(pdf_components.CONTENT_WIDTH)

    # All 6 clusters should be titled in grid drawings
    shared_texts = _extract_drawing_strings(d_grid_shared)
    unshared_texts = _extract_drawing_strings(d_grid_unshared)
    for cid in range(6):
        assert any(f"Cluster {cid}" in t for t in shared_texts)
        assert any(f"Cluster {cid}" in t for t in unshared_texts)

    # Shared vs unshared Y-axis ticks must differ because cluster scales range from 1x to 51x
    assert shared_texts != unshared_texts


def test_cluster_waveforms_grid_drawings_multipage_chunking():
    profiles_info = _make_profiles_info(n_clusters=14)
    drawings = pdf_charts.build_cluster_mean_waveforms_grid_drawings(
        profiles_info,
        max_width=pdf_components.CONTENT_WIDTH,
        lang="tr",
        grid_cols=3,
        shared_y=True,
        max_rows_per_drawing=4,
    )
    # 14 clusters with 3 cols * 4 rows = 12 per drawing -> 2 page-safe drawings
    assert len(drawings) == 2
    for drw in drawings:
        assert drw.width == pytest.approx(pdf_components.CONTENT_WIDTH)
        # Must fit comfortably on A4 printable area without triggering LayoutError
        assert drw.height < 550.0

    # First drawing has clusters 0..11, second drawing has clusters 12..13 (with Turkish labels)
    texts_p1 = _extract_drawing_strings(drawings[0])
    texts_p2 = _extract_drawing_strings(drawings[1])
    assert any("Küme 0" in t for t in texts_p1)
    assert any("Küme 11" in t for t in texts_p1)
    assert any("Küme 12" in t for t in texts_p2)
    assert any("Küme 13" in t for t in texts_p2)


def test_experiment_record_pdf_api_waveform_grid_and_validation(tmp_path):
    ctx = _build_full_multistage_pipeline(tmp_path)
    sub_id = ctx["sub_id"]
    client = TestClient(app)

    r_grid = client.get(
        f"/api/lineage/entity/clustering/{sub_id}/experiment-record/report"
        "?format=pdf&lang=tr&waveform_layout=grid&waveform_grid_cols=3&waveform_shared_y=false"
    )
    assert r_grid.status_code == 200
    assert "application/pdf" in r_grid.headers["content-type"]
    assert r_grid.content.startswith(b"%PDF-")
    pdf_txt = _extract_pdf_text(r_grid.content)
    pdf_txt_norm = " ".join(pdf_txt.split())
    assert "grid, 3 kolon" in pdf_txt_norm

    r_invalid = client.get(
        f"/api/lineage/entity/clustering/{sub_id}/experiment-record/report"
        "?format=pdf&lang=tr&waveform_layout=foo"
    )
    assert r_invalid.status_code == 400

    # Test multi-stat (mean, median, mode) + ±1σ band in PDF API
    r_stats = client.get(
        f"/api/lineage/entity/clustering/{sub_id}/experiment-record/report"
        "?format=pdf&lang=tr&waveform_layout=grid&waveform_grid_cols=2&waveform_stats=mean,median,mode&waveform_show_std=true"
    )
    assert r_stats.status_code == 200
    assert "application/pdf" in r_stats.headers["content-type"]
    assert r_stats.content.startswith(b"%PDF-")
    stats_pdf_txt = " ".join(_extract_pdf_text(r_stats.content).split())
    assert "Ortalama, Medyan, Mod" in stats_pdf_txt

    r_bad_stats = client.get(
        f"/api/lineage/entity/clustering/{sub_id}/experiment-record/report"
        "?format=pdf&lang=en&waveform_stats=bogus"
    )
    assert r_bad_stats.status_code == 400


def test_cluster_signal_profiles_include_median_mode_and_std(monkeypatch):
    import numpy as np
    from app.services.lineage_service import LineageService
    from app.services.reporting.experiment_record import _compute_cluster_signal_profiles

    # Strongly right-skewed cluster: 10 at 1.0, 6 at 8.0, 4 at 25.0 -> mode (1.0) < median (4.5) < mean (7.9)
    c0 = np.vstack([
        np.full((10, 16), 1.0, dtype=np.float64),
        np.full((6, 16), 8.0, dtype=np.float64),
        np.full((4, 16), 25.0, dtype=np.float64),
    ])
    c1 = np.full((10, 16), -2.0, dtype=np.float64)
    signals = np.vstack([c0, c1])
    labels = np.array([0] * len(c0) + [1] * len(c1), dtype=np.int64)

    monkeypatch.setattr(
        LineageService,
        "align_clustering_to_dataset",
        staticmethod(lambda clustering_id, signal_source="raw": {
            "aligned_signals": signals,
            "cluster_labels": labels,
            "lineage_meta": {},
            "matched_mask": np.ones(len(labels), dtype=bool),
            "target_dataset": {"name": "SkewedTestDS", "is_root_raw": True},
        }),
    )

    info = _compute_cluster_signal_profiles("dummy-cid")
    assert info["available"] is True
    p0 = next(p for p in info["profiles"] if p["cluster_id"] == 0)
    assert len(p0["mean_waveform"]) == 16
    assert len(p0["std_waveform"]) == 16
    assert len(p0["median_waveform"]) == 16
    assert len(p0["mode_waveform"]) == 16
    assert p0["std_waveform"][0] > 5.0
    assert p0["mode_waveform"][0] <= p0["median_waveform"][0] < p0["mean_waveform"][0]


def test_cluster_waveforms_charts_render_multi_stat_and_std_band():
    from reportlab.graphics.shapes import Polygon, PolyLine

    profiles_info = _make_profiles_info(n_clusters=8)

    # Single-stat overlay & grid: all clusters (including 5..7) must be solid (no dash array)
    d_single_ov = pdf_charts.build_cluster_mean_waveforms_chart(
        profiles_info,
        max_width=pdf_components.CONTENT_WIDTH,
        lang="en",
        layout="overlay",
        stats=["mean"],
        show_std=False,
    )
    assert d_single_ov is not None
    ov_curves = [el for el in d_single_ov.contents if isinstance(el, PolyLine)]
    assert len(ov_curves) == 8
    assert all(getattr(el, "strokeDashArray", None) is None for el in ov_curves)

    d_single_gr = pdf_charts.build_cluster_mean_waveforms_chart(
        profiles_info,
        max_width=pdf_components.CONTENT_WIDTH,
        lang="en",
        layout="grid",
        grid_cols=4,
        stats=["mean"],
        show_std=False,
    )
    assert d_single_gr is not None
    gr_curves = [el for el in d_single_gr.contents if isinstance(el, PolyLine)]
    assert len(gr_curves) == 8
    assert all(getattr(el, "strokeDashArray", None) is None for el in gr_curves)

    d_overlay = pdf_charts.build_cluster_mean_waveforms_chart(
        profiles_info,
        max_width=pdf_components.CONTENT_WIDTH,
        lang="en",
        layout="overlay",
        stats=["mean", "median", "mode"],
        show_std=True,
    )
    assert d_overlay is not None
    assert any(isinstance(el, Polygon) for el in d_overlay.contents)
    ov_texts = _extract_drawing_strings(d_overlay)
    assert any("Median: dashed" in t and "Mode: dotted" in t and "±1σ" in t for t in ov_texts)

    grid_drawings = pdf_charts.build_cluster_mean_waveforms_grid_drawings(
        profiles_info,
        max_width=pdf_components.CONTENT_WIDTH,
        lang="tr",
        grid_cols=2,
        shared_y=False,
        stats=["mean", "median", "mode"],
        show_std=True,
    )
    assert len(grid_drawings) == 1
    assert any(isinstance(el, Polygon) for el in grid_drawings[0].contents)
    gr_texts = _extract_drawing_strings(grid_drawings[0])
    assert any("Median: kesikli" in t and "Mode: noktalı" in t and "±1σ" in t for t in gr_texts)


def test_frontend_html_and_js_waveform_grid_controls():
    repo_root = Path(__file__).resolve().parents[1]
    html_src = (repo_root / "app" / "templates" / "research_flow.html").read_text(encoding="utf-8")
    js_src = (repo_root / "app" / "static" / "js" / "research_flow.js").read_text(encoding="utf-8")

    # Scoped CSS classes in research_flow.html
    for css_cls in (
        ".rf-wf-controls",
        ".rf-wf-grid-opts",
        ".rf-wf-cols-input",
        ".rf-wf-grid",
        ".rf-wf-grid-cell",
        ".rf-wf-cell-head",
        ".rf-wf-cell-swatch",
        ".rf-wf-stat-legend",
        "--rf-wf-cols",
    ):
        assert css_cls in html_src, f"Missing CSS rule '{css_cls}' in research_flow.html"

    # Interactive control attributes & PDF query param forwarding in research_flow.js
    for token in (
        "data-rf-wf-layout",
        "data-rf-wf-cols",
        "data-rf-wf-shared-y",
        "data-rf-wf-stat",
        "data-rf-wf-show-std",
        "data-rf-wf-fig-id",
        "waveform_layout",
        "waveform_grid_cols",
        "waveform_shared_y",
        "waveform_stats",
        "waveform_show_std",
        "median_waveform",
        "mode_waveform",
        "std_waveform",
        "waveformFigureRegistry",
        "waveformPrefsByCluster",
    ):
        assert token in js_src, f"Missing JS token '{token}' in research_flow.js"
