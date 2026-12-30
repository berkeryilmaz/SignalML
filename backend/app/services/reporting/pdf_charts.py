"""
Publication-grade ReportLab vector charts for SignalML scientific PDF reports.

Provides 4 reusable, real-data vector figures styled with `pdf_components`:
  1. `build_lineage_dag_drawing` — Balanced multi-row TikZ-style Lineage DAG.
  2. `build_training_history_chart` — Grayscale-safe Training/Validation Loss curve.
  3. `build_cluster_distribution_chart` — Horizontal cluster distribution bar chart.
  4. `build_cluster_mean_waveforms_chart` — Colorblind-safe Cluster Mean Waveforms plot.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.services.reporting import pdf_components as _pc

if _pc.REPORTLAB_AVAILABLE:
    from reportlab.graphics.shapes import (
        Circle,
        Drawing,
        Line,
        Polygon,
        PolyLine,
        Rect,
        String,
    )
    from reportlab.lib.colors import Color
else:
    Circle = Drawing = Line = Polygon = PolyLine = Rect = String = Color = Any  # type: ignore


# Colorblind-safe scholarly palette + dash styles for grayscale print readability
_CLUSTER_WAVEFORM_COLORS: Tuple[str, ...] = (
    "#1e40af",  # Oxford Blue
    "#b91c1c",  # Vermilion
    "#15803d",  # Forest Green
    "#b45309",  # Amber
    "#6d28d9",  # Violet
    "#0f766e",  # Teal
    "#be185d",  # Berry
    "#374151",  # Charcoal
    "#0369a1",  # Cerulean
    "#4d7c0f",  # Olive
)

_CLUSTER_WAVEFORM_DASHES: Tuple[Optional[List[float]], ...] = (
    None,
    None,
    None,
    None,
    None,
    None,
    None,
    None,
    None,
    None,
)

_NOISE_SLATE_HEX = "#64748b"


def _draw_arrowhead(d: Drawing, x: float, y: float, direction: str, size: float = 3.8) -> None:
    """Draw a crisp filled arrowhead pointing right, left, down, or up at tip (x, y)."""
    hw = size * 0.52
    if direction == "right":
        pts = [x, y, x - size, y + hw, x - size, y - hw]
    elif direction == "left":
        pts = [x, y, x + size, y + hw, x + size, y - hw]
    elif direction == "down":
        pts = [x, y, x - hw, y + size, x + hw, y + size]
    else:  # up
        pts = [x, y, x - hw, y - size, x + hw, y - size]
    d.add(Polygon(pts, fillColor=_pc.COLOR_CHARCOAL, strokeColor=None))


# ---------------------------------------------------------------------------
# Figure 1: Balanced Multi-Row TikZ-Style Lineage DAG
# ---------------------------------------------------------------------------

def build_lineage_dag_drawing(
    subgraph: Dict[str, Any],
    max_width: float = _pc.CONTENT_WIDTH,
    lang: str = "en",
    target_node_id: Optional[str] = None,
) -> Optional[Drawing]:
    """
    Build a publication-grade vector Lineage DAG diagram (LaTeX/TikZ style):
      - Balanced multi-row grid (max 4 stages per row) so cards stay wide & readable.
      - Integrated top stage header strip per card + pixel-exact 2-line wrapped titles.
      - Target node highlight + collision-free orthogonal routing with dedicated corridors.
    """
    if not _pc.REPORTLAB_AVAILABLE or not isinstance(subgraph, dict):
        return None
    _pc.register_unicode_fonts()

    # Deduplicate nodes by id while preserving order
    seen_ids: set = set()
    nodes: List[Dict[str, Any]] = []
    for n in subgraph.get("nodes") or []:
        if isinstance(n, dict) and n.get("id"):
            nid = str(n["id"])
            if nid not in seen_ids:
                seen_ids.add(nid)
                nodes.append(n)
    edges = [e for e in (subgraph.get("edges") or []) if isinstance(e, dict)]
    if not nodes:
        return None

    stage_groups: Dict[int, List[Dict[str, Any]]] = {}
    for nd in nodes:
        try:
            st_num = int(nd.get("stage", 0))
        except Exception:
            st_num = 0
        stage_groups.setdefault(st_num, []).append(nd)

    stage_keys = sorted(stage_groups.keys())
    n_stages = len(stage_keys)

    # Partition stages into balanced horizontal rows (max 4 per row)
    if n_stages <= 4:
        stage_rows: List[List[int]] = [stage_keys]
    else:
        n_rows_grid = int(math.ceil(n_stages / 4.0))
        base_per_row, extra = divmod(n_stages, n_rows_grid)
        stage_rows = []
        cursor = 0
        for r in range(n_rows_grid):
            cnt = base_per_row + (1 if r < extra else 0)
            stage_rows.append(stage_keys[cursor : cursor + cnt])
            cursor += cnt

    stage_to_grid: Dict[int, Tuple[int, int]] = {}
    for r_idx, row_stages in enumerate(stage_rows):
        for c_idx, st_num in enumerate(row_stages):
            stage_to_grid[st_num] = (r_idx, c_idx)

    node_stage: Dict[str, int] = {}
    for st_num, nds in stage_groups.items():
        for nd in nds:
            node_stage[str(nd["id"])] = st_num

    # Deduplicate and validate directed edges
    valid_edges: List[Tuple[str, str]] = []
    seen_edges: set = set()
    for edge in edges:
        s_id = str(edge.get("source") or "")
        t_id = str(edge.get("target") or "")
        if s_id in node_stage and t_id in node_stage and s_id != t_id and (s_id, t_id) not in seen_edges:
            seen_edges.add((s_id, t_id))
            valid_edges.append((s_id, t_id))

    cross_edges_between: Dict[int, List[Tuple[str, str]]] = {}
    same_row_skip_edges: Dict[int, List[Tuple[str, str]]] = {}
    for s_id, t_id in valid_edges:
        sr, sc = stage_to_grid[node_stage[s_id]]
        tr, tc = stage_to_grid[node_stage[t_id]]
        if tr > sr:
            cross_edges_between.setdefault(sr, []).append((s_id, t_id))
        elif tr == sr and abs(tc - sc) >= 2:
            same_row_skip_edges.setdefault(sr, []).append((s_id, t_id))

    # Geometry parameters
    draw_w = float(max_width)
    pad_x = 12.0
    pad_y = 12.0
    col_gap = 20.0
    avail_w = max(160.0, draw_w - 2 * pad_x)
    max_cols_in_any_row = max(len(r) for r in stage_rows)
    card_w = min(
        145.0,
        max(78.0, (avail_w - max(0, max_cols_in_any_row - 1) * col_gap) / max(1, max_cols_in_any_row)),
    )

    max_stack_overall = max(len(nds) for nds in stage_groups.values())
    card_h = 44.0 if max_stack_overall <= 3 else 36.0
    v_gap = 12.0 if max_stack_overall <= 3 else 9.0
    track_step = 5.5

    def _compute_vertical_layout(ch: float, vg: float) -> Tuple[float, List[float], List[float], List[float]]:
        row_heights: List[float] = []
        corridor_heights: List[float] = []
        skip_heights: List[float] = []
        for r_idx, row_stages in enumerate(stage_rows):
            max_stack = max(len(stage_groups[st]) for st in row_stages)
            rh = max_stack * ch + max(0, max_stack - 1) * vg
            row_heights.append(rh)

            n_skip = len(same_row_skip_edges.get(r_idx, []))
            sh = (10.0 + n_skip * track_step) if n_skip > 0 else 0.0
            skip_heights.append(sh)

            if r_idx < len(stage_rows) - 1:
                n_cross = len(cross_edges_between.get(r_idx, []))
                corr_h = max(26.0, 14.0 + max(1, n_cross) * track_step)
                corridor_heights.append(corr_h)
            else:
                corridor_heights.append(0.0)

        total_h = 2 * pad_y + sum(row_heights) + sum(skip_heights) + sum(corridor_heights)
        return total_h, row_heights, skip_heights, corridor_heights

    draw_h, row_heights, skip_heights, corridor_heights = _compute_vertical_layout(card_h, v_gap)
    # Safely cap height to <= 410pt so KeepTogether never overflows an A4 page
    if draw_h > 410.0:
        scale_v = max(0.68, (410.0 - 2 * pad_y) / max(1.0, draw_h - 2 * pad_y))
        card_h = max(30.0, card_h * scale_v)
        v_gap = max(7.0, v_gap * scale_v)
        draw_h, row_heights, skip_heights, corridor_heights = _compute_vertical_layout(card_h, v_gap)

    d = Drawing(draw_w, draw_h)
    d.add(
        Rect(
            0,
            0,
            draw_w,
            draw_h,
            rx=2.5,
            ry=2.5,
            fillColor=_pc.COLOR_WHITE,
            strokeColor=_pc.COLOR_RULE_LIGHT,
            strokeWidth=0.75,
        )
    )

    # Compute node rectangles (ReportLab y=0 is at bottom)
    # node_pos[id] = (x, y, w, h, row_idx, col_idx, stack_idx)
    node_pos: Dict[str, Tuple[float, float, float, float, int, int, int]] = {}
    row_bottom_y: List[float] = []
    corridor_top_y: List[float] = []
    corridor_bot_y: List[float] = []

    curr_top_y = draw_h - pad_y
    for r_idx, row_stages in enumerate(stage_rows):
        rh = row_heights[r_idx]
        n_rcols = len(row_stages)
        row_total_w = n_rcols * card_w + max(0, n_rcols - 1) * col_gap
        row_start_x = pad_x + max(0.0, (avail_w - row_total_w) / 2.0)

        for c_idx, st_num in enumerate(row_stages):
            col_x = row_start_x + c_idx * (card_w + col_gap)
            col_nodes = stage_groups[st_num]
            col_h = len(col_nodes) * card_h + max(0, len(col_nodes) - 1) * v_gap
            col_top = curr_top_y - max(0.0, (rh - col_h) / 2.0)
            for s_idx, nd in enumerate(col_nodes):
                ny = col_top - (s_idx + 1) * card_h - s_idx * v_gap
                node_pos[str(nd["id"])] = (col_x, ny, card_w, card_h, r_idx, c_idx, s_idx)

        r_bot = curr_top_y - rh
        row_bottom_y.append(r_bot)
        after_skip_y = r_bot - skip_heights[r_idx]
        corridor_top_y.append(after_skip_y)
        next_top_y = after_skip_y - corridor_heights[r_idx]
        corridor_bot_y.append(next_top_y)
        curr_top_y = next_top_y

    # Pre-compute horizontal port fan-outs for cross-row edges sharing a source or target
    cross_out_by_src: Dict[str, List[Tuple[str, str]]] = {}
    cross_in_by_tgt: Dict[str, List[Tuple[str, str]]] = {}
    for elist in cross_edges_between.values():
        elist.sort(key=lambda pair: (node_pos[pair[0]][5], node_pos[pair[1]][5], pair[0], pair[1]))
        for pair in elist:
            cross_out_by_src.setdefault(pair[0], []).append(pair)
            cross_in_by_tgt.setdefault(pair[1], []).append(pair)

    def _port_x(nx: float, nw: float, idx: int, count: int) -> float:
        if count <= 1:
            return nx + nw / 2.0
        span = min(nw * 0.56, (count - 1) * 14.0)
        start = nx + (nw - span) / 2.0
        return start + (idx / float(count - 1)) * span

    arrow_sz = 3.8
    edge_stroke = _pc.COLOR_MUTED
    edge_w = 0.75

    # Draw edges (behind cards)
    skip_counter_by_row: Dict[int, int] = {}
    cross_counter_by_row: Dict[int, int] = {}

    for s_id, t_id in valid_edges:
        sx, sy, sw, sh, sr, sc, s_stack = node_pos[s_id]
        tx, ty, tw, th, tr, tc, t_stack = node_pos[t_id]

        # Case 1: Same row, same column (vertical chain inside a stage)
        if sr == tr and sc == tc:
            cx = sx + sw / 2.0
            if sy > ty:
                if abs(t_stack - s_stack) == 1:
                    d.add(Line(cx, sy, cx, ty + th + arrow_sz, strokeColor=edge_stroke, strokeWidth=edge_w))
                    _draw_arrowhead(d, cx, ty + th, "down", arrow_sz)
                else:
                    ox = sx + sw + min(8.0, col_gap * 0.4)
                    pts = [
                        sx + sw, sy + sh * 0.45,
                        ox, sy + sh * 0.45,
                        ox, ty + th * 0.55,
                        tx + tw + arrow_sz, ty + th * 0.55,
                    ]
                    d.add(PolyLine(pts, strokeColor=edge_stroke, strokeWidth=edge_w))
                    _draw_arrowhead(d, tx + tw, ty + th * 0.55, "left", arrow_sz)
            else:
                d.add(Line(cx, sy + sh, cx, ty - arrow_sz, strokeColor=edge_stroke, strokeWidth=edge_w))
                _draw_arrowhead(d, cx, ty, "up", arrow_sz)
            continue

        # Case 2: Same row, adjacent column
        if sr == tr and tc == sc + 1:
            x1, y1 = sx + sw, sy + sh / 2.0
            x2, y2 = tx, ty + th / 2.0
            if abs(y1 - y2) < 0.5:
                d.add(Line(x1, y1, x2 - arrow_sz, y2, strokeColor=edge_stroke, strokeWidth=edge_w))
            else:
                mid_x = (x1 + x2) / 2.0
                pts = [x1, y1, mid_x, y1, mid_x, y2, x2 - arrow_sz, y2]
                d.add(PolyLine(pts, strokeColor=edge_stroke, strokeWidth=edge_w))
            _draw_arrowhead(d, x2, y2, "right", arrow_sz)
            continue

        # Case 3: Same row, skip column -> dedicated under-row bypass lane
        if sr == tr and abs(tc - sc) >= 2:
            k_idx = skip_counter_by_row.get(sr, 0)
            skip_counter_by_row[sr] = k_idx + 1
            lane_y = row_bottom_y[sr] - 6.5 - k_idx * track_step
            x1 = sx + sw / 2.0
            x2 = tx + tw / 2.0
            pts = [x1, sy, x1, lane_y, x2, lane_y, x2, ty - arrow_sz]
            d.add(PolyLine(pts, strokeColor=edge_stroke, strokeWidth=edge_w))
            _draw_arrowhead(d, x2, ty, "up", arrow_sz)
            continue

        # Case 4: Cross-row forward -> dedicated inter-row corridor
        if tr > sr:
            out_list = cross_out_by_src.get(s_id, [(s_id, t_id)])
            in_list = cross_in_by_tgt.get(t_id, [(s_id, t_id)])
            out_i = out_list.index((s_id, t_id)) if (s_id, t_id) in out_list else 0
            in_i = in_list.index((s_id, t_id)) if (s_id, t_id) in in_list else 0

            sx_p = _port_x(sx, sw, out_i, len(out_list))
            tx_p = _port_x(tx, tw, in_i, len(in_list))

            track_i = cross_counter_by_row.get(sr, 0)
            cross_counter_by_row[sr] = track_i + 1
            corr_t = corridor_top_y[sr]
            corr_b = corridor_bot_y[sr]
            n_c = max(1, len(cross_edges_between.get(sr, [])))
            lane_y = corr_t - ((track_i + 1.0) / float(n_c + 1.0)) * max(10.0, corr_t - corr_b)

            if tr == sr + 1:
                pts = [sx_p, sy, sx_p, lane_y, tx_p, lane_y, tx_p, ty + th + arrow_sz]
                d.add(PolyLine(pts, strokeColor=edge_stroke, strokeWidth=edge_w))
                _draw_arrowhead(d, tx_p, ty + th, "down", arrow_sz)
            else:
                margin_x = draw_w - pad_x * 0.45 - (track_i % 3) * 3.0
                tgt_corr_y = (corridor_top_y[tr - 1] + corridor_bot_y[tr - 1]) / 2.0
                pts = [
                    sx_p, sy,
                    sx_p, lane_y,
                    margin_x, lane_y,
                    margin_x, tgt_corr_y,
                    tx_p, tgt_corr_y,
                    tx_p, ty + th + arrow_sz,
                ]
                d.add(PolyLine(pts, strokeColor=edge_stroke, strokeWidth=edge_w))
                _draw_arrowhead(d, tx_p, ty + th, "down", arrow_sz)
            continue

        # Fallback: rare backward edge
        x1, y1 = sx, sy + sh / 2.0
        x2, y2 = tx + tw, ty + th / 2.0
        d.add(Line(x1, y1, x2 + arrow_sz, y2, strokeColor=edge_stroke, strokeWidth=edge_w))
        _draw_arrowhead(d, x2, y2, "left", arrow_sz)

    # Draw scholarly node cards
    hdr_strip_h = 11.2 if card_h >= 38.0 else 9.6
    accent_bar_h = 2.2
    stage_fs = 5.3 if card_h >= 38.0 else 4.8
    title_fs = 6.7 if card_w >= 98.0 else 6.1
    sub_fs = 5.5 if card_w >= 98.0 else 5.0
    inner_pad_x = 5.0

    for nd in nodes:
        nid = str(nd["id"])
        if nid not in node_pos:
            continue
        nx, ny, nw, nh, _, _, _ = node_pos[nid]
        nk = str(nd.get("node_kind") or "")
        st_num = node_stage[nid]
        accent_col = _pc.hex_color(_pc.NODE_KIND_COLORS.get(nk, "#475569"))
        is_target = bool(target_node_id and nid == target_node_id)

        d.add(
            Rect(
                nx,
                ny,
                nw,
                nh,
                rx=2.4,
                ry=2.4,
                fillColor=_pc.COLOR_NAVY_SOFT if is_target else _pc.COLOR_WHITE,
                strokeColor=_pc.COLOR_INK if is_target else _pc.COLOR_RULE,
                strokeWidth=1.15 if is_target else 0.65,
            )
        )
        # Integrated stage header tint strip
        hdr_y = ny + nh - hdr_strip_h
        d.add(
            Rect(
                nx + 0.4,
                hdr_y,
                nw - 0.8,
                hdr_strip_h - 0.4,
                rx=1.5,
                ry=1.5,
                fillColor=_pc.COLOR_TINT,
                strokeColor=None,
            )
        )
        # Top colored accent bar
        d.add(
            Rect(
                nx + 0.4,
                ny + nh - accent_bar_h,
                nw - 0.8,
                accent_bar_h,
                rx=1.0,
                ry=1.0,
                fillColor=accent_col,
                strokeColor=None,
            )
        )
        # Hairline divider under stage header strip
        d.add(Line(nx + 0.4, hdr_y, nx + nw - 0.4, hdr_y, strokeColor=_pc.COLOR_RULE_LIGHT, strokeWidth=0.5))

        text_avail_w = max(20.0, nw - 2 * inner_pad_x)
        stage_tag = f"S{st_num} · {_pc.stage_short_label(st_num, lang).upper()}"
        stage_tag_fit = _pc.fit_text_to_width(stage_tag, _pc.FONT_SANS_BOLD, stage_fs, text_avail_w)
        d.add(
            String(
                nx + inner_pad_x,
                hdr_y + (hdr_strip_h - accent_bar_h - stage_fs) / 2.0 + 0.6,
                stage_tag_fit,
                fontName=_pc.FONT_SANS_BOLD,
                fontSize=stage_fs,
                fillColor=accent_col,
            )
        )

        # Body: 1- or 2-line exact-width wrapped title + subtitle/shape
        body_h = nh - hdr_strip_h
        raw_title = nd.get("label") or nd.get("entity_id") or nid
        raw_sub = nd.get("shape") or nd.get("subtitle") or _pc.stage_label(nk, lang)
        if nd.get("subtitle") and nd.get("shape") and str(nd["subtitle"]) != str(nd["shape"]):
            cand_sub = f"{nd['subtitle']} · {nd['shape']}"
            raw_sub = cand_sub if _pc.measure_text(cand_sub, _pc.FONT_SANS, sub_fs) <= text_avail_w else nd["shape"]

        title_lines = _pc.wrap_text_to_width(
            raw_title,
            _pc.FONT_SANS_BOLD,
            title_fs,
            text_avail_w,
            max_lines=2 if body_h >= 28.0 else 1,
        )
        sub_fit = _pc.fit_text_to_width(raw_sub, _pc.FONT_SANS, sub_fs, text_avail_w)

        if len(title_lines) >= 2:
            line_lead = title_fs + 1.5
            y_line1 = ny + body_h - title_fs - 3.2
            y_line2 = y_line1 - line_lead
            d.add(
                String(
                    nx + inner_pad_x,
                    y_line1,
                    title_lines[0],
                    fontName=_pc.FONT_SANS_BOLD,
                    fontSize=title_fs,
                    fillColor=_pc.COLOR_INK,
                )
            )
            d.add(
                String(
                    nx + inner_pad_x,
                    y_line2,
                    title_lines[1],
                    fontName=_pc.FONT_SANS_BOLD,
                    fontSize=title_fs,
                    fillColor=_pc.COLOR_INK,
                )
            )
            if sub_fit and (y_line2 - sub_fs - 2.5) >= ny + 2.0:
                d.add(
                    String(
                        nx + inner_pad_x,
                        ny + 3.2,
                        sub_fit,
                        fontName=_pc.FONT_SANS,
                        fontSize=sub_fs,
                        fillColor=_pc.COLOR_MUTED,
                    )
                )
        else:
            t_str = title_lines[0] if title_lines else _pc.fit_text_to_width(raw_title, _pc.FONT_SANS_BOLD, title_fs, text_avail_w)
            if sub_fit and body_h >= 22.0:
                d.add(
                    String(
                        nx + inner_pad_x,
                        ny + body_h * 0.56,
                        t_str,
                        fontName=_pc.FONT_SANS_BOLD,
                        fontSize=title_fs,
                        fillColor=_pc.COLOR_INK,
                    )
                )
                d.add(
                    String(
                        nx + inner_pad_x,
                        ny + body_h * 0.20,
                        sub_fit,
                        fontName=_pc.FONT_SANS,
                        fontSize=sub_fs,
                        fillColor=_pc.COLOR_MUTED,
                    )
                )
            else:
                d.add(
                    String(
                        nx + inner_pad_x,
                        ny + (body_h - title_fs) / 2.0 + 0.8,
                        t_str,
                        fontName=_pc.FONT_SANS_BOLD,
                        fontSize=title_fs,
                        fillColor=_pc.COLOR_INK,
                    )
                )

    return d


# ---------------------------------------------------------------------------
# Figure 2: Grayscale-Safe Training / Validation Loss Curve
# ---------------------------------------------------------------------------

def build_training_history_chart(
    history_entry: Dict[str, Any],
    max_width: float = _pc.CONTENT_WIDTH,
    lang: str = "en",
) -> Optional[Drawing]:
    """
    Build a publication-grade vector training loss curve (grayscale-safe:
    solid Oxford Blue train loss, dashed Vermilion val loss, dotted Forest
    Green best-epoch marker, framed legend).
    """
    if not _pc.REPORTLAB_AVAILABLE or not isinstance(history_entry, dict):
        return None
    _pc.register_unicode_fonts()

    epochs_table = history_entry.get("epochs_table")
    loss_pts: List[Tuple[int, float]] = []
    val_loss_pts: List[Tuple[int, float]] = []

    if isinstance(epochs_table, list) and epochs_table:
        for idx, row in enumerate(epochs_table, 1):
            if not isinstance(row, dict):
                continue
            try:
                ep = int(row.get("epoch", idx))
            except Exception:
                ep = idx
            lv = _pc.to_finite_float(row.get("loss"))
            if lv is not None:
                loss_pts.append((ep, lv))
            vlv = _pc.to_finite_float(row.get("val_loss"))
            if vlv is not None:
                val_loss_pts.append((ep, vlv))
    else:
        for key_name, bucket in (("loss", loss_pts), ("val_loss", val_loss_pts)):
            raw_arr = history_entry.get(key_name)
            if isinstance(raw_arr, list):
                for idx, v in enumerate(raw_arr, 1):
                    fv = _pc.to_finite_float(v)
                    if fv is not None:
                        bucket.append((idx, fv))

    if not loss_pts and not val_loss_pts:
        return None

    draw_w = float(max_width)
    draw_h = 175.0
    pad_l = 52.0
    pad_r = 18.0
    pad_t = 24.0
    pad_b = 30.0
    plot_w = max(80.0, draw_w - pad_l - pad_r)
    plot_h = max(60.0, draw_h - pad_t - pad_b)

    all_epochs = [ep for ep, _ in loss_pts] + [ep for ep, _ in val_loss_pts]
    all_vals = [v for _, v in loss_pts] + [v for _, v in val_loss_pts]

    x_min_raw = min(all_epochs)
    x_max_raw = max(all_epochs)
    if x_max_raw == x_min_raw:
        x_min, x_max = float(x_min_raw) - 0.5, float(x_max_raw) + 0.5
    else:
        x_min, x_max = float(x_min_raw), float(x_max_raw)
    x_span = max(1e-9, x_max - x_min)

    y_min_raw = min(all_vals)
    y_max_raw = max(all_vals)
    if abs(y_max_raw - y_min_raw) < 1e-12:
        pad_val = max(abs(y_min_raw) * 0.15, 0.05)
        y_min, y_max = y_min_raw - pad_val, y_max_raw + pad_val
    else:
        margin_y = (y_max_raw - y_min_raw) * 0.08
        y_min, y_max = y_min_raw - margin_y, y_max_raw + margin_y
    y_span = max(1e-12, y_max - y_min)

    def _map_x(ep_val: float) -> float:
        return pad_l + ((float(ep_val) - x_min) / x_span) * plot_w

    def _map_y(v: float) -> float:
        return pad_b + ((float(v) - y_min) / y_span) * plot_h

    d = Drawing(draw_w, draw_h)
    d.add(
        Rect(
            0,
            0,
            draw_w,
            draw_h,
            rx=2,
            ry=2,
            fillColor=_pc.COLOR_WHITE,
            strokeColor=_pc.COLOR_RULE_LIGHT,
            strokeWidth=0.65,
        )
    )

    is_tr = _pc.normalize_lang(lang) == "tr"
    y_axis_lbl = "Kayıp (Loss)" if is_tr else "Loss"
    d.add(String(pad_l, draw_h - 14.0, y_axis_lbl, fontName=_pc.FONT_SERIF_BOLD, fontSize=7.4, fillColor=_pc.COLOR_INK))

    # Dashed horizontal gridlines & 5 Y ticks
    n_y_ticks = 5
    for i in range(n_y_ticks):
        frac = i / float(n_y_ticks - 1)
        yv = y_min + frac * y_span
        py = pad_b + frac * plot_h
        if i > 0:
            d.add(
                Line(
                    pad_l,
                    py,
                    pad_l + plot_w,
                    py,
                    strokeColor=_pc.COLOR_RULE_LIGHT,
                    strokeWidth=0.5,
                    strokeDashArray=[2, 2],
                )
            )
        d.add(Line(pad_l - 3.0, py, pad_l, py, strokeColor=_pc.COLOR_INK, strokeWidth=0.6))
        lbl = f"{yv:.2e}" if (abs(yv) > 0 and (abs(yv) < 1e-3 or abs(yv) >= 1e4)) else f"{yv:.4g}"
        d.add(
            String(
                pad_l - 5.5,
                py - 2.2,
                lbl,
                fontName=_pc.FONT_MONO,
                fontSize=6.2,
                fillColor=_pc.COLOR_CHARCOAL,
                textAnchor="end",
            )
        )

    # X ticks
    unique_epochs = sorted(set(all_epochs))
    if len(unique_epochs) <= 6:
        x_ticks = unique_epochs
    else:
        step = max(1, int(math.ceil((x_max_raw - x_min_raw) / 5.0)))
        x_ticks = list(range(x_min_raw, x_max_raw + 1, step))
        if x_ticks[-1] != x_max_raw:
            x_ticks.append(x_max_raw)

    for ep_t in x_ticks:
        px = _map_x(ep_t)
        d.add(Line(px, pad_b - 3.0, px, pad_b, strokeColor=_pc.COLOR_INK, strokeWidth=0.6))
        d.add(
            String(
                px,
                pad_b - 11.5,
                str(ep_t),
                fontName=_pc.FONT_MONO,
                fontSize=6.2,
                fillColor=_pc.COLOR_CHARCOAL,
                textAnchor="middle",
            )
        )

    # Clean left & bottom publication spines
    d.add(Line(pad_l, pad_b, pad_l + plot_w, pad_b, strokeColor=_pc.COLOR_INK, strokeWidth=0.85))
    d.add(Line(pad_l, pad_b, pad_l, pad_b + plot_h, strokeColor=_pc.COLOR_INK, strokeWidth=0.85))

    x_axis_lbl = "Epok (Epoch)" if is_tr else "Epoch"
    d.add(
        String(
            pad_l + plot_w / 2.0,
            6.5,
            x_axis_lbl,
            fontName=_pc.FONT_SERIF_BOLD,
            fontSize=7.4,
            fillColor=_pc.COLOR_INK,
            textAnchor="middle",
        )
    )

    # Best epoch vertical dotted Forest Green marker
    best_ep = history_entry.get("best_epoch")
    best_ep_int: Optional[int] = None
    if best_ep is not None:
        try:
            best_ep_int = int(best_ep)
        except Exception:
            best_ep_int = None

    if best_ep_int is not None and x_min <= best_ep_int <= x_max:
        bx = _map_x(best_ep_int)
        d.add(
            Line(
                bx,
                pad_b,
                bx,
                pad_b + plot_h,
                strokeColor=_pc.COLOR_FOREST,
                strokeWidth=0.95,
                strokeDashArray=[2, 2],
            )
        )
        best_lbl = f"En iyi ep {best_ep_int}" if is_tr else f"Best ep {best_ep_int}"
        anchor = "end" if bx > (pad_l + plot_w * 0.78) else "start"
        lbl_x = bx - 3.5 if anchor == "end" else bx + 3.5
        d.add(
            String(
                lbl_x,
                pad_b + plot_h - 9.0,
                best_lbl,
                fontName=_pc.FONT_SANS_BOLD,
                fontSize=6.2,
                fillColor=_pc.COLOR_FOREST,
                textAnchor=anchor,
            )
        )

    # Training loss (solid Oxford Blue)
    if len(loss_pts) >= 2:
        pts: List[float] = []
        for ep, v in loss_pts:
            pts.extend([_map_x(ep), _map_y(v)])
        d.add(PolyLine(pts, strokeColor=_pc.COLOR_OXFORD_BLUE, strokeWidth=1.55))
    if len(loss_pts) <= 20:
        for ep, v in loss_pts:
            d.add(
                Circle(
                    _map_x(ep),
                    _map_y(v),
                    2.0,
                    fillColor=_pc.COLOR_OXFORD_BLUE,
                    strokeColor=_pc.COLOR_WHITE,
                    strokeWidth=0.4,
                )
            )

    # Validation loss (dashed Vermilion — grayscale distinguishable)
    if len(val_loss_pts) >= 2:
        vpts: List[float] = []
        for ep, v in val_loss_pts:
            vpts.extend([_map_x(ep), _map_y(v)])
        d.add(PolyLine(vpts, strokeColor=_pc.COLOR_VERMILION, strokeWidth=1.45, strokeDashArray=[4, 2]))
    if len(val_loss_pts) <= 20:
        for ep, v in val_loss_pts:
            d.add(
                Circle(
                    _map_x(ep),
                    _map_y(v),
                    2.0,
                    fillColor=_pc.COLOR_VERMILION,
                    strokeColor=_pc.COLOR_WHITE,
                    strokeWidth=0.4,
                )
            )

    # Framed legend (top-right, exact measured width for Turkish & English labels)
    leg_fs = 6.2
    swatch_w = 11.0
    leg_gap = 10.0
    leg_entries: List[Tuple[str, Any, Optional[List[int]]]] = []
    if loss_pts:
        leg_entries.append(("eğitim kaybı" if is_tr else "train loss", _pc.COLOR_OXFORD_BLUE, None))
    if val_loss_pts:
        leg_entries.append(("doğrulama kaybı" if is_tr else "val loss", _pc.COLOR_VERMILION, [4, 2]))

    if leg_entries:
        entry_widths = [
            swatch_w + 3.0 + _pc.measure_text(lbl_txt, _pc.FONT_SANS, leg_fs)
            for lbl_txt, _, _ in leg_entries
        ]
        leg_w = sum(entry_widths) + leg_gap * max(0, len(leg_entries) - 1) + 12.0
        leg_h = 14.0
        leg_x = draw_w - pad_r - leg_w
        leg_y = draw_h - 19.0
        d.add(
            Rect(
                leg_x,
                leg_y,
                leg_w,
                leg_h,
                rx=1.5,
                ry=1.5,
                fillColor=_pc.COLOR_WHITE,
                strokeColor=_pc.COLOR_RULE_LIGHT,
                strokeWidth=0.6,
            )
        )
        cx = leg_x + 6.0
        for (lbl_txt, col, dash), ew in zip(leg_entries, entry_widths):
            line_kwargs: Dict[str, Any] = {"strokeColor": col, "strokeWidth": 1.5}
            if dash:
                line_kwargs["strokeDashArray"] = dash
            d.add(Line(cx, leg_y + 7.0, cx + swatch_w, leg_y + 7.0, **line_kwargs))
            d.add(
                String(
                    cx + swatch_w + 3.0,
                    leg_y + 4.5,
                    lbl_txt,
                    fontName=_pc.FONT_SANS,
                    fontSize=leg_fs,
                    fillColor=_pc.COLOR_CHARCOAL,
                )
            )
            cx += ew + leg_gap

    return d


# ---------------------------------------------------------------------------
# Figure 3: Horizontal Cluster Distribution Bar Chart
# ---------------------------------------------------------------------------

def _normalize_cluster_bars(
    cluster_labels: Sequence[Dict[str, Any]],
    lang: str = "en",
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Parse cluster assignment rows into clean bar specs ordered as
    non-noise clusters first, Noise (-1) last. Caps cleanly at 15 bars
    while preserving exact total counts. Returns (bars, omitted_clusters).
    """
    is_tr = _pc.normalize_lang(lang) == "tr"
    non_noise: List[Dict[str, Any]] = []
    noise_item: Optional[Dict[str, Any]] = None

    for item in cluster_labels:
        if not isinstance(item, dict):
            continue
        raw_cnt = item.get("count")
        cnt_f = _pc.to_finite_float(raw_cnt)
        if cnt_f is None or cnt_f < 0:
            continue
        count = int(round(cnt_f))
        raw_cid = item.get("cluster_id")
        cid: Optional[int] = None
        if raw_cid is not None:
            try:
                cid = int(raw_cid)
            except Exception:
                cid = None

        raw_lbl = str(item.get("label") or "").strip()
        raw_lower = raw_lbl.lower()
        if raw_lower.startswith("cluster "):
            stripped_lower = raw_lower[len("cluster "):].strip()
        elif raw_lower.startswith("küme "):
            stripped_lower = raw_lower[len("küme "):].strip()
        else:
            stripped_lower = raw_lower

        if isinstance(item.get("is_noise"), bool):
            is_noise = item["is_noise"]
        else:
            is_noise = (
                (cid == -1)
                or stripped_lower in ("noise", "noise (-1)", "gürültü", "gürültü (-1)")
                or stripped_lower.endswith(".noise")
            )

        if is_noise:
            if not raw_lbl or stripped_lower in ("noise (-1)", "noise", "gürültü (-1)", "gürültü"):
                lbl = "Gürültü (-1)" if is_tr else "Noise (-1)"
            elif is_tr and raw_lbl.startswith("Cluster "):
                lbl = "Küme " + raw_lbl[len("Cluster "):]
            else:
                lbl = raw_lbl
        elif not raw_lbl:
            lbl = (f"Küme {cid}" if is_tr else f"Cluster {cid}") if cid is not None else "—"
        elif is_tr and raw_lbl.startswith("Cluster "):
            lbl = "Küme " + raw_lbl[len("Cluster "):]
        else:
            lbl = raw_lbl

        ratio_f = _pc.to_finite_float(item.get("ratio"))
        entry = {
            "cluster_id": cid,
            "label": lbl,
            "count": count,
            "ratio": ratio_f,
            "is_noise": is_noise,
        }
        if is_noise:
            if noise_item is None:
                noise_item = entry
            else:
                noise_item["count"] += count
                if noise_item["label"] != lbl:
                    noise_item["label"] = "Gürültü (-1)" if is_tr else "Noise (-1)"
                if noise_item["ratio"] is not None and ratio_f is not None:
                    noise_item["ratio"] += ratio_f
                else:
                    noise_item["ratio"] = None
        else:
            non_noise.append(entry)

    # Sort non-noise numerically when cluster IDs are present
    if non_noise and all(b["cluster_id"] is not None for b in non_noise):
        non_noise.sort(key=lambda b: int(b["cluster_id"]))

    total_count = sum(b["count"] for b in non_noise) + (noise_item["count"] if noise_item else 0)
    if total_count <= 0:
        return [], 0

    omitted = 0
    max_non_noise = 14 if noise_item is not None else 15
    if len(non_noise) > max_non_noise:
        # Keep largest (max_non_noise - 1) clusters and aggregate remainder into "Other"
        keep_n = max_non_noise - 1
        by_size = sorted(enumerate(non_noise), key=lambda pair: (-pair[1]["count"], pair[0]))
        keep_idx = {idx for idx, _ in by_size[:keep_n]}
        kept = [b for idx, b in enumerate(non_noise) if idx in keep_idx]
        dropped = [b for idx, b in enumerate(non_noise) if idx not in keep_idx]
        omitted = len(dropped)
        other_cnt = sum(b["count"] for b in dropped)
        other_lbl = f"Diğer ({omitted} küme)" if is_tr else f"Other ({omitted} clusters)"
        kept.append({
            "cluster_id": None,
            "label": other_lbl,
            "count": other_cnt,
            "ratio": None,
            "is_noise": False,
            "is_other": True,
        })
        non_noise = kept

    bars = list(non_noise)
    if noise_item is not None:
        bars.append(noise_item)

    for b in bars:
        if b["ratio"] is None:
            b["ratio"] = float(b["count"]) / float(total_count)
        b["pct"] = max(0.0, float(b["ratio"]) * 100.0)
        b["annot"] = f"{b['count']:,} ({b['pct']:.1f}%)"

    return bars, omitted


def build_cluster_distribution_chart(
    cluster_labels: Sequence[Dict[str, Any]],
    max_width: float = _pc.CONTENT_WIDTH,
    lang: str = "en",
) -> Optional[Drawing]:
    """
    Build a horizontal academic bar chart showing sample count & percentage
    for each cluster (`Cluster 0`, `Cluster 1`, ..., `Noise (-1)` in muted slate).
    Auto-sizes height cleanly and handles 1..15+ clusters without clipping.
    """
    if not _pc.REPORTLAB_AVAILABLE or not isinstance(cluster_labels, (list, tuple)) or not cluster_labels:
        return None
    _pc.register_unicode_fonts()

    bars, omitted = _normalize_cluster_bars(cluster_labels, lang=lang)
    if not bars:
        return None

    n_bars = len(bars)
    is_tr = _pc.normalize_lang(lang) == "tr"
    draw_w = float(max_width)
    draw_h = min(200.0, max(92.0, 42.0 + n_bars * 18.0))

    label_fs = 6.5 if n_bars <= 10 else 5.9
    annot_fs = 6.3 if n_bars <= 10 else 5.8

    max_lbl_w = max(_pc.measure_text(b["label"], _pc.FONT_SANS_BOLD, label_fs) for b in bars)
    pad_l = min(132.0, max(66.0, max_lbl_w + 14.0))

    max_annot_w = max(_pc.measure_text(b["annot"], _pc.FONT_MONO, annot_fs) for b in bars)
    pad_r = min(110.0, max(64.0, max_annot_w + 14.0))

    pad_t = 18.0
    pad_b = 24.0
    plot_w = max(80.0, draw_w - pad_l - pad_r)
    plot_h = max(46.0, draw_h - pad_t - pad_b)

    max_cnt = max(b["count"] for b in bars)
    x_max = float(max_cnt) if max_cnt > 0 else 1.0

    d = Drawing(draw_w, draw_h)
    d.add(
        Rect(
            0,
            0,
            draw_w,
            draw_h,
            rx=2,
            ry=2,
            fillColor=_pc.COLOR_WHITE,
            strokeColor=_pc.COLOR_RULE_LIGHT,
            strokeWidth=0.65,
        )
    )

    # Top title hint
    total_samples = sum(b["count"] for b in bars)
    header_lbl = (
        f"Örnek Dağılımı (N = {total_samples:,})"
        if is_tr
        else f"Sample Distribution (N = {total_samples:,})"
    )
    if omitted > 0:
        header_lbl += f" — ilk {n_bars - (1 if bars[-1].get('is_noise') else 0) - 1} küme" if is_tr else f" — {omitted} grouped"
    d.add(
        String(
            pad_l,
            draw_h - 12.0,
            header_lbl,
            fontName=_pc.FONT_SERIF_BOLD,
            fontSize=7.2,
            fillColor=_pc.COLOR_INK,
        )
    )

    # Subtle vertical dashed gridlines & X ticks (0 .. max)
    n_ticks = 4
    tick_vals = sorted({int(round((i / float(n_ticks)) * x_max)) for i in range(n_ticks + 1)})
    for tv in tick_vals:
        px = pad_l + (float(tv) / x_max) * plot_w
        if tv > 0:
            d.add(
                Line(
                    px,
                    pad_b,
                    px,
                    pad_b + plot_h,
                    strokeColor=_pc.COLOR_RULE_LIGHT,
                    strokeWidth=0.5,
                    strokeDashArray=[2, 2],
                )
            )
        d.add(Line(px, pad_b - 3.0, px, pad_b, strokeColor=_pc.COLOR_INK, strokeWidth=0.6))
        d.add(
            String(
                px,
                pad_b - 10.5,
                f"{tv:,}",
                fontName=_pc.FONT_MONO,
                fontSize=5.9,
                fillColor=_pc.COLOR_CHARCOAL,
                textAnchor="middle",
            )
        )

    # Horizontal bars (top bar = index 0)
    slot_h = plot_h / float(n_bars)
    bar_h = min(16.0, max(5.5, slot_h * 0.64))
    color_cursor = 0

    for idx, b in enumerate(bars):
        cy = pad_b + plot_h - (idx + 0.5) * slot_h
        by = cy - bar_h / 2.0
        bw = (float(b["count"]) / x_max) * plot_w

        if b.get("is_noise"):
            bar_col = _pc.hex_color(_NOISE_SLATE_HEX)
        elif b.get("is_other"):
            bar_col = _pc.COLOR_RULE
        else:
            bar_col = _pc.hex_color(_CLUSTER_WAVEFORM_COLORS[color_cursor % len(_CLUSTER_WAVEFORM_COLORS)])
            color_cursor += 1

        if bw > 0.4:
            d.add(
                Rect(
                    pad_l,
                    by,
                    bw,
                    bar_h,
                    rx=0.8,
                    ry=0.8,
                    fillColor=bar_col,
                    strokeColor=_pc.COLOR_INK,
                    strokeWidth=0.25,
                )
            )

        # Left category label
        fit_lbl = _pc.fit_text_to_width(b["label"], _pc.FONT_SANS_BOLD, label_fs, pad_l - 10.0)
        d.add(
            String(
                pad_l - 5.5,
                cy - label_fs * 0.34,
                fit_lbl,
                fontName=_pc.FONT_SANS_BOLD,
                fontSize=label_fs,
                fillColor=_pc.COLOR_MUTED if b.get("is_noise") else _pc.COLOR_INK,
                textAnchor="end",
            )
        )

        # Value annotation cleanly to the right of each bar
        d.add(
            String(
                pad_l + bw + 4.5,
                cy - annot_fs * 0.34,
                b["annot"],
                fontName=_pc.FONT_MONO,
                fontSize=annot_fs,
                fillColor=_pc.COLOR_CHARCOAL,
                textAnchor="start",
            )
        )

    # Crisp left & bottom COLOR_INK spines
    d.add(Line(pad_l, pad_b, pad_l + plot_w, pad_b, strokeColor=_pc.COLOR_INK, strokeWidth=0.85))
    d.add(Line(pad_l, pad_b, pad_l, pad_b + plot_h, strokeColor=_pc.COLOR_INK, strokeWidth=0.85))

    x_axis_lbl = "Örnek Sayısı" if is_tr else "Sample Count"
    d.add(
        String(
            pad_l + plot_w / 2.0,
            5.0,
            x_axis_lbl,
            fontName=_pc.FONT_SERIF_BOLD,
            fontSize=6.8,
            fillColor=_pc.COLOR_INK,
            textAnchor="middle",
        )
    )

    return d


# ---------------------------------------------------------------------------
# Figure 4: Colorblind-Safe Cluster Mean Waveforms Chart
# ---------------------------------------------------------------------------

_VALID_WAVEFORM_STATS: Tuple[str, ...] = ("mean", "median", "mode")


def _normalize_waveform_stats(stats: Optional[Sequence[str]] = None) -> Tuple[str, ...]:
    """Return canonical non-empty ordered subset of ('mean', 'median', 'mode')."""
    if stats is None:
        return ("mean",)
    if isinstance(stats, str):
        raw_items = [tok.strip().lower() for tok in stats.split(",") if tok.strip()]
    else:
        raw_items = [str(tok or "").strip().lower() for tok in stats if str(tok or "").strip()]
    picked = set(raw_items)
    ordered = tuple(k for k in _VALID_WAVEFORM_STATS if k in picked)
    return ordered if ordered else ("mean",)


def _alpha_color(col: Any, alpha: float) -> Any:
    try:
        return Color(float(col.red), float(col.green), float(col.blue), alpha=float(alpha))
    except Exception:
        return col


def _extract_waveform_series(
    profiles_info: Dict[str, Any],
    lang: str = "en",
    max_series: Optional[int] = None,
    stats: Optional[Sequence[str]] = None,
    show_std: bool = False,
) -> List[Dict[str, Any]]:
    """
    Extract plottable cluster waveform entries from `cluster_signal_profiles`.
    Each entry dict contains:
      - `label`: localized cluster label
      - `sample_count`: Optional[int]
      - `curves`: Dict[str, List[Tuple[float, float]]] for active stats (mean/median/mode)
      - `std_band`: Optional[Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]] (upper, lower)
    """
    if not isinstance(profiles_info, dict) or not profiles_info.get("available"):
        return []
    raw_profiles = profiles_info.get("profiles")
    if not isinstance(raw_profiles, list) or not raw_profiles:
        return []

    active_stats = _normalize_waveform_stats(stats)
    raw_x = profiles_info.get("x_axis_indices")
    sig_len_val = _pc.to_finite_float(profiles_info.get("signal_length"))
    sig_len = int(sig_len_val) if (sig_len_val is not None and sig_len_val > 1) else None
    is_tr = _pc.normalize_lang(lang) == "tr"

    def _to_pts(wf: Any) -> List[Tuple[float, float]]:
        if not isinstance(wf, list) or not wf:
            return []
        pts: List[Tuple[float, float]] = []
        use_raw_x = isinstance(raw_x, list) and len(raw_x) == len(wf)
        for i, y_raw in enumerate(wf):
            yv = _pc.to_finite_float(y_raw)
            if yv is None:
                continue
            if use_raw_x:
                xv = _pc.to_finite_float(raw_x[i])
                if xv is None:
                    xv = float(i)
            elif sig_len is not None and len(wf) > 1 and len(wf) != sig_len:
                xv = i * (float(sig_len - 1) / float(len(wf) - 1))
            else:
                xv = float(i)
            pts.append((xv, yv))
        return pts

    series: List[Dict[str, Any]] = []
    non_noise_idx = 0
    for p in raw_profiles:
        if max_series is not None and len(series) >= max_series:
            break
        if not isinstance(p, dict):
            continue

        curves: Dict[str, List[Tuple[float, float]]] = {}
        for st in active_stats:
            key = "median_waveform" if st == "median" else ("mode_waveform" if st == "mode" else "mean_waveform")
            pts = _to_pts(p.get(key))
            if pts:
                curves[st] = pts
        if not curves:
            fallback_pts = _to_pts(p.get("mean_waveform"))
            if fallback_pts:
                curves["mean"] = fallback_pts
        if not curves:
            continue

        std_band: Optional[Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]] = None
        if show_std:
            mean_wf = p.get("mean_waveform")
            std_wf = p.get("std_waveform")
            if isinstance(mean_wf, list) and isinstance(std_wf, list) and len(mean_wf) == len(std_wf) and len(mean_wf) >= 2:
                use_raw_x = isinstance(raw_x, list) and len(raw_x) == len(mean_wf)
                up_pts: List[Tuple[float, float]] = []
                lo_pts: List[Tuple[float, float]] = []
                for i, (m_raw, s_raw) in enumerate(zip(mean_wf, std_wf)):
                    mv = _pc.to_finite_float(m_raw)
                    sv = _pc.to_finite_float(s_raw)
                    if mv is None or sv is None:
                        continue
                    sv = max(0.0, sv)
                    if use_raw_x:
                        xv = _pc.to_finite_float(raw_x[i])
                        if xv is None:
                            xv = float(i)
                    elif sig_len is not None and len(mean_wf) > 1 and len(mean_wf) != sig_len:
                        xv = i * (float(sig_len - 1) / float(len(mean_wf) - 1))
                    else:
                        xv = float(i)
                    up_pts.append((xv, mv + sv))
                    lo_pts.append((xv, mv - sv))
                if len(up_pts) >= 2:
                    std_band = (up_pts, lo_pts)

        raw_lbl = str(p.get("label") or "").strip()
        is_noise = bool(
            p.get("is_noise", False)
            or p.get("cluster_id") == -1
            or raw_lbl.lower() in ("noise", "noise (-1)", "gürültü", "gürültü (-1)")
        )
        if raw_lbl:
            lbl = raw_lbl
        elif is_noise:
            lbl = "Noise (-1)"
        else:
            lbl = f"Cluster {p.get('cluster_id', len(series))}"

        if is_tr:
            if lbl.lower() in ("noise (-1)", "noise", "gürültü (-1)", "gürültü"):
                lbl = "Gürültü (-1)"
            elif lbl.startswith("Cluster "):
                lbl = "Küme " + lbl[len("Cluster "):]

        if is_noise:
            color_idx = -1
            color_hex = _NOISE_SLATE_HEX
        else:
            color_idx = non_noise_idx
            color_hex = _CLUSTER_WAVEFORM_COLORS[color_idx % len(_CLUSTER_WAVEFORM_COLORS)]
            non_noise_idx += 1

        sc_raw = p.get("sample_count")
        try:
            sc_int: Optional[int] = int(sc_raw) if sc_raw is not None else None
        except Exception:
            sc_int = None
        series.append({
            "label": lbl,
            "sample_count": sc_int,
            "is_noise": is_noise,
            "color_idx": color_idx,
            "color_hex": color_hex,
            "curves": curves,
            "std_band": std_band,
        })

    return series


def _resolve_waveform_series_style(
    item: Dict[str, Any],
    fallback_color_idx: int = 0,
) -> Tuple[Any, Optional[List[float]]]:
    """Resolve ReportLab stroke Color and dash pattern (noise -> solid `#64748b`, valid -> non-noise palette)."""
    if item.get("is_noise"):
        return _pc.hex_color(_NOISE_SLATE_HEX), None
    c_idx = item.get("color_idx")
    idx = int(c_idx) if isinstance(c_idx, int) and c_idx >= 0 else max(0, int(fallback_color_idx))
    c_hex = str(item.get("color_hex") or _CLUSTER_WAVEFORM_COLORS[idx % len(_CLUSTER_WAVEFORM_COLORS)])
    dash = _CLUSTER_WAVEFORM_DASHES[idx % len(_CLUSTER_WAVEFORM_DASHES)]
    return _pc.hex_color(c_hex), dash


def _index_waveform_series_colors(raw_series: Sequence[Dict[str, Any]]) -> List[Tuple[int, Dict[str, Any]]]:
    """Pair each series item with its dedicated non-noise palette index (-1 for noise)."""
    indexed: List[Tuple[int, Dict[str, Any]]] = []
    non_noise_idx = 0
    for item in raw_series:
        if item.get("is_noise"):
            indexed.append((-1, item))
        else:
            c_idx = item.get("color_idx")
            if isinstance(c_idx, int) and c_idx >= 0:
                idx = c_idx
                non_noise_idx = max(non_noise_idx, idx + 1)
            else:
                idx = non_noise_idx
                non_noise_idx += 1
            indexed.append((idx, item))
    return indexed


def _collect_series_xy(series_items: Sequence[Dict[str, Any]]) -> Tuple[List[float], List[float]]:
    all_x: List[float] = []
    all_y: List[float] = []
    for item in series_items:
        for pts in (item.get("curves") or {}).values():
            for xv, yv in pts:
                all_x.append(xv)
                all_y.append(yv)
        band = item.get("std_band")
        if band is not None:
            for xv, yv in band[0]:
                all_x.append(xv)
                all_y.append(yv)
            for xv, yv in band[1]:
                all_x.append(xv)
                all_y.append(yv)
    return all_x, all_y


def _waveform_style_key_text(active_stats: Tuple[str, ...], show_std: bool, lang: str) -> str:
    if len(active_stats) <= 1 and not show_std:
        return ""
    is_tr = _pc.normalize_lang(lang) == "tr"
    parts: List[str] = []
    multi = len(active_stats) > 1
    if "mean" in active_stats:
        parts.append("Mean: düz" if is_tr else "Mean: solid")
    if "median" in active_stats:
        parts.append(("Median: kesikli" if is_tr else "Median: dashed") if multi else ("Median: düz" if is_tr else "Median: solid"))
    if "mode" in active_stats:
        parts.append(("Mode: noktalı" if is_tr else "Mode: dotted") if multi else ("Mode: düz" if is_tr else "Mode: solid"))
    if show_std:
        parts.append("±1σ: taralı bant" if is_tr else "±1σ: shaded band")
    return "  ·  ".join(parts)


def _draw_std_band(
    d: Drawing,
    band: Tuple[List[Tuple[float, float]], List[Tuple[float, float]]],
    col: Any,
    map_x: Any,
    map_y: Any,
    fill_alpha: float = 0.14,
    stroke_alpha: float = 0.45,
) -> None:
    up_pts, lo_pts = band
    if len(up_pts) < 2 or len(lo_pts) < 2:
        return
    poly_pts: List[float] = []
    up_flat: List[float] = []
    lo_flat: List[float] = []
    for xv, yv in up_pts:
        mx, my = map_x(xv), map_y(yv)
        poly_pts.extend([mx, my])
        up_flat.extend([mx, my])
    for xv, yv in reversed(lo_pts):
        poly_pts.extend([map_x(xv), map_y(yv)])
    for xv, yv in lo_pts:
        lo_flat.extend([map_x(xv), map_y(yv)])

    d.add(
        Polygon(
            poly_pts,
            fillColor=_alpha_color(col, fill_alpha),
            strokeColor=None,
            strokeWidth=0,
        )
    )
    bnd_col = _alpha_color(col, stroke_alpha)
    d.add(PolyLine(up_flat, strokeColor=bnd_col, strokeWidth=0.55, strokeDashArray=[2.5, 2.0]))
    d.add(PolyLine(lo_flat, strokeColor=bnd_col, strokeWidth=0.55, strokeDashArray=[2.5, 2.0]))


def _draw_stat_curves(
    d: Drawing,
    curves: Dict[str, List[Tuple[float, float]]],
    active_stats: Tuple[str, ...],
    col: Any,
    base_dash: Any,
    map_x: Any,
    map_y: Any,
    base_width: float = 1.2,
) -> None:
    multi = len(active_stats) > 1
    for st in active_stats:
        pts = curves.get(st)
        if not pts:
            continue
        if multi:
            dash = [4.0, 2.0] if st == "median" else ([1.2, 2.0] if st == "mode" else None)
            width = base_width if st == "mean" else max(0.85, base_width - 0.15)
        else:
            dash = base_dash
            width = base_width
        if len(pts) >= 2:
            flat_pts: List[float] = []
            for xv, yv in pts:
                flat_pts.extend([map_x(xv), map_y(yv)])
            pl_kwargs: Dict[str, Any] = {"strokeColor": col, "strokeWidth": width}
            if dash:
                pl_kwargs["strokeDashArray"] = dash
            d.add(PolyLine(flat_pts, **pl_kwargs))
        else:
            xv, yv = pts[0]
            d.add(Circle(map_x(xv), map_y(yv), 1.8, fillColor=col, strokeColor=_pc.COLOR_WHITE, strokeWidth=0.35))


def _pad_y_bounds(y_min_raw: float, y_max_raw: float) -> Tuple[float, float]:
    if abs(y_max_raw - y_min_raw) < 1e-12:
        pad_val = max(abs(y_min_raw) * 0.15, 0.05)
        return y_min_raw - pad_val, y_max_raw + pad_val
    margin_y = (y_max_raw - y_min_raw) * 0.08
    return y_min_raw - margin_y, y_max_raw + margin_y


def _build_waveform_grid_chunk_drawing(
    chunk_items: Sequence[Tuple[int, Dict[str, Any]]],
    x_bounds: Tuple[float, float],
    global_y_bounds: Tuple[float, float],
    max_width: float = _pc.CONTENT_WIDTH,
    lang: str = "en",
    grid_cols: int = 2,
    shared_y: bool = True,
    active_stats: Tuple[str, ...] = ("mean",),
    show_std: bool = False,
) -> Optional[Drawing]:
    """Render a single page-safe Drawing containing a `grid_cols`-column grid of cluster waveform cards."""
    if not _pc.REPORTLAB_AVAILABLE or not chunk_items:
        return None
    _pc.register_unicode_fonts()

    cols = max(1, min(8, int(grid_cols or 2)))
    n_items = len(chunk_items)
    n_rows = int(math.ceil(n_items / float(cols)))

    style_key_txt = _waveform_style_key_text(active_stats, show_std, lang)
    style_key_h = 11.5 if style_key_txt else 0.0

    draw_w = float(max_width)
    outer_pad = 6.0
    gap_x = 6.0 if cols <= 4 else 4.0
    gap_y = 6.0
    avail_w = max(80.0, draw_w - 2 * outer_pad)
    cell_w = (avail_w - max(0, cols - 1) * gap_x) / float(cols)
    cell_h = 104.0 if cols <= 3 else (92.0 if cols <= 5 else 82.0)

    draw_h = 2 * outer_pad + style_key_h + n_rows * cell_h + max(0, n_rows - 1) * gap_y

    x_min_raw, x_max_raw = x_bounds
    if abs(x_max_raw - x_min_raw) < 1e-12:
        x_min, x_max = x_min_raw - 0.5, x_max_raw + 0.5
    else:
        x_min, x_max = x_min_raw, x_max_raw
    x_span = max(1e-12, x_max - x_min)

    d = Drawing(draw_w, draw_h)
    d.add(
        Rect(
            0,
            0,
            draw_w,
            draw_h,
            rx=2,
            ry=2,
            fillColor=_pc.COLOR_WHITE,
            strokeColor=_pc.COLOR_RULE_LIGHT,
            strokeWidth=0.6,
        )
    )

    if style_key_txt:
        d.add(
            String(
                draw_w / 2.0,
                draw_h - outer_pad - 7.5,
                style_key_txt,
                fontName=_pc.FONT_SANS,
                fontSize=5.8,
                fillColor=_pc.COLOR_CHARCOAL,
                textAnchor="middle",
            )
        )

    title_fs = 6.2 if cols <= 3 else (5.5 if cols <= 5 else 4.9)
    tick_fs = 5.3 if cols <= 3 else (4.7 if cols <= 5 else 4.2)
    swatch_w = 10.0 if cols <= 4 else 7.0
    hdr_h = 13.5 if cols <= 4 else 11.5
    c_pad_l = 28.0 if cols <= 3 else (23.0 if cols <= 5 else 19.0)
    c_pad_r = 6.0 if cols <= 4 else 4.0
    c_pad_b = 14.0 if cols <= 4 else 12.0
    c_pad_t = hdr_h + 4.0

    non_noise_cursor = 0
    for local_idx, (orig_idx, item) in enumerate(chunk_items):
        lbl = item["label"]
        sample_cnt = item.get("sample_count")
        curves = item.get("curves") or {}
        std_band = item.get("std_band")

        row_i = local_idx // cols
        col_i = local_idx % cols
        cx = outer_pad + col_i * (cell_w + gap_x)
        cy = draw_h - outer_pad - style_key_h - (row_i + 1) * cell_h - row_i * gap_y

        if item.get("is_noise"):
            col, dash = _pc.hex_color(_NOISE_SLATE_HEX), None
        else:
            fallback_idx = orig_idx if (isinstance(orig_idx, int) and orig_idx >= 0) else non_noise_cursor
            col, dash = _resolve_waveform_series_style(item, fallback_idx)
            non_noise_cursor += 1

        # Card frame + subtle header strip
        d.add(
            Rect(
                cx,
                cy,
                cell_w,
                cell_h,
                rx=1.8,
                ry=1.8,
                fillColor=_pc.COLOR_WHITE,
                strokeColor=_pc.COLOR_RULE_LIGHT,
                strokeWidth=0.55,
            )
        )
        hdr_y = cy + cell_h - hdr_h
        d.add(
            Rect(
                cx + 0.3,
                hdr_y,
                cell_w - 0.6,
                hdr_h - 0.3,
                rx=1.2,
                ry=1.2,
                fillColor=_pc.COLOR_ABSTRACT_BG,
                strokeColor=None,
            )
        )
        d.add(Line(cx + 0.3, hdr_y, cx + cell_w - 0.3, hdr_y, strokeColor=_pc.COLOR_RULE_LIGHT, strokeWidth=0.45))

        # Swatch + cluster title
        sw_x = cx + 4.5
        sw_y = hdr_y + hdr_h / 2.0
        sw_kwargs: Dict[str, Any] = {"strokeColor": col, "strokeWidth": 1.4}
        if dash and len(active_stats) <= 1:
            sw_kwargs["strokeDashArray"] = dash
        d.add(Line(sw_x, sw_y, sw_x + swatch_w, sw_y, **sw_kwargs))

        full_title = f"{lbl} (n={sample_cnt:,})" if sample_cnt is not None else lbl
        title_avail = max(16.0, cell_w - (swatch_w + 11.0))
        fit_title = _pc.fit_text_to_width(full_title, _pc.FONT_SANS_BOLD, title_fs, title_avail)
        d.add(
            String(
                sw_x + swatch_w + 3.0,
                sw_y - title_fs * 0.34,
                fit_title,
                fontName=_pc.FONT_SANS_BOLD,
                fontSize=title_fs,
                fillColor=_pc.COLOR_INK,
            )
        )

        # Plot bounds
        plot_x = cx + c_pad_l
        plot_y = cy + c_pad_b
        plot_w = max(18.0, cell_w - c_pad_l - c_pad_r)
        plot_h = max(18.0, cell_h - c_pad_t - c_pad_b)

        if shared_y:
            y_min, y_max = global_y_bounds
        else:
            _, cell_ys = _collect_series_xy([item])
            y_min, y_max = _pad_y_bounds(min(cell_ys), max(cell_ys))
        y_span = max(1e-12, y_max - y_min)

        def _mx(xv: float) -> float:
            return plot_x + ((xv - x_min) / x_span) * plot_w

        def _my(yv: float) -> float:
            return plot_y + ((yv - y_min) / y_span) * plot_h

        # Horizontal dashed gridlines & 3 Y ticks (bottom, mid, top)
        n_yt = 3
        for ti in range(n_yt):
            frac = ti / float(n_yt - 1)
            yv = y_min + frac * y_span
            py = plot_y + frac * plot_h
            if ti > 0:
                d.add(
                    Line(
                        plot_x,
                        py,
                        plot_x + plot_w,
                        py,
                        strokeColor=_pc.COLOR_RULE_LIGHT,
                        strokeWidth=0.4,
                        strokeDashArray=[1.8, 1.8],
                    )
                )
            d.add(Line(plot_x - 2.0, py, plot_x, py, strokeColor=_pc.COLOR_INK, strokeWidth=0.45))
            tlbl = f"{yv:.1e}" if (abs(yv) > 0 and (abs(yv) < 1e-3 or abs(yv) >= 1e4)) else f"{yv:.3g}"
            d.add(
                String(
                    plot_x - 3.2,
                    py - tick_fs * 0.34,
                    tlbl,
                    fontName=_pc.FONT_MONO,
                    fontSize=tick_fs,
                    fillColor=_pc.COLOR_CHARCOAL,
                    textAnchor="end",
                )
            )

        # X ticks (start, mid, end)
        n_xt = 3 if cols <= 4 else 2
        if abs(x_max_raw - x_min_raw) < 1e-12:
            xt_vals = [x_min_raw]
        else:
            xt_vals = [x_min_raw + (i / float(n_xt - 1)) * (x_max_raw - x_min_raw) for i in range(n_xt)]
        seen_xt: set = set()
        for xt in xt_vals:
            xt_lbl = str(int(round(xt))) if (abs(xt - round(xt)) < 1e-6 or (x_max_raw - x_min_raw) >= 10) else f"{xt:.2g}"
            if xt_lbl in seen_xt:
                continue
            seen_xt.add(xt_lbl)
            px = _mx(xt)
            d.add(Line(px, plot_y - 2.0, px, plot_y, strokeColor=_pc.COLOR_INK, strokeWidth=0.45))
            d.add(
                String(
                    px,
                    plot_y - tick_fs - 3.0,
                    xt_lbl,
                    fontName=_pc.FONT_MONO,
                    fontSize=tick_fs,
                    fillColor=_pc.COLOR_CHARCOAL,
                    textAnchor="middle",
                )
            )

        # Spines
        d.add(Line(plot_x, plot_y, plot_x + plot_w, plot_y, strokeColor=_pc.COLOR_INK, strokeWidth=0.65))
        d.add(Line(plot_x, plot_y, plot_x, plot_y + plot_h, strokeColor=_pc.COLOR_INK, strokeWidth=0.65))

        # ±1σ shaded band underneath curves
        if show_std and std_band is not None:
            _draw_std_band(d, std_band, col, _mx, _my, fill_alpha=0.15, stroke_alpha=0.45)

        # Active stat waveform curves
        _draw_stat_curves(d, curves, active_stats, col, dash, _mx, _my, base_width=1.15)

    return d


def build_cluster_mean_waveforms_grid_drawings(
    profiles_info: Dict[str, Any],
    max_width: float = _pc.CONTENT_WIDTH,
    lang: str = "en",
    grid_cols: int = 2,
    shared_y: bool = True,
    max_rows_per_drawing: int = 4,
    stats: Optional[Sequence[str]] = None,
    show_std: bool = False,
) -> List[Drawing]:
    """
    Build one or more page-safe ReportLab Drawings showing all plottable cluster
    waveforms (selected mean/median/mode + optional ±1σ band) in a `grid_cols`-column
    grid (clamped 1..8), chunked by `grid_cols * max_rows_per_drawing`.
    """
    if not _pc.REPORTLAB_AVAILABLE:
        return []
    active_stats = _normalize_waveform_stats(stats)
    raw_series = _extract_waveform_series(
        profiles_info,
        lang=lang,
        max_series=None,
        stats=active_stats,
        show_std=bool(show_std),
    )
    if not raw_series:
        return []

    cols = max(1, min(8, int(grid_cols or 2)))
    max_rows = max(1, int(max_rows_per_drawing or 4))
    per_chunk = cols * max_rows

    all_x, all_y = _collect_series_xy(raw_series)
    x_bounds = (min(all_x), max(all_x))
    global_y_bounds = _pad_y_bounds(min(all_y), max(all_y))

    indexed = _index_waveform_series_colors(raw_series)
    drawings: List[Drawing] = []
    for start in range(0, len(indexed), per_chunk):
        chunk = indexed[start : start + per_chunk]
        drw = _build_waveform_grid_chunk_drawing(
            chunk,
            x_bounds=x_bounds,
            global_y_bounds=global_y_bounds,
            max_width=max_width,
            lang=lang,
            grid_cols=cols,
            shared_y=shared_y,
            active_stats=active_stats,
            show_std=bool(show_std),
        )
        if drw is not None:
            drawings.append(drw)
    return drawings


def build_cluster_mean_waveforms_chart(
    profiles_info: Dict[str, Any],
    max_width: float = _pc.CONTENT_WIDTH,
    lang: str = "en",
    layout: str = "overlay",
    grid_cols: int = 2,
    shared_y: bool = True,
    stats: Optional[Sequence[str]] = None,
    show_std: bool = False,
) -> Optional[Drawing]:
    """
    Build a publication-grade ReportLab vector chart showing cluster signal waveforms
    (selectable mean/median/mode + optional ±1σ band).
      - layout="overlay": up to 10 clusters overlaid on a single chart with
        colorblind-safe palette + dash patterns and wrapped top legend.
      - layout="grid": `grid_cols`-column grid of subplot cards (1..8 cols) with
        shared or per-cluster Y-axis scaling.
    """
    if not _pc.REPORTLAB_AVAILABLE or not isinstance(profiles_info, dict) or not profiles_info.get("available"):
        return None
    _pc.register_unicode_fonts()

    active_stats = _normalize_waveform_stats(stats)
    norm_layout = str(layout or "overlay").strip().lower()
    if norm_layout == "grid":
        raw_series = _extract_waveform_series(
            profiles_info,
            lang=lang,
            max_series=None,
            stats=active_stats,
            show_std=bool(show_std),
        )
        if not raw_series:
            return None
        all_x, all_y = _collect_series_xy(raw_series)
        indexed = _index_waveform_series_colors(raw_series)
        return _build_waveform_grid_chunk_drawing(
            indexed,
            x_bounds=(min(all_x), max(all_x)),
            global_y_bounds=_pad_y_bounds(min(all_y), max(all_y)),
            max_width=max_width,
            lang=lang,
            grid_cols=grid_cols,
            shared_y=shared_y,
            active_stats=active_stats,
            show_std=bool(show_std),
        )

    raw_series = _extract_waveform_series(
        profiles_info,
        lang=lang,
        max_series=10,
        stats=active_stats,
        show_std=bool(show_std),
    )
    if not raw_series:
        return None

    draw_w = float(max_width)
    pad_l = 52.0
    pad_r = 16.0
    pad_b = 30.0
    plot_w = max(80.0, draw_w - pad_l - pad_r)

    # Pre-wrap legend items above the plot area (max 4 per row so curves stay unobstructed)
    leg_fs = 6.0
    swatch_w = 13.0
    swatch_gap = 3.0
    item_gap = 9.0
    max_lbl_w = 88.0
    leg_rows: List[List[Tuple[str, int, float]]] = []
    curr_row: List[Tuple[str, int, float]] = []
    curr_row_w = 0.0
    leg_inner_max_w = max(120.0, plot_w - 10.0)

    for s_idx, item in enumerate(raw_series):
        lbl = item["label"]
        fit_lbl = _pc.fit_text_to_width(lbl, _pc.FONT_SANS, leg_fs, max_lbl_w)
        item_w = swatch_w + swatch_gap + _pc.measure_text(fit_lbl, _pc.FONT_SANS, leg_fs)
        needed = item_w if not curr_row else (item_gap + item_w)
        if curr_row and (len(curr_row) >= 4 or curr_row_w + needed > leg_inner_max_w):
            leg_rows.append(curr_row)
            curr_row = [(fit_lbl, s_idx, item_w)]
            curr_row_w = item_w
        else:
            curr_row.append((fit_lbl, s_idx, item_w))
            curr_row_w += needed
    if curr_row:
        leg_rows.append(curr_row)

    style_key_txt = _waveform_style_key_text(active_stats, bool(show_std), lang)
    style_key_h = 9.5 if style_key_txt else 0.0

    leg_row_h = 10.0
    leg_box_h = len(leg_rows) * leg_row_h + 4.5 + style_key_h
    top_margin = 6.0
    y_lbl_h = 11.5
    pad_t = top_margin + leg_box_h + 3.5 + y_lbl_h + 2.5
    draw_h = max(188.0, pad_t + pad_b + 96.0)
    plot_h = max(60.0, draw_h - pad_t - pad_b)

    all_x, all_y = _collect_series_xy(raw_series)

    x_min_raw, x_max_raw = min(all_x), max(all_x)
    if abs(x_max_raw - x_min_raw) < 1e-12:
        x_min, x_max = x_min_raw - 0.5, x_max_raw + 0.5
    else:
        x_min, x_max = x_min_raw, x_max_raw
    x_span = max(1e-12, x_max - x_min)

    y_min, y_max = _pad_y_bounds(min(all_y), max(all_y))
    y_span = max(1e-12, y_max - y_min)

    def _map_x(xv: float) -> float:
        return pad_l + ((xv - x_min) / x_span) * plot_w

    def _map_y(yv: float) -> float:
        return pad_b + ((yv - y_min) / y_span) * plot_h

    d = Drawing(draw_w, draw_h)
    d.add(
        Rect(
            0,
            0,
            draw_w,
            draw_h,
            rx=2,
            ry=2,
            fillColor=_pc.COLOR_WHITE,
            strokeColor=_pc.COLOR_RULE_LIGHT,
            strokeWidth=0.65,
        )
    )

    is_tr = _pc.normalize_lang(lang) == "tr"
    y_axis_lbl = "Genlik" if is_tr else "Amplitude"
    x_axis_lbl = "Sinyal İndeksi" if is_tr else "Signal Index"

    # Legend box above Y-axis label and plot area
    leg_box_y = draw_h - top_margin - leg_box_h
    d.add(
        Rect(
            pad_l,
            leg_box_y,
            plot_w,
            leg_box_h,
            rx=1.5,
            ry=1.5,
            fillColor=_pc.COLOR_ABSTRACT_BG,
            strokeColor=_pc.COLOR_RULE_LIGHT,
            strokeWidth=0.55,
        )
    )
    for r_idx, row_items in enumerate(leg_rows):
        row_total_w = sum(w for _, _, w in row_items) + item_gap * max(0, len(row_items) - 1)
        cx = pad_l + max(5.0, (plot_w - row_total_w) / 2.0)
        ry_mid = leg_box_y + leg_box_h - 2.25 - (r_idx + 0.5) * leg_row_h
        for fit_lbl, s_idx, item_w in row_items:
            col, dash = _resolve_waveform_series_style(raw_series[s_idx], s_idx)
            line_kwargs: Dict[str, Any] = {"strokeColor": col, "strokeWidth": 1.35}
            if dash and len(active_stats) <= 1:
                line_kwargs["strokeDashArray"] = dash
            d.add(Line(cx, ry_mid, cx + swatch_w, ry_mid, **line_kwargs))
            d.add(
                String(
                    cx + swatch_w + swatch_gap,
                    ry_mid - 2.0,
                    fit_lbl,
                    fontName=_pc.FONT_SANS,
                    fontSize=leg_fs,
                    fillColor=_pc.COLOR_CHARCOAL,
                )
            )
            cx += item_w + item_gap

    if style_key_txt:
        d.add(
            String(
                pad_l + plot_w / 2.0,
                leg_box_y + 3.0,
                style_key_txt,
                fontName=_pc.FONT_SANS,
                fontSize=5.5,
                fillColor=_pc.COLOR_CHARCOAL,
                textAnchor="middle",
            )
        )

    # Y-axis label cleanly between legend and plot area
    d.add(
        String(
            pad_l,
            pad_b + plot_h + 3.8,
            y_axis_lbl,
            fontName=_pc.FONT_SERIF_BOLD,
            fontSize=7.2,
            fillColor=_pc.COLOR_INK,
        )
    )

    # Dashed horizontal gridlines & 5 Y ticks
    n_y_ticks = 5
    for i in range(n_y_ticks):
        frac = i / float(n_y_ticks - 1)
        yv = y_min + frac * y_span
        py = pad_b + frac * plot_h
        if i > 0:
            d.add(
                Line(
                    pad_l,
                    py,
                    pad_l + plot_w,
                    py,
                    strokeColor=_pc.COLOR_RULE_LIGHT,
                    strokeWidth=0.5,
                    strokeDashArray=[2, 2],
                )
            )
        d.add(Line(pad_l - 3.0, py, pad_l, py, strokeColor=_pc.COLOR_INK, strokeWidth=0.6))
        lbl = f"{yv:.2e}" if (abs(yv) > 0 and (abs(yv) < 1e-3 or abs(yv) >= 1e4)) else f"{yv:.4g}"
        d.add(
            String(
                pad_l - 5.5,
                py - 2.2,
                lbl,
                fontName=_pc.FONT_MONO,
                fontSize=6.1,
                fillColor=_pc.COLOR_CHARCOAL,
                textAnchor="end",
            )
        )

    # 5-6 X ticks
    if abs(x_max_raw - x_min_raw) < 1e-12:
        x_tick_vals = [x_min_raw]
    else:
        n_x_ticks = 6
        x_tick_vals = [x_min_raw + (i / float(n_x_ticks - 1)) * (x_max_raw - x_min_raw) for i in range(n_x_ticks)]

    seen_x_labels: set = set()
    for xt in x_tick_vals:
        if abs(xt - round(xt)) < 1e-6 or (x_max_raw - x_min_raw) >= 10:
            xt_lbl = str(int(round(xt)))
        else:
            xt_lbl = f"{xt:.3g}"
        if xt_lbl in seen_x_labels:
            continue
        seen_x_labels.add(xt_lbl)
        px = _map_x(xt)
        d.add(Line(px, pad_b - 3.0, px, pad_b, strokeColor=_pc.COLOR_INK, strokeWidth=0.6))
        d.add(
            String(
                px,
                pad_b - 11.5,
                xt_lbl,
                fontName=_pc.FONT_MONO,
                fontSize=6.1,
                fillColor=_pc.COLOR_CHARCOAL,
                textAnchor="middle",
            )
        )

    # Left & bottom publication spines
    d.add(Line(pad_l, pad_b, pad_l + plot_w, pad_b, strokeColor=_pc.COLOR_INK, strokeWidth=0.85))
    d.add(Line(pad_l, pad_b, pad_l, pad_b + plot_h, strokeColor=_pc.COLOR_INK, strokeWidth=0.85))
    d.add(
        String(
            pad_l + plot_w / 2.0,
            6.5,
            x_axis_lbl,
            fontName=_pc.FONT_SERIF_BOLD,
            fontSize=7.2,
            fillColor=_pc.COLOR_INK,
            textAnchor="middle",
        )
    )

    # Draw ±1σ bands underneath all curves
    if show_std:
        non_noise_cursor = 0
        for item in raw_series:
            band = item.get("std_band")
            if item.get("is_noise"):
                col = _pc.hex_color(_NOISE_SLATE_HEX)
            else:
                col, _ = _resolve_waveform_series_style(item, non_noise_cursor)
                non_noise_cursor += 1
            if band is not None:
                _draw_std_band(d, band, col, _map_x, _map_y, fill_alpha=0.12, stroke_alpha=0.35)

    # Plot cluster waveforms for active stats
    non_noise_cursor = 0
    for item in raw_series:
        if item.get("is_noise"):
            col, dash = _pc.hex_color(_NOISE_SLATE_HEX), None
        else:
            col, dash = _resolve_waveform_series_style(item, non_noise_cursor)
            non_noise_cursor += 1
        _draw_stat_curves(d, item.get("curves") or {}, active_stats, col, dash, _map_x, _map_y, base_width=1.25)

    return d
