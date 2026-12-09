"""Interactive Plotly 3D HTML debuggers for initial and relaxed KEITO yarn centerlines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from keito.solver.cache import RelaxedPatchCache
from keito.topology.builder import YarnTopology

# High-contrast row palette so neighboring courses visually separate cleanly.
_ROW_PALETTE: tuple[str, ...] = (
    "#E63946",  # crimson
    "#1D70B8",  # royal blue
    "#2A9D8F",  # teal
    "#E9A01A",  # amber
    "#7B2CBF",  # violet
    "#D95F02",  # burnt orange
    "#008B8B",  # dark cyan
    "#C2185B",  # magenta
    "#4D908E",  # sage teal
    "#577590",  # slate blue
)

# Cool-back (-Z) -> neutral (0) -> bright-warm-front (+Z) depth colorscale.
_Z_DEPTH_COLORSCALE: list[list[float | str]] = [
    [0.00, "#14213D"],
    [0.25, "#2B6CB0"],
    [0.50, "#E2E8F0"],
    [0.75, "#F6AD55"],
    [1.00, "#E53E3E"],
]


def _format_hover_text(topology: YarnTopology, idx: int) -> str:
    x, y, z = topology.points[idx]
    is_dummy = bool(topology.is_dummy[idx])
    p_row = int(topology.patch_row[idx])
    p_col = int(topology.patch_col[idx])
    pad_r = int(topology.padded_row[idx])
    pad_c = int(topology.padded_col[idx])
    sym = topology.symbol[idx]
    kind = topology.point_kind[idx]

    loc = f"Dummy (padded r={pad_r}, c={pad_c})" if is_dummy else f"Row {p_row}, Col {p_col}"

    return f"<b>{loc}</b><br>Symbol: {sym}<br>Kind: {kind}<br>XYZ: ({x:.2f}, {y:.2f}, {z:.2f}) mm"


def _format_cache_hover(cache: RelaxedPatchCache, pts: np.ndarray, idx: int, stage: str) -> str:
    x, y, z = pts[idx]
    is_dummy = cache.is_dummy[idx]
    p_row = cache.patch_row[idx]
    p_col = cache.patch_col[idx]
    pad_r = cache.padded_row[idx]
    pad_c = cache.padded_col[idx]
    sym = cache.symbol[idx]
    kind = cache.point_kind[idx]
    rad = cache.radii_mm[idx]

    loc = f"Dummy (padded r={pad_r}, c={pad_c})" if is_dummy else f"Row {p_row}, Col {p_col}"
    return (
        f"<b>{loc}</b> [{stage}]<br>"
        f"Symbol: {sym} ({kind})<br>"
        f"XYZ: ({x:.2f}, {y:.2f}, {z:.2f}) mm<br>"
        f"Radius: {rad:.2f} mm"
    )


def build_topology_figure(
    topology: YarnTopology,
    *,
    title: str | None = None,
) -> go.Figure:
    """Build an interactive Plotly 3D Figure inspecting a `YarnTopology`.

    - Core patch rows are colored per knitting row so interlocking courses stand out.
    - Outer dummy padding & selvedge turns are shown in translucent gray.
    - Hover tooltips display row, column, stitch/cable symbol, and mm coordinates.
    - Uses `aspectmode="data"` so physical XYZ proportions are never distorted.
    """
    pts = topology.points
    n = topology.num_points
    is_dummy = topology.is_dummy
    patch_row = topology.patch_row

    fig = go.Figure()

    # 1. Single translucent gray trace for all dummy / selvedge runs with boundary bridges.
    dummy_x: list[float | None] = []
    dummy_y: list[float | None] = []
    dummy_z: list[float | None] = []
    dummy_text: list[str] = []

    i = 0
    while i < n:
        if not is_dummy[i]:
            i += 1
            continue
        run_start = i
        while i < n and is_dummy[i]:
            i += 1
        run_end = i

        seg_start = max(0, run_start - 1)
        seg_end = min(n, run_end + 1)

        if dummy_x:
            dummy_x.append(None)
            dummy_y.append(None)
            dummy_z.append(None)
            dummy_text.append("")

        for k in range(seg_start, seg_end):
            dummy_x.append(float(pts[k, 0]))
            dummy_y.append(float(pts[k, 1]))
            dummy_z.append(float(pts[k, 2]))
            dummy_text.append(_format_hover_text(topology, k))

    if dummy_x:
        fig.add_trace(
            go.Scatter3d(
                x=dummy_x,
                y=dummy_y,
                z=dummy_z,
                mode="lines",
                name="Dummy border / selvedge",
                line=dict(color="rgba(140, 145, 155, 0.45)", width=3),
                text=dummy_text,
                hoverinfo="text",
            )
        )

    # 2. Vivid colored trace per original knitting row (Row 1 .. Row H).
    for row_num in range(1, topology.orig_rows + 1):
        indices = np.flatnonzero((~is_dummy) & (patch_row == row_num))
        if indices.size == 0:
            continue

        row_x: list[float | None] = []
        row_y: list[float | None] = []
        row_z: list[float | None] = []
        row_text: list[str] = []

        prev_idx: int | None = None
        for idx_np in indices:
            idx = int(idx_np)
            if prev_idx is not None and idx != prev_idx + 1:
                row_x.append(None)
                row_y.append(None)
                row_z.append(None)
                row_text.append("")
            row_x.append(float(pts[idx, 0]))
            row_y.append(float(pts[idx, 1]))
            row_z.append(float(pts[idx, 2]))
            row_text.append(_format_hover_text(topology, idx))
            prev_idx = idx

        color = _ROW_PALETTE[(row_num - 1) % len(_ROW_PALETTE)]
        side_tag = "RS →" if row_num % 2 == 1 else "← WS"
        fig.add_trace(
            go.Scatter3d(
                x=row_x,
                y=row_y,
                z=row_z,
                mode="lines",
                name=f"Row {row_num} ({side_tag})",
                line=dict(color=color, width=6),
                text=row_text,
                hoverinfo="text",
            )
        )

    # 3. Highlight Tier 2 bobble placeholder markers if present.
    if topology.bobble_markers:
        fig.add_trace(
            go.Scatter3d(
                x=[m.position_mm[0] for m in topology.bobble_markers],
                y=[m.position_mm[1] for m in topology.bobble_markers],
                z=[m.position_mm[2] for m in topology.bobble_markers],
                mode="markers",
                name="Bobble (mb) placeholder",
                marker=dict(size=7, color="#FF2E63", symbol="diamond", opacity=0.9),
                text=[
                    f"<b>Row {m.patch_row}, Col {m.patch_col}</b><br>"
                    f"Symbol: mb (Tier 2 placeholder)<br>"
                    f"XYZ: ({m.position_mm[0]:.2f}, {m.position_mm[1]:.2f}, "
                    f"{m.position_mm[2]:.2f}) mm"
                    for m in topology.bobble_markers
                ],
                hoverinfo="text",
            )
        )

    patch_label = topology.patch_name or "patch"
    yarn_label = topology.yarn_name or "yarn"
    fig_title = title or (
        f"KEITO Initial 3D Topology — {patch_label} "
        f"({topology.orig_rows}r × {topology.orig_cols}c) | {yarn_label} "
        f"[px={topology.pitch_x:.2f}mm, py={topology.pitch_y:.2f}mm, dz={topology.depth_z:.2f}mm]"
    )

    fig.update_layout(
        title=dict(text=fig_title, x=0.02, font=dict(size=15)),
        template="plotly_white",
        margin=dict(l=0, r=0, t=48, b=0),
        legend=dict(
            itemsizing="constant",
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="rgba(0,0,0,0.1)",
            borderwidth=1,
        ),
        scene=dict(
            aspectmode="data",
            xaxis=dict(title="X (mm) [stitch →]", backgroundcolor="#F8F9FA"),
            yaxis=dict(title="Y (mm) [row ↑]", backgroundcolor="#F8F9FA"),
            zaxis=dict(title="Z (mm) [RS + / WS -]", backgroundcolor="#F8F9FA"),
            camera=dict(
                eye=dict(x=0.15, y=-0.45, z=2.15),
                up=dict(x=0.0, y=1.0, z=0.0),
            ),
        ),
    )

    return fig


def export_topology_html(
    topology: YarnTopology,
    output_path: str | Path,
    *,
    title: str | None = None,
    include_plotlyjs: bool | str = True,
) -> Path:
    """Write a standalone interactive Plotly 3D HTML file for inspecting `topology`."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = build_topology_figure(topology, title=title)
    fig.write_html(
        str(out),
        include_plotlyjs=include_plotlyjs,
        full_html=True,
    )
    return out


def _build_dummy_run_arrays(
    cache: RelaxedPatchCache,
    pts: np.ndarray,
    stage: str,
) -> tuple[list[float | None], list[float | None], list[float | None], list[str]]:
    dx: list[float | None] = []
    dy: list[float | None] = []
    dz: list[float | None] = []
    dt: list[str] = []
    n = cache.num_points
    is_dummy = cache.is_dummy
    i = 0
    while i < n:
        if not is_dummy[i]:
            i += 1
            continue
        start = i
        while i < n and is_dummy[i]:
            i += 1
        end = i
        seg_start = max(0, start - 1)
        seg_end = min(n, end + 1)
        if dx:
            dx.append(None)
            dy.append(None)
            dz.append(None)
            dt.append("")
        for k in range(seg_start, seg_end):
            dx.append(float(pts[k, 0]))
            dy.append(float(pts[k, 1]))
            dz.append(float(pts[k, 2]))
            dt.append(_format_cache_hover(cache, pts, k, stage))
    return dx, dy, dz, dt


def _build_core_combined_arrays(
    cache: RelaxedPatchCache,
    pts: np.ndarray,
    stage: str,
) -> tuple[
    list[float | None],
    list[float | None],
    list[float | None],
    list[float | None],
    list[str],
]:
    cx: list[float | None] = []
    cy: list[float | None] = []
    cz: list[float | None] = []
    cval: list[float | None] = []
    ct: list[str] = []
    n = cache.num_points
    is_dummy = cache.is_dummy
    i = 0
    while i < n:
        if is_dummy[i]:
            i += 1
            continue
        if cx:
            cx.append(None)
            cy.append(None)
            cz.append(None)
            cval.append(0.0)
            ct.append("")
        while i < n and not is_dummy[i]:
            z_v = float(pts[i, 2])
            cx.append(float(pts[i, 0]))
            cy.append(float(pts[i, 1]))
            cz.append(z_v)
            cval.append(z_v)
            ct.append(_format_cache_hover(cache, pts, i, stage))
            i += 1
    return cx, cy, cz, cval, ct


def build_relaxed_figure(
    cache: RelaxedPatchCache,
    *,
    title: str | None = None,
) -> go.Figure:
    """Build an interactive Plotly 3D Figure comparing relaxed and initial yarn geometry.

    Includes interactive mode buttons:
    1. Relaxed — Z-Depth Heatmap (+Z warm front / -Z cool back) [default]
    2. Relaxed — Row Colors (course-by-course interlocking view)
    3. Initial (Pre-Relax) — Row Colors
    4. Overlay (Initial Ghost + Relaxed Z-Heatmap)
    """
    relaxed_pts = cache.points_array()
    initial_pts = cache.initial_points_array()
    is_dummy_arr = np.asarray(cache.is_dummy, dtype=bool)
    patch_row_arr = np.asarray(cache.patch_row, dtype=np.int32)

    core_z = relaxed_pts[~is_dummy_arr, 2]
    z_abs_max = float(max(np.max(np.abs(core_z)), cache.depth_z)) if core_z.size > 0 else 2.0

    fig = go.Figure()
    trace_groups: list[str] = []

    def _add(trace: go.Scatter3d, group: str) -> None:
        fig.add_trace(trace)
        trace_groups.append(group)

    # --- Group: relaxed_dummy (shared by relaxed heatmap & relaxed row modes) ---
    rdx, rdy, rdz, rdt = _build_dummy_run_arrays(cache, relaxed_pts, "relaxed")
    if rdx:
        _add(
            go.Scatter3d(
                x=rdx,
                y=rdy,
                z=rdz,
                mode="lines",
                name="Dummy border (relaxed)",
                line=dict(color="rgba(140, 145, 155, 0.38)", width=3),
                text=rdt,
                hoverinfo="text",
                visible=True,
            ),
            "relaxed_dummy",
        )

    # --- Group: relaxed_heatmap (Z-depth warm/cool) ---
    rcx, rcy, rcz, rcval, rct = _build_core_combined_arrays(cache, relaxed_pts, "relaxed")
    _add(
        go.Scatter3d(
            x=rcx,
            y=rcy,
            z=rcz,
            mode="lines",
            name="Core yarn (Z-depth heatmap)",
            line=dict(
                color=rcval,
                colorscale=_Z_DEPTH_COLORSCALE,
                cmin=-z_abs_max,
                cmax=z_abs_max,
                width=7,
                colorbar=dict(
                    title="Z (mm)<br>RS + / WS -",
                    x=0.01,
                    len=0.55,
                    thickness=14,
                ),
            ),
            text=rct,
            hoverinfo="text",
            visible=True,
        ),
        "relaxed_heatmap",
    )

    # --- Group: relaxed_rows ---
    for row_num in range(1, cache.orig_rows + 1):
        indices = np.flatnonzero((~is_dummy_arr) & (patch_row_arr == row_num))
        if indices.size == 0:
            continue
        rx: list[float | None] = []
        ry: list[float | None] = []
        rz: list[float | None] = []
        rt: list[str] = []
        prev_idx: int | None = None
        for idx_np in indices:
            idx = int(idx_np)
            if prev_idx is not None and idx != prev_idx + 1:
                rx.append(None)
                ry.append(None)
                rz.append(None)
                rt.append("")
            rx.append(float(relaxed_pts[idx, 0]))
            ry.append(float(relaxed_pts[idx, 1]))
            rz.append(float(relaxed_pts[idx, 2]))
            rt.append(_format_cache_hover(cache, relaxed_pts, idx, "relaxed"))
            prev_idx = idx

        side_tag = "RS →" if row_num % 2 == 1 else "← WS"
        _add(
            go.Scatter3d(
                x=rx,
                y=ry,
                z=rz,
                mode="lines",
                name=f"Row {row_num} ({side_tag})",
                line=dict(color=_ROW_PALETTE[(row_num - 1) % len(_ROW_PALETTE)], width=6),
                text=rt,
                hoverinfo="text",
                visible=False,
            ),
            "relaxed_rows",
        )

    # --- Group: initial_dummy + initial_rows ---
    idx_x, idx_y, idx_z, idx_t = _build_dummy_run_arrays(cache, initial_pts, "initial")
    if idx_x:
        _add(
            go.Scatter3d(
                x=idx_x,
                y=idx_y,
                z=idx_z,
                mode="lines",
                name="Dummy border (initial)",
                line=dict(color="rgba(160, 165, 175, 0.35)", width=2.5),
                text=idx_t,
                hoverinfo="text",
                visible=False,
            ),
            "initial_dummy",
        )

    for row_num in range(1, cache.orig_rows + 1):
        indices = np.flatnonzero((~is_dummy_arr) & (patch_row_arr == row_num))
        if indices.size == 0:
            continue
        ix: list[float | None] = []
        iy: list[float | None] = []
        iz: list[float | None] = []
        it: list[str] = []
        prev_idx = None
        for idx_np in indices:
            idx = int(idx_np)
            if prev_idx is not None and idx != prev_idx + 1:
                ix.append(None)
                iy.append(None)
                iz.append(None)
                it.append("")
            ix.append(float(initial_pts[idx, 0]))
            iy.append(float(initial_pts[idx, 1]))
            iz.append(float(initial_pts[idx, 2]))
            it.append(_format_cache_hover(cache, initial_pts, idx, "initial"))
            prev_idx = idx

        side_tag = "RS →" if row_num % 2 == 1 else "← WS"
        _add(
            go.Scatter3d(
                x=ix,
                y=iy,
                z=iz,
                mode="lines",
                name=f"Initial Row {row_num} ({side_tag})",
                line=dict(color=_ROW_PALETTE[(row_num - 1) % len(_ROW_PALETTE)], width=5),
                text=it,
                hoverinfo="text",
                visible=False,
            ),
            "initial_rows",
        )

    # --- Group: overlay_ghost (pre-relaxation core wireframe for comparison) ---
    icx, icy, icz, _, ict = _build_core_combined_arrays(cache, initial_pts, "initial")
    _add(
        go.Scatter3d(
            x=icx,
            y=icy,
            z=icz,
            mode="lines",
            name="Initial core (ghost)",
            line=dict(color="rgba(110, 145, 185, 0.28)", width=3),
            text=ict,
            hoverinfo="text",
            visible=False,
        ),
        "overlay_ghost",
    )

    # --- Group: bobbles (visible on all relaxed views) ---
    if cache.bobble_markers:
        _add(
            go.Scatter3d(
                x=[m.position_mm[0] for m in cache.bobble_markers],
                y=[m.position_mm[1] for m in cache.bobble_markers],
                z=[m.position_mm[2] for m in cache.bobble_markers],
                mode="markers",
                name="Bobble (mb) placeholder",
                marker=dict(size=7, color="#FF2E63", symbol="diamond", opacity=0.9),
                text=[
                    f"<b>Row {m.patch_row}, Col {m.patch_col}</b><br>"
                    f"Symbol: mb (Tier 2 placeholder)<br>"
                    f"XYZ: ({m.position_mm[0]:.2f}, {m.position_mm[1]:.2f}, "
                    f"{m.position_mm[2]:.2f}) mm"
                    for m in cache.bobble_markers
                ],
                hoverinfo="text",
                visible=True,
            ),
            "bobbles",
        )

    def _vis(active: set[str]) -> list[bool]:
        return [grp in active for grp in trace_groups]

    buttons = [
        dict(
            label="Relaxed: Z-Depth Heatmap",
            method="update",
            args=[{"visible": _vis({"relaxed_dummy", "relaxed_heatmap", "bobbles"})}],
        ),
        dict(
            label="Relaxed: Row Colors",
            method="update",
            args=[{"visible": _vis({"relaxed_dummy", "relaxed_rows", "bobbles"})}],
        ),
        dict(
            label="Initial (Pre-Relax)",
            method="update",
            args=[{"visible": _vis({"initial_dummy", "initial_rows"})}],
        ),
        dict(
            label="Compare Overlay",
            method="update",
            args=[{"visible": _vis({"overlay_ghost", "relaxed_heatmap", "bobbles"})}],
        ),
    ]

    m = cache.metrics
    patch_label = cache.patch_name or "patch"
    yarn_label = cache.yarn_name or "yarn"
    fig_title = title or (
        f"KEITO Relaxed 3D Yarn — {patch_label} ({cache.orig_rows}r × {cache.orig_cols}c) "
        f"| {yarn_label} | min_d={m.final_min_dist_r:.2f}r, "
        f"draw-in={m.core_draw_in_ratio * 100:+.1f}%, "
        f"Z-thick={m.core_z_thickness_relaxed_mm:.2f}mm"
    )

    fig.update_layout(
        title=dict(text=fig_title, x=0.02, y=0.98, font=dict(size=14)),
        template="plotly_white",
        margin=dict(l=0, r=0, t=72, b=0),
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0.02,
                y=0.94,
                xanchor="left",
                yanchor="top",
                bgcolor="rgba(255,255,255,0.9)",
                bordercolor="rgba(0,0,0,0.15)",
                buttons=buttons,
            )
        ],
        legend=dict(
            itemsizing="constant",
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="rgba(0,0,0,0.1)",
            borderwidth=1,
        ),
        scene=dict(
            aspectmode="data",
            xaxis=dict(title="X (mm) [stitch →]", backgroundcolor="#F8F9FA"),
            yaxis=dict(title="Y (mm) [row ↑]", backgroundcolor="#F8F9FA"),
            zaxis=dict(title="Z (mm) [RS + / WS -]", backgroundcolor="#F8F9FA"),
            camera=dict(
                eye=dict(x=0.15, y=-0.45, z=2.15),
                up=dict(x=0.0, y=1.0, z=0.0),
            ),
        ),
    )

    return fig


def export_relaxed_html(
    cache: RelaxedPatchCache,
    output_path: str | Path,
    *,
    title: str | None = None,
    include_plotlyjs: bool | str = True,
) -> Path:
    """Write a standalone interactive Plotly 3D HTML comparing relaxed & initial centerlines."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = build_relaxed_figure(cache, title=title)
    fig.write_html(
        str(out),
        include_plotlyjs=include_plotlyjs,
        full_html=True,
    )
    return out
