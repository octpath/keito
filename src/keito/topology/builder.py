"""Initial 3D yarn centerline topology generator for flat-knitted patches (Milestone 1-2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from keito.logging_utils import ProgressCallback, emit_log
from keito.models.patch import (
    BasicStitch,
    BasicStitchCell,
    BottomEdgeMode,
    CableContinuationCell,
    CableDirection,
    CableLayer,
    CableStartCell,
    KnittingMode,
    Patch,
    TopEdgeMode,
)
from keito.models.yarn import YarnConfig

BorderStyle = Literal["edge", "garter", "stockinette", "seed"]


class TopologyConfig(BaseModel):
    """Configuration for outer dummy padding and 3D initial centerline geometry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pad_left: int = Field(default=2, ge=0, le=10)
    pad_right: int = Field(default=2, ge=0, le=10)
    pad_bottom: int = Field(default=2, ge=0, le=10)
    pad_top: int = Field(default=2, ge=0, le=10)
    border_style: BorderStyle = "edge"

    # Depth half-amplitude in multiples of yarn radius r.
    # 1.25 * r => 2.50 * r center-to-center Z separation at every interlock crossing (> 2r),
    # giving ample room between front V-legs (+Z) and back crown/sinker (-Z) without shingling.
    depth_z_radius_scale: float = Field(default=1.25, gt=0.5, le=4.0)
    # Cable front/back crossing plane offset in multiples of depth_z.
    # 2-way cables keep crossings snug near the knit/purl planes (1.75 * depth_z -> 3.5*dz gap);
    # 3-way cables use 2.30 * depth_z to give clear room around the central middle bundle.
    cable_z_scale: float = Field(default=1.75, gt=1.1, le=5.0)
    cable_three_way_z_scale: float = Field(default=2.30, gt=1.4, le=5.0)
    # Subtle Z bias applied to interlocked cable target loops to accentuate relief.
    cable_target_bias_scale: float = Field(default=0.35, ge=0.0, le=1.0)
    # Half-separation at the crossed neck of twisted stitches (kt / pt) in multiples of depth_z.
    twist_z_scale: float = Field(default=0.65, gt=0.1, le=2.0)
    # WS/RS float Z depth for slipped (`sl`) / front-float (`fl`) stitches in multiples of depth_z.
    slip_float_z_scale: float = Field(default=2.55, gt=1.2, le=5.0)
    # RS protrusion for bobble (mb) placeholder in multiples of depth_z.
    bobble_z_scale: float = Field(default=2.6, gt=1.2, le=5.0)


@dataclass(frozen=True)
class BobbleMarker:
    """Placeholder marker for Tier 2 bobble (`mb`) stitches."""

    patch_row: int
    patch_col: int
    padded_row: int
    padded_col: int
    position_mm: tuple[float, float, float]


@dataclass(frozen=True)
class YarnTopology:
    """Generated continuous 3D yarn centerline and per-control-point metadata.

    Coordinate system (mm):
    - +X: stitch column direction (left -> right)
    - +Y: course / row direction (bottom -> top)
    - +Z: Right Side (RS / front), -Z: Wrong Side (WS / back)
    """

    points: np.ndarray  # shape (N, 3), float64
    is_dummy: np.ndarray  # shape (N,), bool (True for outer dummy padding & selvedge)
    is_pinned: np.ndarray  # shape (N,), bool (True for outer pinning boundary points)
    padded_row: np.ndarray  # shape (N,), int32 (0..padded_rows-1)
    padded_col: np.ndarray  # shape (N,), int32 (0..padded_cols-1, or -1 for selvedge)
    patch_row: np.ndarray  # shape (N,), int32 (1..orig_rows, or 0 if dummy)
    patch_col: np.ndarray  # shape (N,), int32 (1..orig_cols, or 0 if dummy)
    symbol: tuple[str, ...]  # length N, human-readable RS stitch / cable label
    point_kind: tuple[str, ...]  # length N: stitch, cable_cross, float, bobble, selvedge
    cable_layer: tuple[str | None, ...]  # length N: "front", "middle", "back", or None
    cable_direction: tuple[str | None, ...]  # length N: "CL", "CR", or None

    # Grid & geometric scale metadata
    orig_rows: int
    orig_cols: int
    padded_rows: int
    padded_cols: int
    pad_left: int
    pad_right: int
    pad_bottom: int
    pad_top: int
    pitch_x: float
    pitch_y: float
    depth_z: float
    yarn_radius_mm: float
    bobble_markers: tuple[BobbleMarker, ...]
    patch_name: str | None = None
    yarn_name: str | None = None
    knitting_mode: KnittingMode = "flat"
    bottom_edge: BottomEdgeMode = "open"
    top_edge: TopEdgeMode = "open"
    crown_gather: bool = False

    @property
    def num_points(self) -> int:
        return int(self.points.shape[0])


@dataclass
class _GridCell:
    padded_row: int
    padded_col: int
    patch_row: int  # 1..H if core patch, 0 if dummy
    patch_col: int  # 1..W if core patch, 0 if dummy
    is_dummy: bool
    is_pinned: bool
    stitch: BasicStitch
    display_symbol: str
    incoming_from_col: int
    cable_layer: CableLayer | None = None
    cable_direction: CableDirection | None = None
    cable_raw: str | None = None
    cable_is_three_way: bool = False


@dataclass(frozen=True)
class _ForwardLink:
    target_row: int
    target_col: int
    above_sign: int
    crossing_layer: CableLayer | None
    crossing_direction: CableDirection | None
    crossing_raw: str | None
    crossing_is_three_way: bool = False


def _stitch_sign(stitch: BasicStitch) -> int:
    """RS interlocking sign: +1 for knit-family (legs on +Z), -1 for purl-family (legs on -Z)."""
    if stitch in (BasicStitch.P, BasicStitch.PT):
        return -1
    return 1


def _is_slip_or_float(stitch: BasicStitch) -> bool:
    """True for non-looping stitches whose working yarn floats behind (`sl`) or in front (`fl`)."""
    return stitch in (BasicStitch.SL, BasicStitch.FL)


def _plain_kp_sign(patch: Patch, orig_row: int, orig_col: int) -> int | None:
    """Return +1 for plain `k`, -1 for plain `p`, or None for special/cable cells."""
    cell = patch.get_cell(orig_row, orig_col)
    if isinstance(cell, BasicStitchCell):
        if cell.stitch == BasicStitch.K:
            return 1
        if cell.stitch == BasicStitch.P:
            return -1
    return None


def _is_alternating_axis(signs: list[int | None]) -> bool:
    """True when boundary cells strictly alternate plain `k` (+1) and `p` (-1).

    Requires at least 2 boundary cells; when 3 cells are available, checks all 3
    so a single contrasting edge stitch next to a solid field (`k, p, p`) is not
    misclassified as an alternating pattern (seed / garter / 1x1 rib).
    """
    if len(signs) < 2 or any(s is None for s in signs):
        return False
    return all(signs[i] == -signs[i + 1] for i in range(len(signs) - 1))


def _dummy_stitch(
    padded_row: int,
    padded_col: int,
    style: BorderStyle,
    *,
    patch: Patch,
    config: TopologyConfig,
) -> BasicStitch:
    if style == "edge":
        # Seamlessly extend the nearest core boundary cell's knit/purl family outward.
        # For stockinette, 2x2 rib, and cables, this copies the edge stitch unchanged.
        # When the boundary strictly alternates plain `k` <-> `p` along the row axis
        # (garter / seed stitch) and/or column axis (seed stitch / 1x1 rib), continue the
        # alternation by step parity so top/bottom/side dummy rows never form spurious ribs.
        orig_r = padded_row - config.pad_bottom + 1
        orig_c = padded_col - config.pad_left + 1
        clamped_r = min(max(orig_r, 1), patch.num_rows)
        clamped_c = min(max(orig_c, 1), patch.num_cols)

        edge_sign = _plain_kp_sign(patch, clamped_r, clamped_c)
        if edge_sign is not None:
            dr = abs(orig_r - clamped_r)
            dc = abs(orig_c - clamped_c)
            flip_r = False
            flip_c = False

            if dr > 0 and patch.num_rows >= 2:
                step_r = -1 if orig_r > patch.num_rows else 1
                sample_len_r = min(3, patch.num_rows)
                r_signs = [
                    _plain_kp_sign(patch, clamped_r + k * step_r, clamped_c)
                    for k in range(sample_len_r)
                ]
                if _is_alternating_axis(r_signs) and (dr % 2 == 1):
                    flip_r = True

            if dc > 0 and patch.num_cols >= 2:
                step_c = -1 if orig_c > patch.num_cols else 1
                sample_len_c = min(3, patch.num_cols)
                c_signs = [
                    _plain_kp_sign(patch, clamped_r, clamped_c + k * step_c)
                    for k in range(sample_len_c)
                ]
                if _is_alternating_axis(c_signs) and (dc % 2 == 1):
                    flip_c = True

            final_sign = -edge_sign if (flip_r ^ flip_c) else edge_sign
            return BasicStitch.P if final_sign < 0 else BasicStitch.K

        edge_cell = patch.get_cell(clamped_r, clamped_c)
        if isinstance(edge_cell, BasicStitchCell):
            return BasicStitch.P if _stitch_sign(edge_cell.stitch) < 0 else BasicStitch.K
        if isinstance(edge_cell, CableStartCell):
            first_st = edge_cell.cable.left_bundle[0]
            return BasicStitch.P if _stitch_sign(first_st) < 0 else BasicStitch.K
        return BasicStitch.K
    if style == "stockinette":
        return BasicStitch.K
    if style == "seed":
        return BasicStitch.K if (padded_row + padded_col) % 2 == 0 else BasicStitch.P
    # Garter stitch (alternating k/p rows from RS view).
    return BasicStitch.K if padded_row % 2 == 0 else BasicStitch.P


def _build_padded_grid(patch: Patch, config: TopologyConfig) -> list[list[_GridCell]]:
    """Expand the core patch with outer dummy padding and resolve cable cell mappings."""
    padded_rows = patch.num_rows + config.pad_bottom + config.pad_top
    padded_cols = patch.num_cols + config.pad_left + config.pad_right
    grid: list[list[_GridCell]] = []

    for r in range(padded_rows):
        row_cells: list[_GridCell] = []
        in_core_r = config.pad_bottom <= r < config.pad_bottom + patch.num_rows
        orig_row_num = (r - config.pad_bottom + 1) if in_core_r else 0
        orig_row = patch.get_row(orig_row_num) if in_core_r else None

        # Precompute cable mapping lookup for this core row:
        # orig_col_1based -> (src_orig_col, stitch, layer, direction, raw, is_three_way)
        cable_lookup: dict[int, tuple[int, BasicStitch, CableLayer, CableDirection, str, bool]] = {}
        if orig_row is not None:
            for cell in orig_row.cells:
                if isinstance(cell, CableStartCell):
                    for mapping in cell.cable.stitch_mappings():
                        tgt_orig_col = cell.col + mapping.target_offset
                        src_orig_col = cell.col + mapping.source_offset
                        cable_lookup[tgt_orig_col] = (
                            src_orig_col,
                            mapping.stitch,
                            mapping.layer,
                            cell.cable.direction,
                            cell.cable.raw,
                            cell.cable.is_three_way,
                        )

        for c in range(padded_cols):
            in_core_c = config.pad_left <= c < config.pad_left + patch.num_cols
            is_dummy = not (in_core_r and in_core_c)
            is_outer_ring = r == 0 or r == padded_rows - 1 or c == 0 or c == padded_cols - 1

            if is_dummy:
                st = _dummy_stitch(r, c, config.border_style, patch=patch, config=config)
                row_cells.append(
                    _GridCell(
                        padded_row=r,
                        padded_col=c,
                        patch_row=0,
                        patch_col=0,
                        is_dummy=True,
                        is_pinned=is_outer_ring,
                        stitch=st,
                        display_symbol=f"dummy:{st.value}",
                        incoming_from_col=c,
                    )
                )
                continue

            assert orig_row is not None
            orig_col_num = c - config.pad_left + 1
            orig_cell = orig_row.cells[orig_col_num - 1]

            if isinstance(orig_cell, BasicStitchCell):
                row_cells.append(
                    _GridCell(
                        padded_row=r,
                        padded_col=c,
                        patch_row=orig_row_num,
                        patch_col=orig_col_num,
                        is_dummy=False,
                        is_pinned=False,
                        stitch=orig_cell.stitch,
                        display_symbol=orig_cell.stitch.value,
                        incoming_from_col=c,
                    )
                )
            else:
                assert isinstance(orig_cell, (CableStartCell, CableContinuationCell))
                src_orig_col, stitch, layer, direction, raw, is_three_way = cable_lookup[
                    orig_col_num
                ]
                src_padded_col = config.pad_left + src_orig_col - 1
                row_cells.append(
                    _GridCell(
                        padded_row=r,
                        padded_col=c,
                        patch_row=orig_row_num,
                        patch_col=orig_col_num,
                        is_dummy=False,
                        is_pinned=False,
                        stitch=stitch,
                        display_symbol=f"{raw} [{layer.value}:{stitch.value}]",
                        incoming_from_col=src_padded_col,
                        cable_layer=layer,
                        cable_direction=direction,
                        cable_raw=raw,
                        cable_is_three_way=is_three_way,
                    )
                )
        grid.append(row_cells)

    return grid


def _compute_forward_links(grid: list[list[_GridCell]]) -> dict[tuple[int, int], _ForwardLink]:
    """Map each loop-forming cell (r, c) to the upper cell pulling through its crown."""
    num_rows = len(grid)
    num_cols = len(grid[0])

    # Build inverse lookup for each row r+1: incoming_from_col -> next_col
    next_col_map: list[dict[int, int]] = []
    for r in range(num_rows):
        mapping: dict[int, int] = {}
        for c in range(num_cols):
            mapping[grid[r][c].incoming_from_col] = c
        next_col_map.append(mapping)

    links: dict[tuple[int, int], _ForwardLink] = {}
    for r in range(num_rows):
        for c in range(num_cols):
            cell = grid[r][c]
            if _is_slip_or_float(cell.stitch):
                continue

            cur_r = r
            cur_c = c
            crossing_layer: CableLayer | None = None
            crossing_direction: CableDirection | None = None
            crossing_raw: str | None = None
            crossing_is_three_way = False

            while cur_r + 1 < num_rows:
                nxt_r = cur_r + 1
                nxt_c = next_col_map[nxt_r][cur_c]
                nxt_cell = grid[nxt_r][nxt_c]

                if nxt_cell.cable_layer is not None and crossing_layer is None:
                    crossing_layer = nxt_cell.cable_layer
                    crossing_direction = nxt_cell.cable_direction
                    crossing_raw = nxt_cell.cable_raw
                    crossing_is_three_way = nxt_cell.cable_is_three_way

                cur_r = nxt_r
                cur_c = nxt_c
                if not _is_slip_or_float(nxt_cell.stitch):
                    links[(r, c)] = _ForwardLink(
                        target_row=cur_r,
                        target_col=cur_c,
                        above_sign=_stitch_sign(nxt_cell.stitch),
                        crossing_layer=crossing_layer,
                        crossing_direction=crossing_direction,
                        crossing_raw=crossing_raw,
                        crossing_is_three_way=crossing_is_three_way,
                    )
                    break
            else:
                # Top-most loop with no non-slip stitch above it.
                links[(r, c)] = _ForwardLink(
                    target_row=cur_r + 1,
                    target_col=cur_c,
                    above_sign=_stitch_sign(cell.stitch),
                    crossing_layer=crossing_layer,
                    crossing_direction=crossing_direction,
                    crossing_raw=crossing_raw,
                    crossing_is_three_way=crossing_is_three_way,
                )

    return links


def _layer_bias(layer: CableLayer | None, depth_z: float, config: TopologyConfig) -> float:
    if layer is CableLayer.FRONT:
        return config.cable_target_bias_scale * depth_z
    if layer is CableLayer.BACK:
        return -config.cable_target_bias_scale * depth_z
    return 0.0


def _cable_plane_z(
    layer: CableLayer,
    depth_z: float,
    config: TopologyConfig,
    *,
    is_three_way: bool = False,
) -> float:
    scale = config.cable_three_way_z_scale if is_three_way else config.cable_z_scale
    if layer is CableLayer.FRONT:
        return scale * depth_z
    if layer is CableLayer.BACK:
        return -scale * depth_z
    return 0.0


@dataclass(frozen=True)
class _PointRecord:
    x: float
    y: float
    z: float
    is_dummy: bool
    is_pinned: bool
    padded_row: int
    padded_col: int
    patch_row: int
    patch_col: int
    symbol: str
    point_kind: str
    cable_layer: str | None
    cable_direction: str | None


def _build_loop_points(
    cell: _GridCell,
    link: _ForwardLink,
    *,
    pitch_x: float,
    pitch_y: float,
    depth_z: float,
    config: TopologyConfig,
) -> tuple[list[_PointRecord], BobbleMarker | None]:
    r"""Generate left-to-right 3D control points for a single bottom-up Ω (keyhole) loop stitch.

    Geometry invariants (RS = +Z, bottom-to-top knitting):
    - Sinker entry/exit (`±0.44*p_x`, `y_base - 0.16*p_y`, `z = -s*z_d`) sits on WS (-Z for k),
      curving inward behind Row r-1's wide shoulders to the narrow neck (`±0.15*p_x`).
    - Lower root emerges inside Row r-1's wider crown (`±0.15*p_x`, `y_base + 0.14*p_y`,
      `z = +s*z_d`), giving exact 2*z_d Z-separation over Row r-1's crown (`-s*z_d`).
    - Upright V-legs (`\ /`) flare outward from narrow root (`±0.15*p_x`) through plump mid-leg
      (`±0.24*p_x`, `z = +1.08*s*z_d` when same-sign) to wide upper shoulders (`±0.34*p_x`,
      `y_top - 0.14*p_y`, `z = +s'*z_d`), passing IN FRONT of Row r+1's sinker pinch (`-s'*z_d`).
    - Crown arch wraps OUTSIDE Row r+1's narrow neck (`±0.30*p_x -> 0`, `y_top + [0.18..0.28]*p_y`,
      `z = -s'*z_d`), crossing cleanly BEHIND Row r+1's emerging V-legs.
    """
    x_base = cell.padded_col * pitch_x
    y_base = cell.padded_row * pitch_y
    x_top = link.target_col * pitch_x
    y_top = link.target_row * pitch_y

    s = float(_stitch_sign(cell.stitch))
    s_top = float(link.above_sign)

    base_bias = _layer_bias(cell.cable_layer, depth_z, config)
    top_bias = _layer_bias(link.crossing_layer, depth_z, config)

    z_foot = -s * depth_z + base_bias
    z_leg = s * depth_z + base_bias
    z_shoulder = s_top * depth_z + top_bias
    z_crown = -s_top * depth_z + top_bias

    # Upright Ω-keyhole widths: narrow root (w_neck) -> open V shoulders (w_head > 2 * w_neck)
    # Keeping w_head=0.32 leaves a clean 0.36*pitch_x wale valley between adjacent columns!
    w_sinker = 0.44 * pitch_x
    w_neck = 0.155 * pitch_x
    w_mid = 0.235 * pitch_x
    w_head = 0.32 * pitch_x
    w_crown = 0.29 * pitch_x

    # Local helper to stamp point metadata.
    base_layer_str = cell.cable_layer.value if cell.cable_layer is not None else None
    base_dir_str = cell.cable_direction.value if cell.cable_direction is not None else None

    cross_layer_str = link.crossing_layer.value if link.crossing_layer is not None else None
    cross_dir_str = link.crossing_direction.value if link.crossing_direction is not None else None

    def mk(
        x: float,
        y: float,
        z: float,
        *,
        kind: str = "stitch",
        symbol: str = cell.display_symbol,
        layer: str | None = base_layer_str,
        direction: str | None = base_dir_str,
    ) -> _PointRecord:
        return _PointRecord(
            x=x,
            y=y,
            z=z,
            is_dummy=cell.is_dummy,
            is_pinned=cell.is_pinned,
            padded_row=cell.padded_row,
            padded_col=cell.padded_col,
            patch_row=cell.patch_row,
            patch_col=cell.patch_col,
            symbol=symbol,
            point_kind=kind,
            cable_layer=layer,
            cable_direction=direction,
        )

    is_twisted = cell.stitch in (BasicStitch.KT, BasicStitch.PT)
    is_cable_crossing = link.crossing_layer is not None
    is_bobble = cell.stitch is BasicStitch.MB

    # Left bottom sinker -> inward neck pinch (WS) -> narrow V-root emergence (RS)
    pts: list[_PointRecord] = [
        mk(x_base - w_sinker, y_base - 0.16 * pitch_y, z_foot),
        mk(x_base - w_neck, y_base - 0.12 * pitch_y, z_foot),
        mk(x_base - w_neck, y_base + 0.14 * pitch_y, z_leg),
    ]

    bobble_marker: BobbleMarker | None = None

    if is_twisted and not is_cable_crossing:
        # Twisted stitch (kt/pt): legs cross 180 deg right at the narrow neck before flaring
        # outward to the wider upper shoulders (`±w_head`).
        y_twist = y_base + 0.36 * pitch_y
        z_twist_base = 0.65 * z_leg + 0.35 * z_shoulder
        dz_twist = config.twist_z_scale * depth_z

        pts.extend(
            [
                # Left narrow root crosses diagonally in front to right wide shoulder
                mk(x_base, y_twist, z_twist_base + dz_twist),
                mk(x_top + w_head, y_top - 0.14 * pitch_y, z_shoulder),
                # Crown traversed right -> left behind upper row's emerging neck
                mk(x_top + w_crown, y_top + 0.18 * pitch_y, z_crown),
                mk(x_top, y_top + 0.28 * pitch_y, z_crown),
                mk(x_top - w_crown, y_top + 0.18 * pitch_y, z_crown),
                # Left wide shoulder crosses diagonally behind to right narrow root
                mk(x_top - w_head, y_top - 0.14 * pitch_y, z_shoulder),
                mk(x_base, y_twist, z_twist_base - dz_twist),
            ]
        )
    elif is_cable_crossing:
        assert link.crossing_layer is not None
        z_plane = _cable_plane_z(
            link.crossing_layer,
            depth_z,
            config,
            is_three_way=link.crossing_is_three_way,
        )
        col_delta = link.target_col - cell.padded_col
        cross_sym = f"{link.crossing_raw} [{link.crossing_layer.value}:cross]"
        y_enter = y_base + 0.36 * pitch_y
        y_exit = y_top - 0.25 * pitch_y
        y_shoulder_lead = y_top - 0.19 * pitch_y
        col_shift = abs(col_delta)
        sub_steps = max(1, col_shift)

        def _cable_span(
            x0: float,
            y0: float,
            x1: float,
            y1: float,
            z_const: float,
        ) -> list[_PointRecord]:
            return [
                mk(
                    x0 + (t / sub_steps) * (x1 - x0),
                    y0 + (t / sub_steps) * (y1 - y0),
                    z_const,
                    kind="cable_cross",
                    symbol=cross_sym,
                    layer=cross_layer_str,
                    direction=cross_dir_str,
                )
                for t in range(sub_steps + 1)
            ]

        if is_twisted:
            # Twisted stitch entering a cable: twist cleanly in the narrow neck band below y_enter.
            y_twist = y_base + 0.34 * pitch_y
            y_enter_twist = y_base + 0.46 * pitch_y
            dz_twist = config.twist_z_scale * depth_z
            pts.append(mk(x_base, y_twist, z_leg + dz_twist))
            pts.extend(
                _cable_span(
                    x_base + w_neck,
                    y_enter_twist,
                    x_top + 0.31 * pitch_x,
                    y_exit,
                    z_plane,
                )
            )
            pts.extend(
                [
                    mk(
                        x_top + w_head,
                        y_shoulder_lead,
                        z_shoulder,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                    mk(
                        x_top + w_head,
                        y_top - 0.14 * pitch_y,
                        z_shoulder,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                    mk(
                        x_top + w_crown,
                        y_top + 0.18 * pitch_y,
                        z_crown,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                    mk(
                        x_top,
                        y_top + 0.28 * pitch_y,
                        z_crown,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                    mk(
                        x_top - w_crown,
                        y_top + 0.18 * pitch_y,
                        z_crown,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                    mk(
                        x_top - w_head,
                        y_top - 0.14 * pitch_y,
                        z_shoulder,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                    mk(
                        x_top - w_head,
                        y_shoulder_lead,
                        z_shoulder,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                ]
            )
            pts.extend(
                _cable_span(
                    x_top - 0.31 * pitch_x,
                    y_exit,
                    x_base - w_neck,
                    y_enter_twist,
                    z_plane,
                )
            )
            pts.append(mk(x_base, y_twist, z_leg - dz_twist))
        else:
            # Standard cable crossing: shift to dedicated Z-plane before diagonal X motion
            # and return to shoulder Z before reaching the next row's foot band.
            pts.append(mk(x_base - 0.17 * pitch_x, y_base + 0.28 * pitch_y, z_leg))
            pts.extend(
                _cable_span(
                    x_base - 0.18 * pitch_x,
                    y_enter,
                    x_top - 0.31 * pitch_x,
                    y_exit,
                    z_plane,
                )
            )
            pts.extend(
                [
                    mk(
                        x_top - w_head,
                        y_shoulder_lead,
                        z_shoulder,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                    mk(
                        x_top - w_head,
                        y_top - 0.14 * pitch_y,
                        z_shoulder,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                    mk(
                        x_top - w_crown,
                        y_top + 0.18 * pitch_y,
                        z_crown,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                    mk(
                        x_top,
                        y_top + 0.28 * pitch_y,
                        z_crown,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                    mk(
                        x_top + w_crown,
                        y_top + 0.18 * pitch_y,
                        z_crown,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                    mk(
                        x_top + w_head,
                        y_top - 0.14 * pitch_y,
                        z_shoulder,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                    mk(
                        x_top + w_head,
                        y_shoulder_lead,
                        z_shoulder,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                ]
            )
            pts.extend(
                _cable_span(
                    x_top + 0.31 * pitch_x,
                    y_exit,
                    x_base + 0.18 * pitch_x,
                    y_enter,
                    z_plane,
                )
            )
            pts.append(mk(x_base + 0.17 * pitch_x, y_base + 0.28 * pitch_y, z_leg))
    else:
        # Standard upright Ω-keyhole knit (k), purl (p), or bobble placeholder (mb)
        y_mid = 0.5 * (y_base + 0.14 * pitch_y + y_top - 0.14 * pitch_y)
        x_mid_center = 0.5 * (x_base + x_top)
        if is_bobble:
            z_bobble = config.bobble_z_scale * depth_z
            bobble_marker = BobbleMarker(
                patch_row=cell.patch_row,
                patch_col=cell.patch_col,
                padded_row=cell.padded_row,
                padded_col=cell.padded_col,
                position_mm=(x_mid_center, y_mid, z_bobble),
            )
            pts.extend(
                [
                    mk(x_mid_center - 0.22 * pitch_x, y_mid, z_bobble, kind="bobble"),
                    mk(x_top - w_head, y_top - 0.14 * pitch_y, z_shoulder),
                    mk(x_top - w_crown, y_top + 0.18 * pitch_y, z_crown),
                    mk(x_top, y_top + 0.28 * pitch_y, z_crown),
                    mk(x_top + w_crown, y_top + 0.18 * pitch_y, z_crown),
                    mk(x_top + w_head, y_top - 0.14 * pitch_y, z_shoulder),
                    mk(x_mid_center + 0.22 * pitch_x, y_mid, z_bobble, kind="bobble"),
                ]
            )
        else:
            # Smooth plump upright V mid-leg: slightly proud in Z when same-sign (k->k or p->p),
            # staying firmly at z_leg across garter k<->p flips so the interlock stays clean.
            z_mid = 1.08 * z_leg if s == s_top else z_leg
            pts.extend(
                [
                    mk(x_mid_center - w_mid, y_mid, z_mid),
                    mk(x_top - w_head, y_top - 0.14 * pitch_y, z_shoulder),
                    mk(x_top - w_crown, y_top + 0.18 * pitch_y, z_crown),
                    mk(x_top, y_top + 0.28 * pitch_y, z_crown),
                    mk(x_top + w_crown, y_top + 0.18 * pitch_y, z_crown),
                    mk(x_top + w_head, y_top - 0.14 * pitch_y, z_shoulder),
                    mk(x_mid_center + w_mid, y_mid, z_mid),
                ]
            )

    # Right narrow V-root (RS) -> inward neck pinch (WS) -> right sinker exit (WS)
    pts.extend(
        [
            mk(x_base + w_neck, y_base + 0.14 * pitch_y, z_leg),
            mk(x_base + w_neck, y_base - 0.12 * pitch_y, z_foot),
            mk(x_base + w_sinker, y_base - 0.16 * pitch_y, z_foot),
        ]
    )

    return pts, bobble_marker


def _build_slip_float_points(
    cell: _GridCell,
    *,
    pitch_x: float,
    pitch_y: float,
    depth_z: float,
    config: TopologyConfig,
) -> list[_PointRecord]:
    """Generate left-to-right float control points for `sl` (WS -Z) or `fl` (RS +Z)."""
    x_base = cell.padded_col * pitch_x
    y_base = cell.padded_row * pitch_y
    is_front = cell.stitch is BasicStitch.FL
    z_float = (1.0 if is_front else -1.0) * config.slip_float_z_scale * depth_z
    side_tag = "front-float" if is_front else "float"
    layer_str = cell.cable_layer.value if cell.cable_layer is not None else None
    dir_str = cell.cable_direction.value if cell.cable_direction is not None else None

    def mk(x: float, y: float, z: float) -> _PointRecord:
        return _PointRecord(
            x=x,
            y=y,
            z=z,
            is_dummy=cell.is_dummy,
            is_pinned=cell.is_pinned,
            padded_row=cell.padded_row,
            padded_col=cell.padded_col,
            patch_row=cell.patch_row,
            patch_col=cell.patch_col,
            symbol=f"{cell.display_symbol} ({side_tag})",
            point_kind="float",
            cable_layer=layer_str,
            cable_direction=dir_str,
        )

    # Carry working yarn cleanly on RS (+Z) for `fl` or WS (-Z) for `sl` outside the
    # elongated stitch's legs (|dx| <= 0.30*p_x) so it never intersects the bypassed loop.
    return [
        mk(x_base - 0.42 * pitch_x, y_base - 0.15 * pitch_y, z_float),
        mk(x_base, y_base - 0.15 * pitch_y, z_float),
        mk(x_base + 0.42 * pitch_x, y_base - 0.15 * pitch_y, z_float),
    ]


def _build_selvedge_turn(
    prev_pt: _PointRecord,
    next_pt: _PointRecord,
    *,
    side: Literal["left", "right"],
    padded_row: int,
    pitch_x: float,
    is_dummy: bool = True,
    is_pinned: bool = True,
    patch_row: int = 0,
    patch_col: int = 0,
) -> list[_PointRecord]:
    """Create a smooth C-shaped selvedge turn connecting row r to row r+1."""
    if is_dummy:
        edge_x = prev_pt.x + (0.20 * pitch_x if side == "right" else -0.20 * pitch_x)
    else:
        # Visible finished-edge selvedges tuck gently flush with the outer stitch column so
        # alternating k/p rows (e.g. seed stitch) stay straight rather than bowing outward.
        inward = -0.08 * pitch_x if side == "right" else 0.08 * pitch_x
        edge_x = 0.5 * (prev_pt.x + next_pt.x) + inward
    y0, y1 = prev_pt.y, next_pt.y
    z0, z1 = prev_pt.z, next_pt.z

    return [
        _PointRecord(
            x=edge_x,
            y=y0 + 0.25 * (y1 - y0),
            z=z0 + 0.25 * (z1 - z0),
            is_dummy=is_dummy,
            is_pinned=is_pinned,
            padded_row=padded_row,
            padded_col=-1,
            patch_row=patch_row,
            patch_col=patch_col,
            symbol=f"selvedge ({side})",
            point_kind="selvedge",
            cable_layer=None,
            cable_direction=None,
        ),
        _PointRecord(
            x=edge_x,
            y=y0 + 0.75 * (y1 - y0),
            z=z0 + 0.75 * (z1 - z0),
            is_dummy=is_dummy,
            is_pinned=is_pinned,
            padded_row=padded_row,
            padded_col=-1,
            patch_row=patch_row,
            patch_col=patch_col,
            symbol=f"selvedge ({side})",
            point_kind="selvedge",
            cable_layer=None,
            cable_direction=None,
        ),
    ]


def generate_topology(
    patch: Patch,
    yarn: YarnConfig,
    config: TopologyConfig | None = None,
    *,
    on_progress: ProgressCallback | None = None,
) -> YarnTopology:
    """Generate the initial continuous 3D yarn centerline for a flat-knitted patch.

    Args:
        patch: Validated knitting patch (Row 1 at bottom, RS symbols).
        yarn: Validated yarn configuration providing gauge & radius.
        config: Optional padding and geometric depth parameters.
        on_progress: Optional structured log/progress callback.

    Returns:
        `YarnTopology` containing continuous 3D control points and rich metadata.
    """
    cfg = config or TopologyConfig()
    if (
        patch.knitting_mode == "circular"
        or patch.has_shaping
        or patch.bottom_edge != "open"
        or patch.top_edge != "open"
    ):
        from keito.topology.shaped import generate_shaped_or_circular_topology

        return generate_shaped_or_circular_topology(patch, yarn, cfg, on_progress=on_progress)

    ng = yarn.normalized_gauge
    pitch_x = ng.stitch_width_mm
    pitch_y = ng.stitch_height_mm
    yarn_radius_mm = yarn.thickness.radius_mm
    depth_z = cfg.depth_z_radius_scale * yarn_radius_mm

    emit_log(
        on_progress,
        "topology",
        f"Building 3D centerline for '{patch.name or 'patch'}' "
        f"({patch.num_rows}r x {patch.num_cols}c, "
        f"pad={cfg.pad_left}/{cfg.pad_bottom}, border={cfg.border_style}, "
        f"pitch={pitch_x:.2f}x{pitch_y:.2f}mm, r={yarn_radius_mm:.2f}mm)",
        progress=0.04,
    )

    grid = _build_padded_grid(patch, cfg)
    padded_rows = len(grid)
    padded_cols = len(grid[0])
    links = _compute_forward_links(grid)

    all_points: list[_PointRecord] = []
    bobble_markers: list[BobbleMarker] = []

    for r in range(padded_rows):
        # Patch Row 1 (r == pad_bottom) always goes left -> right (+X); Row 2 goes right -> left.
        is_left_to_right = ((r - cfg.pad_bottom) % 2) == 0
        col_indices = range(padded_cols) if is_left_to_right else range(padded_cols - 1, -1, -1)

        row_points: list[_PointRecord] = []
        for c in col_indices:
            cell = grid[r][c]
            if _is_slip_or_float(cell.stitch):
                cell_pts = _build_slip_float_points(
                    cell,
                    pitch_x=pitch_x,
                    pitch_y=pitch_y,
                    depth_z=depth_z,
                    config=cfg,
                )
            else:
                cell_pts, marker = _build_loop_points(
                    cell,
                    links[(r, c)],
                    pitch_x=pitch_x,
                    pitch_y=pitch_y,
                    depth_z=depth_z,
                    config=cfg,
                )
                if marker is not None:
                    bobble_markers.append(marker)

            if not is_left_to_right:
                # Reverse traversal order on WS rows while preserving exact RS Z coordinates!
                cell_pts = list(reversed(cell_pts))

            row_points.extend(cell_pts)

        if r > 0 and all_points and row_points:
            # After a left->right row we turn on the right edge; else left edge.
            prev_was_ltr = ((r - 1 - cfg.pad_bottom) % 2) == 0
            side: Literal["left", "right"] = "right" if prev_was_ltr else "left"
            selvedge = _build_selvedge_turn(
                all_points[-1],
                row_points[0],
                side=side,
                padded_row=r,
                pitch_x=pitch_x,
            )
            all_points.extend(selvedge)

        all_points.extend(row_points)

    coords = np.array([[p.x, p.y, p.z] for p in all_points], dtype=np.float64)
    emit_log(
        on_progress,
        "topology",
        f"Topology ready: {coords.shape[0]} vertices across "
        f"{padded_rows}x{padded_cols} padded grid (bobbles={len(bobble_markers)})",
        level="DEBUG",
        progress=0.06,
    )
    return YarnTopology(
        points=coords,
        is_dummy=np.array([p.is_dummy for p in all_points], dtype=bool),
        is_pinned=np.array([p.is_pinned for p in all_points], dtype=bool),
        padded_row=np.array([p.padded_row for p in all_points], dtype=np.int32),
        padded_col=np.array([p.padded_col for p in all_points], dtype=np.int32),
        patch_row=np.array([p.patch_row for p in all_points], dtype=np.int32),
        patch_col=np.array([p.patch_col for p in all_points], dtype=np.int32),
        symbol=tuple(p.symbol for p in all_points),
        point_kind=tuple(p.point_kind for p in all_points),
        cable_layer=tuple(p.cable_layer for p in all_points),
        cable_direction=tuple(p.cable_direction for p in all_points),
        orig_rows=patch.num_rows,
        orig_cols=patch.num_cols,
        padded_rows=padded_rows,
        padded_cols=padded_cols,
        pad_left=cfg.pad_left,
        pad_right=cfg.pad_right,
        pad_bottom=cfg.pad_bottom,
        pad_top=cfg.pad_top,
        pitch_x=pitch_x,
        pitch_y=pitch_y,
        depth_z=depth_z,
        yarn_radius_mm=yarn_radius_mm,
        bobble_markers=tuple(bobble_markers),
        patch_name=patch.name,
        yarn_name=yarn.name,
    )
