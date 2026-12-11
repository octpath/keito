"""Variable-count shaping (decreases/increases/eyelets/no-stitch) & circular 3D topology builder."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from keito.logging_utils import ProgressCallback, emit_log
from keito.models.patch import (
    DECREASE_STITCHES,
    ZERO_TO_ONE_INCREASES,
    BasicStitch,
    BasicStitchCell,
    CableContinuationCell,
    CableDirection,
    CableLayer,
    CableStartCell,
    IncreaseContinuationCell,
    IncreaseStartCell,
    Patch,
    get_stitch_spec,
)
from keito.models.yarn import YarnConfig

if TYPE_CHECKING:
    from keito.topology.builder import BobbleMarker, TopologyConfig, YarnTopology


@dataclass
class _LiveNode:
    """One live produced stitch (or slipped float) in the variable-count stitch graph."""

    course: int
    idx: int  # 0 .. N_r - 1 left-to-right (RS view)
    patch_row: int  # 1..H if core, 0 if dummy
    patch_col: int  # 1..W if core, 0 if dummy
    is_dummy: bool
    is_pinned: bool
    stitch: BasicStitch
    display_symbol: str
    parent_indices: tuple[int, ...] = ()
    parent_layers: tuple[CableLayer | None, ...] = ()
    parent_sub_z: tuple[float, ...] = ()  # extra Z offset in depth_z units for 3-way decreases
    cable_layer: CableLayer | None = None
    cable_direction: CableDirection | None = None
    cable_raw: str | None = None
    cable_is_three_way: bool = False
    # Surface parameterization (assigned once all courses are built)
    u: float = 0.0  # flat: X in mm; circular: theta in radians
    du_unit: float = 1.0  # flat: pitch_x (mm); circular: 2*pi / N_r (rad)
    v: float = 0.0  # continuous course index


@dataclass(frozen=True)
class _ShapedForwardLink:
    """Outgoing connection from a loop-forming `_LiveNode` to its upper child(ren)."""

    target_course: int
    target_indices: tuple[int, ...]  # 1 for normal/cable/decrease, 2-3 for multi-inc, () if top
    above_sign: int
    crossing_layer: CableLayer | None = None
    crossing_direction: CableDirection | None = None
    crossing_raw: str | None = None
    crossing_is_three_way: bool = False
    is_decrease_parent: bool = False
    decrease_layer: CableLayer | None = None
    decrease_sub_z: float = 0.0


def _stitch_sign(stitch: BasicStitch) -> int:
    spec = get_stitch_spec(stitch)
    return -1 if spec.rs_sign < 0 else 1


def _is_slip_or_float(stitch: BasicStitch) -> bool:
    return stitch in (BasicStitch.SL, BasicStitch.FL)


def _decrease_parent_layers(
    stitch: BasicStitch,
) -> tuple[tuple[CableLayer, ...], tuple[float, ...]]:
    """Return exact JIS front/middle/back overlap ordering for each parent of a decrease.

    JIS RS-view naming rule (strictly enforced):
    - `k2tog` / `p2tog` (左上2目一度): LEFT parent (`idx 0`) is FRONT (`+Z`, leans `/`),
      RIGHT parent (`idx 1`) is BACK (`-Z`).
    - `skp` / `ssk` / `ssp` (右上2目一度): RIGHT parent (`idx 1`) is FRONT (`+Z`, leans `\\`),
      LEFT parent (`idx 0`) is BACK (`-Z`).
    - `cdd` / `p3tog_c` (中上3目一度): CENTER parent (`idx 1`) is FRONT (`+Z`),
      LEFT (`idx 0`) and RIGHT (`idx 2`) converge BEHIND (`-Z`) with slight Z separation.
    - `k3tog` / `p3tog` (左上3目一度): LEFT=FRONT, CENTER=MIDDLE, RIGHT=BACK.
    - `sk2p` / `sssp` (右上3目一度): LEFT=BACK, CENTER=MIDDLE, RIGHT=FRONT.
    """
    if stitch in (BasicStitch.K2TOG, BasicStitch.P2TOG):
        return (CableLayer.FRONT, CableLayer.BACK), (0.0, 0.0)
    if stitch in (BasicStitch.SKP, BasicStitch.SSP):
        return (CableLayer.BACK, CableLayer.FRONT), (0.0, 0.0)
    if stitch in (BasicStitch.CDD, BasicStitch.P3TOG_C):
        return (CableLayer.BACK, CableLayer.FRONT, CableLayer.BACK), (-0.05, 0.0, -0.60)
    if stitch in (BasicStitch.K3TOG, BasicStitch.P3TOG):
        return (CableLayer.FRONT, CableLayer.MIDDLE, CableLayer.BACK), (0.0, 0.0, 0.0)
    if stitch in (BasicStitch.SK2P, BasicStitch.SSSP):
        return (CableLayer.BACK, CableLayer.MIDDLE, CableLayer.FRONT), (0.0, 0.0, 0.0)
    return (), ()


def _first_live_stitch_of_row(
    patch: Patch, row_num: int, *, from_right: bool = False
) -> BasicStitch:
    row = patch.get_row(row_num)
    cells = reversed(row.cells) if from_right else iter(row.cells)
    for cell in cells:
        if isinstance(cell, BasicStitchCell) and cell.stitch is not BasicStitch.NO_STITCH:
            return BasicStitch.P if _stitch_sign(cell.stitch) < 0 else BasicStitch.K
        if isinstance(cell, CableStartCell):
            st = cell.cable.right_bundle[-1] if from_right else cell.cable.left_bundle[0]
            return BasicStitch.P if _stitch_sign(st) < 0 else BasicStitch.K
        if isinstance(cell, IncreaseStartCell):
            return BasicStitch.P if _stitch_sign(cell.stitch) < 0 else BasicStitch.K
    return BasicStitch.K


def _dummy_boundary_pattern(
    patch: Patch,
    row_num: int,
    count: int,
) -> list[BasicStitch]:
    """Build `count` plain k/p dummy stitches matching the knit/purl rhythm of `row_num`."""
    row = patch.get_row(row_num)
    out: list[BasicStitch] = []
    for cell in row.cells:
        if isinstance(cell, BasicStitchCell):
            if cell.stitch is BasicStitch.NO_STITCH:
                continue
            st = BasicStitch.P if _stitch_sign(cell.stitch) < 0 else BasicStitch.K
            # Repeat by consumed count when mirroring row 1 downward, else produced count
            out.append(st)
        elif isinstance(cell, CableStartCell):
            for m in cell.cable.stitch_mappings():
                out.append(BasicStitch.P if _stitch_sign(m.stitch) < 0 else BasicStitch.K)
        elif isinstance(cell, IncreaseStartCell):
            st = BasicStitch.P if _stitch_sign(cell.stitch) < 0 else BasicStitch.K
            out.extend([st] * cell.produce)
    if not out:
        return [BasicStitch.K] * count
    if len(out) == count:
        return out
    if len(out) < count:
        return out + [out[-1]] * (count - len(out))
    return out[:count]


def _build_live_courses(
    patch: Patch,
    config: TopologyConfig,
) -> tuple[list[list[_LiveNode]], int, int, int, int]:
    """Construct variable-width live-stitch courses with parent connectivity.

    Returns:
        `(courses, pad_left_eff, pad_right_eff, pad_bottom_eff, pad_top_eff)`
    """
    is_circular = patch.knitting_mode == "circular"
    has_cast_on = patch.bottom_edge == "cast_on"
    has_bind_off = patch.top_edge == "bind_off"
    has_crown_gather = is_circular and patch.top_edge == "crown_gather"
    has_finished_edge = has_cast_on or has_bind_off

    pad_l = 0 if (is_circular or has_finished_edge) else config.pad_left
    pad_r = 0 if (is_circular or has_finished_edge) else config.pad_right
    pad_b = 0 if has_cast_on else (max(1, config.pad_bottom) if is_circular else config.pad_bottom)
    pad_t = 0 if (has_bind_off or has_crown_gather) else config.pad_top

    total_rows = patch.num_rows + pad_b + pad_t
    courses: list[list[_LiveNode]] = []

    row1_consume = max(1, patch.rows[0].consumed_count)
    top_produce = max(1, patch.rows[-1].produced_count)
    bottom_template = _dummy_boundary_pattern(patch, 1, row1_consume)
    top_template = _dummy_boundary_pattern(patch, patch.num_rows, top_produce)

    # Detect vertical alternation (seed / garter) at bottom and top for clean edge extension
    def _row_is_vertically_alternating(r_edge: int, r_in: int) -> bool:
        if patch.num_rows < 2:
            return False
        a = _dummy_boundary_pattern(patch, r_edge, 1)[0]
        b = _dummy_boundary_pattern(patch, r_in, 1)[0]
        if a == b:
            return False
        if patch.num_rows >= 3:
            r_in2 = r_in + (1 if r_in > r_edge else -1)
            c = _dummy_boundary_pattern(patch, r_in2, 1)[0]
            return b != c
        return True

    flip_bottom = _row_is_vertically_alternating(1, min(2, patch.num_rows))
    flip_top = _row_is_vertically_alternating(patch.num_rows, max(1, patch.num_rows - 1))

    def _maybe_flip(st: BasicStitch, do_flip: bool) -> BasicStitch:
        if not do_flip:
            return st
        return BasicStitch.P if st is BasicStitch.K else BasicStitch.K

    for r in range(total_rows):
        nodes: list[_LiveNode] = []
        is_bottom_ring = r == 0
        is_top_ring = (r == total_rows - 1) and (pad_t > 0)

        if r < pad_b:
            # Bottom dummy cast-on courses
            dr = pad_b - r
            do_flip = flip_bottom and (dr % 2 == 1)
            left_st = _maybe_flip(bottom_template[0], do_flip)
            right_st = _maybe_flip(bottom_template[-1], do_flip)
            full_st = (
                [left_st] * pad_l
                + [_maybe_flip(s, do_flip) for s in bottom_template]
                + [right_st] * pad_r
            )
            for j, st in enumerate(full_st):
                pinned = is_bottom_ring or (not is_circular and (j == 0 or j == len(full_st) - 1))
                parents = (j,) if r > 0 else ()
                nodes.append(
                    _LiveNode(
                        course=r,
                        idx=j,
                        patch_row=0,
                        patch_col=0,
                        is_dummy=True,
                        is_pinned=pinned,
                        stitch=st,
                        display_symbol=f"dummy:{st.value}",
                        parent_indices=parents,
                        parent_layers=(None,) if parents else (),
                        parent_sub_z=(0.0,) if parents else (),
                    )
                )
            courses.append(nodes)
            continue

        if r >= pad_b + patch.num_rows:
            # Top dummy courses (only when not crown-gathered)
            dr = r - (pad_b + patch.num_rows - 1)
            do_flip = flip_top and (dr % 2 == 1)
            left_st = _maybe_flip(top_template[0], do_flip)
            right_st = _maybe_flip(top_template[-1], do_flip)
            full_st = (
                [left_st] * pad_l
                + [_maybe_flip(s, do_flip) for s in top_template]
                + [right_st] * pad_r
            )
            for j, st in enumerate(full_st):
                pinned = is_top_ring or (not is_circular and (j == 0 or j == len(full_st) - 1))
                parents = (j,) if r > 0 else ()
                nodes.append(
                    _LiveNode(
                        course=r,
                        idx=j,
                        patch_row=0,
                        patch_col=0,
                        is_dummy=True,
                        is_pinned=pinned,
                        stitch=st,
                        display_symbol=f"dummy:{st.value}",
                        parent_indices=parents,
                        parent_layers=(None,) if parents else (),
                        parent_sub_z=(0.0,) if parents else (),
                    )
                )
            courses.append(nodes)
            continue

        # Core patch row (1-based `orig_row_num`)
        orig_row_num = r - pad_b + 1
        orig_row = patch.get_row(orig_row_num)
        has_prev = r > 0
        src = 0  # running parent index into courses[r - 1]

        # Left dummy padding columns (flat mode only)
        if pad_l > 0:
            left_st = _first_live_stitch_of_row(patch, orig_row_num, from_right=False)
            for k_pad in range(pad_l):
                pinned = k_pad == 0
                parents = (src,) if has_prev else ()
                nodes.append(
                    _LiveNode(
                        course=r,
                        idx=len(nodes),
                        patch_row=0,
                        patch_col=0,
                        is_dummy=True,
                        is_pinned=pinned,
                        stitch=left_st,
                        display_symbol=f"dummy:{left_st.value}",
                        parent_indices=parents,
                        parent_layers=(None,) if parents else (),
                        parent_sub_z=(0.0,) if parents else (),
                    )
                )
                if has_prev:
                    src += 1

        # Scan core row cells left-to-right
        for cell in orig_row.cells:
            if isinstance(cell, (CableContinuationCell, IncreaseContinuationCell)):
                continue

            if isinstance(cell, CableStartCell):
                w = cell.cable.width
                mappings_by_tgt = {m.target_offset: m for m in cell.cable.stitch_mappings()}
                for off in range(w):
                    m = mappings_by_tgt[off]
                    parents = (src + m.source_offset,) if has_prev else ()
                    nodes.append(
                        _LiveNode(
                            course=r,
                            idx=len(nodes),
                            patch_row=orig_row_num,
                            patch_col=cell.col + off,
                            is_dummy=False,
                            is_pinned=False,
                            stitch=m.stitch,
                            display_symbol=f"{cell.cable.raw} [{m.layer.value}:{m.stitch.value}]",
                            parent_indices=parents,
                            parent_layers=(m.layer,) if parents else (),
                            parent_sub_z=(0.0,) if parents else (),
                            cable_layer=m.layer,
                            cable_direction=cell.cable.direction,
                            cable_raw=cell.cable.raw,
                            cable_is_three_way=cell.cable.is_three_way,
                        )
                    )
                if has_prev:
                    src += w
                continue

            if isinstance(cell, IncreaseStartCell):
                # 1 -> 2 (`inc_r`, `inc_l`, `pinc_r`, `pinc_l`) or 1 -> 3 (`inc3`)
                n_prod = cell.produce
                parents = (src,) if has_prev else ()
                for off in range(n_prod):
                    nodes.append(
                        _LiveNode(
                            course=r,
                            idx=len(nodes),
                            patch_row=orig_row_num,
                            patch_col=cell.col + off,
                            is_dummy=False,
                            is_pinned=False,
                            stitch=cell.stitch,
                            display_symbol=f"{cell.stitch.value}[{off + 1}/{n_prod}]",
                            parent_indices=parents,
                            parent_layers=(None,) if parents else (),
                            parent_sub_z=(0.0,) if parents else (),
                        )
                    )
                if has_prev:
                    src += 1
                continue

            assert isinstance(cell, BasicStitchCell)
            st = cell.stitch
            if st is BasicStitch.NO_STITCH:
                continue

            if st in DECREASE_STITCHES:
                n_cons = cell.consume
                layers, sub_zs = _decrease_parent_layers(st)
                parents = tuple(src + k for k in range(n_cons)) if has_prev else ()
                nodes.append(
                    _LiveNode(
                        course=r,
                        idx=len(nodes),
                        patch_row=orig_row_num,
                        patch_col=cell.col,
                        is_dummy=False,
                        is_pinned=False,
                        stitch=st,
                        display_symbol=st.value,
                        parent_indices=parents,
                        parent_layers=layers if parents else (),
                        parent_sub_z=sub_zs if parents else (),
                    )
                )
                if has_prev:
                    src += n_cons
                continue

            if st in ZERO_TO_ONE_INCREASES:
                nodes.append(
                    _LiveNode(
                        course=r,
                        idx=len(nodes),
                        patch_row=orig_row_num,
                        patch_col=cell.col,
                        is_dummy=False,
                        is_pinned=False,
                        stitch=st,
                        display_symbol=st.value,
                        parent_indices=(),
                        parent_layers=(),
                        parent_sub_z=(),
                    )
                )
                continue

            # Standard 1 -> 1 stitch (`k`, `p`, `kt`, `pt`, `sl`, `fl`, `mb`)
            parents = (src,) if has_prev else ()
            nodes.append(
                _LiveNode(
                    course=r,
                    idx=len(nodes),
                    patch_row=orig_row_num,
                    patch_col=cell.col,
                    is_dummy=False,
                    is_pinned=False,
                    stitch=st,
                    display_symbol=st.value,
                    parent_indices=parents,
                    parent_layers=(None,) if parents else (),
                    parent_sub_z=(0.0,) if parents else (),
                )
            )
            if has_prev:
                src += 1

        # Right dummy padding columns (flat mode only)
        if pad_r > 0:
            right_st = _first_live_stitch_of_row(patch, orig_row_num, from_right=True)
            for k_pad in range(pad_r):
                pinned = k_pad == pad_r - 1
                parents = (src,) if has_prev else ()
                nodes.append(
                    _LiveNode(
                        course=r,
                        idx=len(nodes),
                        patch_row=0,
                        patch_col=0,
                        is_dummy=True,
                        is_pinned=pinned,
                        stitch=right_st,
                        display_symbol=f"dummy:{right_st.value}",
                        parent_indices=parents,
                        parent_layers=(None,) if parents else (),
                        parent_sub_z=(0.0,) if parents else (),
                    )
                )
                if has_prev:
                    src += 1

        if has_prev and src != len(courses[r - 1]):
            raise ValueError(
                f"Internal stitch graph mismatch on padded row {r}: "
                f"consumed {src} vs prev course {len(courses[r - 1])}."
            )
        courses.append(nodes)

    return courses, pad_l, pad_r, pad_b, pad_t


def _compute_shaped_forward_links(
    courses: list[list[_LiveNode]],
    *,
    top_bind_off: bool = False,
) -> dict[tuple[int, int], _ShapedForwardLink]:
    """Compute outgoing links from every loop-forming `_LiveNode` to its upper child(ren)."""
    num_rows = len(courses)

    # Inverse adjacency: (r, parent_idx) -> list[(child_idx, parent_layer, sub_z, child_node)]
    children_map: list[dict[int, list[tuple[int, CableLayer | None, float]]]] = [
        {} for _ in range(num_rows)
    ]
    for r in range(1, num_rows):
        for child in courses[r]:
            for p_pos, p_idx in enumerate(child.parent_indices):
                p_layer = child.parent_layers[p_pos] if p_pos < len(child.parent_layers) else None
                p_sub_z = child.parent_sub_z[p_pos] if p_pos < len(child.parent_sub_z) else 0.0
                children_map[r - 1].setdefault(p_idx, []).append((child.idx, p_layer, p_sub_z))

    links: dict[tuple[int, int], _ShapedForwardLink] = {}
    for r in range(num_rows):
        for node in courses[r]:
            if _is_slip_or_float(node.stitch):
                continue

            cur_r = r
            cur_idx = node.idx
            crossing_layer: CableLayer | None = None
            crossing_dir: CableDirection | None = None
            crossing_raw: str | None = None
            crossing_3way = False

            while cur_r + 1 < num_rows:
                outs = children_map[cur_r].get(cur_idx, [])
                if not outs:
                    break
                # Multi-child increase (1->2 or 1->3): connect crown across all sibling children
                if len(outs) > 1:
                    tgt_indices = tuple(o[0] for o in outs)
                    first_child = courses[cur_r + 1][tgt_indices[0]]
                    links[(r, node.idx)] = _ShapedForwardLink(
                        target_course=cur_r + 1,
                        target_indices=tgt_indices,
                        above_sign=_stitch_sign(first_child.stitch),
                        crossing_layer=crossing_layer,
                        crossing_direction=crossing_dir,
                        crossing_raw=crossing_raw,
                        crossing_is_three_way=crossing_3way,
                    )
                    break

                nxt_idx, p_layer, p_sub_z = outs[0]
                nxt_node = courses[cur_r + 1][nxt_idx]
                if nxt_node.cable_layer is not None and crossing_layer is None:
                    crossing_layer = nxt_node.cable_layer
                    crossing_dir = nxt_node.cable_direction
                    crossing_raw = nxt_node.cable_raw
                    crossing_3way = nxt_node.cable_is_three_way

                cur_r = cur_r + 1
                cur_idx = nxt_idx
                if not _is_slip_or_float(nxt_node.stitch):
                    is_dec = nxt_node.stitch in DECREASE_STITCHES
                    links[(r, node.idx)] = _ShapedForwardLink(
                        target_course=cur_r,
                        target_indices=(cur_idx,),
                        above_sign=_stitch_sign(nxt_node.stitch),
                        crossing_layer=crossing_layer if not is_dec else None,
                        crossing_direction=crossing_dir if not is_dec else None,
                        crossing_raw=crossing_raw if not is_dec else None,
                        crossing_is_three_way=crossing_3way if not is_dec else False,
                        is_decrease_parent=is_dec,
                        decrease_layer=p_layer if is_dec else None,
                        decrease_sub_z=p_sub_z if is_dec else 0.0,
                    )
                    break
            else:
                # Bind-off follows "bind off in pattern" (`above_sign = self_sign`) so knit columns
                # tuck crowns to -n and purl columns form front purl bumps at +n seamlessly.
                top_sign = _stitch_sign(node.stitch)
                links[(r, node.idx)] = _ShapedForwardLink(
                    target_course=cur_r + 1,
                    target_indices=(),
                    above_sign=top_sign,
                    crossing_layer=crossing_layer,
                    crossing_direction=crossing_dir,
                    crossing_raw=crossing_raw,
                    crossing_is_three_way=crossing_3way,
                )

            if (r, node.idx) not in links:
                top_sign = _stitch_sign(node.stitch)
                links[(r, node.idx)] = _ShapedForwardLink(
                    target_course=cur_r + 1,
                    target_indices=(),
                    above_sign=top_sign,
                )

    return links


class _SurfaceMapper:
    """Maps local `(u, v, n)` stitch coordinates to 3D `(x, y, z)` for flat or circular meshes."""

    def __init__(
        self,
        *,
        is_circular: bool,
        crown_gather: bool,
        courses: list[list[_LiveNode]],
        pad_bottom: int,
        pitch_x: float,
        pitch_y: float,
        yarn_radius_mm: float,
    ) -> None:
        self.is_circular = is_circular
        self.crown_gather = crown_gather
        self.pitch_x = pitch_x
        self.pitch_y = pitch_y
        self.yarn_radius_mm = yarn_radius_mm
        self.num_rows = len(courses)
        self.course_counts = np.array([len(c) for c in courses], dtype=np.float64)

        if not is_circular:
            self.radii = np.zeros(self.num_rows + 1, dtype=np.float64)
            self.heights = np.arange(self.num_rows + 1, dtype=np.float64) * pitch_y
            self.pack_ratios = np.ones(self.num_rows + 1, dtype=np.float64)
            return

        # Natural stitch-count radii R_nat[r] = N_r * pitch_x / (2*pi).
        n_top = max(1, len(courses[-1]))
        r_apex = max(2.15 * yarn_radius_mm, 0.075 * n_top * yarn_radius_mm)
        raw_r = np.array(
            [
                max(len(courses[r]) * pitch_x / (2.0 * math.pi), r_apex)
                for r in range(self.num_rows)
            ],
            dtype=np.float64,
        )

        # Gentle 3-tap smoothing over tapering regions turns alternating decrease steps into a
        # smooth beanie dome while leaving constant-width cylinders untouched!
        smooth_r = raw_r.copy()
        for r in range(1, self.num_rows - 1):
            smooth_r[r] = 0.20 * raw_r[r - 1] + 0.60 * raw_r[r] + 0.20 * raw_r[r + 1]

        if crown_gather and self.num_rows >= 2:
            # Build a smooth meridian dome envelope converging to compact `r_apex` at the top,
            # whether the chart has explicit crown decreases OR is a plain straight cylinder!
            # Compute how many upper courses are needed so each meridian step stays <= pitch_y.
            r_top_row = self.num_rows - 1
            r_core_start = min(pad_bottom, r_top_row)
            r_body = float(np.max(smooth_r[r_core_start:]))
            # Check how much radial narrowing still needs to be absorbed by the dome envelope.
            dr_needed = max(0.0, float(smooth_r[r_top_row]) - r_apex)
            if dr_needed > 0.35 * pitch_y:
                # Choose dome span K_dome so radial steps are gentle (<= 0.90 * pitch_y per row)
                # while keeping a lower cylinder/brim whenever enough rows exist.
                k_dome = max(4, int(math.ceil(1.35 * (r_body - r_apex) / max(pitch_y, 1e-6))))
                dome_start = max(r_core_start + 1, r_top_row - k_dome)
                if dome_start >= r_top_row:
                    dome_start = max(0, r_top_row - 1)
                r_start = float(smooth_r[dome_start])
                denom = max(1, (r_top_row + 1) - dome_start)
                # Smooth cosine quarter-dome from r_start (at dome_start) -> r_apex (at r_top + 1)
                for r in range(dome_start, self.num_rows):
                    t = (r - dome_start) / denom
                    r_env = r_apex + (r_start - r_apex) * math.cos(0.5 * math.pi * (t**1.12))
                    smooth_r[r] = min(smooth_r[r], max(r_apex, r_env))
            # Top crown arch level (v = num_rows) lands cleanly at r_apex.
            top_ext_r = min(float(smooth_r[-1]), r_apex)
        else:
            top_ext_r = float(smooth_r[-1])

        self.radii = np.concatenate([smooth_r, [top_ext_r]])

        # Record local circumferential packing ratio: actual_circ / natural_circ in (0, 1].
        # Equals 1.0 on normal cylinders & decreased crowns; < 1.0 on gathered un-decreased domes.
        pack = np.ones(self.num_rows + 1, dtype=np.float64)
        for r in range(self.num_rows):
            nat_c = max(len(courses[r]) * pitch_x, 1e-6)
            pack[r] = min(1.0, (2.0 * math.pi * float(self.radii[r])) / nat_c)
        pack[self.num_rows] = min(
            1.0, (2.0 * math.pi * float(self.radii[self.num_rows])) / max(n_top * pitch_x, 1e-6)
        )
        self.pack_ratios = pack

        # Integrate meridian height Y[r] preserving true stitch height pitch_y along dome slope.
        heights = np.zeros(self.num_rows + 1, dtype=np.float64)
        for r in range(1, self.num_rows + 1):
            dr = float(self.radii[r] - self.radii[r - 1])
            dy = math.sqrt(max(pitch_y * pitch_y - 0.88 * dr * dr, (0.32 * pitch_y) ** 2))
            heights[r] = heights[r - 1] + dy
        self.heights = heights

    def assign_node_coords(self, courses: list[list[_LiveNode]]) -> None:
        if not self.is_circular:
            for r, row in enumerate(courses):
                n_r = len(row)
                for j, node in enumerate(row):
                    node.u = (j - 0.5 * (n_r - 1)) * self.pitch_x
                    node.du_unit = self.pitch_x
                    node.v = float(r)
            return

        # Strictly horizontal closed rings (v = float(r)) eliminate the 1-row helical notch on
        # Row 1 bottom brim & open-top Row H! Course transitions step up inside the back BOR seam.
        for r, row in enumerate(courses):
            n_r = len(row)
            dtheta = 2.0 * math.pi / max(1, n_r)
            for j, node in enumerate(row):
                node.u = 2.0 * math.pi * ((j + 0.5) / max(1, n_r) - 0.5)
                node.du_unit = dtheta
                node.v = float(r)

    def pack_ratio_at_v(self, v: float) -> float:
        if not self.is_circular:
            return 1.0
        clamped = min(max(v, 0.0), float(self.num_rows))
        i0 = int(math.floor(clamped))
        i1 = min(self.num_rows, i0 + 1)
        t = clamped - i0
        return float((1.0 - t) * self.pack_ratios[i0] + t * self.pack_ratios[i1])

    def delta_u(self, u_from: float, u_to: float) -> float:
        diff = u_to - u_from
        if self.is_circular:
            return (diff + math.pi) % (2.0 * math.pi) - math.pi
        return diff

    def _eval_r_y_slope(self, v: float) -> tuple[float, float, float, float]:
        n = self.num_rows
        if v <= 0.0:
            r0, r1 = float(self.radii[0]), float(self.radii[min(1, n)])
            y0, y1 = float(self.heights[0]), float(self.heights[min(1, n)])
            dr = r1 - r0
            dy = max(y1 - y0, 1e-6)
            return max(0.6 * self.yarn_radius_mm, r0 + v * dr), y0 + v * dy, dr, dy
        if v >= float(n):
            r0, r1 = float(self.radii[max(0, n - 1)]), float(self.radii[n])
            y0, y1 = float(self.heights[max(0, n - 1)]), float(self.heights[n])
            dr = r1 - r0
            dy = max(y1 - y0, 1e-6)
            dv = v - float(n)
            return max(0.6 * self.yarn_radius_mm, r1 + dv * dr), y1 + dv * dy, dr, dy

        i0 = int(math.floor(v))
        i1 = min(n, i0 + 1)
        t = v - i0
        rad = (1.0 - t) * float(self.radii[i0]) + t * float(self.radii[i1])
        y_val = (1.0 - t) * float(self.heights[i0]) + t * float(self.heights[i1])

        # Smooth central-difference meridian tangent so surface normals don't kink at course rows
        lo = max(0, i0 - 1)
        hi = min(n, i1 + 1)
        span = max(1, hi - lo)
        dr = (float(self.radii[hi]) - float(self.radii[lo])) / span
        dy = max((float(self.heights[hi]) - float(self.heights[lo])) / span, 1e-6)
        return rad, y_val, dr, dy

    def to_xyz(self, u: float, v: float, n: float) -> tuple[float, float, float]:
        if not self.is_circular:
            return (u, v * self.pitch_y, n)

        rad, y_val, dr, dy = self._eval_r_y_slope(v)
        ds = math.hypot(dr, dy)
        t_r = dr / ds
        t_y = dy / ds
        # Outward normal perpendicular to meridian tangent: tilts upward (+Y) on beanie dome!
        n_r = t_y
        n_y = -t_r

        # Gentle fabric gather pleats on highly compressed un-decreased dome rings (fading cleanly
        # to zero on the straight cylinder and at the very apex).
        pleat = 0.0
        if self.crown_gather:
            pack = self.pack_ratio_at_v(v)
            if pack < 0.78:
                taper = min(1.0, (0.78 - pack) / 0.45) * min(1.0, rad / (3.0 * self.yarn_radius_mm))
                pleat = 0.55 * self.yarn_radius_mm * taper * math.sin(6.0 * u)

        r_total = max(0.45 * self.yarn_radius_mm, rad + (n + pleat) * n_r)
        return (
            r_total * math.sin(u),
            y_val + (n + pleat) * n_y,
            r_total * math.cos(u),
        )


def generate_shaped_or_circular_topology(
    patch: Patch,
    yarn: YarnConfig,
    config: TopologyConfig,
    *,
    on_progress: ProgressCallback | None = None,
) -> YarnTopology:
    """Generate 3D centerline for variable-count shaped flat patches and circular tubes/hats."""
    from keito.topology.builder import (
        BobbleMarker,
        YarnTopology,
        _build_selvedge_turn,
        _cable_plane_z,
        _layer_bias,
        _PointRecord,
    )

    ng = yarn.normalized_gauge
    pitch_x = ng.stitch_width_mm
    pitch_y = ng.stitch_height_mm
    yarn_radius_mm = yarn.thickness.radius_mm
    depth_z = config.depth_z_radius_scale * yarn_radius_mm
    is_circular = patch.knitting_mode == "circular"
    has_cast_on = patch.bottom_edge == "cast_on"
    has_bind_off = patch.top_edge == "bind_off"
    crown_gather = bool(patch.top_edge == "crown_gather" and is_circular)

    emit_log(
        on_progress,
        "topology",
        f"Building {'circular' if is_circular else 'shaped flat'} 3D centerline for "
        f"'{patch.name or 'patch'}' ({patch.num_rows}r x {patch.num_cols}c, "
        f"live={patch.row_live_counts[0]}->{patch.row_live_counts[-1]}, "
        f"edges={patch.bottom_edge}/{patch.top_edge}, pitch={pitch_x:.2f}x{pitch_y:.2f}mm)",
        progress=0.04,
    )

    courses, pad_l, pad_r, pad_b, pad_t = _build_live_courses(patch, config)
    padded_rows = len(courses)
    padded_cols = max(len(row) for row in courses)
    links = _compute_shaped_forward_links(courses, top_bind_off=has_bind_off)

    mapper = _SurfaceMapper(
        is_circular=is_circular,
        crown_gather=crown_gather,
        courses=courses,
        pad_bottom=pad_b,
        pitch_x=pitch_x,
        pitch_y=pitch_y,
        yarn_radius_mm=yarn_radius_mm,
    )
    mapper.assign_node_coords(courses)

    all_points: list[_PointRecord] = []
    bobble_markers: list[BobbleMarker] = []

    def _emit_loop_for_node(
        node: _LiveNode,
        link: _ShapedForwardLink,
    ) -> list[_PointRecord]:
        u_base = node.u
        v_base = node.v
        du_b = node.du_unit

        # Resolve target top surface coordinates (single child, multi-child fan, or open top)
        if len(link.target_indices) == 1:
            tgt = courses[link.target_course][link.target_indices[0]]
            u_top = u_base + mapper.delta_u(u_base, tgt.u)
            v_top = tgt.v
            du_t = tgt.du_unit
            u_top_left = u_top
            u_top_right = u_top
        elif len(link.target_indices) > 1:
            t_first = courses[link.target_course][link.target_indices[0]]
            t_last = courses[link.target_course][link.target_indices[-1]]
            u_top_left = u_base + mapper.delta_u(u_base, t_first.u)
            u_top_right = u_base + mapper.delta_u(u_base, t_last.u)
            u_top = 0.5 * (u_top_left + u_top_right)
            v_top = 0.5 * (t_first.v + t_last.v)
            du_t = 0.5 * (t_first.du_unit + t_last.du_unit)
        else:
            u_top = u_base
            u_top_left = u_base
            u_top_right = u_base
            # Keep Row H at full natural stitch height so the 2-legged PSSO bind-off loops open
            # Row H's knit V's and purl bumps identically to interior rows 1..(H-1).
            v_top = v_base + 1.0
            du_t = du_b

        s = float(_stitch_sign(node.stitch))
        s_top = float(link.above_sign)
        base_bias = _layer_bias(node.cable_layer, depth_z, config)
        top_bias = _layer_bias(link.crossing_layer, depth_z, config)

        z_foot = -s * depth_z + base_bias
        z_leg = s * depth_z + base_bias
        z_shoulder = s_top * depth_z + top_bias
        z_crown = -s_top * depth_z + top_bias

        w_sinker_b = 0.44 * du_b
        w_neck_b = 0.155 * du_b
        w_mid_b = 0.235 * du_b
        w_head_t = 0.32 * du_t
        w_crown_t = 0.29 * du_t

        base_layer_str = node.cable_layer.value if node.cable_layer is not None else None
        base_dir_str = node.cable_direction.value if node.cable_direction is not None else None
        cross_layer_str = link.crossing_layer.value if link.crossing_layer is not None else None
        cross_dir_str = (
            link.crossing_direction.value if link.crossing_direction is not None else None
        )

        def mk(
            u_val: float,
            v_val: float,
            n_val: float,
            *,
            kind: str = "stitch",
            symbol: str = node.display_symbol,
            layer: str | None = base_layer_str,
            direction: str | None = base_dir_str,
        ) -> _PointRecord:
            x, y, z = mapper.to_xyz(u_val, v_val, n_val)
            return _PointRecord(
                x=x,
                y=y,
                z=z,
                is_dummy=node.is_dummy,
                is_pinned=node.is_pinned,
                padded_row=node.course,
                padded_col=node.idx,
                patch_row=node.patch_row,
                patch_col=node.patch_col,
                symbol=symbol,
                point_kind=kind,
                cable_layer=layer,
                cable_direction=direction,
            )

        is_yo = node.stitch is BasicStitch.YO
        is_bar_inc = node.stitch in (
            BasicStitch.M1R,
            BasicStitch.M1L,
            BasicStitch.M1RP,
            BasicStitch.M1LP,
            BasicStitch.M1_LOOP,
        )
        is_twisted = node.stitch in (BasicStitch.KT, BasicStitch.PT) or is_bar_inc
        is_cable = link.crossing_layer is not None
        is_dec_parent = link.is_decrease_parent and link.decrease_layer is not None
        is_bobble = node.stitch is BasicStitch.MB

        # 1. Special open eyelet for `yo` (かけ目): wide base arch without neck pinch -> lace hole!
        if is_yo and not is_cable and not is_dec_parent:
            v_mid = 0.5 * (v_base + 0.14 + v_top - 0.14)
            u_mid = 0.5 * (u_base + u_top)
            return [
                mk(u_base - w_sinker_b, v_base - 0.06, 0.25 * z_leg, kind="eyelet"),
                mk(u_base - 0.34 * du_b, v_base + 0.14, 0.75 * z_leg, kind="eyelet"),
                mk(u_mid - 0.36 * du_b, v_mid, z_leg, kind="eyelet"),
                mk(u_top_left - w_head_t, v_top - 0.14, z_shoulder, kind="eyelet"),
                mk(u_top_left - w_crown_t, v_top + 0.18, z_crown, kind="eyelet"),
                mk(u_top, v_top + 0.28, z_crown, kind="eyelet"),
                mk(u_top_right + w_crown_t, v_top + 0.18, z_crown, kind="eyelet"),
                mk(u_top_right + w_head_t, v_top - 0.14, z_shoulder, kind="eyelet"),
                mk(u_mid + 0.36 * du_b, v_mid, z_leg, kind="eyelet"),
                mk(u_base + 0.34 * du_b, v_base + 0.14, 0.75 * z_leg, kind="eyelet"),
                mk(u_base + w_sinker_b, v_base - 0.06, 0.25 * z_leg, kind="eyelet"),
            ]

        # 2. Entry sinker -> narrow V-root (bar increases dip lower to catch the running thread)
        v_foot_dip = -0.26 if is_bar_inc else -0.16
        pts: list[_PointRecord] = [
            mk(u_base - w_sinker_b, v_base + v_foot_dip, z_foot),
            mk(u_base - w_neck_b, v_base - 0.12, z_foot),
            mk(u_base - w_neck_b, v_base + 0.14, z_leg),
        ]

        if is_dec_parent:
            # Parent stitch converging into a 2->1 or 3->1 decrease:
            # JIS FRONT parent climbs clearly in front (+Z); BACK parent tucks behind (-Z);
            # both crowns hook cleanly behind the decrease stitch's emerging V-root!
            assert link.decrease_layer is not None
            if link.decrease_layer is CableLayer.FRONT:
                dec_leg_shift = 0.85 * depth_z
                dec_crown_shift = 0.28 * depth_z
                dec_kind = "decrease_front"
            elif link.decrease_layer is CableLayer.MIDDLE:
                dec_leg_shift = 0.0
                dec_crown_shift = -0.08 * depth_z
                dec_kind = "decrease_mid"
            else:
                dec_leg_shift = -0.85 * depth_z + link.decrease_sub_z * depth_z
                dec_crown_shift = -0.30 * depth_z + 0.85 * link.decrease_sub_z * depth_z
                dec_kind = "decrease_back"

            dec_layer_str = link.decrease_layer.value
            v_mid = 0.5 * (v_base + 0.14 + v_top - 0.14)
            u_mid = 0.5 * (u_base + u_top)
            z_dec_mid = z_leg + dec_leg_shift
            z_dec_sh = z_shoulder + 0.55 * dec_leg_shift
            z_dec_cr = z_crown + dec_crown_shift

            pts.extend(
                [
                    mk(u_mid - w_mid_b, v_mid, z_dec_mid, kind=dec_kind, layer=dec_layer_str),
                    mk(
                        u_top - w_head_t,
                        v_top - 0.14,
                        z_dec_sh,
                        kind=dec_kind,
                        layer=dec_layer_str,
                    ),
                    mk(
                        u_top - w_crown_t,
                        v_top + 0.18,
                        z_dec_cr,
                        kind=dec_kind,
                        layer=dec_layer_str,
                    ),
                    mk(u_top, v_top + 0.28, z_dec_cr, kind=dec_kind, layer=dec_layer_str),
                    mk(
                        u_top + w_crown_t,
                        v_top + 0.18,
                        z_dec_cr,
                        kind=dec_kind,
                        layer=dec_layer_str,
                    ),
                    mk(
                        u_top + w_head_t,
                        v_top - 0.14,
                        z_dec_sh,
                        kind=dec_kind,
                        layer=dec_layer_str,
                    ),
                    mk(u_mid + w_mid_b, v_mid, z_dec_mid, kind=dec_kind, layer=dec_layer_str),
                ]
            )
        elif is_twisted and not is_cable:
            # Twisted stitch (`kt`/`pt`) or closed bar increase (`m1r`/`m1l`/`m1rp`/`m1lp`/
            # `m1_loop`) with narrow crossed neck so no eyelet opens.
            v_twist = v_base + 0.36
            z_twist_base = 0.65 * z_leg + 0.35 * z_shoulder
            twist_dir = -1.0 if node.stitch in (BasicStitch.M1L, BasicStitch.M1LP) else 1.0
            dz_twist = twist_dir * config.twist_z_scale * depth_z
            pts.extend(
                [
                    mk(u_base, v_twist, z_twist_base + dz_twist),
                    mk(u_top_right + w_head_t, v_top - 0.14, z_shoulder),
                    mk(u_top_right + w_crown_t, v_top + 0.18, z_crown),
                    mk(u_top, v_top + 0.28, z_crown),
                    mk(u_top_left - w_crown_t, v_top + 0.18, z_crown),
                    mk(u_top_left - w_head_t, v_top - 0.14, z_shoulder),
                    mk(u_base, v_twist, z_twist_base - dz_twist),
                ]
            )
        elif is_cable:
            assert link.crossing_layer is not None
            z_plane = _cable_plane_z(
                link.crossing_layer,
                depth_z,
                config,
                is_three_way=link.crossing_is_three_way,
            )
            cross_sym = f"{link.crossing_raw} [{link.crossing_layer.value}:cross]"
            u_span = abs(u_top - u_base) / max(du_b, 1e-6)
            sub_steps = max(1, int(round(u_span)))
            v_enter = v_base + 0.36
            v_exit = v_top - 0.25
            v_sh_lead = v_top - 0.19

            def _cspan(u0: float, v0: float, u1: float, v1: float) -> list[_PointRecord]:
                return [
                    mk(
                        u0 + (t / sub_steps) * (u1 - u0),
                        v0 + (t / sub_steps) * (v1 - v0),
                        z_plane,
                        kind="cable_cross",
                        symbol=cross_sym,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    )
                    for t in range(sub_steps + 1)
                ]

            pts.append(mk(u_base - 0.17 * du_b, v_base + 0.28, z_leg))
            pts.extend(_cspan(u_base - 0.18 * du_b, v_enter, u_top_left - 0.31 * du_t, v_exit))
            pts.extend(
                [
                    mk(
                        u_top_left - w_head_t,
                        v_sh_lead,
                        z_shoulder,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                    mk(
                        u_top_left - w_head_t,
                        v_top - 0.14,
                        z_shoulder,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                    mk(
                        u_top_left - w_crown_t,
                        v_top + 0.18,
                        z_crown,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                    mk(
                        u_top,
                        v_top + 0.28,
                        z_crown,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                    mk(
                        u_top_right + w_crown_t,
                        v_top + 0.18,
                        z_crown,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                    mk(
                        u_top_right + w_head_t,
                        v_top - 0.14,
                        z_shoulder,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                    mk(
                        u_top_right + w_head_t,
                        v_sh_lead,
                        z_shoulder,
                        layer=cross_layer_str,
                        direction=cross_dir_str,
                    ),
                ]
            )
            pts.extend(_cspan(u_top_right + 0.31 * du_t, v_exit, u_base + 0.18 * du_b, v_enter))
            pts.append(mk(u_base + 0.17 * du_b, v_base + 0.28, z_leg))
        else:
            v_mid = 0.5 * (v_base + 0.14 + v_top - 0.14)
            u_mid = 0.5 * (u_base + u_top)
            if is_bobble:
                z_bobble = config.bobble_z_scale * depth_z
                bx, by, bz = mapper.to_xyz(u_mid, v_mid, z_bobble)
                bobble_markers.append(
                    BobbleMarker(
                        patch_row=node.patch_row,
                        patch_col=node.patch_col,
                        padded_row=node.course,
                        padded_col=node.idx,
                        position_mm=(bx, by, bz),
                    )
                )
                pts.extend(
                    [
                        mk(u_mid - 0.22 * du_b, v_mid, z_bobble, kind="bobble"),
                        mk(u_top_left - w_head_t, v_top - 0.14, z_shoulder),
                        mk(u_top_left - w_crown_t, v_top + 0.18, z_crown),
                        mk(u_top, v_top + 0.28, z_crown),
                        mk(u_top_right + w_crown_t, v_top + 0.18, z_crown),
                        mk(u_top_right + w_head_t, v_top - 0.14, z_shoulder),
                        mk(u_mid + 0.22 * du_b, v_mid, z_bobble, kind="bobble"),
                    ]
                )
            else:
                z_mid = 1.08 * z_leg if s == s_top else z_leg
                pts.extend(
                    [
                        mk(u_mid - w_mid_b, v_mid, z_mid),
                        mk(u_top_left - w_head_t, v_top - 0.14, z_shoulder),
                        mk(u_top_left - w_crown_t, v_top + 0.18, z_crown),
                        mk(u_top, v_top + 0.28, z_crown),
                        mk(u_top_right + w_crown_t, v_top + 0.18, z_crown),
                        mk(u_top_right + w_head_t, v_top - 0.14, z_shoulder),
                        mk(u_mid + w_mid_b, v_mid, z_mid),
                    ]
                )

        # Right narrow V-root -> neck pinch -> right sinker exit
        pts.extend(
            [
                mk(u_base + w_neck_b, v_base + 0.14, z_leg),
                mk(u_base + w_neck_b, v_base - 0.12, z_foot),
                mk(u_base + w_sinker_b, v_base + v_foot_dip, z_foot),
            ]
        )
        return pts

    def _emit_float_for_node(node: _LiveNode) -> list[_PointRecord]:
        is_front = node.stitch is BasicStitch.FL
        z_float = (1.0 if is_front else -1.0) * config.slip_float_z_scale * depth_z
        side_tag = "front-float" if is_front else "float"
        layer_str = node.cable_layer.value if node.cable_layer is not None else None
        dir_str = node.cable_direction.value if node.cable_direction is not None else None

        out_f: list[_PointRecord] = []
        for du_fac in (-0.42, 0.0, 0.42):
            x, y, z = mapper.to_xyz(node.u + du_fac * node.du_unit, node.v - 0.15, z_float)
            out_f.append(
                _PointRecord(
                    x=x,
                    y=y,
                    z=z,
                    is_dummy=node.is_dummy,
                    is_pinned=node.is_pinned,
                    padded_row=node.course,
                    padded_col=node.idx,
                    patch_row=node.patch_row,
                    patch_col=node.patch_col,
                    symbol=f"{node.display_symbol} ({side_tag})",
                    point_kind="float",
                    cable_layer=layer_str,
                    cable_direction=dir_str,
                )
            )
        return out_f

    def _emit_cast_on_edge(row0_nodes: list[_LiveNode]) -> list[_PointRecord]:
        """Generate continuous horizontal Long-Tail Cast-On foundation braid interlocked with Row 1.

        Design invariants:
        - Bottom horizontal foundation cord (`v_co = -0.40`, front `+n_co` / back `-n_co`) is
          centered strictly at `n = 0` and 100% independent of Row 1's `k`/`p` sign `s`, so the
          front/back cast-on cord never flips in Z or drops out beneath purl columns and never
          forms dangling vertical `∪ ∪ ∪` scallops beneath knit cables.
        - Inside each column `u`, a compact upward foundation cradle arch rises from the cord to
          hook Row 1's stitch feet & V-root cleanly with high initial clearance (`>= 0.65 r0`)
          for both knit (`s = +1`) and purl (`s = -1`).
        - Flat start (bottom-right) and end/join (bottom-left `cast_on_join`) tuck smoothly inside
          the outer-column silhouette with zero L-shaped corner protrusion or corner window gap.
        """
        if not row0_nodes:
            return []
        co_pts: list[_PointRecord] = []
        # Flat mode: Row 1 runs LTR (j=0 -> N-1), so cast-on runs RTL (j=N-1 -> 0, d=-1) and
        # curves cleanly around the bottom-left edge into Row 1 j=0.
        # Circular mode: cast-on runs LTR (j=0 -> N-1, d=+1) around 360° and joins Row 1 j=0 at BOR.
        co_ltr = is_circular
        d = 1.0 if co_ltr else -1.0
        ordered_co = row0_nodes if co_ltr else list(reversed(row0_nodes))
        n_co_stitches = len(ordered_co)
        v_co = -0.40
        n_co = 0.88 * depth_z

        for step_co, node in enumerate(ordered_co):
            u = node.u
            du = node.du_unit
            s = float(_stitch_sign(node.stitch))
            is_first_flat = (not co_ltr) and (step_co == 0)
            is_last_flat = (not co_ltr) and (step_co == n_co_stitches - 1)

            # Front horizontal cord entry -> continuous front cord across stitch width ->
            # upward cradle arch wrapping outside Row 1's narrow +-0.155*du V-root ->
            # back horizontal cord -> smooth bottom-rim wrap to next stitch's front cord.
            entry_u = u - (0.30 if is_first_flat else 0.44) * d * du
            entry_v = -0.38 if is_first_flat else v_co
            entry_n = 0.62 * depth_z if is_first_flat else n_co
            sh_out = 0.29 if is_last_flat else 0.31

            unit_specs: list[tuple[float, float, float]] = [
                (entry_u, entry_v, entry_n),
                (u + 0.18 * d * du, v_co, n_co),
                (u + sh_out * d * du, -0.14, +0.85 * s * depth_z),
                (u + 0.28 * d * du, +0.10, -0.85 * s * depth_z),
                (u, +0.18, -0.95 * s * depth_z),
                (u - 0.28 * d * du, +0.10, -0.85 * s * depth_z),
                (u - 0.31 * d * du, -0.14, +0.85 * s * depth_z),
                (u - 0.18 * d * du, v_co, -n_co),
            ]
            if is_last_flat:
                # Finish flat cast-on cleanly inside col 0's left silhouette without protruding.
                unit_specs.append((u + 0.26 * d * du, v_co, -0.85 * depth_z))
            else:
                unit_specs.append((u + 0.26 * d * du, v_co, -n_co))
                unit_specs.append((u + 0.42 * d * du, v_co - 0.05, 0.0))

            for u_v, v_v, n_v in unit_specs:
                cx, cy, cz = mapper.to_xyz(u_v, v_v, n_v)
                co_pts.append(
                    _PointRecord(
                        x=cx,
                        y=cy,
                        z=cz,
                        is_dummy=False,
                        is_pinned=False,
                        padded_row=-1,
                        padded_col=node.idx,
                        patch_row=1,
                        patch_col=node.patch_col,
                        symbol=f"cast_on:{node.stitch.value}",
                        point_kind="cast_on",
                        cable_layer=None,
                        cable_direction=None,
                    )
                )

        # Smooth, tucked transition from cast-on end into Row 1 j=0's left sinker.
        first_node = row0_nodes[0]
        s0 = float(_stitch_sign(first_node.stitch))
        if is_circular:
            jx, jy, jz = mapper.to_xyz(math.pi, -0.26, -1.25 * depth_z)
            co_pts.append(
                _PointRecord(
                    x=jx,
                    y=jy,
                    z=jz,
                    is_dummy=False,
                    is_pinned=False,
                    padded_row=-1,
                    padded_col=-1,
                    patch_row=1,
                    patch_col=0,
                    symbol="cast_on_join",
                    point_kind="cast_on_join",
                    cable_layer=None,
                    cable_direction=None,
                )
            )
        else:
            # Rounded bottom-left transition tucked flush with col 0's left silhouette:
            # smoothly blends from back cord (-0.85*dz) to Row 1 col 0's sinker (-s0*dz).
            join_n = -0.90 * depth_z if s0 > 0.0 else -0.35 * depth_z
            tx, ty, tz = mapper.to_xyz(
                first_node.u - 0.41 * first_node.du_unit,
                -0.33,
                join_n,
            )
            co_pts.append(
                _PointRecord(
                    x=tx,
                    y=ty,
                    z=tz,
                    is_dummy=False,
                    is_pinned=False,
                    padded_row=-1,
                    padded_col=-1,
                    patch_row=1,
                    patch_col=first_node.patch_col,
                    symbol="cast_on_join",
                    point_kind="cast_on_join",
                    cable_layer=None,
                    cable_direction=None,
                )
            )
        return co_pts

    def _emit_bind_off_edge(
        top_nodes: list[_LiveNode], last_row_was_ltr: bool
    ) -> list[_PointRecord]:
        """Generate authentic 2-legged PSSO Chain Bind-Off loops interlocking Row H & neighbors."""
        if not top_nodes:
            return []
        bo_pts: list[_PointRecord] = []
        v_base = top_nodes[0].v
        v_top = v_base + 1.0
        # Compact PSSO chain ridge sitting cleanly atop Row H's crowns (v_crown = v_top + 0.28).
        v_bo = v_top + 0.46
        n_bo = 0.96 * depth_z

        # Circular mode: always LTR around 360° with inner-wall BOR step-up.
        # Flat mode: traverse opposite to final row so working yarn flows continuously around edge.
        bo_ltr = True if is_circular else (not last_row_was_ltr)
        d = 1.0 if bo_ltr else -1.0
        ordered_bo = top_nodes if bo_ltr else list(reversed(top_nodes))
        start_node = ordered_bo[0]

        if is_circular:
            for v_step, n_step in (
                (v_base + 0.32, -1.25 * depth_z),
                (v_top - 0.18, -1.15 * depth_z),
            ):
                bx, by, bz = mapper.to_xyz(math.pi, v_step, n_step)
                bo_pts.append(
                    _PointRecord(
                        x=bx,
                        y=by,
                        z=bz,
                        is_dummy=False,
                        is_pinned=False,
                        padded_row=padded_rows,
                        padded_col=-1,
                        patch_row=patch.num_rows,
                        patch_col=0,
                        symbol="bor_step",
                        point_kind="bor_step",
                        cable_layer=None,
                        cable_direction=None,
                    )
                )
        else:
            side_tag = "left" if bo_ltr else "right"
            s_start = float(_stitch_sign(start_node.stitch))
            edge_u = start_node.u - 0.36 * d * start_node.du_unit
            for v_turn, n_turn in (
                (v_base + 0.38, -s_start * depth_z),
                (v_top - 0.08, -s_start * depth_z),
            ):
                tx, ty, tz = mapper.to_xyz(edge_u, v_turn, n_turn)
                bo_pts.append(
                    _PointRecord(
                        x=tx,
                        y=ty,
                        z=tz,
                        is_dummy=False,
                        is_pinned=False,
                        padded_row=padded_rows,
                        padded_col=-1,
                        patch_row=patch.num_rows,
                        patch_col=start_node.patch_col,
                        symbol=f"selvedge ({side_tag})",
                        point_kind="selvedge",
                        cable_layer=None,
                        cable_direction=None,
                    )
                )

        n_stitches = len(ordered_bo)
        for step_idx, node in enumerate(ordered_bo):
            u = node.u
            du = node.du_unit
            u_next = u + d * du
            s = float(_stitch_sign(node.stitch))
            s_next = (
                float(_stitch_sign(ordered_bo[(step_idx + 1) % n_stitches].stitch))
                if (is_circular or step_idx + 1 < n_stitches)
                else s
            )
            # Follow the fabric's natural rib/cable Z-corrugation gently (`±0.42*dz`) while
            # ramping smoothly across `u -> u_next` so the horizontal PSSO chain never flattens
            # and unfolds Row H's rib/cable draw-in AND never jumps abruptly between k and p.
            z_k = 0.42 * s * depth_z
            z_n = 0.42 * s_next * depth_z
            z_mid = 0.5 * (z_k + z_n)
            is_last_flat = (not is_circular) and (step_idx == n_stitches - 1)
            entry_u = u - (0.46 if (not is_circular and step_idx == 0) else 0.30) * d * du
            if is_last_flat:
                # Final flat bind-off stitch: emerges through L_{last} & B_{last-1}'s eyelet,
                # closes a compact horizontal loop aligned flush with the outer column silhouette,
                # returns through L_{last}, and tucks the cut tail inward & behind Row H.
                link_specs = [
                    (entry_u, v_top - 0.04, -s * depth_z),
                    (u - 0.145 * d * du, v_top - 0.04, -s * depth_z),
                    (u - 0.145 * d * du, v_top + 0.16, +s * depth_z),
                    (u - 0.11 * d * du, v_bo - 0.02, z_k),
                    (u + 0.06 * d * du, v_bo + 0.22, z_k + 0.58 * depth_z),
                    (u + 0.44 * d * du, v_bo + 0.22, z_k + 0.72 * depth_z),
                    (u + 0.54 * d * du, v_bo + 0.20, z_k),
                    (u + 0.44 * d * du, v_bo + 0.22, z_k - 0.72 * depth_z),
                    (u + 0.08 * d * du, v_bo + 0.20, z_k - 0.56 * depth_z),
                    (u + 0.11 * d * du, v_bo - 0.02, z_k),
                    (u + 0.145 * d * du, v_top + 0.16, +s * depth_z),
                    (u + 0.145 * d * du, v_top - 0.04, -s * depth_z),
                    (u - 0.16 * d * du, v_top - 0.22, -1.50 * depth_z),
                ]
            else:
                # Compact 2-legged PSSO chain loop B_k:
                # 1) Rises through Row H stitch L_k on its open +s side & threads up through
                #    previous link B_{k-1}'s horizontal eyelet at z_k.
                # 2) Crests over B_{k-1}'s eyelet rim and lays horizontally toward u_next (ramping
                #    smoothly z_k -> z_n) with front (+n_bo) & back (-n_bo) legs enclosing B_{k+1}.
                # 3) Returns down through B_{k-1}'s eyelet & L_k's arch to Row H's upper sinker.
                is_first_flat = (not is_circular) and (step_idx == 0)
                crest_u0 = u - 0.44 * d * du if is_first_flat else u + 0.04 * d * du
                link_specs = [
                    (entry_u, v_top - 0.04, -s * depth_z),
                    (u - 0.145 * d * du, v_top - 0.04, -s * depth_z),
                    (u - 0.145 * d * du, v_top + 0.16, +s * depth_z),
                    (u - (0.24 if is_first_flat else 0.11) * d * du, v_bo - 0.02, z_k),
                    (crest_u0, v_bo + 0.20, z_k + 0.58 * depth_z),
                    (u + 0.30 * d * du, v_bo + 0.16, z_mid + n_bo),
                    (u_next - 0.10 * d * du, v_bo + 0.00, z_n + n_bo),
                    (u_next + 0.20 * d * du, v_bo - 0.02, z_n + 0.80 * depth_z),
                    (u_next + 0.27 * d * du, v_bo - 0.02, z_n),
                    (u_next + 0.20 * d * du, v_bo - 0.02, z_n - 0.80 * depth_z),
                    (u_next - 0.10 * d * du, v_bo + 0.00, z_n - n_bo),
                    (u + 0.30 * d * du, v_bo + 0.16, z_mid - n_bo),
                    (u + 0.12 * d * du, v_bo + 0.18, z_k - 0.56 * depth_z),
                    (u + 0.12 * d * du, v_bo - 0.02, z_k),
                    (u + 0.145 * d * du, v_top + 0.16, +s * depth_z),
                    (u + 0.145 * d * du, v_top - 0.04, -s * depth_z),
                    (u + 0.30 * d * du, v_top - 0.04, -s * depth_z),
                ]
            for u_v, v_v, n_v in link_specs:
                bx, by, bz = mapper.to_xyz(u_v, v_v, n_v)
                bo_pts.append(
                    _PointRecord(
                        x=bx,
                        y=by,
                        z=bz,
                        is_dummy=False,
                        is_pinned=False,
                        padded_row=padded_rows,
                        padded_col=node.idx,
                        patch_row=patch.num_rows,
                        patch_col=node.patch_col,
                        symbol=f"bind_off:{node.stitch.value}",
                        point_kind="bind_off",
                        cable_layer=None,
                        cable_direction=None,
                    )
                )
        return bo_pts

    # Optional visible cast-on foundation edge before Row 1
    if has_cast_on and padded_rows > 0:
        all_points.extend(_emit_cast_on_edge(courses[0]))

    # Traverse all courses
    last_row_ltr = True
    for r in range(padded_rows):
        row_nodes = courses[r]
        is_ltr = True if is_circular else (((r - pad_b) % 2) == 0)
        last_row_ltr = is_ltr
        ordered = row_nodes if is_ltr else list(reversed(row_nodes))

        row_points: list[_PointRecord] = []
        for node in ordered:
            if _is_slip_or_float(node.stitch):
                c_pts = _emit_float_for_node(node)
            else:
                c_pts = _emit_loop_for_node(node, links[(r, node.idx)])
            if not is_ltr:
                c_pts = list(reversed(c_pts))
            row_points.extend(c_pts)

        if r > 0 and all_points and row_points:
            if not is_circular:
                prev_was_ltr = ((r - 1 - pad_b) % 2) == 0
                side: Literal["left", "right"] = "right" if prev_was_ltr else "left"
                selv_dummy = (
                    (pad_l > 0)
                    or (pad_r > 0)
                    or (pad_b > 0 and r <= pad_b)
                    or (pad_t > 0 and r >= pad_b + patch.num_rows)
                )
                selv_pinned = (
                    (pad_l > 0)
                    or (pad_r > 0)
                    or (pad_b > 0 and r == 1)
                    or (pad_t > 0 and r == padded_rows - 1)
                )
                selv_patch_row = (r - pad_b + 1) if not selv_dummy else 0
                selv_patch_col = (patch.num_cols if side == "right" else 1) if not selv_dummy else 0
                all_points.extend(
                    _build_selvedge_turn(
                        all_points[-1],
                        row_points[0],
                        side=side,
                        padded_row=r,
                        pitch_x=pitch_x,
                        is_dummy=selv_dummy,
                        is_pinned=selv_pinned,
                        patch_row=selv_patch_row,
                        patch_col=selv_patch_col,
                    )
                )
            else:
                # Circular BOR (Beginning-of-Round) inner-wall step-up at theta = pi:
                # keeps every course strictly horizontal (zero 1-row notch on Row 1 / Row H!)
                # while stepping smoothly on the inside (-normal) behind the knit legs.
                is_bor_dummy = (pad_b > 0 and r <= pad_b) or (
                    pad_t > 0 and r >= pad_b + patch.num_rows
                )
                is_bor_pinned = (pad_b > 0 and r == 1) or (pad_t > 0 and r == padded_rows - 1)
                bor_patch_row = (r - pad_b + 1) if not is_bor_dummy else 0
                for v_step in (float(r - 1) + 0.12, float(r - 1) + 0.56):
                    bx, by, bz = mapper.to_xyz(math.pi, v_step, -1.55 * depth_z)
                    all_points.append(
                        _PointRecord(
                            x=bx,
                            y=by,
                            z=bz,
                            is_dummy=is_bor_dummy,
                            is_pinned=is_bor_pinned,
                            padded_row=r,
                            padded_col=-1,
                            patch_row=bor_patch_row,
                            patch_col=0,
                            symbol="bor_step",
                            point_kind="bor_step",
                            cable_layer=None,
                            cable_direction=None,
                        )
                    )
        all_points.extend(row_points)

    # Optional visible chain bind-off edge after final row
    if has_bind_off and padded_rows > 0:
        all_points.extend(_emit_bind_off_edge(courses[-1], last_row_ltr))

    # Compact crown gather drawstring ring threading cleanly through the eye of every top-row
    # loop at the compact dome apex radius `r_apex` (zero excess length -> zero interior yarn ball).
    # Each drawstring vertex carries `padded_col = node.idx` so `relax.py` binds it directly to its
    # paired top-row crown apex via a bidirectional eyelet-coupling spring (zero slip-out!).
    if crown_gather and padded_rows > 0:
        top_nodes = courses[-1]
        if top_nodes:
            first_node = top_nodes[0]
            # Smooth lead-in from the BOR back seam (theta = pi) up to the drawstring pocket
            for v_lead, n_lead in (
                (first_node.v + 0.25, -1.20 * depth_z),
                (first_node.v + 0.62, -0.80 * depth_z),
            ):
                lx, ly, lz = mapper.to_xyz(math.pi, v_lead, n_lead)
                all_points.append(
                    _PointRecord(
                        x=lx,
                        y=ly,
                        z=lz,
                        is_dummy=False,
                        is_pinned=False,
                        padded_row=padded_rows - 1,
                        padded_col=-2,
                        patch_row=patch.num_rows,
                        patch_col=first_node.patch_col,
                        symbol="crown_gather_lead",
                        point_kind="crown_gather_lead",
                        cable_layer=None,
                        cable_direction=None,
                    )
                )

            # One crisp eyelet vertex per top stitch `j` right inside its loop pocket
            # (`v = node.v + 0.92`, `n = -0.15 * depth_z`), staying clear of both front legs (+dz)
            # and back crown arch (`v + 1.28, -dz`). `relax.py` closes the ring via an explicit
            # stretch spring between first and last `crown_gather` vertices (no duplicate point).
            for node in top_nodes:
                rx, ry, rz = mapper.to_xyz(
                    node.u,
                    node.v + 0.92,
                    -0.15 * depth_z,
                )
                all_points.append(
                    _PointRecord(
                        x=rx,
                        y=ry,
                        z=rz,
                        is_dummy=False,
                        is_pinned=False,
                        padded_row=padded_rows - 1,
                        padded_col=node.idx,
                        patch_row=patch.num_rows,
                        patch_col=node.patch_col,
                        symbol="crown_gather",
                        point_kind="crown_gather",
                        cable_layer=None,
                        cable_direction=None,
                    )
                )

    coords = np.array([[p.x, p.y, p.z] for p in all_points], dtype=np.float64)
    emit_log(
        on_progress,
        "topology",
        f"Topology ready ({patch.knitting_mode}): {coords.shape[0]} vertices across "
        f"{padded_rows} courses (bobbles={len(bobble_markers)}, crown_gather={crown_gather})",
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
        pad_left=pad_l,
        pad_right=pad_r,
        pad_bottom=pad_b,
        pad_top=pad_t,
        pitch_x=pitch_x,
        pitch_y=pitch_y,
        depth_z=depth_z,
        yarn_radius_mm=yarn_radius_mm,
        bobble_markers=tuple(bobble_markers),
        patch_name=patch.name,
        yarn_name=yarn.name,
        knitting_mode=patch.knitting_mode,
        bottom_edge=patch.bottom_edge,
        top_edge=patch.top_edge,
        crown_gather=crown_gather,
    )
