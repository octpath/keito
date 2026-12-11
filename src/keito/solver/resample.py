"""Arc-length resampling, slub radius profile, and rest-length calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from keito.models.patch import BasicStitch, BottomEdgeMode, KnittingMode, Patch, TopEdgeMode
from keito.models.yarn import YarnConfig
from keito.topology.builder import BobbleMarker, YarnTopology


@dataclass(frozen=True)
class ResampledCenterline:
    """Uniformly subdivided 3D yarn centerline ready for physics relaxation."""

    points: np.ndarray  # shape (N, 3), float64
    arc_lengths: np.ndarray  # shape (N,), float64 cumulative initial arc length (mm)
    rest_lengths: np.ndarray  # shape (N - 1,), float64 per-segment target rest length (mm)
    radii_mm: np.ndarray  # shape (N,), float64 local visual/slub radius (mm)
    collision_radii_mm: np.ndarray  # shape (N - 1,), float64 per-segment collision radius (mm)
    is_dummy: np.ndarray  # shape (N,), bool
    is_pinned: np.ndarray  # shape (N,), bool
    padded_row: np.ndarray  # shape (N,), int32
    padded_col: np.ndarray  # shape (N,), int32
    patch_row: np.ndarray  # shape (N,), int32
    patch_col: np.ndarray  # shape (N,), int32
    symbol: tuple[str, ...]
    point_kind: tuple[str, ...]
    cable_layer: tuple[str | None, ...]
    cable_direction: tuple[str | None, ...]
    bobble_markers: tuple[BobbleMarker, ...]

    # Scale & padding metadata inherited from YarnTopology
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
    patch_name: str | None = None
    yarn_name: str | None = None
    knitting_mode: KnittingMode = "flat"
    bottom_edge: BottomEdgeMode = "open"
    top_edge: TopEdgeMode = "open"
    crown_gather: bool = False

    @property
    def num_points(self) -> int:
        return int(self.points.shape[0])


def compute_slub_radii(arc_lengths_mm: np.ndarray, yarn: YarnConfig) -> np.ndarray:
    """Compute smooth deterministic per-vertex yarn radii along arc length (SPEC 4.1.2)."""
    r0 = yarn.thickness.radius_mm
    slub = yarn.thickness.slub
    if not slub.is_enabled:
        return np.full(arc_lengths_mm.shape, r0, dtype=np.float64)

    pitch = slub.pitch_mm
    irreg = slub.irregularity
    two_pi = 2.0 * math.pi
    wave = (
        np.sin(two_pi * arc_lengths_mm / pitch)
        + 0.5 * irreg * np.sin(two_pi * arc_lengths_mm / (0.61803398875 * pitch) + 1.3)
        + 0.3 * irreg * np.cos(two_pi * arc_lengths_mm / (1.73205080757 * pitch) + 2.7)
    )
    peak = 1.0 + 0.8 * irreg
    norm_wave = wave / max(peak, 1e-6)
    radii = r0 * (1.0 + slub.amplitude * norm_wave)
    return np.clip(radii, 0.25 * r0, 2.5 * r0).astype(np.float64)


def resample_topology(
    topology: YarnTopology,
    yarn: YarnConfig,
    *,
    patch: Patch | None = None,
    spacing_radius_scale: float = 0.80,
    rest_length_scale: float = 1.00,
    cable_extra_slack_per_col: float = 0.08,
) -> ResampledCenterline:
    """Subdivide initial segments to `<= spacing_radius_scale * r` and calibrate rest lengths.

    All original vertices are preserved verbatim so initial interlocking topology and exact
    minimum non-adjacent clearance are 100% preserved before physics relaxation begins.
    """
    pts_in = topology.points
    n_in = topology.num_points
    r0 = yarn.thickness.radius_mm
    ds_target = spacing_radius_scale * r0
    loop_length_mm = yarn.normalized_gauge.loop_length_mm * rest_length_scale

    # First pass: subdivide each original segment (k -> k+1) into m_k >= 1 equal parts.
    out_pts: list[np.ndarray] = []
    out_dummy: list[bool] = []
    out_pinned: list[bool] = []
    out_pad_r: list[int] = []
    out_pad_c: list[int] = []
    out_patch_r: list[int] = []
    out_patch_c: list[int] = []
    out_sym: list[str] = []
    out_kind: list[str] = []
    out_layer: list[str | None] = []
    out_dir: list[str | None] = []

    # Track per-segment group key for rest-length calibration:
    # ("stitch", padded_row, padded_col), ("sinker", padded_row, col_a, col_b),
    # ("float", padded_row, padded_col), or ("selvedge", padded_row)
    seg_groups: list[tuple[str, int, int]] = []
    seg_init_lens: list[float] = []

    for k in range(n_in - 1):
        p0 = pts_in[k]
        p1 = pts_in[k + 1]
        seg_len = float(np.linalg.norm(p1 - p0))
        sub = max(1, int(math.ceil(seg_len / max(ds_target, 1e-6))))

        r0_idx = int(topology.padded_row[k])
        c0_idx = int(topology.padded_col[k])
        r1_idx = int(topology.padded_row[k + 1])
        c1_idx = int(topology.padded_col[k + 1])
        kind0 = topology.point_kind[k]
        kind1 = topology.point_kind[k + 1]

        if kind0 == "crown_gather" and kind1 == "crown_gather":
            group = ("crown_gather", max(r0_idx, r1_idx), -2)
        elif kind0 == "crown_gather_lead" or kind1 == "crown_gather_lead":
            group = ("crown_gather_lead", max(r0_idx, r1_idx), -3)
        elif kind0 == "crown_gather" or kind1 == "crown_gather":
            group = ("crown_gather", max(r0_idx, r1_idx), -2)
        elif kind0 == "cast_on_join" or kind1 == "cast_on_join":
            group = ("cast_on_join", -1, -5)
        elif kind0 == "cast_on" and kind1 == "cast_on":
            group = ("cast_on", -1, c0_idx if c0_idx == c1_idx else -5)
        elif kind0 == "cast_on" or kind1 == "cast_on":
            group = ("cast_on_join", -1, -5)
        elif kind0 == "bind_off" and kind1 == "bind_off":
            group = ("bind_off", max(r0_idx, r1_idx), c0_idx if c0_idx == c1_idx else -6)
        elif kind0 == "bor_step" or kind1 == "bor_step":
            group = ("bor_step", max(r0_idx, r1_idx), -4)
        elif kind0 == "selvedge" or kind1 == "selvedge":
            group = ("selvedge", max(r0_idx, r1_idx), -1)
        elif kind0 == "bind_off" or kind1 == "bind_off":
            group = ("bind_off", max(r0_idx, r1_idx), -6)
        elif r0_idx == r1_idx and c0_idx == c1_idx:
            if kind0 == "float" or kind1 == "float":
                group = ("float", r0_idx, c0_idx)
            elif kind0 == "eyelet" or kind1 == "eyelet":
                group = ("eyelet", r0_idx, c0_idx)
            else:
                group = ("stitch", r0_idx, c0_idx)
        else:
            # Sinker bridge between adjacent columns on the same course (or circular wrap).
            group = ("sinker", r0_idx, min(c0_idx, c1_idx))

        sub_len = seg_len / sub
        is_stitch_float_bridge = group[0] == "sinker" and (kind0 == "float") != (kind1 == "float")
        stitch_end = k if kind0 != "float" else (k + 1)
        is_selvedge_bridge = group[0] == "selvedge" and (kind0 == "selvedge") != (
            kind1 == "selvedge"
        )
        selvedge_end = k if kind0 == "selvedge" else (k + 1)
        is_bor_bridge = group[0] == "bor_step" and (kind0 == "bor_step") != (kind1 == "bor_step")
        bor_end = k if kind0 == "bor_step" else (k + 1)
        is_cast_on_join_bridge = (kind0 == "cast_on_join") != (kind1 == "cast_on_join")
        cast_on_join_end = k if kind0 == "cast_on_join" else (k + 1)
        is_gather_lead_bridge = (kind0 == "crown_gather_lead") != (kind1 == "crown_gather_lead")
        gather_lead_end = k if kind0 == "crown_gather_lead" else (k + 1)
        is_gather_ring_seg = kind0 == "crown_gather" and kind1 == "crown_gather"
        for s in range(sub):
            t = s / sub
            pt = p0 + t * (p1 - p0)
            # Inherit metadata from nearest endpoint:
            # - On stitch<->float bridges, keep interior ramp points (`s > 0`) on the stitch side
            #   so float markers cover only the true front/back float span.
            # - On stitch<->selvedge, stitch<->bor_step, and cast_on_join bridges, keep interior
            #   ramp points (`s > 0`) on the bridge side so boundary stitches stay clean.
            # - On crown_gather_lead<->crown_gather bridges, keep interior points on the lead side,
            #   and on drawstring ring spans (`G_k -> G_{k+1}`) keep all `s` on `k` so the FIRST
            #   `crown_gather` vertex with `padded_col == k` is always the exact eyelet point `G_k`.
            nearest = k if t < 0.5 else (k + 1)
            if is_stitch_float_bridge and s > 0:
                src = stitch_end
            elif is_selvedge_bridge and s > 0:
                src = selvedge_end
            elif is_bor_bridge and s > 0:
                src = bor_end
            elif is_cast_on_join_bridge and s > 0:
                src = cast_on_join_end
            elif is_gather_lead_bridge and s > 0:
                src = gather_lead_end
            elif is_gather_ring_seg:
                src = k
            else:
                src = nearest
            out_pts.append(pt)
            out_dummy.append(bool(topology.is_dummy[src]))
            out_pinned.append(bool(topology.is_pinned[src]))
            out_pad_r.append(int(topology.padded_row[src]))
            out_pad_c.append(int(topology.padded_col[src]))
            out_patch_r.append(int(topology.patch_row[src]))
            out_patch_c.append(int(topology.patch_col[src]))
            out_sym.append(topology.symbol[src])
            out_kind.append(topology.point_kind[src])
            out_layer.append(topology.cable_layer[src])
            out_dir.append(topology.cable_direction[src])

            seg_groups.append(group)
            seg_init_lens.append(sub_len)

    # Append final endpoint.
    last = n_in - 1
    out_pts.append(pts_in[last].copy())
    out_dummy.append(bool(topology.is_dummy[last]))
    out_pinned.append(bool(topology.is_pinned[last]))
    out_pad_r.append(int(topology.padded_row[last]))
    out_pad_c.append(int(topology.padded_col[last]))
    out_patch_r.append(int(topology.patch_row[last]))
    out_patch_c.append(int(topology.patch_col[last]))
    out_sym.append(topology.symbol[last])
    out_kind.append(topology.point_kind[last])
    out_layer.append(topology.cable_layer[last])
    out_dir.append(topology.cable_direction[last])

    points = np.asarray(out_pts, dtype=np.float64)
    init_lens = np.asarray(seg_init_lens, dtype=np.float64)
    arc_lengths = np.concatenate(([0.0], np.cumsum(init_lens)))

    # Accumulate total initial length per stitch group to calibrate rest lengths.
    group_total_len: dict[tuple[str, int, int], float] = {}
    group_x_span: dict[tuple[str, int, int], tuple[float, float]] = {}
    group_y_span: dict[tuple[str, int, int], tuple[float, float]] = {}
    group_z_span: dict[tuple[str, int, int], tuple[float, float]] = {}
    is_circular = topology.knitting_mode == "circular"

    for seg_idx, group in enumerate(seg_groups):
        group_total_len[group] = group_total_len.get(group, 0.0) + float(init_lens[seg_idx])
        if group[0] in ("stitch", "eyelet"):
            x_a, y_a, z_a = (
                float(points[seg_idx, 0]),
                float(points[seg_idx, 1]),
                float(points[seg_idx, 2]),
            )
            x_b, y_b, z_b = (
                float(points[seg_idx + 1, 0]),
                float(points[seg_idx + 1, 1]),
                float(points[seg_idx + 1, 2]),
            )
            xmin, xmax = group_x_span.get(group, (x_a, x_a))
            ymin, ymax = group_y_span.get(group, (y_a, y_a))
            zmin, zmax = group_z_span.get(group, (z_a, z_a))
            group_x_span[group] = (min(xmin, x_a, x_b), max(xmax, x_a, x_b))
            group_y_span[group] = (min(ymin, y_a, y_b), max(ymax, y_a, y_b))
            group_z_span[group] = (min(zmin, z_a, z_b), max(zmax, z_a, z_b))

    nominal_sinker_mm = 0.20 * topology.pitch_x
    rest_lengths = np.empty_like(init_lens)

    _ = patch
    _ = BasicStitch

    for seg_idx, group in enumerate(seg_groups):
        g_kind = group[0]
        l_init = float(init_lens[seg_idx])
        g_tot = max(group_total_len[group], 1e-6)

        if g_kind in ("stitch", "eyelet"):
            xmin, xmax = group_x_span[group]
            ymin, ymax = group_y_span[group]
            if is_circular:
                zmin, zmax = group_z_span[group]
                horiz_span = math.hypot(xmax - xmin, zmax - zmin)
            else:
                horiz_span = xmax - xmin
            col_jump = max(0.0, horiz_span / topology.pitch_x - 0.90)
            row_span = max(1.0, (ymax - ymin) / topology.pitch_y - 0.45)

            base_loop = max(0.5 * loop_length_mm, loop_length_mm - nominal_sinker_mm)
            eyelet_slack = 1.12 if g_kind == "eyelet" else 1.0
            target_stitch_len = (
                base_loop
                * eyelet_slack
                * (
                    1.0
                    + cable_extra_slack_per_col * min(col_jump, 4.0)
                    + 0.30 * max(0.0, row_span - 1.0)
                )
            )
            scale = target_stitch_len / g_tot
            if is_circular and topology.crown_gather:
                # Gathered dome courses are intentionally narrowed circumferentially; never inflate
                # their rest length back to flat-cylinder gauge (prevents floppy slack on crown).
                scale = min(scale, 0.98)
            rest_lengths[seg_idx] = max(0.15 * r0, l_init * scale)
        elif g_kind == "sinker":
            target_sinker = min(g_tot, nominal_sinker_mm)
            rest_lengths[seg_idx] = max(0.15 * r0, l_init * (target_sinker / g_tot))
        elif g_kind == "float":
            target_float = 0.92 * topology.pitch_x
            rest_lengths[seg_idx] = max(0.15 * r0, l_init * (target_float / g_tot))
        elif g_kind == "cast_on":
            # Long-Tail foundation braid calibrated to track body width cleanly (no flare or pinch).
            rest_lengths[seg_idx] = max(0.18 * r0, 0.965 * l_init)
        elif g_kind == "cast_on_join":
            rest_lengths[seg_idx] = max(0.18 * r0, 0.88 * l_init)
        elif g_kind == "bind_off":
            # 2-legged PSSO horizontal chain calibrated to track body width without flare or pinch.
            rest_lengths[seg_idx] = max(0.18 * r0, 1.00 * l_init)
        elif g_kind == "crown_gather":
            # Drawstring is already generated at compact `r_apex`; mild tension keeps it snug
            # without collapsing into an interior yarn ball.
            rest_lengths[seg_idx] = max(0.20 * r0, 0.90 * l_init)
        elif g_kind == "crown_gather_lead":
            rest_lengths[seg_idx] = max(0.20 * r0, 0.96 * l_init)
        elif g_kind == "bor_step":
            # Relaxed inner-wall BOR step-up prevents vertical shear between col W and col 1
            # on horizontal circular rims.
            rest_lengths[seg_idx] = max(0.20 * r0, 1.12 * l_init)
        else:
            # Selvedge turn: keep visible finished-edge turns taut so alternating k/p selvedges
            # stay aligned with the outer stitch column instead of bowing outward.
            is_vis_selv = (not out_dummy[seg_idx]) and (not out_dummy[seg_idx + 1])
            selv_scale = 0.58 if is_vis_selv else 0.92
            rest_lengths[seg_idx] = max(0.15 * r0, selv_scale * l_init)

    radii_mm = compute_slub_radii(arc_lengths, yarn)
    if yarn.thickness.slub.affect_physics and yarn.thickness.slub.is_enabled:
        collision_radii_mm = 0.5 * (radii_mm[:-1] + radii_mm[1:])
    else:
        collision_radii_mm = np.full(init_lens.shape, r0, dtype=np.float64)

    return ResampledCenterline(
        points=points,
        arc_lengths=arc_lengths,
        rest_lengths=rest_lengths,
        radii_mm=radii_mm,
        collision_radii_mm=collision_radii_mm,
        is_dummy=np.asarray(out_dummy, dtype=bool),
        is_pinned=np.asarray(out_pinned, dtype=bool),
        padded_row=np.asarray(out_pad_r, dtype=np.int32),
        padded_col=np.asarray(out_pad_c, dtype=np.int32),
        patch_row=np.asarray(out_patch_r, dtype=np.int32),
        patch_col=np.asarray(out_patch_c, dtype=np.int32),
        symbol=tuple(out_sym),
        point_kind=tuple(out_kind),
        cable_layer=tuple(out_layer),
        cable_direction=tuple(out_dir),
        bobble_markers=topology.bobble_markers,
        orig_rows=topology.orig_rows,
        orig_cols=topology.orig_cols,
        padded_rows=topology.padded_rows,
        padded_cols=topology.padded_cols,
        pad_left=topology.pad_left,
        pad_right=topology.pad_right,
        pad_bottom=topology.pad_bottom,
        pad_top=topology.pad_top,
        pitch_x=topology.pitch_x,
        pitch_y=topology.pitch_y,
        depth_z=topology.depth_z,
        yarn_radius_mm=r0,
        patch_name=topology.patch_name,
        yarn_name=topology.yarn_name,
        knitting_mode=topology.knitting_mode,
        bottom_edge=topology.bottom_edge,
        top_edge=topology.top_edge,
        crown_gather=topology.crown_gather,
    )
