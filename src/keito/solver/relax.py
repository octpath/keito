"""PyTorch GPU/CPU differentiable yarn-level physical relaxation solver (Milestone 1-3)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from keito.logging_utils import ProgressCallback, emit_log
from keito.models.patch import Patch
from keito.models.yarn import YarnConfig
from keito.solver.resample import ResampledCenterline, resample_topology
from keito.topology.builder import BobbleMarker, TopologyConfig, YarnTopology, generate_topology
from keito.topology.diagnostics import min_non_adjacent_segment_distance


class SolverConfig(BaseModel):
    """Hyperparameters for resampling, energy terms, radius annealing, and blocking."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    device: Literal["auto", "cuda", "cpu"] = "auto"
    iterations: int = Field(default=500, ge=10, le=5000)
    warmup_fraction: float = Field(default=0.35, gt=0.0, lt=0.95)
    beta_start: float = Field(default=0.25, gt=0.05, le=1.0)
    beta_end: float = Field(default=1.0, gt=0.1, le=1.5)

    # Resampling & rest-length calibration
    spacing_radius_scale: float = Field(default=0.80, gt=0.2, le=1.5)
    rest_length_scale: float = Field(default=0.90, gt=0.5, le=1.5)
    cable_extra_slack_per_col: float = Field(default=0.11, ge=0.0, le=0.5)

    # Dimensionless energy weights (internally scaled by yarn radius r for scale invariance)
    k_stretch: float = Field(default=140.0, gt=0.0)
    k_bend: float = Field(default=0.22, ge=0.0)
    # Two-stage wool contact potential:
    # - Outer soft wool cushion up to contact_compression * (r_i + r_j) (~1.70r)
    # - Stiff inner core barrier below core_compression * (r_i + r_j) (~1.52r) to prevent tunneling
    k_contact: float = Field(default=42.0, ge=0.0)
    k_contact_core_multiplier: float = Field(default=16.0, ge=1.0, le=50.0)
    contact_compression: float = Field(default=0.85, gt=0.5, le=1.1)
    core_compression: float = Field(default=0.77, gt=0.4, le=1.0)
    # Exclude segment pairs whose arc-length distance along the yarn is < exclusion_arc_scale * r.
    exclusion_arc_scale: float = Field(default=2.8, gt=1.0, le=6.0)

    # Smooth pitch-relative contact core caps (decouples visual lofted tube radius from physical
    # collision core radius so dense commercial gauges 52-58% never overpack/shingle in X-Y while
    # preserving plump 3D Z-thickness on ribs, cables, and front-to-back interlocks).
    max_contact_xy_pitch_x_ratio: float = Field(default=0.185, gt=0.08, le=0.35)
    max_contact_xy_pitch_y_ratio: float = Field(default=0.245, gt=0.10, le=0.45)
    max_contact_z_pitch_x_ratio: float = Field(default=0.255, gt=0.12, le=0.45)

    # Soft blocking boundary & mat-support springs
    k_pin_y: float = Field(default=14.0, ge=0.0)
    k_pin_z: float = Field(default=22.0, ge=0.0)
    k_pin_x_lr: float = Field(default=0.04, ge=0.0)
    k_inner_dummy_z: float = Field(default=3.5, ge=0.0)
    # Per-stitch mean-Z blocking mat support (prevents sheet drift without flattening loop relief)
    k_block_mat_z: float = Field(default=1.0, ge=0.0)
    # Lateral & vertical Z-flatness coupling between adjacent same-sign plain stitches (suppresses
    # Euler corrugation & edge curl in uniform stockinette/garter; zero on rib folds & cables)
    k_same_stitch_z: float = Field(default=6.5, ge=0.0)
    # In-stitch left/right symmetry anti-roll & anti-shingling spring (split by lower/upper
    # and front/back quadrants) for plain stitches flanked by same-sign neighbors.
    # Suppresses leg shingling & domain walls even on 64x64 swatches; zero on rib seams & cables.
    k_stitch_roll_z: float = Field(default=48.0, ge=0.0)
    # Circular hat crown drawstring radial gathering & bidirectional eyelet coupling (crown_gather)
    k_crown_gather: float = Field(default=2.2, ge=0.0)
    k_crown_eyelet: float = Field(default=95.0, ge=0.0)
    # Circular BOR jogless seam-leveling spring (keeps col 1 and col W level on each round)
    k_bor_level: float = Field(default=10.0, ge=0.0)
    # Finished cast-on / bind-off edge interlock & gentle blocking mat support (X / R stay free!)
    k_edge_interlock: float = Field(default=80.0, ge=0.0)
    k_edge_y: float = Field(default=7.0, ge=0.0)
    k_edge_z: float = Field(default=2.2, ge=0.0)
    # Translation-invariant horizontal Y-leveling for bind-off (zero net Y force so top edge
    # follows natural vertical fabric contraction without stretching Row H!)
    k_bo_level_y: float = Field(default=5.5, ge=0.0)

    # Optimizer & tunneling prevention
    lr_radius_scale: float = Field(default=0.08, gt=0.001, le=0.5)
    min_lr_fraction: float = Field(default=0.12, gt=0.0, le=1.0)
    max_disp_radius_scale: float = Field(default=0.12, gt=0.01, le=0.3)
    neighbor_update_interval: int = Field(default=10, ge=1, le=100)
    log_interval: int = Field(default=50, ge=1, le=1000)


class RelaxationMetrics(BaseModel):
    """Diagnostic summary recorded after physical relaxation."""

    model_config = ConfigDict(frozen=True)

    device: str
    iterations: int
    elapsed_seconds: float
    num_points: int
    initial_energy: float
    final_energy: float
    initial_min_dist_mm: float
    final_min_dist_mm: float
    initial_min_dist_r: float
    final_min_dist_r: float
    core_width_initial_mm: float
    core_width_relaxed_mm: float
    core_draw_in_ratio: float  # (initial - relaxed) / initial; positive => narrowed in X
    core_z_thickness_initial_mm: float
    core_z_thickness_relaxed_mm: float
    core_z_std_initial_mm: float
    core_z_std_relaxed_mm: float


@dataclass(frozen=True)
class RelaxationResult:
    """Output of yarn-level physical relaxation, preserving initial & relaxed geometry."""

    resampled: ResampledCenterline
    relaxed_points: np.ndarray  # shape (N, 3), float64
    bobble_markers: tuple[BobbleMarker, ...]
    metrics: RelaxationMetrics
    solver_config: SolverConfig


def _select_device(requested: Literal["auto", "cuda", "cpu"]) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested for KEITO solver, but torch.cuda.is_available() is False."
            )
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def _build_neighbor_pairs(
    pos: torch.Tensor,
    seg_arc_mid: torch.Tensor,
    *,
    margin: float,
    exclusion_arc_len: float,
    block_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked GPU/CPU AABB broadphase returning candidate non-adjacent segment index pairs."""
    p0 = pos[:-1]
    p1 = pos[1:]
    m = p0.shape[0]
    half_margin = 0.5 * margin
    seg_min = torch.minimum(p0, p1) - half_margin
    seg_max = torch.maximum(p0, p1) + half_margin

    pairs_i: list[torch.Tensor] = []
    pairs_j: list[torch.Tensor] = []

    for i0 in range(0, m, block_size):
        i1 = min(m, i0 + block_size)
        # Only test j >= i0 to avoid duplicate (i, j) / (j, i) work.
        min_i = seg_min[i0:i1].unsqueeze(1)  # (B, 1, 3)
        max_i = seg_max[i0:i1].unsqueeze(1)
        min_j = seg_min[i0:].unsqueeze(0)  # (1, R, 3)
        max_j = seg_max[i0:].unsqueeze(0)

        overlap = (min_i <= max_j) & (max_i >= min_j)
        overlap_3d = overlap[..., 0] & overlap[..., 1] & overlap[..., 2]

        # Arc-length exclusion guarantees j > i and skips nearby segments along the same strand.
        arc_diff = seg_arc_mid[i0:].unsqueeze(0) - seg_arc_mid[i0:i1].unsqueeze(1)
        mask = overlap_3d & (arc_diff >= exclusion_arc_len)

        bi, bj = torch.nonzero(mask, as_tuple=True)
        if bi.numel() > 0:
            pairs_i.append(bi + i0)
            pairs_j.append(bj + i0)

    if not pairs_i:
        empty = torch.empty(0, dtype=torch.long, device=pos.device)
        return empty, empty

    return torch.cat(pairs_i), torch.cat(pairs_j)


@torch.no_grad()
def _closest_segment_params(
    p0: torch.Tensor,
    p1: torch.Tensor,
    q0: torch.Tensor,
    q1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact clamped closest-point parameters (s, t) in [0, 1]^2 for 3D segment pairs."""
    u = p1 - p0
    v = q1 - q0
    w = p0 - q0

    a = (u * u).sum(dim=-1)
    b = (u * v).sum(dim=-1)
    c = (v * v).sum(dim=-1)
    d = (u * w).sum(dim=-1)
    e = (v * w).sum(dim=-1)

    eps = 1e-10
    denom = a * c - b * b
    parallel = denom < eps

    s_n = torch.where(parallel, torch.zeros_like(denom), b * e - c * d)
    s_d = torch.where(parallel, torch.ones_like(denom), denom)
    t_n = torch.where(parallel, e, a * e - b * d)
    t_d = torch.where(parallel, c, denom)

    # Clamp s in [0, 1]
    s_lt_0 = s_n < 0.0
    s_n = torch.where(s_lt_0, torch.zeros_like(s_n), s_n)
    t_n = torch.where(s_lt_0, e, t_n)
    t_d = torch.where(s_lt_0, c, t_d)

    s_gt_sd = s_n > s_d
    s_n = torch.where(s_gt_sd, s_d, s_n)
    t_n = torch.where(s_gt_sd, e + b, t_n)
    t_d = torch.where(s_gt_sd, c, t_d)

    # Clamp t in [0, 1] and recompute s
    t_lt_0 = t_n < 0.0
    t_n = torch.where(t_lt_0, torch.zeros_like(t_n), t_n)
    neg_d = -d
    s_n = torch.where(t_lt_0 & (neg_d < 0.0), torch.zeros_like(s_n), s_n)
    s_n = torch.where(t_lt_0 & (neg_d > a), s_d, s_n)
    mid_t0 = t_lt_0 & (neg_d >= 0.0) & (neg_d <= a)
    s_n = torch.where(mid_t0, neg_d, s_n)
    s_d = torch.where(mid_t0, a, s_d)

    t_gt_td = t_n > t_d
    t_n = torch.where(t_gt_td, t_d, t_n)
    b_minus_d = b - d
    s_n = torch.where(t_gt_td & (b_minus_d < 0.0), torch.zeros_like(s_n), s_n)
    s_n = torch.where(t_gt_td & (b_minus_d > a), s_d, s_n)
    mid_t1 = t_gt_td & (b_minus_d >= 0.0) & (b_minus_d <= a)
    s_n = torch.where(mid_t1, b_minus_d, s_n)
    s_d = torch.where(mid_t1, a, s_d)

    sc = torch.where(s_d > eps, s_n / torch.clamp(s_d, min=eps), torch.zeros_like(s_n))
    tc = torch.where(t_d > eps, t_n / torch.clamp(t_d, min=eps), torch.zeros_like(t_n))
    return torch.clamp(sc, 0.0, 1.0), torch.clamp(tc, 0.0, 1.0)


def _soft_cap_radii(radii: torch.Tensor, cap: float, knee_ratio: float = 0.85) -> torch.Tensor:
    """C^1 smooth, strictly monotonic soft cap keeping radii below `cap`."""
    knee = knee_ratio * cap
    span = max((1.0 - knee_ratio) * cap, 1e-6)
    excess = torch.relu(radii - knee)
    return torch.where(radii <= knee, radii, knee + span * torch.tanh(excess / span))


def _compute_energy_terms(
    pos: torch.Tensor,
    pos_init: torch.Tensor,
    rest_lens: torch.Tensor,
    seg_col_radii_xy: torch.Tensor,
    z_contact_scale: float,
    pair_i: torch.Tensor,
    pair_j: torch.Tensor,
    *,
    tb_pin_mask: torch.Tensor,
    lr_pin_mask: torch.Tensor,
    inner_dummy_mask: torch.Tensor,
    plain_pt_idx: torch.Tensor,
    plain_cell_idx: torch.Tensor,
    plain_cell_counts: torch.Tensor,
    same_pair_a: torch.Tensor,
    same_pair_b: torch.Tensor,
    roll_left_pt: torch.Tensor,
    roll_left_cid: torch.Tensor,
    roll_left_counts: torch.Tensor,
    roll_right_pt: torch.Tensor,
    roll_right_cid: torch.Tensor,
    roll_right_counts: torch.Tensor,
    is_circular: bool = False,
    circ_pin_idx: torch.Tensor | None = None,
    circ_pin_tangent: torch.Tensor | None = None,
    circ_pin_r0: torch.Tensor | None = None,
    crown_gather_mask: torch.Tensor | None = None,
    crown_cinch_target_r: float = 0.0,
    eyelet_crown_idx: torch.Tensor | None = None,
    eyelet_gather_idx: torch.Tensor | None = None,
    eyelet_target_dist: torch.Tensor | None = None,
    gather_ring_first_idx: int | None = None,
    gather_ring_last_idx: int | None = None,
    gather_ring_close_len: float = 0.0,
    bor_first_pt: torch.Tensor | None = None,
    bor_first_rid: torch.Tensor | None = None,
    bor_first_counts: torch.Tensor | None = None,
    bor_last_pt: torch.Tensor | None = None,
    bor_last_rid: torch.Tensor | None = None,
    bor_last_counts: torch.Tensor | None = None,
    edge_interlock_a: torch.Tensor | None = None,
    edge_interlock_b: torch.Tensor | None = None,
    edge_interlock_dist: torch.Tensor | None = None,
    finished_edge_idx: torch.Tensor | None = None,
    finished_edge_y_weights: torch.Tensor | None = None,
    finished_edge_z_weights: torch.Tensor | None = None,
    bind_off_level_y_idx: torch.Tensor | None = None,
    free_selvedge_idx: torch.Tensor | None = None,
    edge_col_a_pt: torch.Tensor | None = None,
    edge_col_a_gid: torch.Tensor | None = None,
    edge_col_a_cnt: torch.Tensor | None = None,
    edge_col_b_pt: torch.Tensor | None = None,
    edge_col_b_gid: torch.Tensor | None = None,
    edge_col_b_cnt: torch.Tensor | None = None,
    edge_col_weight: torch.Tensor | None = None,
    circ_cast_on_idx: torch.Tensor | None = None,
    circ_cast_on_tangent: torch.Tensor | None = None,
    circ_cast_on_r0: torch.Tensor | None = None,
    edge_ring_closures: tuple[tuple[int, int, float], ...] = (),
    beta: float,
    r0: float,
    cfg: SolverConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(total, stretch, bend, contact, boundary)` differentiable energies."""
    # 1. Stretch energy: 0.5 * k_stretch * sum((l - l0)^2 / l0)
    diffs = pos[1:] - pos[:-1]
    seg_lens = torch.sqrt((diffs * diffs).sum(dim=-1) + 1e-10)
    stretch_err = seg_lens - rest_lens
    e_stretch = 0.5 * cfg.k_stretch * torch.sum((stretch_err * stretch_err) / rest_lens)

    # Close circular edge rings (crown drawstring, cast-on ring, bind-off ring) without duplicates
    if is_circular and edge_ring_closures:
        for idx_a, idx_b, l_close in edge_ring_closures:
            d_vec = pos[idx_b] - pos[idx_a]
            d_len = torch.sqrt(torch.sum(d_vec * d_vec) + 1e-10)
            c_err = d_len - l_close
            e_stretch = e_stretch + 0.5 * cfg.k_stretch * (c_err * c_err) / l_close
    if (
        is_circular
        and gather_ring_first_idx is not None
        and gather_ring_last_idx is not None
        and gather_ring_close_len > 0.0
    ):
        d_close_vec = pos[gather_ring_last_idx] - pos[gather_ring_first_idx]
        d_close = torch.sqrt(torch.sum(d_close_vec * d_close_vec) + 1e-10)
        close_err = d_close - gather_ring_close_len
        e_stretch = (
            e_stretch + 0.5 * cfg.k_stretch * (close_err * close_err) / gather_ring_close_len
        )

    # 2. Length-normalized discrete elastic rod bending energy
    tangents = diffs / seg_lens.unsqueeze(-1)
    dt = tangents[1:] - tangents[:-1]
    dual_len = 0.5 * (rest_lens[:-1] + rest_lens[1:])
    k_bend_eff = cfg.k_bend * (r0 * r0)
    e_bend = 0.5 * k_bend_eff * torch.sum((dt * dt).sum(dim=-1) / dual_len)

    # 3. Ellipsoidal segment-to-segment contact repulsion (exact gradient via Envelope Theorem):
    #    Evaluating segment distance in (x, y, z_contact_scale * z) models real wool's lateral
    #    ribbon squash under stitch packing while maintaining plump Z-thickness for ribs & cables!
    if pair_i.numel() > 0 and cfg.k_contact > 0.0:
        if z_contact_scale < 0.9999:
            metric = pos.new_tensor([1.0, 1.0, z_contact_scale])
            pos_c = pos * metric
        else:
            pos_c = pos
        p0 = pos_c[pair_i]
        p1 = pos_c[pair_i + 1]
        q0 = pos_c[pair_j]
        q1 = pos_c[pair_j + 1]
        sc, tc = _closest_segment_params(p0, p1, q0, q1)
        c_i = p0 + sc.unsqueeze(-1) * (p1 - p0)
        c_j = q0 + tc.unsqueeze(-1) * (q1 - q0)
        delta_c = c_i - c_j
        dist = torch.sqrt((delta_c * delta_c).sum(dim=-1) + 1e-10)

        r_sum = seg_col_radii_xy[pair_i] + seg_col_radii_xy[pair_j]
        d_outer = (beta * cfg.contact_compression) * r_sum
        d_core = (beta * cfg.core_compression) * r_sum
        pen_outer = torch.relu(d_outer - dist)
        pen_core = torch.relu(d_core - dist)
        # Discretization-invariant double arc-length quadrature weight (l_i * l_j / r0^2).
        pair_weight = (rest_lens[pair_i] * rest_lens[pair_j]) / (r0 * r0)
        k_contact_eff = cfg.k_contact / r0
        e_contact = (
            0.5
            * k_contact_eff
            * torch.sum(
                pair_weight
                * (pen_outer * pen_outer + cfg.k_contact_core_multiplier * pen_core * pen_core)
            )
        )
    else:
        e_contact = pos.new_zeros(())

    # 4. Soft blocking boundary constraints
    disp = pos - pos_init
    inv_r = 1.0 / r0
    e_bound = pos.new_zeros(())

    # Bidirectional cast-on / bind-off interlock tether (keeps Row 1 / Row H locked to edge)
    if (
        edge_interlock_a is not None
        and edge_interlock_b is not None
        and edge_interlock_dist is not None
        and edge_interlock_a.numel() > 0
        and cfg.k_edge_interlock > 0.0
    ):
        d_ei_vec = pos[edge_interlock_a] - pos[edge_interlock_b]
        d_ei = torch.sqrt((d_ei_vec * d_ei_vec).sum(dim=-1) + 1e-10)
        ei_err = d_ei - edge_interlock_dist
        e_bound = e_bound + 0.5 * inv_r * cfg.k_edge_interlock * torch.sum(ei_err * ei_err)

    if is_circular:
        # Circular tube / beanie mode: NEVER apply global Z=0 plane constraints!
        # Pin cast-on (and optional open-top) dummy ring in Y + soft azimuthal anti-spin,
        # leaving radius R free to contract/expand (e.g., 2x2 rib brim draw-in!).
        if (
            circ_pin_idx is not None
            and circ_pin_idx.numel() > 0
            and circ_pin_tangent is not None
            and circ_pin_r0 is not None
        ):
            p_pin = pos[circ_pin_idx]
            d_pin = disp[circ_pin_idx]
            # Firm Y anchor + soft azimuthal tangent guide + tiny radial tether
            tang_err = d_pin[:, 0] * circ_pin_tangent[:, 0] + d_pin[:, 2] * circ_pin_tangent[:, 1]
            r_cur = torch.sqrt(p_pin[:, 0] ** 2 + p_pin[:, 2] ** 2 + 1e-8)
            r_err = r_cur - circ_pin_r0
            e_bound = e_bound + 0.5 * inv_r * (
                cfg.k_pin_y * torch.sum(d_pin[:, 1] ** 2)
                + (0.18 * cfg.k_pin_y) * torch.sum(tang_err * tang_err)
                + (0.02 * cfg.k_pin_y) * torch.sum(r_err * r_err)
            )
        # Circular visible cast-on ring: horizontal Y anchor + soft anti-spin, FREE radius R!
        if (
            circ_cast_on_idx is not None
            and circ_cast_on_idx.numel() > 0
            and circ_cast_on_tangent is not None
            and circ_cast_on_r0 is not None
        ):
            p_co = pos[circ_cast_on_idx]
            d_co = disp[circ_cast_on_idx]
            tang_co = (
                d_co[:, 0] * circ_cast_on_tangent[:, 0] + d_co[:, 2] * circ_cast_on_tangent[:, 1]
            )
            r_co = torch.sqrt(p_co[:, 0] ** 2 + p_co[:, 2] ** 2 + 1e-8)
            r_co_err = r_co - circ_cast_on_r0
            e_bound = e_bound + 0.5 * inv_r * (
                (0.75 * cfg.k_pin_y) * torch.sum(d_co[:, 1] ** 2)
                + (0.14 * cfg.k_pin_y) * torch.sum(tang_co * tang_co)
                + (0.015 * cfg.k_pin_y) * torch.sum(r_co_err * r_co_err)
            )
        # Crown gather drawstring: smooth radial cinch toward a tight sealed apex
        # plus explicit bidirectional eyelet tether binding every top-row stitch crown `C_k` to its
        # drawstring eyelet `G_k` (makes drawstring slip-out / top-row collapse impossible!).
        if crown_gather_mask is not None and torch.any(crown_gather_mask):
            p_cg = pos[crown_gather_mask]
            r_cg = torch.sqrt(p_cg[:, 0] ** 2 + p_cg[:, 2] ** 2 + 1e-8)
            r_cinch_excess = torch.relu(r_cg - crown_cinch_target_r)
            k_cg = beta * cfg.k_crown_gather
            e_bound = e_bound + 0.5 * inv_r * k_cg * torch.sum(r_cinch_excess * r_cinch_excess)
        if (
            eyelet_crown_idx is not None
            and eyelet_gather_idx is not None
            and eyelet_target_dist is not None
            and eyelet_crown_idx.numel() > 0
            and cfg.k_crown_eyelet > 0.0
        ):
            d_eye_vec = pos[eyelet_crown_idx] - pos[eyelet_gather_idx]
            d_eye = torch.sqrt((d_eye_vec * d_eye_vec).sum(dim=-1) + 1e-10)
            eye_err = d_eye - eyelet_target_dist
            e_bound = e_bound + 0.5 * inv_r * cfg.k_crown_eyelet * torch.sum(eye_err * eye_err)
        # Jogless circular BOR seam leveling: keep first & last stitch of each round at equal Y
        if (
            bor_first_pt is not None
            and bor_first_rid is not None
            and bor_first_counts is not None
            and bor_last_pt is not None
            and bor_last_rid is not None
            and bor_last_counts is not None
            and bor_first_counts.numel() > 0
            and cfg.k_bor_level > 0.0
        ):
            n_bor_rows = int(bor_first_counts.numel())
            y_first = pos.new_zeros((n_bor_rows,))
            y_first.index_add_(0, bor_first_rid, pos[bor_first_pt, 1])
            y_first = y_first / bor_first_counts
            y_last = pos.new_zeros((n_bor_rows,))
            y_last.index_add_(0, bor_last_rid, pos[bor_last_pt, 1])
            y_last = y_last / bor_last_counts
            dy_bor = y_first - y_last
            e_bound = e_bound + 0.5 * inv_r * cfg.k_bor_level * torch.sum(
                0.5 * (bor_first_counts + bor_last_counts) * (dy_bor * dy_bor)
            )
        # Gentle global XZ axis centering prevents whole-hat lateral drift
        mean_x = torch.mean(pos[:, 0])
        mean_z = torch.mean(pos[:, 2])
        e_bound = e_bound + 0.5 * inv_r * 0.25 * (mean_x * mean_x + mean_z * mean_z)
    else:
        if torch.any(tb_pin_mask):
            d_tb = disp[tb_pin_mask]
            # Firm Y & Z blocking at top/bottom; tiny X centering so swatch can draw in cleanly.
            e_bound = e_bound + 0.5 * inv_r * (
                cfg.k_pin_y * torch.sum(d_tb[:, 1] ** 2)
                + cfg.k_pin_z * torch.sum(d_tb[:, 2] ** 2)
                + (0.04 * cfg.k_pin_x_lr) * torch.sum(d_tb[:, 0] ** 2)
            )

        if torch.any(lr_pin_mask):
            d_lr = disp[lr_pin_mask]
            # Soft X spring on left/right edges allows rib & cable draw-in without collapse.
            e_bound = e_bound + 0.5 * inv_r * (
                cfg.k_pin_x_lr * torch.sum(d_lr[:, 0] ** 2)
                + (0.25 * cfg.k_pin_y) * torch.sum(d_lr[:, 1] ** 2)
                + cfg.k_pin_z * torch.sum(d_lr[:, 2] ** 2)
            )

        if torch.any(inner_dummy_mask):
            d_in = disp[inner_dummy_mask]
            e_bound = e_bound + 0.5 * inv_r * cfg.k_inner_dummy_z * torch.sum(d_in[:, 2] ** 2)

        # Flat finished edges (`cast_on` / `bind_off`): cast_on pins Y & Z while bind_off has
        # ZERO absolute Y pin (uses translation-invariant E_bo_level_y below) and gentle Z support.
        if finished_edge_idx is not None and finished_edge_idx.numel() > 0:
            d_fe = disp[finished_edge_idx]
            if finished_edge_y_weights is not None:
                e_fe_y = cfg.k_edge_y * torch.sum(finished_edge_y_weights * (d_fe[:, 1] ** 2))
            else:
                e_fe_y = cfg.k_edge_y * torch.sum(d_fe[:, 1] ** 2)
            if finished_edge_z_weights is not None:
                e_fe_z = cfg.k_edge_z * torch.sum(finished_edge_z_weights * (d_fe[:, 2] ** 2))
            else:
                e_fe_z = cfg.k_edge_z * torch.sum(d_fe[:, 2] ** 2)
            e_bound = e_bound + 0.5 * inv_r * (e_fe_y + e_fe_z)
            # Global X centering prevents whole finished piece from drifting laterally when unpinned
            mean_x_flat = torch.mean(pos[:, 0])
            e_bound = e_bound + 0.5 * inv_r * 0.25 * (mean_x_flat * mean_x_flat)
        if free_selvedge_idx is not None and free_selvedge_idx.numel() > 0:
            z_selv = pos[free_selvedge_idx, 2]
            e_bound = e_bound + 0.5 * inv_r * (0.65 * cfg.k_block_mat_z) * torch.sum(
                z_selv * z_selv
            )
        # Translation- & draw-in-invariant rectangular blocking alignment for finished flat edges:
        # aligns each edge/boundary-row column mean X to the corresponding interior mid-row column
        # mean X so cables, 1x1 rib, and seed stitch all finish with straight vertical side edges.
        if (
            edge_col_a_pt is not None
            and edge_col_a_gid is not None
            and edge_col_a_cnt is not None
            and edge_col_b_pt is not None
            and edge_col_b_gid is not None
            and edge_col_b_cnt is not None
            and edge_col_weight is not None
            and edge_col_a_cnt.numel() > 0
        ):
            n_g = int(edge_col_a_cnt.numel())
            xa_sum = pos.new_zeros((n_g,))
            xb_sum = pos.new_zeros((n_g,))
            xa_sum.index_add_(0, edge_col_a_gid, pos[edge_col_a_pt, 0])
            xb_sum.index_add_(0, edge_col_b_gid, pos[edge_col_b_pt, 0])
            dx_col = (xa_sum / edge_col_a_cnt) - (xb_sum / edge_col_b_cnt)
            e_bound = e_bound + 0.5 * inv_r * torch.sum(edge_col_weight * (dx_col * dx_col))

        # 5. Blocking-mat per-stitch mean-Z support & same-stitch lateral flatness coupling
        num_plain_cells = int(plain_cell_counts.numel())
        if num_plain_cells > 0 and (cfg.k_block_mat_z > 0.0 or cfg.k_same_stitch_z > 0.0):
            z_sum = pos.new_zeros((num_plain_cells,))
            z_sum.index_add_(0, plain_cell_idx, pos[plain_pt_idx, 2])
            z_mean = z_sum / plain_cell_counts
            if cfg.k_block_mat_z > 0.0:
                e_bound = e_bound + 0.5 * inv_r * cfg.k_block_mat_z * torch.sum(
                    plain_cell_counts * (z_mean * z_mean)
                )
            if cfg.k_same_stitch_z > 0.0 and same_pair_a.numel() > 0:
                pair_w = 0.5 * (plain_cell_counts[same_pair_a] + plain_cell_counts[same_pair_b])
                dz = z_mean[same_pair_a] - z_mean[same_pair_b]
                e_bound = e_bound + 0.5 * inv_r * cfg.k_same_stitch_z * torch.sum(
                    pair_w * (dz * dz)
                )

        num_roll_cells = int(roll_left_counts.numel())
        if num_roll_cells > 0 and cfg.k_stitch_roll_z > 0.0:
            yz_left = pos.new_zeros((num_roll_cells, 2))
            yz_left.index_add_(0, roll_left_cid, pos[roll_left_pt, 1:3])
            yz_left = yz_left / roll_left_counts.unsqueeze(-1)
            yz_right = pos.new_zeros((num_roll_cells, 2))
            yz_right.index_add_(0, roll_right_cid, pos[roll_right_pt, 1:3])
            yz_right = yz_right / roll_right_counts.unsqueeze(-1)
            d_sym = yz_left - yz_right
            e_bound = e_bound + 0.5 * inv_r * cfg.k_stitch_roll_z * torch.sum(
                (roll_left_counts + roll_right_counts).unsqueeze(-1) * (d_sym * d_sym)
            )

    # Translation-invariant bind-off Y-leveling (flat & circular): zero net Y force so top edge
    # follows natural vertical fabric contraction while preventing waviness or tilt.
    if (
        bind_off_level_y_idx is not None
        and bind_off_level_y_idx.numel() > 0
        and cfg.k_bo_level_y > 0.0
    ):
        dy_bo = disp[bind_off_level_y_idx, 1]
        dy_bo_rel = dy_bo - torch.mean(dy_bo)
        e_bound = e_bound + 0.5 * inv_r * cfg.k_bo_level_y * torch.sum(dy_bo_rel * dy_bo_rel)

    total = e_stretch + e_bend + e_contact + e_bound
    return total, e_stretch, e_bend, e_contact, e_bound


def _update_bobble_markers(
    resampled: ResampledCenterline,
    relaxed_pts: np.ndarray,
) -> tuple[BobbleMarker, ...]:
    """Recompute bobble marker 3D coordinates from the relaxed bobble control points."""
    updated: list[BobbleMarker] = []
    for marker in resampled.bobble_markers:
        idx = [
            i
            for i in range(resampled.num_points)
            if resampled.point_kind[i] == "bobble"
            and int(resampled.patch_row[i]) == marker.patch_row
            and int(resampled.patch_col[i]) == marker.patch_col
        ]
        if idx:
            center = np.mean(relaxed_pts[idx], axis=0)
            pos_tuple = (float(center[0]), float(center[1]), float(center[2]))
        else:
            pos_tuple = marker.position_mm
        updated.append(
            BobbleMarker(
                patch_row=marker.patch_row,
                patch_col=marker.patch_col,
                padded_row=marker.padded_row,
                padded_col=marker.padded_col,
                position_mm=pos_tuple,
            )
        )
    return tuple(updated)


def _core_span_stats(
    points: np.ndarray,
    is_dummy: np.ndarray,
    patch_col: np.ndarray,
    orig_cols: int,
    pitch_x: float,
    *,
    is_circular: bool = False,
) -> tuple[float, float, float]:
    """Return (core_width_mm, z_thickness_mm, z_std_mm) over core patch vertices."""
    core = ~is_dummy
    core_pts = points[core]
    if core_pts.shape[0] == 0:
        core_pts = points
        width_x = float(np.max(core_pts[:, 0]) - np.min(core_pts[:, 0]))
    elif is_circular or orig_cols < 2:
        width_x = float(np.max(core_pts[:, 0]) - np.min(core_pts[:, 0]))
    else:
        c1_mask = core & (patch_col == 1)
        clast_mask = core & (patch_col == orig_cols)
        if np.any(c1_mask) and np.any(clast_mask):
            c1_x = float(np.mean(points[c1_mask, 0]))
            c_last_x = float(np.mean(points[clast_mask, 0]))
            width_x = abs(c_last_x - c1_x) + pitch_x
        else:
            width_x = float(np.max(core_pts[:, 0]) - np.min(core_pts[:, 0]))

    thick_z = float(np.max(core_pts[:, 2]) - np.min(core_pts[:, 2]))
    std_z = float(np.std(core_pts[:, 2]))
    return width_x, thick_z, std_z


def _min_dist_excluding_arc(
    points: np.ndarray,
    arc_lengths: np.ndarray,
    exclusion_arc_len: float,
) -> float:
    """Exact minimum 3D distance among segment pairs separated by >= exclusion_arc_len."""
    # Fast path using PyTorch on CPU/float64 for exact verification matching solver exclusion.
    pts_t = torch.from_numpy(points.astype(np.float64))
    seg_arc_mid = torch.from_numpy((0.5 * (arc_lengths[:-1] + arc_lengths[1:])).astype(np.float64))

    # First check with a modest margin; if empty, fall back to full check.
    p0 = pts_t[:-1]
    p1 = pts_t[1:]
    margin = float(exclusion_arc_len * 2.0)
    pair_i, pair_j = _build_neighbor_pairs(
        pts_t,
        seg_arc_mid,
        margin=margin,
        exclusion_arc_len=exclusion_arc_len,
    )
    if pair_i.numel() == 0:
        dist, _ = min_non_adjacent_segment_distance(points)
        return dist

    sc, tc = _closest_segment_params(p0[pair_i], p1[pair_i], p0[pair_j], p1[pair_j])
    c_i = p0[pair_i] + sc.unsqueeze(-1) * (p1[pair_i] - p0[pair_i])
    c_j = p0[pair_j] + tc.unsqueeze(-1) * (p1[pair_j] - p0[pair_j])
    dists = torch.linalg.norm(c_i - c_j, dim=-1)
    return float(torch.min(dists).item())


def relax_centerline(
    resampled: ResampledCenterline,
    config: SolverConfig | None = None,
    *,
    on_progress: ProgressCallback | None = None,
) -> RelaxationResult:
    """Relax a resampled 3D yarn centerline via radius-annealed PyTorch energy minimization."""
    cfg = config or SolverConfig()
    device = _select_device(cfg.device)
    t0 = time.perf_counter()

    device_desc = (
        f"cuda ({torch.cuda.get_device_name(0)})"
        if device.type == "cuda" and torch.cuda.is_available()
        else str(device)
    )
    r0 = resampled.yarn_radius_mm
    exclusion_arc_len = cfg.exclusion_arc_scale * r0
    initial_min_dist = _min_dist_excluding_arc(
        resampled.points, resampled.arc_lengths, exclusion_arc_len
    )
    is_circular = resampled.knitting_mode == "circular"
    w_init, zt_init, zs_init = _core_span_stats(
        resampled.points,
        resampled.is_dummy,
        resampled.patch_col,
        resampled.orig_cols,
        resampled.pitch_x,
        is_circular=is_circular,
    )
    emit_log(
        on_progress,
        "solver",
        f"Starting relaxation on {device_desc}: patch={resampled.orig_rows}x{resampled.orig_cols} "
        f"(padded {resampled.padded_rows}x{resampled.padded_cols}), "
        f"points={resampled.num_points}, r={r0:.2f}mm, "
        f"init_min_dist={initial_min_dist:.3f}mm ({initial_min_dist / r0:.2f}r)",
        progress=0.10,
        data={"device": device_desc, "num_points": resampled.num_points},
    )

    pos_init = torch.tensor(resampled.points, dtype=torch.float32, device=device)
    pos = pos_init.clone().detach().requires_grad_(True)
    rest_lens = torch.tensor(resampled.rest_lengths, dtype=torch.float32, device=device)
    seg_col_radii_raw = torch.tensor(
        resampled.collision_radii_mm, dtype=torch.float32, device=device
    )
    if is_circular:
        # Isotropic 3D contact cap for circular tubes/hats (rotationally symmetric around Y!)
        cap_iso = min(
            0.205 * resampled.pitch_x,
            0.255 * resampled.pitch_y,
        )
        seg_col_radii_xy = _soft_cap_radii(seg_col_radii_raw, cap_iso)
        if resampled.crown_gather:
            # Smoothly compress physical collision core on densely gathered dome courses
            # (e.g., 36 un-decreased stitches drawn into a closed crown) while keeping full
            # body cylinder core radius and full visual `radii_mm` in Blender!
            course_cols: dict[int, set[int]] = {}
            for i_pt in range(resampled.num_points):
                if resampled.point_kind[i_pt] in (
                    "crown_gather",
                    "crown_gather_lead",
                    "bor_step",
                    "cast_on",
                    "cast_on_join",
                    "bind_off",
                ):
                    continue
                pc_i = int(resampled.padded_col[i_pt])
                if pc_i >= 0:
                    course_cols.setdefault(int(resampled.padded_row[i_pt]), set()).add(pc_i)
            course_n = {pr_k: max(1, len(cols)) for pr_k, cols in course_cols.items()}
            top_row_idx = resampled.padded_rows - 1
            seg_mid = 0.5 * (resampled.points[:-1] + resampled.points[1:])
            seg_r_init = np.hypot(seg_mid[:, 0], seg_mid[:, 2])
            pack_factors = np.ones(seg_r_init.shape[0], dtype=np.float32)
            for s_i in range(seg_r_init.shape[0]):
                kind_s = resampled.point_kind[s_i]
                if kind_s in ("cast_on", "cast_on_join", "bind_off"):
                    continue
                pr_s = (
                    top_row_idx
                    if kind_s in ("crown_gather", "crown_gather_lead")
                    else int(resampled.padded_row[s_i])
                )
                n_r = course_n.get(pr_s, max(1, resampled.orig_cols))
                nat_circ = max(n_r * resampled.pitch_x, 1e-6)
                pack_i = min(1.0, (2.0 * math.pi * float(seg_r_init[s_i])) / nat_circ)
                pack_factors[s_i] = float(np.clip((pack_i / 0.65) ** 0.75, 0.36, 1.0))
            seg_col_radii_xy = seg_col_radii_xy * torch.tensor(
                pack_factors, dtype=torch.float32, device=device
            )
        z_contact_scale = 1.0
    else:
        cap_xy = min(
            cfg.max_contact_xy_pitch_x_ratio * resampled.pitch_x,
            cfg.max_contact_xy_pitch_y_ratio * resampled.pitch_y,
        )
        cap_z = cfg.max_contact_z_pitch_x_ratio * resampled.pitch_x
        seg_col_radii_xy = _soft_cap_radii(seg_col_radii_raw, cap_xy)
        seg_col_radii_z = _soft_cap_radii(seg_col_radii_raw, cap_z)
        r_xy_mean = float(torch.mean(seg_col_radii_xy).item())
        r_z_mean = float(torch.mean(seg_col_radii_z).item())
        z_contact_scale = min(1.0, r_xy_mean / max(r_z_mean, 1e-6))
    if resampled.top_edge == "bind_off":
        # Dense 4-strand PSSO bind-off braid compresses slightly more in its collision core so
        # overlapping horizontal chain legs don't jack Row H outward on cables or 1x1 rib.
        bo_pack = np.ones((resampled.num_points - 1,), dtype=np.float32)
        for s_idx in range(resampled.num_points - 1):
            if (
                resampled.point_kind[s_idx] == "bind_off"
                or resampled.point_kind[s_idx + 1] == "bind_off"
            ):
                bo_pack[s_idx] = 0.92
        seg_col_radii_xy = seg_col_radii_xy * torch.tensor(
            bo_pack, dtype=torch.float32, device=device
        )
    seg_arc_mid = torch.tensor(
        0.5 * (resampled.arc_lengths[:-1] + resampled.arc_lengths[1:]),
        dtype=torch.float32,
        device=device,
    )

    is_dummy_t = torch.tensor(resampled.is_dummy, dtype=torch.bool, device=device)
    is_pinned_t = torch.tensor(resampled.is_pinned, dtype=torch.bool, device=device)
    pad_r_t = torch.tensor(resampled.padded_row, dtype=torch.int32, device=device)
    pad_c_t = torch.tensor(resampled.padded_col, dtype=torch.int32, device=device)

    tb_pin_mask = is_pinned_t & ((pad_r_t == 0) | (pad_r_t == resampled.padded_rows - 1))
    lr_pin_mask = is_pinned_t & (
        (pad_c_t == 0) | (pad_c_t == resampled.padded_cols - 1) | (pad_c_t == -1)
    )
    inner_dummy_mask = is_dummy_t & (~is_pinned_t)

    # Circular mode boundary tensors (radial-free brim/top ring + crown gather drawstring & eyelets)
    circ_pin_idx: torch.Tensor | None = None
    circ_pin_tangent: torch.Tensor | None = None
    circ_pin_r0: torch.Tensor | None = None
    crown_gather_mask: torch.Tensor | None = None
    crown_cinch_target_r: float = 0.0
    eyelet_crown_idx: torch.Tensor | None = None
    eyelet_gather_idx: torch.Tensor | None = None
    eyelet_target_dist: torch.Tensor | None = None
    gather_ring_first_idx: int | None = None
    gather_ring_last_idx: int | None = None
    gather_ring_close_len: float = 0.0
    bor_first_pt: torch.Tensor | None = None
    bor_first_rid: torch.Tensor | None = None
    bor_first_counts: torch.Tensor | None = None
    bor_last_pt: torch.Tensor | None = None
    bor_last_rid: torch.Tensor | None = None
    bor_last_counts: torch.Tensor | None = None
    if is_circular:
        pin_np = np.flatnonzero(resampled.is_pinned)
        if pin_np.size > 0:
            circ_pin_idx = torch.tensor(pin_np, dtype=torch.long, device=device)
            px_pin = resampled.points[pin_np, 0]
            pz_pin = resampled.points[pin_np, 2]
            r0_pin = np.hypot(px_pin, pz_pin)
            theta_pin = np.arctan2(px_pin, pz_pin)
            tang_pin = np.stack([np.cos(theta_pin), -np.sin(theta_pin)], axis=-1)
            circ_pin_tangent = torch.tensor(tang_pin, dtype=torch.float32, device=device)
            circ_pin_r0 = torch.tensor(r0_pin, dtype=torch.float32, device=device)

        # Build jogless BOR seam-leveling index tensors (col 0 vs col N_r-1 on each unpinned round)
        round_cols_pts: dict[int, dict[int, list[int]]] = {}
        for i_pt in range(resampled.num_points):
            if resampled.is_pinned[i_pt]:
                continue
            pk_i = resampled.point_kind[i_pt]
            if pk_i in ("crown_gather", "crown_gather_lead", "bor_step", "cast_on_join"):
                continue
            pc_i = int(resampled.padded_col[i_pt])
            if pc_i < 0:
                continue
            pr_i = int(resampled.padded_row[i_pt])
            round_cols_pts.setdefault(pr_i, {}).setdefault(pc_i, []).append(i_pt)

        bf_pts: list[int] = []
        bf_rids: list[int] = []
        bl_pts: list[int] = []
        bl_rids: list[int] = []
        rid_counter = 0
        for pr_i in sorted(round_cols_pts):
            cols_map = round_cols_pts[pr_i]
            if len(cols_map) < 2:
                continue
            c_min = min(cols_map)
            c_max = max(cols_map)
            for idx_p in cols_map[c_min]:
                bf_pts.append(idx_p)
                bf_rids.append(rid_counter)
            for idx_p in cols_map[c_max]:
                bl_pts.append(idx_p)
                bl_rids.append(rid_counter)
            rid_counter += 1
        if rid_counter > 0:
            bor_first_pt = torch.tensor(bf_pts, dtype=torch.long, device=device)
            bor_first_rid = torch.tensor(bf_rids, dtype=torch.long, device=device)
            bor_first_counts = (
                torch.bincount(bor_first_rid, minlength=rid_counter).float().clamp(min=1.0)
            )
            bor_last_pt = torch.tensor(bl_pts, dtype=torch.long, device=device)
            bor_last_rid = torch.tensor(bl_rids, dtype=torch.long, device=device)
            bor_last_counts = (
                torch.bincount(bor_last_rid, minlength=rid_counter).float().clamp(min=1.0)
            )
        if resampled.crown_gather:
            cg_np = np.array([k == "crown_gather" for k in resampled.point_kind], dtype=bool)
            crown_gather_mask = torch.tensor(cg_np, dtype=torch.bool, device=device)

            # Pair every top-row stitch `k`'s crown apex `C_k` with its drawstring eyelet `G_k`.
            gather_by_col: dict[int, int] = {}
            top_row_idx = resampled.padded_rows - 1
            top_stitch_pts: dict[int, list[int]] = {}
            for i_pt in range(resampled.num_points):
                pk_i = resampled.point_kind[i_pt]
                pc_i = int(resampled.padded_col[i_pt])
                if pc_i < 0:
                    continue
                if pk_i == "crown_gather":
                    if pc_i not in gather_by_col:
                        gather_by_col[pc_i] = i_pt
                elif int(resampled.padded_row[i_pt]) == top_row_idx and pk_i not in (
                    "crown_gather_lead",
                    "bor_step",
                    "float",
                ):
                    top_stitch_pts.setdefault(pc_i, []).append(i_pt)

            eye_c_list: list[int] = []
            eye_g_list: list[int] = []
            eye_d_list: list[float] = []
            for col_k in sorted(gather_by_col):
                g_idx = gather_by_col[col_k]
                s_pts = top_stitch_pts.get(col_k)
                if not s_pts:
                    continue
                lo = len(s_pts) // 4
                hi = max(lo + 1, (3 * len(s_pts)) // 4)
                g_pt = resampled.points[g_idx]
                c_idx = min(
                    s_pts[lo:hi],
                    key=lambda idx: float(np.linalg.norm(resampled.points[idx] - g_pt)),
                )
                d_init = float(np.linalg.norm(resampled.points[c_idx] - g_pt))
                eye_c_list.append(c_idx)
                eye_g_list.append(g_idx)
                eye_d_list.append(float(np.clip(d_init, 0.45 * r0, 1.45 * r0)))

            if eye_c_list:
                eyelet_crown_idx = torch.tensor(eye_c_list, dtype=torch.long, device=device)
                eyelet_gather_idx = torch.tensor(eye_g_list, dtype=torch.long, device=device)
                eyelet_target_dist = torch.tensor(eye_d_list, dtype=torch.float32, device=device)

            if len(gather_by_col) >= 2:
                cols_sorted = sorted(gather_by_col)
                n_top_gather = len(cols_sorted)
                crown_cinch_target_r = max(1.65 * r0, 0.055 * n_top_gather * r0)
                gather_ring_first_idx = gather_by_col[cols_sorted[0]]
                gather_ring_last_idx = gather_by_col[cols_sorted[-1]]
                d_ring_init = float(
                    np.linalg.norm(
                        resampled.points[gather_ring_last_idx]
                        - resampled.points[gather_ring_first_idx]
                    )
                )
                gather_ring_close_len = max(0.25 * r0, 0.90 * d_ring_init)

    # Finished cast-on / bind-off edge interlock tethers, blocking masks & circular edge rings
    edge_interlock_a: torch.Tensor | None = None
    edge_interlock_b: torch.Tensor | None = None
    edge_interlock_dist: torch.Tensor | None = None
    finished_edge_idx: torch.Tensor | None = None
    finished_edge_y_weights: torch.Tensor | None = None
    finished_edge_z_weights: torch.Tensor | None = None
    bind_off_level_y_idx: torch.Tensor | None = None
    free_selvedge_idx: torch.Tensor | None = None
    edge_col_a_pt: torch.Tensor | None = None
    edge_col_a_gid: torch.Tensor | None = None
    edge_col_a_cnt: torch.Tensor | None = None
    edge_col_b_pt: torch.Tensor | None = None
    edge_col_b_gid: torch.Tensor | None = None
    edge_col_b_cnt: torch.Tensor | None = None
    edge_col_weight: torch.Tensor | None = None
    circ_cast_on_idx: torch.Tensor | None = None
    circ_cast_on_tangent: torch.Tensor | None = None
    circ_cast_on_r0: torch.Tensor | None = None
    edge_ring_closures_list: list[tuple[int, int, float]] = []

    has_cast_on = resampled.bottom_edge == "cast_on"
    has_bind_off = resampled.top_edge == "bind_off"
    if has_cast_on or has_bind_off:
        ei_a: list[int] = []
        ei_b: list[int] = []
        ei_d: list[float] = []

        if has_cast_on:
            co_by_col: dict[int, list[int]] = {}
            r0_by_col: dict[int, list[int]] = {}
            co_all_idx: list[int] = []
            for i_pt in range(resampled.num_points):
                pk_i = resampled.point_kind[i_pt]
                pc_i = int(resampled.padded_col[i_pt])
                if pk_i == "cast_on":
                    co_all_idx.append(i_pt)
                    if pc_i >= 0:
                        co_by_col.setdefault(pc_i, []).append(i_pt)
                elif (
                    int(resampled.padded_row[i_pt]) == 0
                    and pc_i >= 0
                    and pk_i
                    not in (
                        "cast_on_join",
                        "bor_step",
                        "selvedge",
                        "float",
                    )
                ):
                    r0_by_col.setdefault(pc_i, []).append(i_pt)

            for col_k, co_pts_k in sorted(co_by_col.items()):
                r0_pts_k = r0_by_col.get(col_k)
                if not r0_pts_k:
                    continue
                # Highest-Y vertex of cast-on stitch k is its upward foundation arch apex
                # cradling Row 1's V-root; pair symmetrically with both entry and exit legs
                # of Row 1 stitch k so Row 1 stays centered with zero lateral tilt.
                co_mid = max(co_pts_k, key=lambda idx: float(resampled.points[idx, 1]))
                co_pt = resampled.points[co_mid]
                half_r0 = max(1, len(r0_pts_k) // 2)
                r0_left = min(
                    r0_pts_k[:half_r0],
                    key=lambda idx: float(np.linalg.norm(resampled.points[idx] - co_pt)),
                )
                r0_right = min(
                    r0_pts_k[half_r0:],
                    key=lambda idx: float(np.linalg.norm(resampled.points[idx] - co_pt)),
                )
                for r0_anchor in (r0_left, r0_right):
                    d_init = float(np.linalg.norm(resampled.points[r0_anchor] - co_pt))
                    ei_a.append(co_mid)
                    ei_b.append(r0_anchor)
                    ei_d.append(float(np.clip(d_init, 0.85 * r0, 1.85 * r0)))

            if is_circular and co_all_idx:
                co_np = np.asarray(co_all_idx, dtype=np.int64)
                circ_cast_on_idx = torch.tensor(co_np, dtype=torch.long, device=device)
                px_co = resampled.points[co_np, 0]
                pz_co = resampled.points[co_np, 2]
                r0_co = np.hypot(px_co, pz_co)
                theta_co = np.arctan2(px_co, pz_co)
                tang_co = np.stack([np.cos(theta_co), -np.sin(theta_co)], axis=-1)
                circ_cast_on_tangent = torch.tensor(tang_co, dtype=torch.float32, device=device)
                circ_cast_on_r0 = torch.tensor(r0_co, dtype=torch.float32, device=device)
                if len(co_all_idx) >= 2:
                    d_co_close = float(
                        np.linalg.norm(
                            resampled.points[co_all_idx[-1]] - resampled.points[co_all_idx[0]]
                        )
                    )
                    edge_ring_closures_list.append(
                        (co_all_idx[0], co_all_idx[-1], max(0.30 * r0, 0.94 * d_co_close))
                    )

        if has_bind_off:
            bo_by_col: dict[int, list[int]] = {}
            top_by_col: dict[int, list[int]] = {}
            bo_all_idx: list[int] = []
            top_pr = resampled.padded_rows - 1
            for i_pt in range(resampled.num_points):
                pk_i = resampled.point_kind[i_pt]
                pc_i = int(resampled.padded_col[i_pt])
                if pk_i == "bind_off":
                    bo_all_idx.append(i_pt)
                    if pc_i >= 0:
                        bo_by_col.setdefault(pc_i, []).append(i_pt)
                elif (
                    int(resampled.padded_row[i_pt]) == top_pr
                    and pc_i >= 0
                    and pk_i
                    not in (
                        "bor_step",
                        "selvedge",
                        "float",
                    )
                ):
                    top_by_col.setdefault(pc_i, []).append(i_pt)

            r_xy_mean_bo = (
                float(torch.mean(seg_col_radii_xy).item()) if seg_col_radii_xy.numel() > 0 else r0
            )
            d_core_xy_bo = 2.0 * cfg.core_compression * cfg.beta_end * r_xy_mean_bo
            bo_interlock_min = max(1.12 * r0, 0.88 * d_core_xy_bo)
            bo_interlock_max = 1.85 * r0

            for col_k, bo_pts_k in sorted(bo_by_col.items()):
                top_pts_k = top_by_col.get(col_k)
                if not top_pts_k:
                    continue
                # Pair Row H stitch k's crown apex with both the rising (first-third) and returning
                # (last-third) PSSO root legs of B_k so neither leg can slip out during warmup
                # while leaving B_k's horizontal eyelet free to embrace B_{k+1}.
                lo_t = len(top_pts_k) // 4
                hi_t = max(lo_t + 1, (3 * len(top_pts_k)) // 4)
                c_anchor = max(
                    top_pts_k[lo_t:hi_t],
                    key=lambda idx: float(resampled.points[idx, 1]),
                )
                c_pt = resampled.points[c_anchor]
                n_bo_k = len(bo_pts_k)
                in_end = max(1, n_bo_k // 3)
                out_start = min(n_bo_k - 1, (2 * n_bo_k) // 3)
                bo_in = min(
                    bo_pts_k[:in_end],
                    key=lambda idx: float(np.linalg.norm(resampled.points[idx] - c_pt)),
                )
                bo_out = min(
                    bo_pts_k[out_start:],
                    key=lambda idx: float(np.linalg.norm(resampled.points[idx] - c_pt)),
                )
                for bo_anchor in (bo_in, bo_out):
                    d_init = float(np.linalg.norm(resampled.points[bo_anchor] - c_pt))
                    ei_a.append(c_anchor)
                    ei_b.append(bo_anchor)
                    ei_d.append(float(np.clip(d_init, bo_interlock_min, bo_interlock_max)))

            if bo_all_idx:
                bind_off_level_y_idx = torch.tensor(bo_all_idx, dtype=torch.long, device=device)
                if is_circular and len(bo_all_idx) >= 2:
                    d_bo_close = float(
                        np.linalg.norm(
                            resampled.points[bo_all_idx[-1]] - resampled.points[bo_all_idx[0]]
                        )
                    )
                    edge_ring_closures_list.append(
                        (bo_all_idx[0], bo_all_idx[-1], max(1.05 * r0, 0.94 * d_bo_close))
                    )

        if ei_a:
            edge_interlock_a = torch.tensor(ei_a, dtype=torch.long, device=device)
            edge_interlock_b = torch.tensor(ei_b, dtype=torch.long, device=device)
            edge_interlock_dist = torch.tensor(ei_d, dtype=torch.float32, device=device)

        if not is_circular:
            fe_np = np.array(
                [k in ("cast_on", "cast_on_join", "bind_off") for k in resampled.point_kind],
                dtype=bool,
            )
            if np.any(fe_np):
                fe_indices = np.flatnonzero(fe_np)
                finished_edge_idx = torch.tensor(fe_indices, dtype=torch.long, device=device)
                fe_y_w = np.array(
                    [
                        0.02 if resampled.point_kind[int(i)] == "bind_off" else 1.0
                        for i in fe_indices
                    ],
                    dtype=np.float32,
                )
                finished_edge_y_weights = torch.tensor(fe_y_w, dtype=torch.float32, device=device)
                fe_z_w = np.array(
                    [
                        0.06 if resampled.point_kind[int(i)] in ("bind_off", "cast_on") else 0.15
                        for i in fe_indices
                    ],
                    dtype=np.float32,
                )
                finished_edge_z_weights = torch.tensor(fe_z_w, dtype=torch.float32, device=device)
            selv_np = np.array(
                [
                    resampled.point_kind[i] == "selvedge" and not resampled.is_pinned[i]
                    for i in range(resampled.num_points)
                ],
                dtype=bool,
            )
            if np.any(selv_np):
                free_selvedge_idx = torch.tensor(
                    np.flatnonzero(selv_np), dtype=torch.long, device=device
                )

            # Rectangular wet-blocking column alignment for constant-width flat finished pieces:
            # couples bottom (cast_on / Row 1) and top (bind_off / Row H / Row H-1) column mean X
            # to the interior mid-row column mean X (100% draw-in- & translation-invariant!).
            if resampled.orig_rows >= 4:
                mid_pr = resampled.pad_bottom + (resampled.orig_rows // 2)
                row_col_pts: dict[int, dict[int, list[int]]] = {}
                co_col_pts: dict[int, list[int]] = {}
                bo_col_pts: dict[int, list[int]] = {}
                for i_pt in range(resampled.num_points):
                    if resampled.is_dummy[i_pt]:
                        continue
                    pk_i = resampled.point_kind[i_pt]
                    pc_i = int(resampled.padded_col[i_pt])
                    if pc_i < 0:
                        continue
                    if pk_i == "cast_on":
                        co_col_pts.setdefault(pc_i, []).append(i_pt)
                    elif pk_i == "bind_off":
                        bo_col_pts.setdefault(pc_i, []).append(i_pt)
                    elif pk_i not in ("selvedge", "bor_step", "cast_on_join"):
                        pr_i = int(resampled.padded_row[i_pt])
                        row_col_pts.setdefault(pr_i, {}).setdefault(pc_i, []).append(i_pt)

                ref_map = row_col_pts.get(mid_pr, {})
                ref_cols = set(ref_map.keys())
                if len(ref_cols) >= 2:
                    ea_pt: list[int] = []
                    ea_gid: list[int] = []
                    eb_pt: list[int] = []
                    eb_gid: list[int] = []
                    ew_list: list[float] = []
                    gid_acc = 0

                    def _add_col_pairs(src_map: dict[int, list[int]], k_w: float) -> None:
                        nonlocal gid_acc
                        if set(src_map.keys()) != ref_cols:
                            return
                        for c_k in sorted(ref_cols):
                            a_list = src_map[c_k]
                            b_list = ref_map[c_k]
                            if not a_list or not b_list:
                                continue
                            for idx_a in a_list:
                                ea_pt.append(idx_a)
                                ea_gid.append(gid_acc)
                            for idx_b in b_list:
                                eb_pt.append(idx_b)
                                eb_gid.append(gid_acc)
                            ew_list.append(k_w)
                            gid_acc += 1

                    if has_cast_on:
                        r_bot = resampled.pad_bottom
                        _add_col_pairs(row_col_pts.get(r_bot, {}), 48.0)
                        if r_bot + 1 < mid_pr:
                            _add_col_pairs(row_col_pts.get(r_bot + 1, {}), 24.0)
                    if has_bind_off:
                        r_top = resampled.pad_bottom + resampled.orig_rows - 1
                        _add_col_pairs(row_col_pts.get(r_top, {}), 64.0)
                        if r_top - 1 > mid_pr:
                            _add_col_pairs(row_col_pts.get(r_top - 1, {}), 36.0)

                    if gid_acc > 0:
                        edge_col_a_pt = torch.tensor(ea_pt, dtype=torch.long, device=device)
                        edge_col_a_gid = torch.tensor(ea_gid, dtype=torch.long, device=device)
                        edge_col_a_cnt = (
                            torch.bincount(edge_col_a_gid, minlength=gid_acc).float().clamp(min=1.0)
                        )
                        edge_col_b_pt = torch.tensor(eb_pt, dtype=torch.long, device=device)
                        edge_col_b_gid = torch.tensor(eb_gid, dtype=torch.long, device=device)
                        edge_col_b_cnt = (
                            torch.bincount(edge_col_b_gid, minlength=gid_acc).float().clamp(min=1.0)
                        )
                        edge_col_weight = torch.tensor(ew_list, dtype=torch.float32, device=device)

    edge_ring_closures = tuple(edge_ring_closures_list)

    # Group plain non-cable core vertices by padded cell `(padded_row, padded_col)` for flat mode.
    _shaping_kinds = (
        "bobble",
        "cable_cross",
        "float",
        "eyelet",
        "decrease_front",
        "decrease_mid",
        "decrease_back",
        "crown_gather",
        "cast_on",
        "cast_on_join",
        "bind_off",
    )
    _shaping_syms = (
        "yo",
        "k2tog",
        "skp",
        "cdd",
        "k3tog",
        "sk2p",
        "p2tog",
        "ssp",
        "p3tog_c",
        "p3tog",
        "sssp",
        "m1r",
        "m1l",
        "m1rp",
        "m1lp",
        "m1_loop",
    )
    cable_or_bobble_cells: set[tuple[int, int]] = set()
    twisted_cells: set[tuple[int, int]] = set()
    padded_sign: dict[tuple[int, int], int] = {}
    cell_x_sum: dict[tuple[int, int], float] = {}
    cell_y_sum: dict[tuple[int, int], float] = {}
    cell_x_cnt: dict[tuple[int, int], int] = {}

    if not is_circular:
        for idx in range(resampled.num_points):
            pr, pc = int(resampled.padded_row[idx]), int(resampled.padded_col[idx])
            if pc < 0:
                continue
            key = (pr, pc)
            sym = resampled.symbol[idx]
            if (
                resampled.cable_layer[idx] is not None
                or resampled.point_kind[idx] in _shaping_kinds
                or sym in _shaping_syms
                or sym.startswith(("inc_r", "inc_l", "pinc_r", "pinc_l", "inc3"))
            ):
                cable_or_bobble_cells.add(key)
            if sym in ("kt", "pt"):
                twisted_cells.add(key)
            if key not in padded_sign:
                padded_sign[key] = -1 if sym in ("p", "pt", "dummy:p") else 1
            if not resampled.is_pinned[idx]:
                cell_x_sum[key] = cell_x_sum.get(key, 0.0) + float(resampled.points[idx, 0])
                cell_y_sum[key] = cell_y_sum.get(key, 0.0) + float(resampled.points[idx, 1])
                cell_x_cnt[key] = cell_x_cnt.get(key, 0) + 1

    cell_to_id: dict[tuple[int, int], int] = {}
    plain_pt_list: list[int] = []
    plain_cell_list: list[int] = []
    # Keyed by (padded_row, padded_col, band) where band encodes (lower/upper Y) x (front/back Z).
    # Including unpinned inner dummy stitches ensures seamless edge transitions without boundary
    # layers or right/left edge compression discontinuities!
    roll_to_id: dict[tuple[int, int, int], int] = {}
    roll_l_pts: list[int] = []
    roll_l_cids: list[int] = []
    roll_r_pts: list[int] = []
    roll_r_cids: list[int] = []

    if not is_circular:
        for idx in range(resampled.num_points):
            if resampled.is_pinned[idx]:
                continue
            pr, pc = int(resampled.padded_row[idx]), int(resampled.padded_col[idx])
            if pc < 0:
                continue
            key = (pr, pc)
            if key in cable_or_bobble_cells:
                continue
            cid = cell_to_id.get(key)
            if cid is None:
                cid = len(cell_to_id)
                cell_to_id[key] = cid
            plain_pt_list.append(idx)
            plain_cell_list.append(cid)

            s_me = padded_sign.get(key, 1)
            left_k = (pr, pc - 1)
            right_k = (pr, pc + 1)
            if (
                key not in twisted_cells
                and left_k not in cable_or_bobble_cells
                and right_k not in cable_or_bobble_cells
                and padded_sign.get(left_k) == s_me
                and padded_sign.get(right_k) == s_me
            ):
                cnt = max(1, cell_x_cnt[key])
                xc = cell_x_sum[key] / cnt
                yc = cell_y_sum[key] / cnt
                x_val = float(resampled.points[idx, 0])
                if abs(x_val - xc) <= 0.02 * resampled.pitch_x:
                    continue
                y_val = float(resampled.points[idx, 1])
                z_init_val = float(resampled.points[idx, 2])
                band = (0 if y_val < yc else 1) + (0 if z_init_val >= 0.0 else 2)
                rkey = (pr, pc, band)
                rcid = roll_to_id.get(rkey)
                if rcid is None:
                    rcid = len(roll_to_id)
                    roll_to_id[rkey] = rcid
                if x_val < xc:
                    roll_l_pts.append(idx)
                    roll_l_cids.append(rcid)
                else:
                    roll_r_pts.append(idx)
                    roll_r_cids.append(rcid)

    same_a_list: list[int] = []
    same_b_list: list[int] = []
    for (pr, pc), cid in cell_to_id.items():
        s_me = padded_sign.get((pr, pc))
        right_key = (pr, pc + 1)
        if right_key in cell_to_id and padded_sign.get(right_key) == s_me:
            same_a_list.append(cid)
            same_b_list.append(cell_to_id[right_key])
        up_key = (pr + 1, pc)
        if up_key in cell_to_id and padded_sign.get(up_key) == s_me:
            same_a_list.append(cid)
            same_b_list.append(cell_to_id[up_key])

    plain_pt_idx = torch.tensor(plain_pt_list, dtype=torch.long, device=device)
    plain_cell_idx = torch.tensor(plain_cell_list, dtype=torch.long, device=device)
    if cell_to_id:
        plain_cell_counts = (
            torch.bincount(plain_cell_idx, minlength=len(cell_to_id)).float().clamp(min=1.0)
        )
    else:
        plain_cell_counts = torch.empty(0, dtype=torch.float32, device=device)
    same_pair_a = torch.tensor(same_a_list, dtype=torch.long, device=device)
    same_pair_b = torch.tensor(same_b_list, dtype=torch.long, device=device)

    roll_left_pt = torch.tensor(roll_l_pts, dtype=torch.long, device=device)
    roll_left_cid = torch.tensor(roll_l_cids, dtype=torch.long, device=device)
    roll_right_pt = torch.tensor(roll_r_pts, dtype=torch.long, device=device)
    roll_right_cid = torch.tensor(roll_r_cids, dtype=torch.long, device=device)
    if roll_to_id:
        roll_left_counts = (
            torch.bincount(roll_left_cid, minlength=len(roll_to_id)).float().clamp(min=1.0)
        )
        roll_right_counts = (
            torch.bincount(roll_right_cid, minlength=len(roll_to_id)).float().clamp(min=1.0)
        )
    else:
        roll_left_counts = torch.empty(0, dtype=torch.float32, device=device)
        roll_right_counts = torch.empty(0, dtype=torch.float32, device=device)

    max_disp = cfg.max_disp_radius_scale * r0
    max_col_r = float(np.max(resampled.collision_radii_mm))
    # Search margin covers max target diameter + worst-case relative drift over rebuild interval.
    neighbor_margin = (
        2.0 * cfg.beta_end * cfg.contact_compression * max_col_r
        + 2.2 * cfg.neighbor_update_interval * max_disp
    )

    lr_base = cfg.lr_radius_scale * r0
    optimizer = torch.optim.Adam([pos], lr=lr_base, betas=(0.8, 0.95))

    warmup_steps = max(1, int(round(cfg.iterations * cfg.warmup_fraction)))
    pair_i = torch.empty(0, dtype=torch.long, device=device)
    pair_j = torch.empty(0, dtype=torch.long, device=device)

    initial_energy = 0.0
    final_energy = 0.0

    for step in range(cfg.iterations):
        # Radius annealing: linearly grow effective collision radius during warmup.
        if step < warmup_steps:
            frac = step / max(1, warmup_steps - 1)
            beta = cfg.beta_start + frac * (cfg.beta_end - cfg.beta_start)
            lr_cur = lr_base
        else:
            beta = cfg.beta_end
            decay_frac = (step - warmup_steps) / max(1, cfg.iterations - warmup_steps)
            cos_factor = 0.5 * (1.0 + math.cos(math.pi * decay_frac))
            lr_cur = lr_base * (cfg.min_lr_fraction + (1.0 - cfg.min_lr_fraction) * cos_factor)

        for group in optimizer.param_groups:
            group["lr"] = lr_cur

        if step % cfg.neighbor_update_interval == 0:
            pair_i, pair_j = _build_neighbor_pairs(
                pos.detach(),
                seg_arc_mid,
                margin=neighbor_margin,
                exclusion_arc_len=exclusion_arc_len,
            )

        optimizer.zero_grad(set_to_none=True)
        energy, e_stretch, e_bend, e_contact, e_bound = _compute_energy_terms(
            pos,
            pos_init,
            rest_lens,
            seg_col_radii_xy,
            z_contact_scale,
            pair_i,
            pair_j,
            tb_pin_mask=tb_pin_mask,
            lr_pin_mask=lr_pin_mask,
            inner_dummy_mask=inner_dummy_mask,
            plain_pt_idx=plain_pt_idx,
            plain_cell_idx=plain_cell_idx,
            plain_cell_counts=plain_cell_counts,
            same_pair_a=same_pair_a,
            same_pair_b=same_pair_b,
            roll_left_pt=roll_left_pt,
            roll_left_cid=roll_left_cid,
            roll_left_counts=roll_left_counts,
            roll_right_pt=roll_right_pt,
            roll_right_cid=roll_right_cid,
            roll_right_counts=roll_right_counts,
            is_circular=is_circular,
            circ_pin_idx=circ_pin_idx,
            circ_pin_tangent=circ_pin_tangent,
            circ_pin_r0=circ_pin_r0,
            crown_gather_mask=crown_gather_mask,
            crown_cinch_target_r=crown_cinch_target_r,
            eyelet_crown_idx=eyelet_crown_idx,
            eyelet_gather_idx=eyelet_gather_idx,
            eyelet_target_dist=eyelet_target_dist,
            gather_ring_first_idx=gather_ring_first_idx,
            gather_ring_last_idx=gather_ring_last_idx,
            gather_ring_close_len=gather_ring_close_len,
            bor_first_pt=bor_first_pt,
            bor_first_rid=bor_first_rid,
            bor_first_counts=bor_first_counts,
            bor_last_pt=bor_last_pt,
            bor_last_rid=bor_last_rid,
            bor_last_counts=bor_last_counts,
            edge_interlock_a=edge_interlock_a,
            edge_interlock_b=edge_interlock_b,
            edge_interlock_dist=edge_interlock_dist,
            finished_edge_idx=finished_edge_idx,
            finished_edge_y_weights=finished_edge_y_weights,
            finished_edge_z_weights=finished_edge_z_weights,
            bind_off_level_y_idx=bind_off_level_y_idx,
            free_selvedge_idx=free_selvedge_idx,
            edge_col_a_pt=edge_col_a_pt,
            edge_col_a_gid=edge_col_a_gid,
            edge_col_a_cnt=edge_col_a_cnt,
            edge_col_b_pt=edge_col_b_pt,
            edge_col_b_gid=edge_col_b_gid,
            edge_col_b_cnt=edge_col_b_cnt,
            edge_col_weight=edge_col_weight,
            circ_cast_on_idx=circ_cast_on_idx,
            circ_cast_on_tangent=circ_cast_on_tangent,
            circ_cast_on_r0=circ_cast_on_r0,
            edge_ring_closures=edge_ring_closures,
            beta=beta,
            r0=r0,
            cfg=cfg,
        )
        energy_val = float(energy.detach().item())
        if step == 0:
            initial_energy = energy_val
        final_energy = energy_val

        is_log_step = on_progress is not None and (
            step == 0 or (step + 1) % cfg.log_interval == 0 or step == cfg.iterations - 1
        )
        if is_log_step:
            elapsed_now = time.perf_counter() - t0
            prog = 0.12 + 0.50 * ((step + 1) / cfg.iterations)
            emit_log(
                on_progress,
                "solver",
                f"iter {step + 1:4d}/{cfg.iterations} | beta={beta:.2f} | "
                f"pairs={pair_i.numel():6d} | E={energy_val:8.1f} "
                f"(stretch={float(e_stretch.detach().item()):7.1f}, "
                f"bend={float(e_bend.detach().item()):6.1f}, "
                f"contact={float(e_contact.detach().item()):7.1f}, "
                f"pin={float(e_bound.detach().item()):6.1f}) | {elapsed_now:.2f}s",
                level="DEBUG",
                progress=prog,
                data={
                    "step": step + 1,
                    "beta": round(beta, 3),
                    "pairs": int(pair_i.numel()),
                    "energy": round(energy_val, 2),
                },
            )

        energy.backward()

        # Perform Adam step with strict per-vertex displacement cap to guarantee zero tunneling.
        with torch.no_grad():
            prev_pos = pos.clone()
        optimizer.step()
        with torch.no_grad():
            delta = pos - prev_pos
            disp_norm = torch.linalg.norm(delta, dim=-1, keepdim=True)
            scale = torch.clamp(max_disp / (disp_norm + 1e-8), max=1.0)
            pos.copy_(prev_pos + delta * scale)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    relaxed_pts = pos.detach().cpu().numpy().astype(np.float64)
    final_min_dist = _min_dist_excluding_arc(relaxed_pts, resampled.arc_lengths, exclusion_arc_len)
    w_final, zt_final, zs_final = _core_span_stats(
        relaxed_pts,
        resampled.is_dummy,
        resampled.patch_col,
        resampled.orig_cols,
        resampled.pitch_x,
        is_circular=is_circular,
    )
    draw_in = (w_init - w_final) / max(w_init, 1e-6)

    metrics = RelaxationMetrics(
        device=str(device),
        iterations=cfg.iterations,
        elapsed_seconds=elapsed,
        num_points=resampled.num_points,
        initial_energy=initial_energy,
        final_energy=final_energy,
        initial_min_dist_mm=initial_min_dist,
        final_min_dist_mm=final_min_dist,
        initial_min_dist_r=initial_min_dist / r0,
        final_min_dist_r=final_min_dist / r0,
        core_width_initial_mm=w_init,
        core_width_relaxed_mm=w_final,
        core_draw_in_ratio=draw_in,
        core_z_thickness_initial_mm=zt_init,
        core_z_thickness_relaxed_mm=zt_final,
        core_z_std_initial_mm=zs_init,
        core_z_std_relaxed_mm=zs_final,
    )

    emit_log(
        on_progress,
        "solver",
        f"Relaxation done in {elapsed:.2f}s: min_dist {initial_min_dist / r0:.2f}r -> "
        f"{final_min_dist / r0:.2f}r ({final_min_dist:.3f}mm), "
        f"core_width {w_init:.1f} -> {w_final:.1f}mm (draw-in {draw_in * 100:+.1f}%), "
        f"Z-thick={zt_final:.2f}mm",
        progress=0.65,
    )

    return RelaxationResult(
        resampled=resampled,
        relaxed_points=relaxed_pts,
        bobble_markers=_update_bobble_markers(resampled, relaxed_pts),
        metrics=metrics,
        solver_config=cfg,
    )


def relax_patch(
    patch: Patch,
    yarn: YarnConfig,
    *,
    topology_config: TopologyConfig | None = None,
    solver_config: SolverConfig | None = None,
    on_progress: ProgressCallback | None = None,
) -> tuple[YarnTopology, RelaxationResult]:
    """End-to-end convenience helper: Patch + YarnConfig -> initial topology + relaxed result."""
    topo_cfg = topology_config or TopologyConfig()
    sol_cfg = solver_config or SolverConfig()

    # Generalize yarn cross-section compressibility & crimp elasticity into continuous solver
    # scales centered at baseline (comp=0.35, elas=0.72 -> 1.0x). Dense-gauge overpacking is
    # handled cleanly by the pitch-relative ellipsoidal core cap inside `relax_centerline()`, so
    # contact compression only reflects intrinsic fiber compressibility here.
    eff_comp = yarn.thickness.effective_compressibility
    eff_elas = yarn.thickness.effective_elasticity
    delta_c = eff_comp - 0.35
    delta_e = eff_elas - 0.72
    if abs(delta_c) > 1e-4 or abs(delta_e) > 1e-4:
        comp_scale = max(0.84, min(1.03, 1.0 - 0.24 * delta_c))
        k_contact_scale = max(0.70, min(1.08, 1.0 - 0.42 * delta_c))
        rest_scale = max(0.86, min(0.95, sol_cfg.rest_length_scale * (1.0 - 0.04 * delta_e)))
        bend_scale = max(0.75, min(1.20, 1.0 + 0.35 * delta_e))
        mat_scale = max(0.80, min(1.20, 1.0 - 0.22 * delta_e))
        sol_cfg = sol_cfg.model_copy(
            update={
                "contact_compression": round(
                    max(0.55, min(1.05, sol_cfg.contact_compression * comp_scale)), 4
                ),
                "core_compression": round(
                    max(0.45, min(0.95, sol_cfg.core_compression * comp_scale)), 4
                ),
                "k_contact": round(sol_cfg.k_contact * k_contact_scale, 3),
                "rest_length_scale": round(rest_scale, 4),
                "k_bend": round(sol_cfg.k_bend * bend_scale, 4),
                "k_block_mat_z": round(sol_cfg.k_block_mat_z * mat_scale, 4),
            }
        )
        emit_log(
            on_progress,
            "solver",
            f"Fiber physics applied (comp={eff_comp:.2f}, elas={eff_elas:.2f}): "
            f"contact_comp={sol_cfg.contact_compression:.3f}, "
            f"core_comp={sol_cfg.core_compression:.3f}, k_contact={sol_cfg.k_contact:.1f}, "
            f"rest={sol_cfg.rest_length_scale:.3f}, k_bend={sol_cfg.k_bend:.3f}",
            level="DEBUG",
        )
    topo = generate_topology(patch, yarn, topo_cfg, on_progress=on_progress)
    emit_log(
        on_progress,
        "resample",
        f"Resampling {topo.num_points} topology vertices to <= "
        f"{sol_cfg.spacing_radius_scale * yarn.thickness.radius_mm:.2f}mm spacing",
        level="DEBUG",
        progress=0.08,
    )
    resampled = resample_topology(
        topo,
        yarn,
        patch=patch,
        spacing_radius_scale=sol_cfg.spacing_radius_scale,
        rest_length_scale=sol_cfg.rest_length_scale,
        cable_extra_slack_per_col=sol_cfg.cable_extra_slack_per_col,
    )
    result = relax_centerline(resampled, sol_cfg, on_progress=on_progress)
    return topo, result
