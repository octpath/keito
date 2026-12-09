"""Geometric health & collision diagnostics for 3D yarn centerlines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from keito.topology.builder import YarnTopology


@dataclass(frozen=True)
class TopologyDiagnostics:
    """Summary geometric diagnostics for an initial or relaxed 3D yarn centerline."""

    num_points: int
    num_segments: int
    has_non_finite: bool
    min_segment_length_mm: float
    max_segment_length_mm: float
    total_length_mm: float
    min_non_adjacent_distance_mm: float
    closest_segment_pair: tuple[int, int] | None


def _segment_segment_distances(
    p0: np.ndarray,
    p1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
) -> np.ndarray:
    """Exact vectorized 3D Euclidean distance between segment pairs (p0->p1) and (q0->q1).

    Based on Ericson's Real-Time Collision Detection closest-point-between-segments algorithm.
    All inputs have shape (M, 3). Returns distances of shape (M,).
    """
    u = p1 - p0  # (M, 3)
    v = q1 - q0  # (M, 3)
    w = p0 - q0  # (M, 3)

    a = np.einsum("ij,ij->i", u, u)
    b = np.einsum("ij,ij->i", u, v)
    c = np.einsum("ij,ij->i", v, v)
    d = np.einsum("ij,ij->i", u, w)
    e = np.einsum("ij,ij->i", v, w)

    eps = 1e-12
    denom = a * c - b * b

    s_n = np.empty_like(denom)
    s_d = denom.copy()
    t_n = np.empty_like(denom)
    t_d = denom.copy()

    parallel = denom < eps
    s_n = np.where(parallel, 0.0, b * e - c * d)
    s_d = np.where(parallel, 1.0, denom)
    t_n = np.where(parallel, e, a * e - b * d)
    t_d = np.where(parallel, c, denom)

    # Clamp s_n to [0, s_d]
    s_lt_0 = s_n < 0.0
    s_n = np.where(s_lt_0, 0.0, s_n)
    t_n = np.where(s_lt_0, e, t_n)
    t_d = np.where(s_lt_0, c, t_d)

    s_gt_sd = s_n > s_d
    s_n = np.where(s_gt_sd, s_d, s_n)
    t_n = np.where(s_gt_sd, e + b, t_n)
    t_d = np.where(s_gt_sd, c, t_d)

    # Clamp t_n to [0, t_d] and recompute s accordingly
    t_lt_0 = t_n < 0.0
    t_n = np.where(t_lt_0, 0.0, t_n)
    neg_d = -d
    s_n = np.where(t_lt_0 & (neg_d < 0.0), 0.0, s_n)
    s_n = np.where(t_lt_0 & (neg_d > a), s_d, s_n)
    s_n = np.where(t_lt_0 & (neg_d >= 0.0) & (neg_d <= a), neg_d, s_n)
    s_d = np.where(t_lt_0 & (neg_d >= 0.0) & (neg_d <= a), a, s_d)

    t_gt_td = t_n > t_d
    t_n = np.where(t_gt_td, t_d, t_n)
    b_minus_d = b - d
    s_n = np.where(t_gt_td & (b_minus_d < 0.0), 0.0, s_n)
    s_n = np.where(t_gt_td & (b_minus_d > a), s_d, s_n)
    s_n = np.where(t_gt_td & (b_minus_d >= 0.0) & (b_minus_d <= a), b_minus_d, s_n)
    s_d = np.where(t_gt_td & (b_minus_d >= 0.0) & (b_minus_d <= a), a, s_d)

    sc = np.where(
        np.abs(s_n) < eps, 0.0, np.divide(s_n, s_d, out=np.zeros_like(s_n), where=s_d > eps)
    )
    tc = np.where(
        np.abs(t_n) < eps, 0.0, np.divide(t_n, t_d, out=np.zeros_like(t_n), where=t_d > eps)
    )

    diff = w + sc[:, None] * u - tc[:, None] * v
    return np.linalg.norm(diff, axis=1)


def min_non_adjacent_segment_distance(
    points: np.ndarray,
    *,
    min_index_gap: int = 2,
) -> tuple[float, tuple[int, int] | None]:
    """Compute exact minimum 3D distance among all non-adjacent polyline segments.

    Uses AABB pruning with a shrinking upper bound so large patches (thousands of
    segments) evaluate cleanly in tens of milliseconds without approximation.
    """
    n_pts = int(points.shape[0])
    n_seg = n_pts - 1
    if n_seg <= min_index_gap:
        return (float("inf"), None)

    p0 = points[:-1]
    p1 = points[1:]
    seg_min = np.minimum(p0, p1)
    seg_max = np.maximum(p0, p1)

    best_dist = float("inf")
    best_pair: tuple[int, int] | None = None

    for i in range(n_seg - min_index_gap):
        j_start = i + min_index_gap
        # AABB lower-bound distance between segment i and all segments j >= j_start.
        dx = np.maximum(
            0.0,
            np.maximum(seg_min[i, 0] - seg_max[j_start:, 0], seg_min[j_start:, 0] - seg_max[i, 0]),
        )
        dy = np.maximum(
            0.0,
            np.maximum(seg_min[i, 1] - seg_max[j_start:, 1], seg_min[j_start:, 1] - seg_max[i, 1]),
        )
        dz = np.maximum(
            0.0,
            np.maximum(seg_min[i, 2] - seg_max[j_start:, 2], seg_min[j_start:, 2] - seg_max[i, 2]),
        )
        aabb_dist_sq = dx * dx + dy * dy + dz * dz

        if np.isfinite(best_dist):
            cand_rel = np.flatnonzero(aabb_dist_sq < best_dist * best_dist)
        else:
            cand_rel = np.arange(n_seg - j_start)

        if cand_rel.size == 0:
            continue

        cand_j = cand_rel + j_start
        p0_i = np.broadcast_to(p0[i], (cand_j.size, 3))
        p1_i = np.broadcast_to(p1[i], (cand_j.size, 3))
        dists = _segment_segment_distances(p0_i, p1_i, p0[cand_j], p1[cand_j])

        local_idx = int(np.argmin(dists))
        local_min = float(dists[local_idx])
        if local_min < best_dist:
            best_dist = local_min
            best_pair = (i, int(cand_j[local_idx]))

    return best_dist, best_pair


def inspect_topology(topology: YarnTopology) -> TopologyDiagnostics:
    """Compute geometric health metrics for a generated `YarnTopology`."""
    pts = topology.points
    has_non_finite = bool(not np.all(np.isfinite(pts)))
    if pts.shape[0] < 2:
        return TopologyDiagnostics(
            num_points=int(pts.shape[0]),
            num_segments=0,
            has_non_finite=has_non_finite,
            min_segment_length_mm=0.0,
            max_segment_length_mm=0.0,
            total_length_mm=0.0,
            min_non_adjacent_distance_mm=float("inf"),
            closest_segment_pair=None,
        )

    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    min_dist, closest_pair = min_non_adjacent_segment_distance(pts)
    return TopologyDiagnostics(
        num_points=int(pts.shape[0]),
        num_segments=int(seg_lens.shape[0]),
        has_non_finite=has_non_finite,
        min_segment_length_mm=float(np.min(seg_lens)),
        max_segment_length_mm=float(np.max(seg_lens)),
        total_length_mm=float(np.sum(seg_lens)),
        min_non_adjacent_distance_mm=min_dist,
        closest_segment_pair=closest_pair,
    )
