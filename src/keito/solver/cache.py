"""Intermediate JSON cache schema for relaxed 3D yarn centerlines (Blender & re-skinning I/O)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, computed_field

from keito.models.patch import BottomEdgeMode, KnittingMode, Patch, TopEdgeMode
from keito.models.yarn import YarnConfig
from keito.solver.relax import RelaxationMetrics, RelaxationResult, SolverConfig
from keito.solver.resample import compute_slub_radii
from keito.topology.builder import BobbleMarker, TopologyConfig

# Bump whenever stitch topology, resampling rest-length rules, or relaxation physics change so
# stale disk caches from earlier engine revisions are never reused for unchanged CSV/YAML inputs.
SIMULATION_CACHE_VERSION = 7


def compute_visible_arc_lengths_mm(
    points_mm: np.ndarray,
    is_dummy: np.ndarray,
) -> np.ndarray:
    """Cumulative 3D arc length (mm) accumulating ONLY visible (`is_dummy == False`) segments.

    Holding arc length constant across hidden outer dummy rows/selvedge turns guarantees
    that gradient color transitions never skip or lose yarn length at flat row turnarounds.
    """
    n = int(points_mm.shape[0])
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    seg_len = np.linalg.norm(points_mm[1:] - points_mm[:-1], axis=1)
    vis_mask = (~is_dummy[:-1]) & (~is_dummy[1:])
    # Degenerate fallback to total length if all points are marked dummy.
    vis_seg = np.where(vis_mask, seg_len, 0.0) if np.any(vis_mask) else seg_len
    out = np.empty(n, dtype=np.float64)
    out[0] = 0.0
    np.cumsum(vis_seg, out=out[1:])
    return out


class BobbleMarkerSchema(BaseModel):
    model_config = ConfigDict(frozen=True)

    patch_row: int
    patch_col: int
    padded_row: int
    padded_col: int
    position_mm: tuple[float, float, float]


class RelaxedPatchCache(BaseModel):
    """Serializable intermediate artifact bridging PyTorch relaxation and Headless Blender."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal[1] = 1
    cache_version: int = 1
    simulation_cache_key: str
    yarn_physics_cache_key: str

    patch_name: str | None = None
    yarn_name: str | None = None
    yarn_id: str | None = None
    knitting_mode: KnittingMode = "flat"
    bottom_edge: BottomEdgeMode = "open"
    top_edge: TopEdgeMode = "open"
    crown_gather: bool = False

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

    # Full YarnConfig dict so Blender scripts can read color/fuzz/luster/twist without keito deps.
    yarn: dict[str, Any]
    metrics: RelaxationMetrics

    # Per-vertex arrays (length N)
    points: list[tuple[float, float, float]]
    initial_points: list[tuple[float, float, float]]
    arc_lengths_mm: list[float]
    radii_mm: list[float]
    is_dummy: list[bool]
    is_pinned: list[bool]
    padded_row: list[int]
    padded_col: list[int]
    patch_row: list[int]
    patch_col: list[int]
    symbol: list[str]
    point_kind: list[str]
    bobble_markers: list[BobbleMarkerSchema]

    @property
    def num_points(self) -> int:
        return len(self.points)

    def points_array(self) -> np.ndarray:
        return np.asarray(self.points, dtype=np.float64)

    def initial_points_array(self) -> np.ndarray:
        return np.asarray(self.initial_points, dtype=np.float64)

    def radii_array(self) -> np.ndarray:
        return np.asarray(self.radii_mm, dtype=np.float64)

    def visible_arc_lengths_mm(self) -> np.ndarray:
        """Return cumulative arc length (mm) over visible (`is_dummy == False`) segments."""
        pts = np.asarray(self.points, dtype=np.float64)
        dummy = np.asarray(self.is_dummy, dtype=bool)
        return compute_visible_arc_lengths_mm(pts, dummy)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def estimated_yarn_length_m(self) -> float:
        """Total visible yarn length consumed by the core patch in meters."""
        vis = self.visible_arc_lengths_mm()
        return round(float(vis[-1]) / 1000.0, 3) if vis.size > 0 else 0.0

    def to_json_file(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out

    @classmethod
    def from_json_file(cls, path: str | Path) -> RelaxedPatchCache:
        raw = Path(path).read_text(encoding="utf-8")
        return cls.model_validate_json(raw)

    def reskin_with_yarn(self, new_yarn: YarnConfig) -> RelaxedPatchCache:
        """Swap visual yarn settings (color/surface/non-physics slub) reusing relaxed geometry."""
        new_key = new_yarn.physics_cache_key()
        if new_key != self.yarn_physics_cache_key:
            raise ValueError(
                "Cannot reuse relaxed geometry: yarn physics_cache_key differs "
                f"(cached={self.yarn_physics_cache_key[:12]}..., new={new_key[:12]}...)."
            )
        arc = np.asarray(self.arc_lengths_mm, dtype=np.float64)
        new_radii = [round(float(r), 5) for r in compute_slub_radii(arc, new_yarn)]
        return self.model_copy(
            update={
                "yarn_name": new_yarn.name,
                "yarn_id": new_yarn.id,
                "yarn": new_yarn.model_dump(mode="json"),
                "radii_mm": new_radii,
            }
        )


def compute_simulation_cache_key(
    patch: Patch,
    yarn: YarnConfig,
    *,
    topology_config: TopologyConfig | None = None,
    solver_config: SolverConfig | None = None,
) -> str:
    """Compute deterministic cache key combining patch topology, yarn physics, and solver params."""
    topo_cfg = topology_config or TopologyConfig()
    sol_cfg = solver_config or SolverConfig()
    # Exclude `device` from cache key so CUDA and CPU share the same logical simulation key.
    sol_dict = sol_cfg.model_dump(mode="json")
    sol_dict.pop("device", None)

    payload = {
        "cache_version": SIMULATION_CACHE_VERSION,
        "patch_rows": patch.model_dump(mode="json")["rows"],
        "knitting_mode": patch.knitting_mode,
        "bottom_edge": patch.bottom_edge,
        "top_edge": patch.top_edge,
        "crown_gather": patch.crown_gather,
        "yarn_physics_key": yarn.physics_cache_key(),
        "topology_config": topo_cfg.model_dump(mode="json"),
        "solver_config": sol_dict,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_relaxed_cache(
    patch: Patch,
    yarn: YarnConfig,
    result: RelaxationResult,
    *,
    topology_config: TopologyConfig | None = None,
) -> RelaxedPatchCache:
    """Package a `RelaxationResult` into a serializable `RelaxedPatchCache`."""
    res = result.resampled
    sim_key = compute_simulation_cache_key(
        patch,
        yarn,
        topology_config=topology_config,
        solver_config=result.solver_config,
    )

    def _round_pts(arr: np.ndarray) -> list[tuple[float, float, float]]:
        return [
            (round(float(row[0]), 5), round(float(row[1]), 5), round(float(row[2]), 5))
            for row in arr
        ]

    def _convert_marker(m: BobbleMarker) -> BobbleMarkerSchema:
        return BobbleMarkerSchema(
            patch_row=m.patch_row,
            patch_col=m.patch_col,
            padded_row=m.padded_row,
            padded_col=m.padded_col,
            position_mm=(
                round(m.position_mm[0], 5),
                round(m.position_mm[1], 5),
                round(m.position_mm[2], 5),
            ),
        )

    return RelaxedPatchCache(
        cache_version=SIMULATION_CACHE_VERSION,
        simulation_cache_key=sim_key,
        yarn_physics_cache_key=yarn.physics_cache_key(),
        patch_name=res.patch_name,
        yarn_name=yarn.name,
        yarn_id=yarn.id,
        knitting_mode=res.knitting_mode,
        bottom_edge=res.bottom_edge,
        top_edge=res.top_edge,
        crown_gather=res.crown_gather,
        orig_rows=res.orig_rows,
        orig_cols=res.orig_cols,
        padded_rows=res.padded_rows,
        padded_cols=res.padded_cols,
        pad_left=res.pad_left,
        pad_right=res.pad_right,
        pad_bottom=res.pad_bottom,
        pad_top=res.pad_top,
        pitch_x=res.pitch_x,
        pitch_y=res.pitch_y,
        depth_z=res.depth_z,
        yarn_radius_mm=res.yarn_radius_mm,
        yarn=yarn.model_dump(mode="json"),
        metrics=result.metrics,
        points=_round_pts(result.relaxed_points),
        initial_points=_round_pts(res.points),
        arc_lengths_mm=[round(float(a), 5) for a in res.arc_lengths],
        radii_mm=[round(float(r), 5) for r in res.radii_mm],
        is_dummy=[bool(v) for v in res.is_dummy],
        is_pinned=[bool(v) for v in res.is_pinned],
        padded_row=[int(v) for v in res.padded_row],
        padded_col=[int(v) for v in res.padded_col],
        patch_row=[int(v) for v in res.patch_row],
        patch_col=[int(v) for v in res.patch_col],
        symbol=list(res.symbol),
        point_kind=list(res.point_kind),
        bobble_markers=[_convert_marker(m) for m in result.bobble_markers],
    )
