"""UI-independent swatch simulation & rendering service with persistent physics cache reuse."""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from keito.logging_utils import ProgressCallback, emit_log
from keito.models.patch import BottomEdgeMode, KnittingMode, Patch, TopEdgeMode
from keito.models.yarn import GradientColorConfig, GradientStop, YarnConfig
from keito.render import RenderConfig, RenderOutput, render_relaxed_cache
from keito.services.patch_service import (
    MAX_CHART_COLS,
    MAX_CHART_ROWS,
    PatchLibraryService,
    parse_grid_or_csv,
    patch_content_hash,
)
from keito.solver import (
    SIMULATION_CACHE_VERSION,
    RelaxationMetrics,
    RelaxedPatchCache,
    SolverConfig,
    build_relaxed_cache,
    relax_patch,
)
from keito.topology import TopologyConfig


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


class PatchInfo(BaseModel):
    """Metadata summary for an available benchmark or user knitting patch."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    source: Literal["preset", "user"] = "preset"
    path: str
    num_rows: int
    num_cols: int
    delimiter: str | None
    has_cables: bool
    has_shaping: bool = False
    knitting_mode: KnittingMode = "flat"
    bottom_edge: BottomEdgeMode = "open"
    top_edge: TopEdgeMode = "open"
    crown_gather: bool = False
    content_hash: str | None = None


class GradientPreviewPlan(BaseModel):
    """Auto-sized stockinette swatch & pitch-scale plan for previewing 1 full gradient cycle."""

    model_config = ConfigDict(frozen=True)

    actual_cycle_length_m: float
    target_yarn_length_m: float
    scale_denominator: int
    scaled_cycle_length_m: float
    scaled_target_length_m: float
    stitch_length_mm: float
    estimated_stitches_needed: int
    cols: int
    rows: int
    clipped_to_max: bool = False
    summary_label: str


_AUTO_GRADIENT_MAX_STITCHES = 1200
_AUTO_GRADIENT_MAX_COLS = 44
_AUTO_GRADIENT_MAX_ROWS = 32
_AUTO_GRADIENT_MIN_COLS = 12
_AUTO_GRADIENT_MIN_ROWS = 10
_CLEAN_SCALE_DIVISORS = (1, 2, 5, 10, 20, 50, 100, 200, 500)


def plan_gradient_cycle_swatch(
    yarn: YarnConfig,
    *,
    scale_mode: str | int = "auto",
) -> tuple[GradientPreviewPlan, YarnConfig, Patch]:
    """Compute a comfort-sized stockinette swatch and temporary scaled preview yarn.

    Never mutates the input `yarn`; returns `(plan, preview_yarn, stockinette_patch)`.
    `preview_yarn.physics_cache_key()` is strictly identical to `yarn.physics_cache_key()`.
    """
    if not isinstance(yarn.color, GradientColorConfig):
        raise ValueError("1-cycle gradient preview requires a yarn with color.pattern='gradient'.")

    color_cfg = yarn.color
    ng = yarn.normalized_gauge
    stitch_len_mm = max(float(ng.loop_length_mm), 1.0)
    actual_cycle_m = color_cfg.effective_cycle_length_m
    cycle_mult = 1.00 if color_cfg.repeat_mode == "clamp" else 1.08
    target_m = actual_cycle_m * cycle_mult

    mode_str = str(scale_mode).strip().lower()
    if mode_str == "auto":
        scale_denom = _CLEAN_SCALE_DIVISORS[-1]
        found = False
        for d in _CLEAN_SCALE_DIVISORS:
            sts_needed = math.ceil(((target_m * 1000.0) / d) / stitch_len_mm)
            if sts_needed <= _AUTO_GRADIENT_MAX_STITCHES:
                scale_denom = d
                found = True
                break
        if not found:
            scale_denom = max(
                1,
                math.ceil((target_m * 1000.0) / (_AUTO_GRADIENT_MAX_STITCHES * stitch_len_mm)),
            )
    else:
        try:
            scale_denom = int(mode_str)
        except ValueError as exc:
            raise ValueError(
                f"Invalid scale_mode '{scale_mode}': expected 'auto' or positive integer."
            ) from exc
        if scale_denom < 1 or scale_denom > 1000:
            raise ValueError(f"scale_mode denominator must be in [1, 1000], got {scale_denom}.")

    scaled_cycle_m = actual_cycle_m / scale_denom
    scaled_target_m = target_m / scale_denom
    est_stitches = max(
        _AUTO_GRADIENT_MIN_COLS * _AUTO_GRADIENT_MIN_ROWS,
        math.ceil((scaled_target_m * 1000.0) / stitch_len_mm),
    )

    clipped = False
    if mode_str == "auto":
        raw_cols = int(round(math.sqrt(est_stitches * 1.25)))
        cols = max(_AUTO_GRADIENT_MIN_COLS, min(_AUTO_GRADIENT_MAX_COLS, raw_cols))
        rows = max(_AUTO_GRADIENT_MIN_ROWS, math.ceil(est_stitches / cols))
        if rows > _AUTO_GRADIENT_MAX_ROWS:
            rows = _AUTO_GRADIENT_MAX_ROWS
            cols = max(
                _AUTO_GRADIENT_MIN_COLS,
                min(_AUTO_GRADIENT_MAX_COLS, math.ceil(est_stitches / rows)),
            )
    else:
        raw_cols = int(round(math.sqrt(est_stitches * 1.25)))
        cols = max(_AUTO_GRADIENT_MIN_COLS, min(MAX_CHART_COLS, raw_cols))
        rows = max(_AUTO_GRADIENT_MIN_ROWS, math.ceil(est_stitches / cols))
        if rows > MAX_CHART_ROWS:
            cols = MAX_CHART_COLS
            rows = MAX_CHART_ROWS
            clipped = True

    if scale_denom == 1:
        preview_yarn = yarn
    else:
        scaled_stops = tuple(
            GradientStop(
                color=s.color,
                length_m=max(0.01, round(s.length_m / scale_denom, 4)),
            )
            for s in color_cfg.stops
        )
        preview_color = color_cfg.model_copy(update={"stops": scaled_stops})
        preview_yarn = yarn.model_copy(update={"color": preview_color})

    if clipped:
        summary = (
            f"段染めプレビュー: 実寸 {actual_cycle_m:.1f}m（1/{scale_denom}）は"
            f"上限サイズ {cols}目×{rows}段 までの区間を表示中"
            f"（全色を見るには自動または 1/10〜1/50 縮小を選択）"
        )
    elif scale_denom == 1:
        summary = f"段染めプレビュー: 実寸 {actual_cycle_m:.1f}m（1/1 表示 / {cols}目×{rows}段）"
    else:
        summary = (
            f"段染めプレビュー: 実寸 {actual_cycle_m:.1f}m → 1/{scale_denom} 縮小表示中"
            f"（{scaled_cycle_m:.2f}m相当 / {cols}目×{rows}段）"
        )

    plan = GradientPreviewPlan(
        actual_cycle_length_m=round(actual_cycle_m, 3),
        target_yarn_length_m=round(target_m, 3),
        scale_denominator=scale_denom,
        scaled_cycle_length_m=round(scaled_cycle_m, 3),
        scaled_target_length_m=round(scaled_target_m, 3),
        stitch_length_mm=round(stitch_len_mm, 3),
        estimated_stitches_needed=est_stitches,
        cols=cols,
        rows=rows,
        clipped_to_max=clipped,
        summary_label=summary,
    )
    grid = [["k"] * cols for _ in range(rows)]
    patch, _, _, _ = parse_grid_or_csv(grid=grid, name=f"gradient_stockinette_{cols}x{rows}")
    return plan, preview_yarn, patch


class SwatchPreviewResult(BaseModel):
    """Rendered 3D swatch preview output with cache & physics telemetry."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    patch_id: str
    patch_content_hash: str
    knitting_mode: KnittingMode = "flat"
    yarn_name: str
    yarn_physics_cache_key: str
    reused_physics_cache: bool
    relax_seconds: float
    render_seconds: float
    total_seconds: float
    estimated_yarn_length_m: float = 0.0
    gradient_plan: GradientPreviewPlan | None = None
    front_webp: str | None = None
    angled_webp: str | None = None
    back_webp: str | None = None
    top_webp: str | None = None
    glb: str | None = None
    front_rel: str | None = None
    angled_rel: str | None = None
    back_rel: str | None = None
    top_rel: str | None = None
    glb_rel: str | None = None
    metrics: RelaxationMetrics
    render_output: RenderOutput


class SwatchPreviewService:
    """Orchestrates cached 3D relaxation + Headless Blender rendering for studio previews.

    Physics caches are content-addressed by `(patch_content_hash, yarn_physics_cache_key)` so
    unsaved in-memory chart edits and saved charts sharing identical stitch topology reuse the
    same relaxed 3D centerline automatically.
    """

    def __init__(
        self,
        *,
        patch_service: PatchLibraryService | None = None,
        patches_dir: str | Path | None = None,
        user_patches_dir: str | Path | None = None,
        work_dir: str | Path | None = None,
        blender_executable: str = "/usr/local/bin/blender",
    ) -> None:
        root = _default_repo_root()
        if patch_service is not None:
            self.patch_service = patch_service
        else:
            # When tests pass a custom `patches_dir`, isolate `user_dir` inside `work_dir`.
            inferred_user_dir: str | Path | None = user_patches_dir
            if inferred_user_dir is None and patches_dir is not None and work_dir is not None:
                inferred_user_dir = Path(work_dir) / "user_patches"
            self.patch_service = PatchLibraryService(
                presets_dir=patches_dir,
                user_dir=inferred_user_dir,
            )
        self.patches_dir = self.patch_service.presets_dir
        self.work_dir = Path(work_dir) if work_dir is not None else root / "outputs" / "studio"
        self.cache_dir = self.work_dir / "cache"
        self.previews_dir = self.work_dir / "previews"
        self.blender_executable = blender_executable
        self._mem_cache: dict[tuple[str, str], RelaxedPatchCache] = {}

    def list_patches(self) -> list[PatchInfo]:
        """Discover and inspect available user and built-in patch charts."""
        return [
            PatchInfo(
                id=rec.id,
                name=rec.name,
                source=rec.source,
                path=rec.path,
                num_rows=rec.num_rows,
                num_cols=rec.num_cols,
                delimiter=rec.delimiter,
                has_cables=rec.has_cables,
                has_shaping=rec.has_shaping,
                knitting_mode=rec.knitting_mode,
                bottom_edge=rec.bottom_edge,
                top_edge=rec.top_edge,
                crown_gather=rec.crown_gather,
                content_hash=rec.content_hash,
            )
            for rec in self.patch_service.list_patches()
        ]

    def load_patch(self, patch_id: str) -> Patch:
        return self.patch_service.load_patch(patch_id)

    def _disk_cache_path(self, patch_hash: str, phys_key: str) -> Path:
        return (
            self.cache_dir
            / f"v{SIMULATION_CACHE_VERSION}_p_{patch_hash[:12]}__{phys_key[:16]}.json"
        )

    def cached_physics_keys_for_hash(self, patch_hash: str) -> set[str]:
        """Return all `yarn_physics_cache_key` values cached for a patch `content_hash`."""
        keys: set[str] = {k for (ph, k) in self._mem_cache if ph == patch_hash}
        if self.cache_dir.is_dir():
            prefix = f"v{SIMULATION_CACHE_VERSION}_p_{patch_hash[:12]}__"
            for path in self.cache_dir.glob(f"{prefix}*.json"):
                try:
                    cached = RelaxedPatchCache.from_json_file(path)
                    if cached.cache_version == SIMULATION_CACHE_VERSION:
                        keys.add(cached.yarn_physics_cache_key)
                except Exception:
                    continue
        return keys

    def cached_physics_keys(self, patch_id: str) -> set[str]:
        """Return all `yarn_physics_cache_key` values currently cached for `patch_id`."""
        try:
            rec = self.patch_service.get_patch(patch_id)
        except KeyError:
            return set()
        return self.cached_physics_keys_for_hash(rec.content_hash)

    def has_physics_cache_for_patch(self, patch: Patch, yarn: YarnConfig) -> bool:
        p_hash = patch_content_hash(patch)
        phys_key = yarn.physics_cache_key()
        if (p_hash, phys_key) in self._mem_cache:
            return True
        return self._disk_cache_path(p_hash, phys_key).is_file()

    def has_physics_cache(self, patch_id: str, yarn: YarnConfig) -> bool:
        try:
            patch = self.load_patch(patch_id)
        except KeyError:
            return False
        return self.has_physics_cache_for_patch(patch, yarn)

    def _get_or_relax_cache(
        self,
        patch_label: str,
        patch: Patch,
        patch_hash: str,
        yarn: YarnConfig,
        *,
        topology_config: TopologyConfig,
        solver_config: SolverConfig,
        on_progress: ProgressCallback | None = None,
    ) -> tuple[RelaxedPatchCache, bool, float]:
        phys_key = yarn.physics_cache_key()
        mem_key = (patch_hash, phys_key)

        if mem_key in self._mem_cache:
            emit_log(
                on_progress,
                "cache",
                f"MEMORY CACHE HIT for patch='{patch_label}' "
                f"(patch={patch_hash[:8]}, yarn={phys_key[:10]}) "
                "-> skipping relaxation, running reskin_with_yarn()",
                progress=0.66,
            )
            return self._mem_cache[mem_key].reskin_with_yarn(yarn), True, 0.0

        disk_path = self._disk_cache_path(patch_hash, phys_key)
        if disk_path.is_file():
            try:
                base_cache = RelaxedPatchCache.from_json_file(disk_path)
            except Exception:
                base_cache = None
            if base_cache is not None and base_cache.cache_version == SIMULATION_CACHE_VERSION:
                emit_log(
                    on_progress,
                    "cache",
                    f"DISK CACHE HIT at {disk_path.name} -> loading & running reskin_with_yarn()",
                    progress=0.66,
                )
                self._mem_cache[mem_key] = base_cache
                return base_cache.reskin_with_yarn(yarn), True, 0.0

        emit_log(
            on_progress,
            "cache",
            f"CACHE MISS for patch='{patch_label}' "
            f"(patch={patch_hash[:8]}, yarn={phys_key[:10]}) "
            "-> running PyTorch physical relaxation",
            progress=0.02,
        )
        _, relax_result = relax_patch(
            patch,
            yarn,
            topology_config=topology_config,
            solver_config=solver_config,
            on_progress=on_progress,
        )
        cache = build_relaxed_cache(patch, yarn, relax_result, topology_config=topology_config)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache.to_json_file(disk_path)
        self._mem_cache[mem_key] = cache
        return cache, False, round(relax_result.metrics.elapsed_seconds, 3)

    def render_patch_swatch(
        self,
        patch: Patch,
        yarn: YarnConfig,
        *,
        patch_label: str | None = None,
        samples: int = 48,
        width: int = 768,
        iterations: int = 450,
        render_angled: bool = True,
        render_back: bool = True,
        render_top: bool = True,
        export_glb: bool = True,
        reuse_existing_renders: bool = False,
        device: Literal["auto", "cuda", "cpu"] = "auto",
        gradient_plan: GradientPreviewPlan | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> SwatchPreviewResult:
        """Generate multi-view 3D swatch `.webp` and `.glb` assets for an in-memory/loaded Patch."""
        t0 = time.perf_counter()
        label = (patch_label or patch.name or "draft").strip() or "draft"
        p_hash = patch_content_hash(patch)
        topo_cfg = TopologyConfig()
        sol_cfg = SolverConfig(device=device, iterations=iterations)

        cache, reused, relax_sec = self._get_or_relax_cache(
            label,
            patch,
            p_hash,
            yarn,
            topology_config=topo_cfg,
            solver_config=sol_cfg,
            on_progress=on_progress,
        )

        safe_prefix = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in label)[:28]
        safe_prefix = safe_prefix.strip("_-") or "draft"
        is_circular = patch.knitting_mode == "circular"
        want_top = bool(render_top and is_circular)
        sig = hashlib.sha256(
            f"v{SIMULATION_CACHE_VERSION}|{p_hash}|{yarn.model_dump_json()}|{samples}|{width}|"
            f"{int(render_angled)}|{int(render_back)}|{int(want_top)}|{int(export_glb)}".encode()
        ).hexdigest()[:12]
        run_id = f"{safe_prefix}__{sig}"
        out_dir = self.previews_dir / run_id
        out_dir.mkdir(parents=True, exist_ok=True)

        # Fast-path reuse when identical multi-view assets already exist on disk (e.g. Recipe PDF).
        cand_front = out_dir / f"{run_id}_front.webp"
        cand_angled = (out_dir / f"{run_id}_angled.webp") if render_angled else None
        cand_back = (out_dir / f"{run_id}_back.webp") if render_back else None
        cand_top = (out_dir / f"{run_id}_top.webp") if want_top else None
        cand_glb = (out_dir / f"{run_id}.glb") if export_glb else None
        needed_existing = [
            p for p in (cand_front, cand_angled, cand_back, cand_top, cand_glb) if p is not None
        ]
        if reuse_existing_renders and needed_existing and all(p.is_file() for p in needed_existing):
            emit_log(
                on_progress,
                "blender",
                f"Reusing existing multi-view renders at {run_id}",
                progress=0.98,
            )
            render_out = RenderOutput(
                front_webp=cand_front,
                angled_webp=cand_angled,
                back_webp=cand_back,
                top_webp=cand_top,
                glb=cand_glb,
                cycles_backend="CACHED",
                total_seconds=0.0,
                front_bytes=cand_front.stat().st_size,
                angled_bytes=cand_angled.stat().st_size if cand_angled else None,
                back_bytes=cand_back.stat().st_size if cand_back else None,
                top_bytes=cand_top.stat().st_size if cand_top else None,
                glb_bytes=cand_glb.stat().st_size if cand_glb else None,
                estimated_yarn_length_m=cache.estimated_yarn_length_m,
            )
        else:
            ren_cfg = RenderConfig(
                blender_executable=self.blender_executable,
                width=width,
                samples=samples,
                render_front=True,
                render_angled=render_angled,
                render_back=render_back,
                render_top=want_top,
                export_glb=export_glb,
            )
            render_out = render_relaxed_cache(
                cache,
                yarn,
                out_dir,
                stem=run_id,
                config=ren_cfg,
                on_progress=on_progress,
            )
        total_sec = round(time.perf_counter() - t0, 3)

        def _rel(p: Path | None) -> str | None:
            if p is None:
                return None
            return str(p.relative_to(self.previews_dir))

        emit_log(
            on_progress,
            "service",
            f"Swatch preview ready in {total_sec:.2f}s (cache_hit={reused}, "
            f"relax={relax_sec:.2f}s, blender={render_out.total_seconds:.2f}s)",
            progress=1.0,
        )

        est_yarn_m = (
            render_out.estimated_yarn_length_m
            if render_out.estimated_yarn_length_m is not None
            else cache.estimated_yarn_length_m
        )
        return SwatchPreviewResult(
            run_id=run_id,
            patch_id=label,
            patch_content_hash=p_hash,
            knitting_mode=patch.knitting_mode,
            yarn_name=yarn.name,
            yarn_physics_cache_key=yarn.physics_cache_key(),
            reused_physics_cache=reused,
            relax_seconds=relax_sec,
            render_seconds=render_out.total_seconds,
            total_seconds=total_sec,
            estimated_yarn_length_m=est_yarn_m,
            gradient_plan=gradient_plan,
            front_webp=str(render_out.front_webp) if render_out.front_webp else None,
            angled_webp=str(render_out.angled_webp) if render_out.angled_webp else None,
            back_webp=str(render_out.back_webp) if render_out.back_webp else None,
            top_webp=str(render_out.top_webp) if render_out.top_webp else None,
            glb=str(render_out.glb) if render_out.glb else None,
            front_rel=_rel(render_out.front_webp),
            angled_rel=_rel(render_out.angled_webp),
            back_rel=_rel(render_out.back_webp),
            top_rel=_rel(render_out.top_webp),
            glb_rel=_rel(render_out.glb),
            metrics=cache.metrics,
            render_output=render_out,
        )

    def render_swatch(
        self,
        patch_id: str,
        yarn: YarnConfig,
        *,
        samples: int = 48,
        width: int = 768,
        iterations: int = 450,
        render_angled: bool = True,
        render_back: bool = True,
        render_top: bool = True,
        export_glb: bool = True,
        reuse_existing_renders: bool = False,
        device: Literal["auto", "cuda", "cpu"] = "auto",
        gradient_plan: GradientPreviewPlan | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> SwatchPreviewResult:
        """Generate multi-view 3D swatch `.webp` & `.glb` assets for a saved `(patch_id, yarn)`."""
        patch = self.load_patch(patch_id)
        return self.render_patch_swatch(
            patch,
            yarn,
            patch_label=patch_id,
            samples=samples,
            width=width,
            iterations=iterations,
            render_angled=render_angled,
            render_back=render_back,
            render_top=render_top,
            export_glb=export_glb,
            reuse_existing_renders=reuse_existing_renders,
            device=device,
            gradient_plan=gradient_plan,
            on_progress=on_progress,
        )
