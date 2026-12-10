"""Subprocess orchestrator invoking Headless Blender 4.2 from `.venv` via intermediate JSON."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from keito.logging_utils import ProgressCallback, emit_log
from keito.models.patch import Patch
from keito.models.yarn import YarnConfig
from keito.render.catalog import CatalogEntry, write_comparison_catalog
from keito.render.textures import generate_yarn_textures
from keito.solver.cache import RelaxedPatchCache, build_relaxed_cache
from keito.solver.relax import SolverConfig, relax_patch
from keito.topology.builder import TopologyConfig

BLENDER_SCRIPT_PATH = Path(__file__).resolve().parent / "blender_scripts" / "render_patch.py"


class BlenderRenderError(RuntimeError):
    """Raised when the headless Blender subprocess fails."""


class RenderConfig(BaseModel):
    """Configuration for headless Blender Cycles (.webp) and glTF (.glb) rendering."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    blender_executable: str = "/usr/local/bin/blender"
    width: int = Field(default=1024, ge=128, le=4096)
    samples: int = Field(default=64, ge=4, le=1024)
    webp_quality: int = Field(default=90, ge=10, le=100)
    texture_resolution: int = Field(default=512, ge=64, le=2048)
    glb_radial_segments: int = Field(default=8, ge=4, le=24)
    cycles_radial_segments: int = Field(default=12, ge=6, le=32)
    margin_ratio: float = Field(default=0.06, ge=0.0, le=0.4)
    enable_fuzz: bool = True
    export_glb: bool = True
    render_front: bool = True
    render_angled: bool = True
    render_back: bool = True
    render_top: bool = True
    device: Literal["AUTO", "OPTIX", "CUDA", "CPU"] = "AUTO"
    timeout_seconds: int = Field(default=300, ge=10, le=3600)


class RenderOutput(BaseModel):
    """Paths and telemetry returned from a single headless Blender render run."""

    model_config = ConfigDict(frozen=True)

    front_webp: Path | None = None
    angled_webp: Path | None = None
    back_webp: Path | None = None
    top_webp: Path | None = None
    glb: Path | None = None
    cycles_backend: str | None = None
    fuzz_applied: bool | None = None
    fuzz_count: int | None = None
    halo_compositor_used: bool | None = None
    front_seconds: float | None = None
    angled_seconds: float | None = None
    back_seconds: float | None = None
    top_seconds: float | None = None
    glb_seconds: float | None = None
    total_seconds: float
    glb_bytes: int | None = None
    front_bytes: int | None = None
    angled_bytes: int | None = None
    back_bytes: int | None = None
    top_bytes: int | None = None
    glb_verts: int | None = None
    glb_polys: int | None = None
    estimated_yarn_length_m: float | None = None


class BatchYarnResult(BaseModel):
    """Single yarn item outcome inside a `run_batch_comparison` run."""

    model_config = ConfigDict(frozen=True)

    yarn_id: str
    yarn_name: str
    yarn_physics_cache_key: str
    reused_physics_cache: bool
    relax_seconds: float
    cache_json: Path
    render_output: RenderOutput


class BatchComparisonResult(BaseModel):
    """Complete result of multi-yarn batch simulation and catalog generation."""

    model_config = ConfigDict(frozen=True)

    patch_name: str
    output_dir: Path
    catalog_html: Path
    entries: tuple[BatchYarnResult, ...]
    physics_runs: int
    cache_hits: int


def resolve_blender_executable(preferred: str = "/usr/local/bin/blender") -> str:
    """Locate the Blender binary without relying on `.venv`."""
    pref_path = Path(preferred)
    if pref_path.is_file():
        return str(pref_path)
    found = shutil.which("blender")
    if found:
        return found
    raise BlenderRenderError(
        f"Blender executable not found at '{preferred}' or on PATH. "
        "Install Blender 4.2 LTS and pass --blender if in a custom location."
    )


def render_relaxed_cache(
    cache: RelaxedPatchCache,
    yarn: YarnConfig,
    output_dir: str | Path,
    *,
    stem: str | None = None,
    config: RenderConfig | None = None,
    on_progress: ProgressCallback | None = None,
) -> RenderOutput:
    """Render `.glb` and Cycles `.webp` assets from a `RelaxedPatchCache` via Blender subprocess."""
    cfg = config or RenderConfig()
    blender_exe = resolve_blender_executable(cfg.blender_executable)
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    file_stem = stem or f"{cache.patch_name or 'patch'}__{yarn.id or 'yarn'}"
    is_circular = cache.knitting_mode == "circular"
    out_glb = (out_dir / f"{file_stem}.glb") if cfg.export_glb else None
    out_front = (out_dir / f"{file_stem}_front.webp") if cfg.render_front else None
    out_angled = (out_dir / f"{file_stem}_angled.webp") if cfg.render_angled else None
    out_back = (out_dir / f"{file_stem}_back.webp") if cfg.render_back else None
    out_top = (out_dir / f"{file_stem}_top.webp") if (cfg.render_top and is_circular) else None

    if not any((out_glb, out_front, out_angled, out_back, out_top)):
        raise ValueError(
            "At least one output (export_glb, render_front, render_angled, render_back, "
            "or render_top) is needed."
        )

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="keito_blender_") as tmp:
        tmp_dir = Path(tmp)
        cache_path = cache.to_json_file(tmp_dir / "cache.json")
        emit_log(
            on_progress,
            "texture",
            f"Generating seamless {cfg.texture_resolution}x{cfg.texture_resolution} albedo "
            f"({yarn.color.pattern}) & {yarn.surface.twist.plies}-ply "
            f"{yarn.surface.twist.direction}-twist normal map",
            progress=0.70,
        )
        textures = generate_yarn_textures(
            yarn,
            tmp_dir,
            resolution=cfg.texture_resolution,
            prefix=file_stem,
        )
        report_path = tmp_dir / "report.json"
        manifest = {
            "cache_json": str(cache_path),
            "albedo_png": str(textures.albedo_path),
            "normal_png": str(textures.normal_path),
            "output_glb": str(out_glb) if out_glb else None,
            "output_front_webp": str(out_front) if out_front else None,
            "output_angled_webp": str(out_angled) if out_angled else None,
            "output_back_webp": str(out_back) if out_back else None,
            "output_top_webp": str(out_top) if out_top else None,
            "report_json": str(report_path),
            "render_settings": {
                "width": cfg.width,
                "samples": cfg.samples,
                "webp_quality": cfg.webp_quality,
                "glb_radial_segments": cfg.glb_radial_segments,
                "cycles_radial_segments": cfg.cycles_radial_segments,
                "margin_ratio": cfg.margin_ratio,
                "enable_fuzz": cfg.enable_fuzz,
                "device": cfg.device,
            },
        }
        manifest_path = tmp_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        cmd = [
            blender_exe,
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(BLENDER_SCRIPT_PATH),
            "--",
            "--manifest",
            str(manifest_path),
        ]
        emit_log(
            on_progress,
            "blender",
            f"Launching Blender 4.2 ({cfg.width}px, {cfg.samples}spp, device={cfg.device}): "
            f"{' '.join(cmd)}",
            level="DEBUG",
            progress=0.75,
        )
        emit_log(
            on_progress,
            "blender",
            f"Rendering {'GLB + ' if out_glb else ''}"
            f"{'Front ' if out_front else ''}{'Angled ' if out_angled else ''}"
            f"{'Back ' if out_back else ''}{'Top ' if out_top else ''}"
            f"in Headless Blender ({cfg.samples} samples, {cfg.width}px)...",
            progress=0.78,
        )
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=cfg.timeout_seconds,
            check=False,
        )
        if proc.returncode != 0:
            tail_err = (proc.stderr or "")[-2000:]
            tail_out = (proc.stdout or "")[-2000:]
            emit_log(
                on_progress,
                "blender",
                f"Blender failed with exit code {proc.returncode}",
                level="ERROR",
            )
            raise BlenderRenderError(
                f"Blender exited with code {proc.returncode}.\n"
                f"--- STDERR ---\n{tail_err}\n--- STDOUT ---\n{tail_out}"
            )

        report: dict = {}
        if report_path.exists():
            report = json.loads(report_path.read_text(encoding="utf-8"))

    total_sec = round(time.perf_counter() - t0, 3)

    if out_glb and not out_glb.exists():
        raise BlenderRenderError(f"Expected GLB output missing: {out_glb}")
    if out_front and not out_front.exists():
        raise BlenderRenderError(f"Expected front WEBP output missing: {out_front}")
    if out_angled and not out_angled.exists():
        raise BlenderRenderError(f"Expected angled WEBP output missing: {out_angled}")
    if out_back and not out_back.exists():
        raise BlenderRenderError(f"Expected back WEBP output missing: {out_back}")
    if out_top and not out_top.exists():
        raise BlenderRenderError(f"Expected top WEBP output missing: {out_top}")

    layer_mode = (
        "2-Layer Halo Compositor (BodyLayer+FuzzLayer)"
        if report.get("halo_compositor_used")
        else "Single-Layer"
    )
    emit_log(
        on_progress,
        "blender",
        f"Blender done in {total_sec:.2f}s | backend={report.get('cycles_backend', 'GLB')} | "
        f"mode={layer_mode} | fuzz_curves={report.get('fuzz_count', 0)} | "
        f"glb={report.get('glb_seconds', '-')}s, front={report.get('front_seconds', '-')}s, "
        f"angled={report.get('angled_seconds', '-')}s, back={report.get('back_seconds', '-')}s, "
        f"top={report.get('top_seconds', '-')}s",
        progress=0.98,
        data=report,
    )

    return RenderOutput(
        front_webp=out_front,
        angled_webp=out_angled,
        back_webp=out_back,
        top_webp=out_top,
        glb=out_glb,
        cycles_backend=report.get("cycles_backend"),
        fuzz_applied=report.get("fuzz_applied"),
        fuzz_count=report.get("fuzz_count"),
        halo_compositor_used=report.get("halo_compositor_used"),
        front_seconds=report.get("front_seconds"),
        angled_seconds=report.get("angled_seconds"),
        back_seconds=report.get("back_seconds"),
        top_seconds=report.get("top_seconds"),
        glb_seconds=report.get("glb_seconds"),
        total_seconds=total_sec,
        glb_bytes=report.get("glb_bytes"),
        front_bytes=report.get("front_bytes"),
        angled_bytes=report.get("angled_bytes"),
        back_bytes=report.get("back_bytes"),
        top_bytes=report.get("top_bytes"),
        glb_verts=report.get("glb_verts"),
        glb_polys=report.get("glb_polys"),
        estimated_yarn_length_m=(
            float(report["estimated_yarn_length_m"])
            if report.get("estimated_yarn_length_m") is not None
            else cache.estimated_yarn_length_m
        ),
    )


def run_batch_comparison(
    patch: Patch,
    yarns: list[YarnConfig],
    output_dir: str | Path,
    *,
    topology_config: TopologyConfig | None = None,
    solver_config: SolverConfig | None = None,
    render_config: RenderConfig | None = None,
    on_progress: ProgressCallback | None = None,
) -> BatchComparisonResult:
    """Simulate and render a patch across multiple yarns, reusing physics caches when possible."""
    if not yarns:
        raise ValueError("run_batch_comparison requires at least one YarnConfig.")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    topo_cfg = topology_config or TopologyConfig()
    sol_cfg = solver_config or SolverConfig()
    ren_cfg = render_config or RenderConfig()
    patch_name = patch.name or "patch"

    physics_cache_map: dict[str, RelaxedPatchCache] = {}
    entries: list[BatchYarnResult] = []
    catalog_entries: list[CatalogEntry] = []
    physics_runs = 0
    cache_hits = 0

    for idx, yarn in enumerate(yarns):
        yarn_slug = yarn.id or f"yarn_{idx + 1}"
        stem = f"{patch_name}__{yarn_slug}"
        phys_key = yarn.physics_cache_key()

        if phys_key in physics_cache_map:
            emit_log(
                on_progress,
                "cache",
                f"[{idx + 1}/{len(yarns)}] {yarn_slug}: CACHE HIT "
                f"(physics_cache_key={phys_key[:12]}...) -> instant reskin_with_yarn()",
            )
            cache = physics_cache_map[phys_key].reskin_with_yarn(yarn)
            reused = True
            relax_sec = 0.0
            cache_hits += 1
        else:
            emit_log(
                on_progress,
                "cache",
                f"[{idx + 1}/{len(yarns)}] {yarn_slug}: CACHE MISS "
                f"(physics_cache_key={phys_key[:12]}...) -> running PyTorch relaxation",
            )
            _, relax_result = relax_patch(
                patch,
                yarn,
                topology_config=topo_cfg,
                solver_config=sol_cfg,
                on_progress=on_progress,
            )
            cache = build_relaxed_cache(patch, yarn, relax_result, topology_config=topo_cfg)
            physics_cache_map[phys_key] = cache
            reused = False
            relax_sec = round(relax_result.metrics.elapsed_seconds, 3)
            physics_runs += 1

        cache_json_path = cache.to_json_file(cache_dir / f"{stem}.json")
        render_out = render_relaxed_cache(
            cache,
            yarn,
            out_dir,
            stem=stem,
            config=ren_cfg,
            on_progress=on_progress,
        )

        entries.append(
            BatchYarnResult(
                yarn_id=yarn_slug,
                yarn_name=yarn.name,
                yarn_physics_cache_key=phys_key,
                reused_physics_cache=reused,
                relax_seconds=relax_sec,
                cache_json=cache_json_path,
                render_output=render_out,
            )
        )
        catalog_entries.append(
            CatalogEntry(
                yarn=yarn,
                cache=cache,
                reused_physics_cache=reused,
                relax_seconds=relax_sec,
                front_webp=render_out.front_webp,
                angled_webp=render_out.angled_webp,
                back_webp=render_out.back_webp,
                top_webp=render_out.top_webp,
                glb=render_out.glb,
                render_seconds=render_out.total_seconds,
                cycles_backend=render_out.cycles_backend,
            )
        )

    catalog_path = write_comparison_catalog(
        patch=patch,
        entries=catalog_entries,
        output_path=out_dir / "catalog.html",
    )

    return BatchComparisonResult(
        patch_name=patch_name,
        output_dir=out_dir,
        catalog_html=catalog_path,
        entries=tuple(entries),
        physics_runs=physics_runs,
        cache_hits=cache_hits,
    )
