"""FastAPI web adapter layer for KEITO Studio (Yarn Library & JIS Knitting Chart Editor)."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import re
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import torch
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from keito.models.patch import BottomEdgeMode, CableStartCell, KnittingMode, TopEdgeMode
from keito.models.yarn import YarnConfig, compute_label_physics
from keito.parsers import PatchParseError, YarnConfigError
from keito.render.blender_runner import BlenderRenderError, resolve_blender_executable
from keito.services import (
    FastStrandPreviewService,
    PatchLibraryService,
    RecipePdfConfig,
    SwatchPreviewService,
    YarnLibraryService,
    generate_recipe_pdf,
    patch_content_hash,
    plan_gradient_cycle_swatch,
)
from keito.web.jobs import SwatchJobManager

STATIC_DIR = Path(__file__).resolve().parent / "static"


class NoCacheStaticFiles(StaticFiles):
    """Serve frontend static assets with `Cache-Control: no-cache` so reloads pick up edits."""

    async def get_response(self, path: str, scope: Any) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response


class ValidateYarnRequest(BaseModel):
    yarn: dict[str, Any]
    patch_id: str | None = None
    patch_content_hash: str | None = None
    reference_key: str | None = None


class EstimateLabelRequest(BaseModel):
    label_spec: dict[str, Any]
    stitches_per_10cm: float | None = None
    rows_per_10cm: float | None = None
    diameter_mm: float | None = None


class SaveYarnRequest(BaseModel):
    yarn: dict[str, Any]
    yarn_id: str | None = None
    overwrite: bool = True


class ValidatePatchRequest(BaseModel):
    grid: list[list[str]] | None = None
    csv_text: str | None = None
    name: str | None = None
    knitting_mode: KnittingMode | None = None
    bottom_edge: BottomEdgeMode | None = None
    top_edge: TopEdgeMode | None = None
    crown_gather: bool | None = None


class SavePatchRequest(BaseModel):
    grid: list[list[str]] | None = None
    csv_text: str | None = None
    name: str | None = None
    patch_id: str | None = None
    overwrite: bool = True
    knitting_mode: KnittingMode | None = None
    bottom_edge: BottomEdgeMode | None = None
    top_edge: TopEdgeMode | None = None
    crown_gather: bool | None = None


class StrandPreviewRequest(BaseModel):
    yarn: dict[str, Any]


class SwatchPreviewRequest(BaseModel):
    patch_id: str | None = None
    patch_grid: list[list[str]] | None = None
    patch_csv: str | None = None
    patch_name: str | None = None
    knitting_mode: KnittingMode | None = None
    bottom_edge: BottomEdgeMode | None = None
    top_edge: TopEdgeMode | None = None
    crown_gather: bool | None = None
    yarn: dict[str, Any]
    samples: int = Field(default=48, ge=8, le=256)
    width: int = Field(default=768, ge=256, le=2048)
    iterations: int = Field(default=450, ge=50, le=1500)
    render_angled: bool = True
    render_back: bool = True
    render_top: bool = True
    export_glb: bool = True


class RecipePdfRequest(BaseModel):
    patch_id: str | None = None
    patch_grid: list[list[str]] | None = None
    patch_csv: str | None = None
    patch_name: str | None = None
    knitting_mode: KnittingMode | None = None
    bottom_edge: BottomEdgeMode | None = None
    top_edge: TopEdgeMode | None = None
    crown_gather: bool | None = None
    yarn: dict[str, Any]
    samples: int = Field(default=48, ge=8, le=256)
    width: int = Field(default=768, ge=256, le=2048)
    iterations: int = Field(default=450, ge=50, le=1500)
    blank_k: bool = False
    page2_orientation: Literal["auto", "portrait", "landscape"] = "auto"


class GradientCyclePreviewRequest(BaseModel):
    yarn: dict[str, Any]
    scale_mode: str | int = "auto"
    samples: int = Field(default=48, ge=8, le=256)
    width: int = Field(default=768, ge=256, le=2048)
    iterations: int = Field(default=450, ge=50, le=1500)
    render_angled: bool = True
    render_back: bool = True
    render_top: bool = False
    export_glb: bool = True


def _format_sse(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(
    *,
    yarn_service: YarnLibraryService | None = None,
    patch_service: PatchLibraryService | None = None,
    strand_service: FastStrandPreviewService | None = None,
    swatch_service: SwatchPreviewService | None = None,
) -> FastAPI:
    """Construct the KEITO Studio FastAPI application backed by pure-Python services."""
    yarns = yarn_service or YarnLibraryService()
    strand = strand_service or FastStrandPreviewService()
    if swatch_service is not None:
        swatches = swatch_service
        patches = patch_service or swatches.patch_service
    else:
        patches = patch_service or PatchLibraryService()
        swatches = SwatchPreviewService(patch_service=patches)
    jobs = SwatchJobManager(swatches)

    app = FastAPI(
        title="KEITO Studio",
        version="0.1.0",
        description="Knit Editable Image & Texture Orchestrator — Yarn & JIS Chart Studio",
    )
    app.state.yarn_service = yarns
    app.state.patch_service = patches
    app.state.strand_service = strand
    app.state.swatch_service = swatches
    app.state.job_manager = jobs

    if STATIC_DIR.is_dir():
        app.mount("/static", NoCacheStaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        index_html = STATIC_DIR / "index.html"
        if not index_html.is_file():
            raise HTTPException(status_code=500, detail="Frontend static assets not found.")
        return FileResponse(index_html, headers={"Cache-Control": "no-cache, must-revalidate"})

    @app.get("/assets/{asset_path:path}", include_in_schema=False)
    async def serve_preview_asset(asset_path: str) -> FileResponse:
        base = swatches.previews_dir.resolve()
        candidate = (base / asset_path).resolve()
        try:
            candidate.relative_to(base)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Invalid asset path.") from exc
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail="Preview asset not found.")
        media_type: str | None = None
        if candidate.suffix.lower() == ".glb":
            media_type = "model/gltf-binary"
        elif candidate.suffix.lower() == ".webp":
            media_type = "image/webp"
        else:
            media_type, _ = mimetypes.guess_type(str(candidate))
        return FileResponse(
            candidate,
            media_type=media_type,
            headers={"Cache-Control": "no-store, max-age=0"},
        )

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        cuda_ok = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
        blender_path: str | None = None
        blender_ok = False
        try:
            blender_path = resolve_blender_executable(swatches.blender_executable)
            blender_ok = True
        except BlenderRenderError:
            blender_ok = False
        return {
            "status": "ok",
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "blender_available": blender_ok,
            "blender_path": blender_path,
        }

    # ------------------------------------------------------------------ #
    # Yarn Library APIs                                                  #
    # ------------------------------------------------------------------ #
    @app.get("/api/yarns")
    async def list_yarns() -> dict[str, Any]:
        records = yarns.list_yarns()
        return {"yarns": [rec.model_dump(mode="json") for rec in records]}

    @app.get("/api/yarns/{yarn_id}")
    async def get_yarn(
        yarn_id: str,
        source: Literal["preset", "user"] | None = Query(default=None),
    ) -> dict[str, Any]:
        try:
            rec = yarns.get_yarn(yarn_id, source=source)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return rec.model_dump(mode="json")

    @app.post("/api/yarns/validate")
    async def validate_yarn(req: ValidateYarnRequest) -> dict[str, Any]:
        try:
            yarn, ng, yaml_text = yarns.validate_yarn_dict(req.yarn)
        except YarnConfigError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        available_keys: set[str] | None = None
        if req.patch_content_hash:
            available_keys = swatches.cached_physics_keys_for_hash(req.patch_content_hash)
        elif req.patch_id:
            available_keys = swatches.cached_physics_keys(req.patch_id)
        compat = yarns.check_cache_compatibility(
            yarn,
            reference_key=req.reference_key,
            available_keys=available_keys,
        )
        label_physics = None
        if yarn.label_spec is not None:
            label_physics = compute_label_physics(
                yarn.label_spec,
                stitches_per_10cm=ng.stitches_per_10cm,
                rows_per_10cm=ng.rows_per_10cm,
                diameter_mm=yarn.thickness.diameter_mm,
            ).model_dump(mode="json")
        return {
            "valid": True,
            "config": yarn.model_dump(mode="json"),
            "normalized_gauge": ng.model_dump(mode="json"),
            "physics_cache_key": yarn.physics_cache_key(),
            "yaml_text": yaml_text,
            "cache": compat.model_dump(mode="json"),
            "label_physics": label_physics,
        }

    @app.post("/api/yarns/estimate-label")
    async def estimate_label(req: EstimateLabelRequest) -> dict[str, Any]:
        try:
            est = yarns.estimate_label_physics(
                req.label_spec,
                stitches_per_10cm=req.stitches_per_10cm,
                rows_per_10cm=req.rows_per_10cm,
                diameter_mm=req.diameter_mm,
            )
        except YarnConfigError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return est.model_dump(mode="json")

    @app.post("/api/yarns")
    async def save_yarn(req: SaveYarnRequest) -> dict[str, Any]:
        try:
            rec = yarns.save_user_yarn(req.yarn, yarn_id=req.yarn_id, overwrite=req.overwrite)
        except YarnConfigError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return rec.model_dump(mode="json")

    @app.delete("/api/yarns/{yarn_id}")
    async def delete_yarn(yarn_id: str) -> dict[str, Any]:
        try:
            yarns.delete_user_yarn(yarn_id)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"deleted": True, "id": yarn_id}

    @app.post("/api/preview/strand")
    async def preview_strand(req: StrandPreviewRequest) -> Response:
        try:
            yarn = YarnConfig.model_validate(req.yarn)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        t0 = time.perf_counter()
        png_bytes = strand.render_png_bytes(yarn)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "X-Render-Ms": f"{elapsed_ms:.1f}",
                "X-Physics-Key": yarn.physics_cache_key()[:12],
                "Cache-Control": "no-store",
            },
        )

    # ------------------------------------------------------------------ #
    # Patch Library CRUD & Validation APIs                               #
    # ------------------------------------------------------------------ #
    @app.get("/api/patches")
    async def list_patches() -> dict[str, Any]:
        infos = swatches.list_patches()
        return {"patches": [p.model_dump(mode="json") for p in infos]}

    @app.get("/api/patches/{patch_id}")
    async def get_patch(
        patch_id: str,
        source: Literal["preset", "user"] | None = Query(default=None),
    ) -> dict[str, Any]:
        try:
            rec = patches.get_patch(patch_id, source=source)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return rec.model_dump(mode="json")

    @app.post("/api/patches/validate")
    async def validate_patch(req: ValidatePatchRequest) -> dict[str, Any]:
        try:
            patch, grid, csv_text, content_hash = patches.validate_patch(
                grid=req.grid,
                csv_text=req.csv_text,
                name=req.name,
                knitting_mode=req.knitting_mode,
                crown_gather=req.crown_gather,
                bottom_edge=req.bottom_edge,
                top_edge=req.top_edge,
            )
        except PatchParseError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        has_cables = any(
            isinstance(cell, CableStartCell) for row in patch.rows for cell in row.cells
        )
        return {
            "valid": True,
            "num_rows": patch.num_rows,
            "num_cols": patch.num_cols,
            "has_cables": has_cables,
            "has_shaping": patch.has_shaping,
            "knitting_mode": patch.knitting_mode,
            "bottom_edge": patch.bottom_edge,
            "top_edge": patch.top_edge,
            "crown_gather": patch.crown_gather,
            "row_live_counts": list(patch.row_live_counts),
            "content_hash": content_hash,
            "row_order": "bottom_to_top",
            "grid": grid,
            "csv_text": csv_text,
        }

    @app.post("/api/patches")
    async def save_patch(req: SavePatchRequest) -> dict[str, Any]:
        try:
            rec = patches.save_user_patch(
                grid=req.grid,
                csv_text=req.csv_text,
                name=req.name,
                patch_id=req.patch_id,
                overwrite=req.overwrite,
                knitting_mode=req.knitting_mode,
                crown_gather=req.crown_gather,
                bottom_edge=req.bottom_edge,
                top_edge=req.top_edge,
            )
        except (PatchParseError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return rec.model_dump(mode="json")

    @app.delete("/api/patches/{patch_id}")
    async def delete_patch(patch_id: str) -> dict[str, Any]:
        try:
            patches.delete_user_patch(patch_id)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"deleted": True, "id": patch_id}

    # ------------------------------------------------------------------ #
    # 3D Swatch Preview & SSE Jobs (Saved or Unsaved In-Memory Patch)    #
    # ------------------------------------------------------------------ #
    @app.post("/api/preview/swatch")
    async def start_swatch_preview(req: SwatchPreviewRequest) -> dict[str, Any]:
        try:
            yarn = YarnConfig.model_validate(req.yarn)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if req.patch_grid is not None or req.patch_csv is not None:
            try:
                patch_obj, _, _, content_hash = patches.validate_patch(
                    grid=req.patch_grid,
                    csv_text=req.patch_csv,
                    name=req.patch_name or req.patch_id or "draft",
                    knitting_mode=req.knitting_mode,
                    crown_gather=req.crown_gather,
                    bottom_edge=req.bottom_edge,
                    top_edge=req.top_edge,
                )
            except PatchParseError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            will_reuse = swatches.has_physics_cache_for_patch(patch_obj, yarn)
            job = jobs.submit(
                patch=patch_obj,
                patch_label=req.patch_name or req.patch_id or "draft",
                yarn=yarn,
                samples=req.samples,
                width=req.width,
                iterations=req.iterations,
                render_angled=req.render_angled,
                render_back=req.render_back,
                render_top=req.render_top,
                export_glb=req.export_glb,
            )
            return {
                "job_id": job.job_id,
                "status": job.status,
                "will_reuse_physics_cache": will_reuse,
                "physics_cache_key": yarn.physics_cache_key(),
                "patch_content_hash": content_hash,
            }

        if not req.patch_id:
            raise HTTPException(
                status_code=422,
                detail="Specify either 'patch_id' or 'patch_grid'/'patch_csv'.",
            )
        try:
            patch_obj = swatches.load_patch(req.patch_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        will_reuse = swatches.has_physics_cache_for_patch(patch_obj, yarn)
        job = jobs.submit(
            patch_id=req.patch_id,
            yarn=yarn,
            samples=req.samples,
            width=req.width,
            iterations=req.iterations,
            render_angled=req.render_angled,
            render_back=req.render_back,
            render_top=req.render_top,
            export_glb=req.export_glb,
        )
        return {
            "job_id": job.job_id,
            "status": job.status,
            "will_reuse_physics_cache": will_reuse,
            "physics_cache_key": yarn.physics_cache_key(),
        }

    @app.post("/api/preview/gradient-cycle")
    async def start_gradient_cycle_preview(req: GradientCyclePreviewRequest) -> dict[str, Any]:
        try:
            yarn = YarnConfig.model_validate(req.yarn)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        try:
            plan, preview_yarn, patch_obj = plan_gradient_cycle_swatch(
                yarn,
                scale_mode=req.scale_mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        will_reuse = swatches.has_physics_cache_for_patch(patch_obj, preview_yarn)
        job = jobs.submit(
            patch=patch_obj,
            patch_label=patch_obj.name or f"gradient_{plan.cols}x{plan.rows}",
            yarn=preview_yarn,
            samples=req.samples,
            width=req.width,
            iterations=req.iterations,
            render_angled=req.render_angled,
            render_back=req.render_back,
            render_top=req.render_top,
            export_glb=req.export_glb,
            gradient_plan=plan,
        )
        return {
            "job_id": job.job_id,
            "status": job.status,
            "will_reuse_physics_cache": will_reuse,
            "physics_cache_key": preview_yarn.physics_cache_key(),
            "patch_content_hash": patch_content_hash(patch_obj),
            "plan": plan.model_dump(mode="json"),
        }

    # ------------------------------------------------------------------ #
    # Tablet-Friendly Knitting Recipe PDF Export                         #
    # ------------------------------------------------------------------ #
    @app.post("/api/export/recipe-pdf")
    async def export_recipe_pdf(req: RecipePdfRequest) -> Response:
        try:
            yarn = YarnConfig.model_validate(req.yarn)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if req.patch_grid is not None or req.patch_csv is not None:
            try:
                patch_obj, _, _, _ = patches.validate_patch(
                    grid=req.patch_grid,
                    csv_text=req.patch_csv,
                    name=req.patch_name or req.patch_id or "KEITO 編み物レシピ",
                    knitting_mode=req.knitting_mode,
                    crown_gather=req.crown_gather,
                    bottom_edge=req.bottom_edge,
                    top_edge=req.top_edge,
                )
            except PatchParseError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        elif req.patch_id:
            try:
                patch_obj = swatches.load_patch(req.patch_id)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            if req.patch_name:
                patch_obj = patch_obj.model_copy(update={"name": req.patch_name})
        else:
            raise HTTPException(
                status_code=422,
                detail="Specify either 'patch_id' or 'patch_grid'/'patch_csv'.",
            )

        def _build_pdf() -> bytes:
            swatch_res = swatches.render_patch_swatch(
                patch_obj,
                yarn,
                patch_label=patch_obj.name or req.patch_id or "recipe",
                samples=req.samples,
                width=req.width,
                iterations=req.iterations,
                render_angled=True,
                render_back=True,
                render_top=True,
                export_glb=True,
                reuse_existing_renders=True,
            )
            pdf_cfg = RecipePdfConfig(
                blank_k=req.blank_k,
                page2_orientation=req.page2_orientation,
            )
            return generate_recipe_pdf(
                patch_obj,
                yarn,
                swatch_result=swatch_res,
                config=pdf_cfg,
            )

        try:
            pdf_bytes = await asyncio.to_thread(_build_pdf)
        except (BlenderRenderError, FileNotFoundError, ValueError, OSError) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        raw_stem = (patch_obj.name or req.patch_id or "keito_recipe").strip()
        safe_utf8 = re.sub(r'[\\/:*?"<>|]+', "_", raw_stem) or "keito_recipe"
        ascii_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", safe_utf8).strip("_") or "keito_recipe"
        disp = (
            f'attachment; filename="{ascii_stem}_recipe.pdf"; '
            f"filename*=UTF-8''{quote(safe_utf8 + '_recipe.pdf')}"
        )
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": disp,
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, Any]:
        snap = jobs.get_snapshot(job_id)
        if snap is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return snap

    @app.get("/api/jobs/{job_id}/events")
    async def stream_job_events(job_id: str) -> StreamingResponse:
        loop = asyncio.get_running_loop()
        try:
            backlog, status, snapshot, queue = jobs.subscribe(job_id, loop)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        async def _event_stream() -> AsyncIterator[str]:
            try:
                for entry in backlog:
                    yield _format_sse("log", entry)
                if queue is None:
                    yield _format_sse("done" if status == "done" else "error", snapshot)
                    return
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=15.0)
                    except TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    if item is None:
                        break
                    ev_name, payload = item
                    yield _format_sse(ev_name, payload)
            finally:
                if queue is not None:
                    jobs.unsubscribe(job_id, queue)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app
