"""Thread-safe background job runner with live asyncio SSE fan-out for swatch previews."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

from keito.logging_utils import LogEvent, emit_log
from keito.models.patch import Patch
from keito.models.yarn import YarnConfig
from keito.services.swatch_service import (
    GradientPreviewPlan,
    SwatchPreviewResult,
    SwatchPreviewService,
)

JobStatus = Literal["queued", "running", "done", "error"]
_Subscriber = tuple[asyncio.AbstractEventLoop, asyncio.Queue[tuple[str, dict[str, Any]] | None]]


@dataclass
class SwatchJob:
    """Mutable runtime state for a single 3D swatch preview job."""

    job_id: str
    patch_id: str
    yarn_name: str
    status: JobStatus = "queued"
    progress: float = 0.0
    logs: list[LogEvent] = field(default_factory=list)
    result: SwatchPreviewResult | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    subscribers: list[_Subscriber] = field(default_factory=list)


class SwatchJobManager:
    """Executes swatch simulation/render jobs on a serialized GPU lock and streams logs to SSE."""

    def __init__(self, swatch_service: SwatchPreviewService, *, max_history: int = 64) -> None:
        self.swatch_service = swatch_service
        self.max_history = max_history
        self._state_lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self._jobs: dict[str, SwatchJob] = {}
        self._order: list[str] = []

    def submit(
        self,
        *,
        patch_id: str | None = None,
        patch: Patch | None = None,
        patch_label: str | None = None,
        yarn: YarnConfig,
        samples: int = 48,
        width: int = 768,
        iterations: int = 450,
        render_angled: bool = True,
        render_back: bool = True,
        render_top: bool = True,
        export_glb: bool = True,
        gradient_plan: GradientPreviewPlan | None = None,
    ) -> SwatchJob:
        """Create a job record and spawn a background worker thread."""
        if patch is None and not patch_id:
            raise ValueError("Either 'patch_id' or an in-memory 'patch' must be supplied.")
        job_id = uuid.uuid4().hex[:12]
        display_patch = patch_label or patch_id or (patch.name if patch else None) or "draft"
        job = SwatchJob(job_id=job_id, patch_id=display_patch, yarn_name=yarn.name)

        with self._state_lock:
            self._jobs[job_id] = job
            self._order.append(job_id)
            while len(self._order) > self.max_history:
                old_id = self._order.pop(0)
                old_job = self._jobs.get(old_id)
                if old_job is not None and old_job.status in ("done", "error"):
                    self._jobs.pop(old_id, None)

        self._record_event(
            job,
            LogEvent(
                timestamp=time.strftime("%H:%M:%S") + f".{int((time.time() % 1) * 1000):03d}",
                stage="job",
                level="INFO",
                message=(
                    f"Queued swatch preview job {job_id} "
                    f"(patch='{display_patch}', yarn='{yarn.name}')"
                ),
                progress=0.0,
            ),
        )

        worker = threading.Thread(
            target=self._run_worker,
            kwargs={
                "job": job,
                "patch_id": patch_id,
                "patch": patch,
                "patch_label": display_patch,
                "yarn": yarn,
                "samples": samples,
                "width": width,
                "iterations": iterations,
                "render_angled": render_angled,
                "render_back": render_back,
                "render_top": render_top,
                "export_glb": export_glb,
                "gradient_plan": gradient_plan,
            },
            daemon=True,
            name=f"keito-swatch-{job_id}",
        )
        worker.start()
        return job

    def _broadcast_locked(self, job: SwatchJob, item: tuple[str, dict[str, Any]] | None) -> None:
        alive: list[_Subscriber] = []
        for loop, queue in job.subscribers:
            if loop.is_closed():
                continue
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
                alive.append((loop, queue))
            except RuntimeError:
                continue
        job.subscribers = alive

    def _record_event(self, job: SwatchJob, event: LogEvent) -> None:
        with self._state_lock:
            job.logs.append(event)
            if event.progress is not None:
                job.progress = max(job.progress, float(event.progress))
            payload = event.model_dump(mode="json")
            self._broadcast_locked(job, ("log", payload))

    def _run_worker(
        self,
        *,
        job: SwatchJob,
        patch_id: str | None,
        patch: Patch | None,
        patch_label: str,
        yarn: YarnConfig,
        samples: int,
        width: int,
        iterations: int,
        render_angled: bool,
        render_back: bool,
        render_top: bool,
        export_glb: bool,
        gradient_plan: GradientPreviewPlan | None = None,
    ) -> None:
        def _on_progress(event: LogEvent) -> None:
            self._record_event(job, event)

        with self._gpu_lock:
            with self._state_lock:
                job.status = "running"

            emit_log(
                _on_progress,
                "job",
                f"Starting swatch preview (samples={samples}, width={width}px, iters={iterations})",
                progress=0.01,
            )
            try:
                if patch is not None:
                    result = self.swatch_service.render_patch_swatch(
                        patch,
                        yarn,
                        patch_label=patch_label,
                        samples=samples,
                        width=width,
                        iterations=iterations,
                        render_angled=render_angled,
                        render_back=render_back,
                        render_top=render_top,
                        export_glb=export_glb,
                        reuse_existing_renders=False,
                        gradient_plan=gradient_plan,
                        on_progress=_on_progress,
                    )
                else:
                    assert patch_id is not None
                    result = self.swatch_service.render_swatch(
                        patch_id,
                        yarn,
                        samples=samples,
                        width=width,
                        iterations=iterations,
                        render_angled=render_angled,
                        render_back=render_back,
                        render_top=render_top,
                        export_glb=export_glb,
                        reuse_existing_renders=False,
                        gradient_plan=gradient_plan,
                        on_progress=_on_progress,
                    )
            except Exception as exc:
                emit_log(_on_progress, "job", f"Job failed: {exc}", level="ERROR")
                with self._state_lock:
                    job.status = "error"
                    job.error = str(exc)
                    job.finished_at = time.time()
                    snapshot = self._serialize_locked(job)
                    self._broadcast_locked(job, ("error", snapshot))
                    self._broadcast_locked(job, None)
                return

            with self._state_lock:
                job.status = "done"
                job.progress = 1.0
                job.result = result
                job.finished_at = time.time()
                snapshot = self._serialize_locked(job)
                self._broadcast_locked(job, ("done", snapshot))
                self._broadcast_locked(job, None)

    def _serialize_locked(self, job: SwatchJob, *, asset_prefix: str = "/assets") -> dict[str, Any]:
        result_dict: dict[str, Any] | None = None
        if job.result is not None:
            r = job.result
            buster = f"?v={job.job_id}"
            result_dict = {
                "run_id": r.run_id,
                "patch_id": r.patch_id,
                "patch_content_hash": r.patch_content_hash,
                "knitting_mode": r.knitting_mode,
                "yarn_name": r.yarn_name,
                "yarn_physics_cache_key": r.yarn_physics_cache_key,
                "reused_physics_cache": r.reused_physics_cache,
                "relax_seconds": r.relax_seconds,
                "render_seconds": r.render_seconds,
                "total_seconds": r.total_seconds,
                "estimated_yarn_length_m": r.estimated_yarn_length_m,
                "gradient_plan": (
                    r.gradient_plan.model_dump(mode="json") if r.gradient_plan else None
                ),
                "front_url": f"{asset_prefix}/{r.front_rel}{buster}" if r.front_rel else None,
                "angled_url": f"{asset_prefix}/{r.angled_rel}{buster}" if r.angled_rel else None,
                "back_url": f"{asset_prefix}/{r.back_rel}{buster}" if r.back_rel else None,
                "top_url": f"{asset_prefix}/{r.top_rel}{buster}" if r.top_rel else None,
                "glb_url": f"{asset_prefix}/{r.glb_rel}{buster}" if r.glb_rel else None,
                "cycles_backend": r.render_output.cycles_backend,
                "fuzz_applied": r.render_output.fuzz_applied,
                "front_bytes": r.render_output.front_bytes,
                "angled_bytes": r.render_output.angled_bytes,
                "back_bytes": r.render_output.back_bytes,
                "top_bytes": r.render_output.top_bytes,
                "glb_bytes": r.render_output.glb_bytes,
                "metrics": r.metrics.model_dump(mode="json"),
            }
        return {
            "job_id": job.job_id,
            "patch_id": job.patch_id,
            "yarn_name": job.yarn_name,
            "status": job.status,
            "progress": round(job.progress, 4),
            "logs": [e.model_dump(mode="json") for e in job.logs],
            "result": result_dict,
            "error": job.error,
        }

    def get_snapshot(self, job_id: str) -> dict[str, Any] | None:
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return self._serialize_locked(job)

    def subscribe(
        self,
        job_id: str,
        loop: asyncio.AbstractEventLoop,
    ) -> tuple[
        list[dict[str, Any]],
        JobStatus,
        dict[str, Any],
        asyncio.Queue[tuple[str, dict[str, Any]] | None] | None,
    ]:
        """Atomically read backlog + attach an asyncio queue if the job is still active."""
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"Job '{job_id}' not found.")
            backlog = [e.model_dump(mode="json") for e in job.logs]
            snapshot = self._serialize_locked(job)
            if job.status in ("done", "error"):
                return backlog, job.status, snapshot, None
            queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
            job.subscribers.append((loop, queue))
            return backlog, job.status, snapshot, queue

    def unsubscribe(
        self,
        job_id: str,
        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None],
    ) -> None:
        with self._state_lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.subscribers = [(lp, q) for (lp, q) in job.subscribers if q is not queue]
