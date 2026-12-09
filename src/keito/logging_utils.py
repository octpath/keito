"""Structured runtime logging and progress hook utilities shared by CLI and Web UI."""

from __future__ import annotations

import sys
from collections.abc import Callable
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

LogLevel = Literal["DEBUG", "INFO", "WARN", "ERROR"]


class LogEvent(BaseModel):
    """Single timestamped progress or debug log event from the KEITO pipeline."""

    model_config = ConfigDict(frozen=True)

    timestamp: str
    stage: str
    level: LogLevel = "INFO"
    message: str
    progress: float | None = Field(default=None, ge=0.0, le=1.0)
    data: dict[str, Any] = Field(default_factory=dict)

    def format_line(self) -> str:
        pct = f" ({int(round(self.progress * 100)):3d}%)" if self.progress is not None else ""
        return f"[{self.timestamp}] [{self.stage.upper():8s}] [{self.level:5s}]{pct} {self.message}"


ProgressCallback = Callable[[LogEvent], None]


def emit_log(
    callback: ProgressCallback | None,
    stage: str,
    message: str,
    *,
    level: LogLevel = "INFO",
    progress: float | None = None,
    data: dict[str, Any] | None = None,
) -> None:
    """Emit a structured `LogEvent` if a callback is attached."""
    if callback is None:
        return
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    event = LogEvent(
        timestamp=ts,
        stage=stage,
        level=level,
        message=message,
        progress=progress,
        data=data or {},
    )
    callback(event)


def make_stderr_logger(*, include_debug: bool = True) -> ProgressCallback:
    """Create a CLI callback writing timestamped log lines to `sys.stderr`."""

    def _sink(event: LogEvent) -> None:
        if not include_debug and event.level == "DEBUG":
            return
        print(event.format_line(), file=sys.stderr, flush=True)

    return _sink
