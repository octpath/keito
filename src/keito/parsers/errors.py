"""Structured error types for KEITO parsers and configuration loaders."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class PatchValidationIssue(BaseModel):
    """Single validation or syntax diagnostic with source coordinates."""

    model_config = ConfigDict(frozen=True)

    code: str
    message: str
    line: int
    row: int | None = None
    col: int | None = None
    token: str | None = None

    def format(self) -> str:
        coords: list[str] = []
        if self.row is not None:
            coords.append(f"row {self.row}")
        if self.col is not None:
            coords.append(f"col {self.col}")
        coord_str = f" ({', '.join(coords)})" if coords else ""
        return f"Line {self.line}{coord_str}: [{self.code}] {self.message}"


class PatchParseError(ValueError):
    """Raised when a knitting patch file fails parsing or validation."""

    def __init__(self, issues: list[PatchValidationIssue] | tuple[PatchValidationIssue, ...]):
        if not issues:
            raise ValueError("PatchParseError requires at least one issue.")
        self.issues: tuple[PatchValidationIssue, ...] = tuple(issues)
        summary = "\n".join(issue.format() for issue in self.issues)
        super().__init__(summary)

    @property
    def line(self) -> int:
        return self.issues[0].line

    @property
    def row(self) -> int | None:
        return self.issues[0].row

    @property
    def col(self) -> int | None:
        return self.issues[0].col

    @property
    def code(self) -> str:
        return self.issues[0].code


class YarnConfigError(ValueError):
    """Raised when a yarn YAML/JSON configuration cannot be loaded or validated."""

    def __init__(self, message: str, *, source: str | None = None):
        self.source = source
        full_msg = f"{source}: {message}" if source else message
        super().__init__(full_msg)
