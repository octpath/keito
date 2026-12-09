"""YAML / JSON loader for KEITO yarn configuration files."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from keito.models.yarn import YarnConfig
from keito.parsers.errors import YarnConfigError


def load_yarn_yaml(text: str, *, source: str | None = None) -> YarnConfig:
    """Parse and validate a yarn configuration from a YAML (or JSON) string."""
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise YarnConfigError(f"Invalid YAML syntax: {exc}", source=source) from exc

    if not isinstance(raw, dict):
        raise YarnConfigError(
            f"Yarn config root must be a YAML mapping, got {type(raw).__name__}.",
            source=source,
        )

    try:
        return YarnConfig.model_validate(raw)
    except ValidationError as exc:
        raise YarnConfigError(f"Yarn config validation failed:\n{exc}", source=source) from exc


def load_yarn_file(path: str | Path) -> YarnConfig:
    """Load and validate a yarn configuration file (`.yaml`, `.yml`, or `.json`)."""
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise YarnConfigError(f"Could not read file: {exc}", source=str(file_path)) from exc
    return load_yarn_yaml(text, source=str(file_path))
