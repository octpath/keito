"""Integration tests verifying all example patches, yarn YAMLs, and CLI validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from keito.cli import main as cli_main
from keito.parsers import load_yarn_file, parse_patch_file

REPO_ROOT = Path(__file__).resolve().parent.parent
PATCH_FILES = sorted((REPO_ROOT / "examples" / "patches").iterdir())
YARN_FILES = sorted((REPO_ROOT / "examples" / "yarns").iterdir())


def test_example_directories_are_populated() -> None:
    assert len(PATCH_FILES) >= 3
    assert len(YARN_FILES) >= 3


@pytest.mark.parametrize("patch_path", PATCH_FILES, ids=lambda p: p.name)
def test_example_patch_files_parse_cleanly(patch_path: Path) -> None:
    patch = parse_patch_file(patch_path)
    assert patch.num_rows >= 6
    assert patch.num_cols >= 8


@pytest.mark.parametrize("yarn_path", YARN_FILES, ids=lambda p: p.name)
def test_example_yarn_files_load_cleanly(yarn_path: Path) -> None:
    yarn = load_yarn_file(yarn_path)
    ng = yarn.normalized_gauge
    assert ng.loop_length_ratio > 5.0
    assert 0.5 <= ng.aspect_ratio <= 1.2
    assert len(yarn.physics_cache_key()) == 64


def test_cli_validate_passes_on_all_examples(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["validate"]
    for p in PATCH_FILES:
        argv.extend(["--patch", str(p)])
    for y in YARN_FILES:
        argv.extend(["--yarn", str(y)])

    exit_code = cli_main(argv)
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert captured.out.count("OK  patch") == len(PATCH_FILES)
    assert captured.out.count("OK  yarn") == len(YARN_FILES)
