"""Parser and validator for KEITO CSV/TSV/whitespace knitting patches (SPEC 3 + Phase 3-2)."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from keito.models.patch import (
    CABLE_ALLOWED_STITCHES,
    MULTI_SPAN_INCREASES,
    STITCH_ALIASES,
    BasicStitch,
    BasicStitchCell,
    BottomEdgeMode,
    CableContinuationCell,
    CableDirection,
    CableOperation,
    CableStartCell,
    IncreaseContinuationCell,
    IncreaseStartCell,
    KnittingMode,
    Patch,
    PatchCell,
    PatchRow,
    TopEdgeMode,
    get_stitch_spec,
)
from keito.parsers.errors import PatchParseError, PatchValidationIssue

DelimiterKind = Literal[",", "\t", "whitespace"]

_SINGLE_STITCH_MAP: dict[str, BasicStitch] = {
    st.value: st for st in BasicStitch if st not in MULTI_SPAN_INCREASES
}
_SINGLE_STITCH_MAP.update(STITCH_ALIASES)

_MULTI_INC_MAP: dict[str, BasicStitch] = {st.value: st for st in MULTI_SPAN_INCREASES}

_CABLE_STITCH_TOKENS: tuple[tuple[str, BasicStitch], ...] = (
    ("kt", BasicStitch.KT),
    ("pt", BasicStitch.PT),
    ("sl", BasicStitch.SL),
    ("fl", BasicStitch.FL),
    ("k", BasicStitch.K),
    ("p", BasicStitch.P),
)
_CONTINUATION_TOKEN = "_"
_CABLE_PATTERN = re.compile(r"^(CL|CR)\((.*)\)$")

_HEADER_NAME_RE = re.compile(r"^#\s*name\s*:\s*(.+)$", re.IGNORECASE)
_HEADER_MODE_RE = re.compile(r"^#\s*knitting_mode\s*:\s*(.+)$", re.IGNORECASE)
_HEADER_CROWN_RE = re.compile(r"^#\s*crown_gather\s*:\s*(.+)$", re.IGNORECASE)
_HEADER_BOTTOM_EDGE_RE = re.compile(r"^#\s*bottom_edge\s*:\s*(.+)$", re.IGNORECASE)
_HEADER_TOP_EDGE_RE = re.compile(r"^#\s*top_edge\s*:\s*(.+)$", re.IGNORECASE)


@dataclass(frozen=True)
class _RawLine:
    source_line: int
    text: str


@dataclass(frozen=True)
class _TokenizedLine:
    source_line: int
    row_number: int
    tokens: tuple[str, ...]


def _detect_delimiter(lines: list[_RawLine]) -> DelimiterKind:
    if any("," in raw.text for raw in lines):
        return ","
    if any("\t" in raw.text for raw in lines):
        return "\t"
    return "whitespace"


def _split_line(text: str, delimiter: DelimiterKind) -> tuple[str, ...]:
    if delimiter == "whitespace":
        return tuple(text.split())
    row = next(csv.reader([text], delimiter=delimiter))
    return tuple(cell.strip() for cell in row)


def _tokenize_cable_bundle(
    bundle_str: str,
    *,
    raw_token: str,
    line: int,
    row: int,
    col: int,
) -> tuple[BasicStitch, ...] | PatchValidationIssue:
    cleaned = bundle_str.strip()
    if not cleaned:
        return PatchValidationIssue(
            code="MALFORMED_CABLE",
            message=f"Cable '{raw_token}' contains an empty stitch bundle.",
            line=line,
            row=row,
            col=col,
            token=raw_token,
        )

    stitches: list[BasicStitch] = []
    pos = 0
    while pos < len(cleaned):
        matched = False
        for sym, stitch in _CABLE_STITCH_TOKENS:
            if cleaned.startswith(sym, pos):
                if stitch not in CABLE_ALLOWED_STITCHES:
                    return PatchValidationIssue(
                        code="MALFORMED_CABLE",
                        message=(
                            f"Stitch '{sym}' is not allowed inside cable bundle in '{raw_token}'."
                        ),
                        line=line,
                        row=row,
                        col=col,
                        token=raw_token,
                    )
                stitches.append(stitch)
                pos += len(sym)
                matched = True
                break
        if not matched:
            bad_char = cleaned[pos:]
            return PatchValidationIssue(
                code="MALFORMED_CABLE",
                message=(
                    f"Invalid stitch sequence '{bad_char}' in cable bundle '{cleaned}' "
                    f"of '{raw_token}'. Allowed inside cables: k, p, kt, pt, sl, fl."
                ),
                line=line,
                row=row,
                col=col,
                token=raw_token,
            )

    return tuple(stitches)


def _parse_cable_token(
    token: str,
    *,
    line: int,
    row: int,
    col: int,
) -> CableOperation | PatchValidationIssue:
    match = _CABLE_PATTERN.match(token)
    if not match:
        return PatchValidationIssue(
            code="MALFORMED_CABLE",
            message=(
                f"Malformed cable notation '{token}'. "
                "Expected CL(bundle1/bundle2) or CR(bundle1/bundle2) "
                "(or 3-bundle CL(left/center/right))."
            ),
            line=line,
            row=row,
            col=col,
            token=token,
        )

    direction = CableDirection(match.group(1))
    inner = match.group(2).strip()
    if not inner:
        return PatchValidationIssue(
            code="MALFORMED_CABLE",
            message=f"Cable '{token}' has empty bundle specification.",
            line=line,
            row=row,
            col=col,
            token=token,
        )

    raw_bundles = inner.split("/")
    if len(raw_bundles) not in (2, 3):
        return PatchValidationIssue(
            code="MALFORMED_CABLE",
            message=(
                f"Cable '{token}' must specify 2 or 3 bundles separated by '/', "
                f"got {len(raw_bundles)}."
            ),
            line=line,
            row=row,
            col=col,
            token=token,
        )

    parsed_bundles: list[tuple[BasicStitch, ...]] = []
    for raw_bundle in raw_bundles:
        result = _tokenize_cable_bundle(
            raw_bundle,
            raw_token=token,
            line=line,
            row=row,
            col=col,
        )
        if isinstance(result, PatchValidationIssue):
            return result
        parsed_bundles.append(result)

    return CableOperation(
        direction=direction,
        bundles=tuple(parsed_bundles),
        raw=token,
    )


def _looks_like_cable(token: str) -> bool:
    upper = token.upper()
    return (
        upper.startswith("CL")
        or upper.startswith("CR")
        or "(" in token
        or ")" in token
        or "/" in token
    )


def _parse_row(
    tok_line: _TokenizedLine,
    issues: list[PatchValidationIssue],
) -> PatchRow | None:
    tokens = tok_line.tokens
    num_tokens = len(tokens)
    cells: list[PatchCell] = []
    idx = 0
    row_has_errors = False

    while idx < num_tokens:
        token = tokens[idx]
        col_1based = idx + 1

        if token == "":
            issues.append(
                PatchValidationIssue(
                    code="EMPTY_CELL",
                    message="Empty stitch cell is not allowed.",
                    line=tok_line.source_line,
                    row=tok_line.row_number,
                    col=col_1based,
                    token=token,
                )
            )
            row_has_errors = True
            idx += 1
            continue

        if token == _CONTINUATION_TOKEN:
            issues.append(
                PatchValidationIssue(
                    code="ORPHAN_PLACEHOLDER",
                    message=(
                        f"Unexpected continuation placeholder '{token}' without a "
                        "preceding cable or multi-column increase symbol."
                    ),
                    line=tok_line.source_line,
                    row=tok_line.row_number,
                    col=col_1based,
                    token=token,
                )
            )
            row_has_errors = True
            idx += 1
            continue

        # 1. Single-column stitches (basic, no-stitch `.`, decreases, 0->1 increases / yo)
        single = _SINGLE_STITCH_MAP.get(token)
        if single is not None:
            cells.append(
                BasicStitchCell(
                    stitch=single,
                    row=tok_line.row_number,
                    col=col_1based,
                    source_line=tok_line.source_line,
                )
            )
            idx += 1
            continue

        # 2. Multi-column increases (`inc_r`, `inc_l`, `pinc_r`, `pinc_l`, `inc3`) + `_`
        multi_inc = _MULTI_INC_MAP.get(token)
        if multi_inc is not None:
            spec = get_stitch_spec(multi_inc)
            needed = spec.span_width - 1
            found = 0
            while idx + 1 + found < num_tokens and tokens[idx + 1 + found] == _CONTINUATION_TOKEN:
                found += 1

            remaining_cols = num_tokens - (idx + 1)
            if needed > remaining_cols:
                issues.append(
                    PatchValidationIssue(
                        code="INCREASE_OVERFLOW",
                        message=(
                            f"Increase '{token}' spans {spec.span_width} columns "
                            f"(requires {needed} '_' continuation cell(s)), but only "
                            f"{remaining_cols} column(s) remain in row."
                        ),
                        line=tok_line.source_line,
                        row=tok_line.row_number,
                        col=col_1based,
                        token=token,
                    )
                )
                row_has_errors = True
                idx += 1 + found
                continue

            if found < needed:
                next_col = col_1based + 1 + found
                found_token = tokens[idx + 1 + found]
                issues.append(
                    PatchValidationIssue(
                        code="INCREASE_TOO_FEW_PLACEHOLDERS",
                        message=(
                            f"Increase '{token}' spans {spec.span_width} columns "
                            f"(requires {needed} '_' continuation cell(s)), but found only "
                            f"{found} before '{found_token}' at col {next_col}."
                        ),
                        line=tok_line.source_line,
                        row=tok_line.row_number,
                        col=col_1based,
                        token=token,
                    )
                )
                row_has_errors = True
                idx += 1 + found
                continue

            if found > needed:
                extra_col = col_1based + 1 + needed
                issues.append(
                    PatchValidationIssue(
                        code="INCREASE_TOO_MANY_PLACEHOLDERS",
                        message=(
                            f"Increase '{token}' spans {spec.span_width} columns "
                            f"(requires {needed} '_' continuation cell(s)), but found "
                            f"{found} consecutive '_' placeholders."
                        ),
                        line=tok_line.source_line,
                        row=tok_line.row_number,
                        col=extra_col,
                        token=tokens[idx + 1 + needed],
                    )
                )
                row_has_errors = True
                idx += 1 + found
                continue

            cells.append(
                IncreaseStartCell(
                    stitch=multi_inc,
                    row=tok_line.row_number,
                    col=col_1based,
                    source_line=tok_line.source_line,
                )
            )
            for offset in range(1, needed + 1):
                cells.append(
                    IncreaseContinuationCell(
                        increase_start_col=col_1based,
                        offset=offset,
                        placeholder="_",
                        row=tok_line.row_number,
                        col=col_1based + offset,
                        source_line=tok_line.source_line,
                    )
                )
            idx += 1 + needed
            continue

        # 3. Cable crossings (`CL(...)` / `CR(...)`) + `_` (with legacy `.` continuation compat)
        if _looks_like_cable(token):
            cable_result = _parse_cable_token(
                token,
                line=tok_line.source_line,
                row=tok_line.row_number,
                col=col_1based,
            )
            if isinstance(cable_result, PatchValidationIssue):
                issues.append(cable_result)
                row_has_errors = True
                idx += 1
                while idx < num_tokens and tokens[idx] == _CONTINUATION_TOKEN:
                    idx += 1
                continue

            cable = cable_result
            needed = cable.width - 1

            # Primary canonical continuation token is `_`.
            # Legacy compatibility: if 0 `_` follow and `.` immediately follows a cable,
            # allow exactly up to `needed` legacy `.` continuations (leaving any further `.`
            # as standalone NO_STITCH cells).
            found = 0
            while idx + 1 + found < num_tokens and tokens[idx + 1 + found] == _CONTINUATION_TOKEN:
                found += 1

            use_legacy_dot = False
            if found == 0 and idx + 1 < num_tokens and tokens[idx + 1] == ".":
                dot_run = 0
                while (
                    dot_run < needed
                    and idx + 1 + dot_run < num_tokens
                    and tokens[idx + 1 + dot_run] == "."
                ):
                    dot_run += 1
                if dot_run > 0:
                    found = dot_run
                    use_legacy_dot = True

            remaining_cols = num_tokens - (idx + 1)
            if needed > remaining_cols:
                issues.append(
                    PatchValidationIssue(
                        code="CABLE_OVERFLOW",
                        message=(
                            f"Cable '{cable.raw}' spans {cable.width} stitches "
                            f"(requires {needed} '_' continuation cells), but only "
                            f"{remaining_cols} column(s) remain in row."
                        ),
                        line=tok_line.source_line,
                        row=tok_line.row_number,
                        col=col_1based,
                        token=token,
                    )
                )
                row_has_errors = True
                idx += 1 + found
                continue

            if found < needed:
                next_col = col_1based + 1 + found
                found_token = tokens[idx + 1 + found]
                issues.append(
                    PatchValidationIssue(
                        code="CABLE_TOO_FEW_PLACEHOLDERS",
                        message=(
                            f"Cable '{cable.raw}' spans {cable.width} stitches "
                            f"(requires {needed} '_' continuation cells), but found only "
                            f"{found} before '{found_token}' at col {next_col}."
                        ),
                        line=tok_line.source_line,
                        row=tok_line.row_number,
                        col=col_1based,
                        token=token,
                    )
                )
                row_has_errors = True
                idx += 1 + found
                continue

            if found > needed:
                extra_col = col_1based + 1 + needed
                issues.append(
                    PatchValidationIssue(
                        code="CABLE_TOO_MANY_PLACEHOLDERS",
                        message=(
                            f"Cable '{cable.raw}' spans {cable.width} stitches "
                            f"(requires {needed} '_' continuation cells), but found "
                            f"{found} consecutive placeholders."
                        ),
                        line=tok_line.source_line,
                        row=tok_line.row_number,
                        col=extra_col,
                        token=tokens[idx + 1 + needed],
                    )
                )
                row_has_errors = True
                idx += 1 + found
                continue

            cells.append(
                CableStartCell(
                    cable=cable,
                    row=tok_line.row_number,
                    col=col_1based,
                    source_line=tok_line.source_line,
                )
            )
            for offset in range(1, needed + 1):
                placeholder_tok: Literal["_", "."] = "." if use_legacy_dot else "_"
                cells.append(
                    CableContinuationCell(
                        cable_start_col=col_1based,
                        offset=offset,
                        placeholder=placeholder_tok,
                        row=tok_line.row_number,
                        col=col_1based + offset,
                        source_line=tok_line.source_line,
                    )
                )
            idx += 1 + needed
            continue

        issues.append(
            PatchValidationIssue(
                code="UNKNOWN_SYMBOL",
                message=(
                    f"Unknown stitch symbol '{token}'. "
                    "Allowed: k, p, kt, pt, sl, fl, mb, '.', decreases (k2tog/skp/ssk/cdd/k3tog/"
                    "sk2p/p2tog/ssp/p3tog_c/p3tog/sssp), increases (yo/m1r/m1l/m1rp/m1lp/m1_loop/"
                    "inc_r/inc_l/pinc_r/pinc_l/inc3), CL(...), CR(...), and '_'."
                ),
                line=tok_line.source_line,
                row=tok_line.row_number,
                col=col_1based,
                token=token,
            )
        )
        row_has_errors = True
        idx += 1

    if row_has_errors:
        return None

    return PatchRow(
        row_number=tok_line.row_number,
        source_line=tok_line.source_line,
        cells=tuple(cells),
    )


def validate_patch_text(
    text: str,
    *,
    delimiter: DelimiterKind | None = None,
    knitting_mode: KnittingMode | None = None,
    crown_gather: bool | None = None,
) -> list[PatchValidationIssue]:
    """Validate patch text and return all detected issues without raising."""
    try:
        parse_patch_text(
            text,
            delimiter=delimiter,
            knitting_mode=knitting_mode,
            crown_gather=crown_gather,
        )
    except PatchParseError as exc:
        return list(exc.issues)
    return []


def parse_patch_text(
    text: str,
    *,
    delimiter: DelimiterKind | None = None,
    name: str | None = None,
    knitting_mode: KnittingMode | None = None,
    crown_gather: bool | None = None,
    bottom_edge: BottomEdgeMode | None = None,
    top_edge: TopEdgeMode | None = None,
) -> Patch:
    """Parse a CSV, TSV, or whitespace-delimited knitting patch string.

    - Leading `# name:`, `# knitting_mode:`, `# bottom_edge:`, `# top_edge:`, and legacy
      `# crown_gather:` metadata headers are parsed automatically (overridden by explicit
      function arguments when provided).
    - The bottom-most data line becomes Row 1 (knitting order).
    - Validates row-to-row stitch conservation: `sum(consume(r)) == sum(produce(r - 1))`.
    """
    cleaned_text = text.lstrip("\ufeff")
    raw_lines: list[_RawLine] = []
    issues: list[PatchValidationIssue] = []

    header_name: str | None = None
    header_mode: KnittingMode | None = None
    header_crown: bool | None = None
    header_bottom: BottomEdgeMode | None = None
    header_top: TopEdgeMode | None = None

    for line_no, raw in enumerate(cleaned_text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            m_name = _HEADER_NAME_RE.match(stripped)
            if m_name and header_name is None:
                val = m_name.group(1).strip()
                if val:
                    header_name = val
                continue
            m_mode = _HEADER_MODE_RE.match(stripped)
            if m_mode and header_mode is None:
                val = m_mode.group(1).strip().lower()
                if val in ("flat", "circular"):
                    header_mode = val  # type: ignore[assignment]
                else:
                    issues.append(
                        PatchValidationIssue(
                            code="INVALID_HEADER",
                            message=(
                                f"Invalid knitting_mode '{val}' in header. "
                                "Expected 'flat' or 'circular'."
                            ),
                            line=line_no,
                        )
                    )
                continue
            m_bottom = _HEADER_BOTTOM_EDGE_RE.match(stripped)
            if m_bottom and header_bottom is None:
                val = m_bottom.group(1).strip().lower()
                if val in ("open", "cast_on"):
                    header_bottom = val  # type: ignore[assignment]
                else:
                    issues.append(
                        PatchValidationIssue(
                            code="INVALID_HEADER",
                            message=(
                                f"Invalid bottom_edge '{val}' in header. "
                                "Expected 'open' or 'cast_on'."
                            ),
                            line=line_no,
                        )
                    )
                continue
            m_top = _HEADER_TOP_EDGE_RE.match(stripped)
            if m_top and header_top is None:
                val = m_top.group(1).strip().lower()
                if val in ("open", "bind_off", "crown_gather"):
                    header_top = val  # type: ignore[assignment]
                else:
                    issues.append(
                        PatchValidationIssue(
                            code="INVALID_HEADER",
                            message=(
                                f"Invalid top_edge '{val}' in header. "
                                "Expected 'open', 'bind_off', or 'crown_gather'."
                            ),
                            line=line_no,
                        )
                    )
                continue
            m_crown = _HEADER_CROWN_RE.match(stripped)
            if m_crown and header_crown is None:
                val = m_crown.group(1).strip().lower()
                if val in ("true", "1", "yes", "on"):
                    header_crown = True
                elif val in ("false", "0", "no", "off"):
                    header_crown = False
                else:
                    issues.append(
                        PatchValidationIssue(
                            code="INVALID_HEADER",
                            message=(
                                f"Invalid crown_gather '{val}' in header. "
                                "Expected 'true' or 'false'."
                            ),
                            line=line_no,
                        )
                    )
                continue
            continue
        raw_lines.append(_RawLine(source_line=line_no, text=raw.rstrip("\r\n")))

    if not raw_lines:
        issues.append(
            PatchValidationIssue(
                code="EMPTY_PATCH",
                message="Patch contains no stitch rows.",
                line=1,
            )
        )
        raise PatchParseError(issues)

    resolved_mode: KnittingMode = (
        knitting_mode if knitting_mode is not None else (header_mode or "flat")
    )
    resolved_bottom: BottomEdgeMode = (
        bottom_edge if bottom_edge is not None else (header_bottom or "open")
    )

    # Resolve top_edge <-> crown_gather with strict backward compatibility & conflict checks.
    resolved_top: TopEdgeMode
    if top_edge is not None:
        if crown_gather is not None and (crown_gather != (top_edge == "crown_gather")):
            issues.append(
                PatchValidationIssue(
                    code="INVALID_MODE_COMBINATION",
                    message=f"Conflicting top_edge='{top_edge}' and crown_gather={crown_gather}.",
                    line=1,
                )
            )
        resolved_top = top_edge
    elif crown_gather is not None:
        if crown_gather:
            resolved_top = "crown_gather"
        elif header_top is not None and header_top != "crown_gather":
            resolved_top = header_top
        else:
            resolved_top = "open"
    elif header_top is not None:
        if header_crown is not None and (header_crown != (header_top == "crown_gather")):
            issues.append(
                PatchValidationIssue(
                    code="INVALID_MODE_COMBINATION",
                    message=(
                        f"Conflicting header top_edge='{header_top}' and "
                        f"crown_gather={header_crown}."
                    ),
                    line=1,
                )
            )
        resolved_top = header_top
    elif header_crown is True:
        resolved_top = "crown_gather"
    else:
        resolved_top = "open"

    resolved_crown: bool = resolved_top == "crown_gather"
    if resolved_crown and resolved_mode != "circular":
        issues.append(
            PatchValidationIssue(
                code="INVALID_MODE_COMBINATION",
                message=(
                    "top_edge='crown_gather' (crown_gather=true) requires knitting_mode='circular'."
                ),
                line=1,
            )
        )

    detected_delimiter = delimiter if delimiter is not None else _detect_delimiter(raw_lines)
    total_rows = len(raw_lines)

    tokenized_lines: list[_TokenizedLine] = []
    for idx, raw_line in enumerate(raw_lines):
        row_number = total_rows - idx
        tokens = _split_line(raw_line.text, detected_delimiter)
        tokenized_lines.append(
            _TokenizedLine(
                source_line=raw_line.source_line,
                row_number=row_number,
                tokens=tokens,
            )
        )

    expected_cols = len(tokenized_lines[0].tokens)
    for tok_line in tokenized_lines[1:]:
        if len(tok_line.tokens) != expected_cols:
            issues.append(
                PatchValidationIssue(
                    code="COLUMN_COUNT_MISMATCH",
                    message=(
                        f"Row has {len(tok_line.tokens)} column(s), expected {expected_cols} "
                        f"(matching line {tokenized_lines[0].source_line})."
                    ),
                    line=tok_line.source_line,
                    row=tok_line.row_number,
                    col=None,
                )
            )

    parsed_rows_top_to_bottom: list[PatchRow] = []
    for tok_line in tokenized_lines:
        parsed_row = _parse_row(tok_line, issues)
        if parsed_row is not None:
            parsed_rows_top_to_bottom.append(parsed_row)

    if issues:
        raise PatchParseError(issues)

    # Reverse to knitting order: Row 1 (bottom) -> Row H (top).
    rows_bottom_to_top = tuple(reversed(parsed_rows_top_to_bottom))

    # Row-to-row stitch conservation invariant:
    # sum(consume(r)) == sum(produce(r - 1)) for all r >= 2, and produce(r) >= 1.
    for idx, row in enumerate(rows_bottom_to_top):
        if row.produced_count < 1:
            issues.append(
                PatchValidationIssue(
                    code="ZERO_LIVE_STITCHES",
                    message=f"Row {row.row_number} must produce at least 1 live stitch.",
                    line=row.source_line,
                    row=row.row_number,
                )
            )
        if idx > 0:
            prev_row = rows_bottom_to_top[idx - 1]
            if row.consumed_count != prev_row.produced_count:
                issues.append(
                    PatchValidationIssue(
                        code="STITCH_COUNT_MISMATCH",
                        message=(
                            f"Row {row.row_number} consumes {row.consumed_count} stitch(es), "
                            f"but Row {prev_row.row_number} produced {prev_row.produced_count} "
                            "stitch(es)."
                        ),
                        line=row.source_line,
                        row=row.row_number,
                    )
                )

    if issues:
        raise PatchParseError(issues)

    return Patch(
        rows=rows_bottom_to_top,
        name=name if name is not None else header_name,
        delimiter=detected_delimiter,
        knitting_mode=resolved_mode,
        bottom_edge=resolved_bottom,
        top_edge=resolved_top,
        crown_gather=resolved_crown,
    )


def parse_patch_file(
    path: str | Path,
    *,
    delimiter: DelimiterKind | None = None,
    name: str | None = None,
    knitting_mode: KnittingMode | None = None,
    crown_gather: bool | None = None,
    bottom_edge: BottomEdgeMode | None = None,
    top_edge: TopEdgeMode | None = None,
) -> Patch:
    """Load and parse a knitting patch file (`.csv`, `.tsv`, `.txt`, etc.)."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    inferred_delimiter = delimiter
    if inferred_delimiter is None:
        suffix = file_path.suffix.lower()
        if suffix == ".csv":
            inferred_delimiter = ","
        elif suffix == ".tsv":
            inferred_delimiter = "\t"
    parsed = parse_patch_text(
        text,
        delimiter=inferred_delimiter,
        name=name,
        knitting_mode=knitting_mode,
        crown_gather=crown_gather,
        bottom_edge=bottom_edge,
        top_edge=top_edge,
    )
    if parsed.name is None:
        return parsed.model_copy(update={"name": file_path.stem})
    return parsed
