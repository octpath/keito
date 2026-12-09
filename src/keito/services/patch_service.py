"""UI-independent knitting patch library service (presets + user patches CRUD & CSV/grid codec)."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from keito.models.patch import (
    MULTI_SPAN_INCREASES,
    STITCH_ALIASES,
    BasicStitch,
    BasicStitchCell,
    BottomEdgeMode,
    CableContinuationCell,
    CableStartCell,
    IncreaseContinuationCell,
    IncreaseStartCell,
    KnittingMode,
    Patch,
    TopEdgeMode,
    get_stitch_spec,
)
from keito.parsers import PatchParseError, parse_patch_file, parse_patch_text
from keito.parsers.errors import PatchValidationIssue

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_NAME_HEADER_RE = re.compile(r"^#\s*name\s*:\s*(.+)$", re.IGNORECASE)
MAX_CHART_COLS = 120
MAX_CHART_ROWS = 100


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _slugify(raw: str, *, default: str = "my_patch") -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "_", raw.strip().lower()).strip("_-")
    if not slug:
        return default
    if not re.search(r"[a-z]", slug):
        return f"{default}_{slug}"[:56]
    return slug[:56]


def _extract_name_header(path: Path) -> str | None:
    try:
        with path.open("r", encoding="utf-8") as fh:
            for _ in range(5):
                line = fh.readline()
                if not line:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                if not stripped.startswith("#"):
                    break
                match = _NAME_HEADER_RE.match(stripped)
                if match:
                    val = match.group(1).strip()
                    if val:
                        return val
    except OSError:
        return None
    return None


def patch_to_grid(patch: Patch) -> list[list[str]]:
    """Convert a validated `Patch` into a 2D token grid in knitting order (index 0 = Row 1 bottom).

    Columns run left-to-right (RS view): `grid[r][c]` is Row `r + 1`, Column `c + 1`.
    """
    grid: list[list[str]] = []
    for row in patch.iter_rows_bottom_to_top():
        tokens: list[str] = []
        for cell in row.cells:
            if isinstance(cell, BasicStitchCell):
                tokens.append(cell.stitch.value)
            elif isinstance(cell, CableStartCell):
                tokens.append(cell.cable.raw)
            elif isinstance(cell, IncreaseStartCell):
                tokens.append(cell.stitch.value)
            else:
                assert isinstance(cell, (CableContinuationCell, IncreaseContinuationCell))
                tokens.append("_")
        grid.append(tokens)
    return grid


def grid_to_csv(
    grid: Sequence[Sequence[str]],
    *,
    name: str | None = None,
    knitting_mode: KnittingMode = "flat",
    crown_gather: bool = False,
    bottom_edge: BottomEdgeMode = "open",
    top_edge: TopEdgeMode | None = None,
) -> str:
    """Serialize a bottom-to-top grid into canonical KEITO CSV (top = Row H, bottom = Row 1)."""
    lines: list[str] = []
    if name and name.strip():
        clean_name = name.strip().replace("\r", " ").replace("\n", " ")
        lines.append(f"# name: {clean_name}")
    if knitting_mode != "flat":
        lines.append(f"# knitting_mode: {knitting_mode}")
    if bottom_edge != "open":
        lines.append(f"# bottom_edge: {bottom_edge}")
    eff_top: TopEdgeMode = (
        top_edge if top_edge is not None else ("crown_gather" if crown_gather else "open")
    )
    if eff_top != "open":
        lines.append(f"# top_edge: {eff_top}")
    # Reverse rows so Row H sits on top and Row 1 sits at the bottom (SPEC.md 3.1).
    for row in reversed(grid):
        lines.append(", ".join(str(tok).strip() for tok in row))
    return "\n".join(lines) + "\n"


def patch_content_hash(patch: Patch) -> str:
    """Compute a deterministic SHA-256 hash of a patch's canonical stitch layout & edge modes."""
    canonical_rows = [",".join(row) for row in patch_to_grid(patch)]
    if (
        patch.knitting_mode != "flat"
        or patch.crown_gather
        or patch.bottom_edge != "open"
        or patch.top_edge != "open"
    ):
        canonical_rows.insert(
            0,
            f"#mode={patch.knitting_mode};bottom={patch.bottom_edge};"
            f"top={patch.top_edge};crown={int(patch.crown_gather)}",
        )
    payload = "\n".join(canonical_rows).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


_MULTI_INC_TOKENS: frozenset[str] = frozenset(st.value for st in MULTI_SPAN_INCREASES)


def _row_cable_spans(row: Sequence[str]) -> list[tuple[int, int]]:
    """Return 0-based `(start, end)` inclusive index spans for all multi-col ops in `row`.

    Covers both cable crossings (`CL(...)` / `CR(...)`) and multi-column increases
    (`inc_r`, `inc_l`, `pinc_r`, `pinc_l`, `inc3`) followed by `_` continuation placeholders.
    """
    spans: list[tuple[int, int]] = []
    c = 0
    n = len(row)
    while c < n:
        tok = row[c].strip()
        if tok.startswith(("CL(", "CR(")) or tok in _MULTI_INC_TOKENS:
            end = c
            while end + 1 < n and row[end + 1].strip() == "_":
                end += 1
            if end > c:
                spans.append((c, end))
            c = end + 1
        else:
            c += 1
    return spans


def insert_column_safe(
    grid: Sequence[Sequence[str]],
    insert_idx: int,
    fill_symbol: str = "k",
) -> tuple[list[list[str]], int]:
    """Insert a column at `insert_idx` while safely decomposing any cable split by `insert_idx`.

    Cables strictly to the left (`end < insert_idx`) or right (`start >= insert_idx`) are kept
    intact; any cable span with `start < insert_idx <= end` is reset to `'k'` before insertion.
    """
    if not grid:
        return [], 0
    num_cols = len(grid[0])
    if not (0 <= insert_idx <= num_cols):
        raise IndexError(f"insert_idx {insert_idx} out of range 0..{num_cols}.")

    out: list[list[str]] = []
    broken = 0
    for row in grid:
        mutable = [str(tok).strip() for tok in row]
        for start, end in _row_cable_spans(mutable):
            if start < insert_idx <= end:
                for i in range(start, end + 1):
                    mutable[i] = "k"
                broken += 1
        mutable.insert(insert_idx, fill_symbol)
        out.append(mutable)
    return out, broken


def delete_column_safe(
    grid: Sequence[Sequence[str]],
    col_idx: int,
) -> tuple[list[list[str]], int]:
    """Delete column `col_idx` while safely decomposing any cable span covering `col_idx`."""
    if not grid:
        return [], 0
    num_cols = len(grid[0])
    if num_cols <= 1:
        raise ValueError("Cannot delete the last remaining column of a patch.")
    if not (0 <= col_idx < num_cols):
        raise IndexError(f"col_idx {col_idx} out of range 0..{num_cols - 1}.")

    out: list[list[str]] = []
    broken = 0
    for row in grid:
        mutable = [str(tok).strip() for tok in row]
        for start, end in _row_cable_spans(mutable):
            if start <= col_idx <= end:
                for i in range(start, end + 1):
                    mutable[i] = "k"
                broken += 1
        mutable.pop(col_idx)
        out.append(mutable)
    return out, broken


def extract_columns_safe(
    grid: Sequence[Sequence[str]],
    start_col: int,
    end_col: int,
) -> tuple[list[list[str]], int]:
    """Extract column slice `[start_col, end_col]` (inclusive) without mutating `grid`.

    Cable spans completely inside `[start_col, end_col]` are preserved intact; any cable span
    partially crossing either boundary is converted to `'k'` inside the extracted slice so no
    orphan `_` or truncated cable tokens can appear.
    """
    if not grid:
        return [], 0
    num_cols = len(grid[0])
    lo, hi = (start_col, end_col) if start_col <= end_col else (end_col, start_col)
    if not (0 <= lo <= hi < num_cols):
        raise IndexError(f"Column range {lo}..{hi} out of range 0..{num_cols - 1}.")

    block: list[list[str]] = []
    broken = 0
    for row in grid:
        tokens = [str(tok).strip() for tok in row]
        sliced = tokens[lo : hi + 1]
        for s, e in _row_cable_spans(tokens):
            if s <= hi and e >= lo and (s < lo or e > hi):
                for i in range(max(s, lo), min(e, hi) + 1):
                    sliced[i - lo] = "k"
                broken += 1
        block.append(sliced)
    return block, broken


def duplicate_columns_left_safe(
    grid: Sequence[Sequence[str]],
    start_col: int,
    end_col: int,
    *,
    max_cols: int = MAX_CHART_COLS,
) -> tuple[list[list[str]], int]:
    """Duplicate columns `[start_col, end_col]` and insert the copy immediately to the left.

    Matches Japanese right-to-left knitting progression: inserting at `insert_idx = start_col`
    extends the pattern leftward. Cables fully contained in `[start_col, end_col]` are duplicated
    intact; any cable split across `start_col` or `end_col` is safely decomposed to `'k'`.
    """
    if not grid:
        return [], 0
    num_cols = len(grid[0])
    lo, hi = (start_col, end_col) if start_col <= end_col else (end_col, start_col)
    if not (0 <= lo <= hi < num_cols):
        raise IndexError(f"Column range {lo}..{hi} out of range 0..{num_cols - 1}.")
    width = hi - lo + 1
    if num_cols + width > max_cols:
        raise ValueError(f"Column count {num_cols + width} exceeds maximum {max_cols}.")

    out: list[list[str]] = []
    broken = 0
    for row in grid:
        mutable = [str(tok).strip() for tok in row]
        spans = _row_cable_spans(mutable)
        sliced = mutable[lo : hi + 1]
        for s, e in spans:
            if s < lo <= e:
                # Split by the left insertion boundary: decompose in both copy and original.
                for i in range(max(s, lo), min(e, hi) + 1):
                    sliced[i - lo] = "k"
                for i in range(s, e + 1):
                    mutable[i] = "k"
                broken += 1
            elif lo <= s <= hi < e:
                # Split only at the right boundary: original shifts right intact; copy gets `'k'`.
                for i in range(s, hi + 1):
                    sliced[i - lo] = "k"
                broken += 1
        mutable[lo:lo] = sliced
        out.append(mutable)
    return out, broken


def paste_columns_left_safe(
    grid: Sequence[Sequence[str]],
    copied_cols: Sequence[Sequence[str]],
    target_right_col: int,
    *,
    max_cols: int = MAX_CHART_COLS,
) -> tuple[list[list[str]], int, int, int]:
    """Overwrite columns leftward starting at `target_right_col` (Japanese right-to-left paste).

    If the copied block extends past the left edge (`col < 0`), prepends `'k'` columns on the left
    up to `max_cols`. Existing cables intersecting the overwrite boundary are safely decomposed to
    `'k'`, while cables inside `copied_cols` remain intact.

    Returns:
        `(next_grid, paste_start_col, paste_end_col, broken_count)`
    """
    if not grid:
        return [], 0, 0, 0
    if not copied_cols or not copied_cols[0]:
        raise ValueError("copied_cols must be a non-empty 2D column block.")
    num_cols = len(grid[0])
    if not (0 <= target_right_col < num_cols):
        raise IndexError(f"target_right_col {target_right_col} out of range 0..{num_cols - 1}.")

    copy_width = len(copied_cols[0])
    overflow = copy_width - (target_right_col + 1)
    add_left = min(max(0, overflow), max(0, max_cols - num_cols))
    adj_right = target_right_col + add_left
    avail_width = min(copy_width, adj_right + 1)
    paste_start = adj_right - avail_width + 1
    src_offset = copy_width - avail_width

    out: list[list[str]] = []
    broken = 0
    for r, row in enumerate(grid):
        mutable = (["k"] * add_left) + [str(tok).strip() for tok in row]
        if r < len(copied_cols):
            src_row = [str(tok).strip() for tok in copied_cols[r]]
            src_slice = src_row[src_offset : src_offset + avail_width]
            src_end = src_offset + avail_width - 1
            for s, e in _row_cable_spans(src_row):
                if s <= src_end and e >= src_offset and (s < src_offset or e > src_end):
                    for i in range(max(s, src_offset), min(e, src_end) + 1):
                        src_slice[i - src_offset] = "k"
                    broken += 1

            for s, e in _row_cable_spans(mutable):
                if s <= adj_right and e >= paste_start:
                    for i in range(s, e + 1):
                        mutable[i] = "k"
                    if s < paste_start or e > adj_right:
                        broken += 1

            mutable[paste_start : adj_right + 1] = src_slice
        out.append(mutable)
    return out, paste_start, adj_right, broken


def delete_columns_safe(
    grid: Sequence[Sequence[str]],
    start_col: int,
    end_col: int,
) -> tuple[list[list[str]], int]:
    """Delete column range `[start_col, end_col]` (inclusive), decomposing split cables safely."""
    if not grid:
        return [], 0
    num_cols = len(grid[0])
    lo, hi = (start_col, end_col) if start_col <= end_col else (end_col, start_col)
    if not (0 <= lo <= hi < num_cols):
        raise IndexError(f"Column range {lo}..{hi} out of range 0..{num_cols - 1}.")
    del_count = hi - lo + 1
    if num_cols - del_count < 1:
        raise ValueError("Cannot delete all remaining columns of a patch.")

    out: list[list[str]] = []
    broken = 0
    for row in grid:
        mutable = [str(tok).strip() for tok in row]
        for s, e in _row_cable_spans(mutable):
            if s <= hi and e >= lo and (s < lo or e > hi):
                for i in range(s, e + 1):
                    mutable[i] = "k"
                broken += 1
        del mutable[lo : hi + 1]
        out.append(mutable)
    return out, broken


_TOKEN_TO_BASIC: dict[str, BasicStitch] = {st.value: st for st in BasicStitch}
_TOKEN_TO_BASIC.update(STITCH_ALIASES)


def _row_consume_produce(row: Sequence[str]) -> tuple[int, int]:
    """Compute `(consumed, produced)` stitch counts for a single grid token row."""
    consume = 0
    produce = 0
    c = 0
    n = len(row)
    while c < n:
        tok = str(row[c]).strip()
        if tok == "_":
            c += 1
            continue
        if tok.startswith(("CL(", "CR(")):
            end = c
            while end + 1 < n and str(row[end + 1]).strip() == "_":
                end += 1
            w = end - c + 1
            consume += w
            produce += w
            c = end + 1
            continue
        st = _TOKEN_TO_BASIC.get(tok)
        if st is not None:
            spec = get_stitch_spec(st)
            consume += spec.consume
            produce += spec.produce
            c += spec.span_width
        else:
            consume += 1
            produce += 1
            c += 1
    return consume, produce


_DECREASE_ABSORB_SPECS: dict[str, tuple[int, int]] = {
    # (right_count [+1 col index, smaller JP stitch num], left_count [-1 col index, larger JP num])
    "k2tog": (1, 0),
    "p2tog": (1, 0),
    "skp": (0, 1),
    "ssk": (0, 1),
    "ssp": (0, 1),
    "cdd": (1, 1),
    "p3tog_c": (1, 1),
    "k3tog": (2, 0),
    "p3tog": (2, 0),
    "sk2p": (0, 2),
    "sssp": (0, 2),
}


def make_inherited_row(ref_row: Sequence[str], fill_symbol: str = "k") -> list[str]:
    """Create a plain row inheriting `.` (no-stitch) columns from `ref_row`.

    Because every non-`.` token in KEITO produces exactly 1 live stitch per grid column while
    `.` produces 0, replacing non-`.` cells with `fill_symbol` preserves `consume == produce`.
    """
    return ["." if str(tok).strip() == "." else fill_symbol for tok in ref_row]


def insert_row_inheriting_no_stitch(
    grid: Sequence[Sequence[str]],
    insert_idx: int,
    fill_symbol: str = "k",
    *,
    auto_align: bool = True,
    max_cols: int = MAX_CHART_COLS,
) -> list[list[str]]:
    """Insert a plain row at `insert_idx` inheriting `.` columns from the adjacent lower row."""
    if not grid or not grid[0]:
        return []
    num_rows = len(grid)
    if not (0 <= insert_idx <= num_rows):
        raise IndexError(f"insert_idx {insert_idx} out of range 0..{num_rows}.")
    out = [[str(tok).strip() for tok in row] for row in grid]
    ref_row = out[insert_idx - 1] if insert_idx > 0 else out[0]
    new_row = make_inherited_row(ref_row, fill_symbol)
    out.insert(insert_idx, new_row)
    if auto_align:
        out = auto_align_no_stitch_grid(out, start_row=max(1, insert_idx), max_cols=max_cols)
    return out


def resize_grid_inheriting_no_stitch(
    grid: Sequence[Sequence[str]],
    new_cols: int,
    new_rows: int,
    fill_symbol: str = "k",
    *,
    auto_align: bool = True,
    max_cols: int = MAX_CHART_COLS,
) -> list[list[str]]:
    """Resize `grid` to `(new_rows, new_cols)`, inheriting `.` columns on newly appended rows."""
    if not grid or not grid[0]:
        return [[fill_symbol] * new_cols for _ in range(new_rows)]
    cur_rows = len(grid)
    cur_cols = len(grid[0])
    out: list[list[str]] = []
    for r in range(new_rows):
        if r < cur_rows:
            old_row = [str(tok).strip() for tok in grid[r]]
            if new_cols >= cur_cols:
                out.append([*old_row, *([fill_symbol] * (new_cols - cur_cols))])
            else:
                sliced = old_row[:new_cols]
                for s, e in _row_cable_spans(old_row):
                    if s < new_cols <= e:
                        for i in range(s, new_cols):
                            sliced[i] = fill_symbol
                out.append(sliced)
        else:
            ref_row = out[r - 1] if r > 0 else [fill_symbol] * new_cols
            out.append(make_inherited_row(ref_row, fill_symbol))
    if auto_align:
        out = auto_align_no_stitch_grid(out, start_row=1, max_cols=max_cols)
    return out


def _segment_bounds(col: int, num_cols: int, wall_cols: set[int]) -> tuple[int, int]:
    """Return inclusive `[seg_lo, seg_hi]` live-panel bounds around `col` bounded by `wall_cols`."""
    lo = col
    while lo > 0 and (lo - 1) not in wall_cols:
        lo -= 1
    hi = col
    while hi + 1 < num_cols and (hi + 1) not in wall_cols:
        hi += 1
    return lo, hi


def _is_convertible_cell(
    row: list[str],
    col: int,
    span_cells: set[int],
    *,
    protected_col: int | None = None,
    allow_any_plain: bool = False,
) -> bool:
    if col == protected_col or col in span_cells:
        return False
    tok = row[col]
    if allow_any_plain:
        if tok in (".", "_") or tok in _DECREASE_ABSORB_SPECS:
            return False
        st = _TOKEN_TO_BASIC.get(tok)
        if st is not None:
            spec = get_stitch_spec(st)
            return spec.consume == 1 and spec.produce == 1 and spec.span_width == 1
        return False
    return tok in ("k", "p")


def _convert_scan_cols(
    row: list[str],
    cols_iter: Sequence[int],
    limit: int,
    diff: int,
    span_cells: set[int],
    anchor_cols: list[int],
    *,
    protected_col: int | None = None,
    allow_any_plain: bool = False,
) -> tuple[int, int]:
    """Convert up to `min(limit, diff)` convertible cells in `cols_iter` to `.`."""
    taken = 0
    for cc in cols_iter:
        if taken >= limit or diff <= 0:
            break
        if _is_convertible_cell(
            row,
            cc,
            span_cells,
            protected_col=protected_col,
            allow_any_plain=allow_any_plain,
        ):
            row[cc] = "."
            anchor_cols.append(cc)
            diff -= 1
            taken += 1
    return taken, diff


def auto_align_no_stitch_grid(
    grid: Sequence[Sequence[str]],
    *,
    preferred_col: int | None = None,
    start_row: int = 0,
    max_cols: int = MAX_CHART_COLS,
    realign_existing: bool = False,
    protected_col: int | None = None,
) -> list[list[str]]:
    """Auto-adjust `.` (no-stitch) cells bottom-to-top so every row `r >= 1` satisfies
    `consume(r) == produce(r - 1)`.

    JIS directional absorption rules (0-based array col `c`: 0 = left edge W, W-1 = right edge 1):
    - `k2tog` / `p2tog` (左上2目一度): absorbs RIGHT (`c + 1`).
    - `skp` / `ssk` / `ssp` (右上2目一度): absorbs LEFT (`c - 1`).
    - `cdd` / `p3tog_c` (中上3目一度): absorbs RIGHT (`c + 1`) AND LEFT (`c - 1`).
    - `k3tog` / `p3tog` (左上3目一度): absorbs 2 RIGHT (`c + 1, c + 2`).
    - `sk2p` / `sssp` (右上3目一度): absorbs 2 LEFT (`c - 1, c - 2`).

    Searches strictly inside the same live-stitch panel bounded by `r - 1`'s `.` walls before
    falling back to the opposite side of that same panel (never stealing across repeat panels).
    """
    if not grid or not grid[0]:
        return []
    out = [[str(tok).strip() for tok in row] for row in grid]
    num_rows = len(out)
    anchor_cols: list[int] = []
    if preferred_col is not None:
        anchor_cols.append(preferred_col)
    # Track columns restored from `.` -> `k` on row `r - 1` so stale `.` above them shift cleanly.
    restored_from_prev: set[int] = set()
    if protected_col is not None:
        restored_from_prev.add(protected_col)

    first_r = max(1, start_row)
    for r in range(first_r, num_rows):
        row = out[r]
        prev_row = out[r - 1]
        num_cols = len(row)
        prev_dots = {c for c in range(num_cols) if prev_row[c] == "."}

        span_cells: set[int] = set()
        for s, e in _row_cable_spans(row):
            span_cells.update(range(s, e + 1))

        row_decreases = [c for c in range(num_cols) if row[c] in _DECREASE_ABSORB_SPECS]
        prot = protected_col if r == first_r else None

        # On explicit full re-alignment (`✨ 目なしを自動整列`), clear non-inherited `.` cells
        # on row `r` back to `k` so misplaced `.` cells re-seat on the true JIS side of decreases.
        if realign_existing:
            for c in range(num_cols):
                if row[c] == "." and c not in prev_dots:
                    row[c] = "k"
                    restored_from_prev.add(c)

        # Sync shifted `.` columns from row `r - 1` (e.g., when row `r - 1` repaired a misplaced `.`
        # from col 19 -> col 17 without changing total stitch count, so `diff == 0` on row `r`).
        missing_inherited = [
            c
            for c in sorted(prev_dots)
            if _is_convertible_cell(row, c, span_cells, protected_col=prot)
        ]
        if missing_inherited:
            # Identify non-inherited `.` cells on row `r` not owned by a decrease on row `r`.
            owned_cur_dots: set[int] = set()
            for c_dec in row_decreases:
                r_cnt, l_cnt = _DECREASE_ABSORB_SPECS[row[c_dec]]
                seg_lo, seg_hi = _segment_bounds(c_dec, num_cols, prev_dots)
                rem_r = r_cnt
                for cc in range(c_dec + 1, seg_hi + 1):
                    if rem_r <= 0:
                        break
                    if row[cc] == "." and cc not in prev_dots and cc not in owned_cur_dots:
                        owned_cur_dots.add(cc)
                        rem_r -= 1
                rem_l = l_cnt
                for cc in range(c_dec - 1, seg_lo - 1, -1):
                    if rem_l <= 0:
                        break
                    if row[cc] == "." and cc not in prev_dots and cc not in owned_cur_dots:
                        owned_cur_dots.add(cc)
                        rem_l -= 1

            stale_dots = [
                c
                for c in range(num_cols)
                if row[c] == "." and c not in prev_dots and c not in owned_cur_dots
            ]
            if stale_dots:
                # Prefer restoring columns that were just restored on row `r - 1`
                stale_dots.sort(key=lambda c: (0 if c in restored_from_prev else 1, c))
                swap_cnt = min(len(missing_inherited), len(stale_dots))
                for idx_s in range(swap_cnt):
                    c_stale = stale_dots[idx_s]
                    c_inh = missing_inherited[idx_s]
                    row[c_stale] = "k"
                    row[c_inh] = "."
                    restored_from_prev.add(c_stale)

        _, prev_prod = _row_consume_produce(prev_row)
        cur_cons, _ = _row_consume_produce(row)
        diff = cur_cons - prev_prod  # > 0: too many consumed; < 0: too few consumed
        next_restored: set[int] = set()

        if diff > 0:
            # 1. First inherit any `prev_dots` columns that are currently live on row `r`.
            for c in sorted(prev_dots):
                if diff <= 0:
                    break
                if _is_convertible_cell(row, c, span_cells, protected_col=prot):
                    row[c] = "."
                    anchor_cols.append(c)
                    diff -= 1

            # 2. Match remaining `diff > 0` to row `r`'s decreases in exact JIS direction(s),
            #    strictly staying inside each decrease's live panel bounded by `prev_dots`.
            if diff > 0 and row_decreases:
                # Prioritize the freshly edited decrease at `preferred_col` first.
                ordered_decs = sorted(
                    row_decreases,
                    key=lambda c: (
                        0
                        if (r == first_r and preferred_col is not None and c == preferred_col)
                        else 1,
                        c,
                    ),
                )
                claimed_existing: set[int] = set()
                # Pre-claim existing non-inherited `.` already paired next to untouched decreases.
                satisfied_r: dict[int, int] = {}
                satisfied_l: dict[int, int] = {}
                for c_dec in ordered_decs:
                    r_cnt, l_cnt = _DECREASE_ABSORB_SPECS[row[c_dec]]
                    seg_lo, seg_hi = _segment_bounds(c_dec, num_cols, prev_dots)
                    got_r = 0
                    for cc in range(c_dec + 1, seg_hi + 1):
                        if got_r >= r_cnt:
                            break
                        if row[cc] == "." and cc not in prev_dots and cc not in claimed_existing:
                            claimed_existing.add(cc)
                            got_r += 1
                        elif row[cc] in _DECREASE_ABSORB_SPECS:
                            continue
                        else:
                            break
                    got_l = 0
                    for cc in range(c_dec - 1, seg_lo - 1, -1):
                        if got_l >= l_cnt:
                            break
                        if row[cc] == "." and cc not in prev_dots and cc not in claimed_existing:
                            claimed_existing.add(cc)
                            got_l += 1
                        elif row[cc] in _DECREASE_ABSORB_SPECS:
                            continue
                        else:
                            break
                    satisfied_r[c_dec] = got_r
                    satisfied_l[c_dec] = got_l

                for c_dec in ordered_decs:
                    if diff <= 0:
                        break
                    r_cnt, l_cnt = _DECREASE_ABSORB_SPECS[row[c_dec]]
                    need_r = max(0, r_cnt - satisfied_r.get(c_dec, 0))
                    need_l = max(0, l_cnt - satisfied_l.get(c_dec, 0))
                    if need_r == 0 and need_l == 0:
                        continue
                    seg_lo, seg_hi = _segment_bounds(c_dec, num_cols, prev_dots)
                    right_cols = list(range(c_dec + 1, seg_hi + 1))
                    left_cols = list(range(c_dec - 1, seg_lo - 1, -1))

                    # Primary direction inside same panel (prefer `k`/`p`, then any 1->1 plain)
                    if need_r > 0 and diff > 0:
                        got, diff = _convert_scan_cols(
                            row,
                            right_cols,
                            need_r,
                            diff,
                            span_cells,
                            anchor_cols,
                            protected_col=prot,
                            allow_any_plain=False,
                        )
                        need_r -= got
                        if need_r > 0 and diff > 0:
                            got, diff = _convert_scan_cols(
                                row,
                                right_cols,
                                need_r,
                                diff,
                                span_cells,
                                anchor_cols,
                                protected_col=prot,
                                allow_any_plain=True,
                            )
                            need_r -= got
                    if need_l > 0 and diff > 0:
                        got, diff = _convert_scan_cols(
                            row,
                            left_cols,
                            need_l,
                            diff,
                            span_cells,
                            anchor_cols,
                            protected_col=prot,
                            allow_any_plain=False,
                        )
                        need_l -= got
                        if need_l > 0 and diff > 0:
                            got, diff = _convert_scan_cols(
                                row,
                                left_cols,
                                need_l,
                                diff,
                                span_cells,
                                anchor_cols,
                                protected_col=prot,
                                allow_any_plain=True,
                            )
                            need_l -= got

                    # Opposite-side fallback strictly inside the SAME panel `[seg_lo, seg_hi]`
                    rem_same = need_r + need_l
                    if rem_same > 0 and diff > 0:
                        fb_cols = left_cols if need_r > 0 else right_cols
                        got, diff = _convert_scan_cols(
                            row,
                            fb_cols,
                            rem_same,
                            diff,
                            span_cells,
                            anchor_cols,
                            protected_col=prot,
                            allow_any_plain=False,
                        )
                        rem_same -= got
                        if rem_same > 0 and diff > 0:
                            _, diff = _convert_scan_cols(
                                row,
                                fb_cols,
                                rem_same,
                                diff,
                                span_cells,
                                anchor_cols,
                                protected_col=prot,
                                allow_any_plain=True,
                            )

            # 3. Final fallback if excess `diff > 0` still remains (e.g. non-decrease mismatch or
            #    completely exhausted 1-stitch panel): nearest convertible cell in row `r`.
            if diff > 0:
                pref = anchor_cols[-1] if anchor_cols else (num_cols - 1)
                for allow_any in (False, True):
                    if diff <= 0:
                        break
                    cands = [
                        c
                        for c in range(num_cols)
                        if _is_convertible_cell(
                            row, c, span_cells, protected_col=prot, allow_any_plain=allow_any
                        )
                    ]
                    cands.sort(
                        key=lambda c: (
                            0 if c in prev_dots else 1,
                            abs(c - pref),
                            0 if c == 0 or c == num_cols - 1 else 1,
                            -c,  # bias right (+1) on exact tie
                        )
                    )
                    for c in cands[:diff]:
                        row[c] = "."
                        anchor_cols.append(c)
                        diff -= 1

        elif diff < 0:
            need = -diff
            # First restore orphaned `.` cells (not in `prev_dots`), closest to anchor/restored.
            pref = anchor_cols[-1] if anchor_cols else 0
            dot_cols = [c for c in range(num_cols) if row[c] == "."]
            dot_cols.sort(
                key=lambda c: (
                    0 if c not in prev_dots else 1,
                    0 if c in restored_from_prev else 1,
                    abs(c - pref),
                    c,
                )
            )
            restored = 0
            for c in dot_cols:
                if restored >= need:
                    break
                row[c] = "k"
                anchor_cols.append(c)
                next_restored.add(c)
                restored += 1

            # If still short (pure increase without available `.`), add columns on the left
            # padded with `.` on rows 0..r-1 and `k` on rows r..H-1 (up to max_cols).
            remaining = need - restored
            while remaining > 0 and len(out[0]) < max_cols:
                for rr in range(num_rows):
                    out[rr].insert(0, "." if rr < r else "k")
                anchor_cols = [c + 1 for c in anchor_cols]
                next_restored = {c + 1 for c in next_restored}
                if protected_col is not None:
                    protected_col += 1
                remaining -= 1

        restored_from_prev = next_restored | restored_from_prev

    return out


def parse_grid_or_csv(
    *,
    grid: Sequence[Sequence[str]] | None = None,
    csv_text: str | None = None,
    name: str | None = None,
    knitting_mode: KnittingMode | None = None,
    crown_gather: bool | None = None,
    bottom_edge: BottomEdgeMode | None = None,
    top_edge: TopEdgeMode | None = None,
) -> tuple[Patch, list[list[str]], str, str]:
    """Validate either a bottom-to-top `grid` or raw `csv_text`.

    Returns:
        `(patch, canonical_grid, canonical_csv, content_hash)`
    """
    if grid is None and csv_text is None:
        raise PatchParseError(
            [
                PatchValidationIssue(
                    code="EMPTY_PATCH",
                    message="Either 'grid' or 'csv_text' must be provided.",
                    line=1,
                )
            ]
        )

    if grid is not None:
        if len(grid) == 0:
            raise PatchParseError(
                [
                    PatchValidationIssue(
                        code="EMPTY_PATCH",
                        message="Patch grid must contain at least one row.",
                        line=1,
                    )
                ]
            )
        eff_top: TopEdgeMode = (
            top_edge if top_edge is not None else ("crown_gather" if crown_gather else "open")
        )
        eff_bottom: BottomEdgeMode = bottom_edge or "open"
        mode_eff: KnittingMode = knitting_mode or (
            "circular" if eff_top == "crown_gather" else "flat"
        )
        raw_csv = grid_to_csv(
            grid,
            knitting_mode=mode_eff,
            bottom_edge=eff_bottom,
            top_edge=eff_top,
        )
        patch = parse_patch_text(
            raw_csv,
            delimiter=",",
            name=name,
            knitting_mode=mode_eff,
            crown_gather=crown_gather,
            bottom_edge=eff_bottom,
            top_edge=top_edge if top_edge is not None else eff_top,
        )
    else:
        assert csv_text is not None
        patch = parse_patch_text(
            csv_text,
            name=name,
            knitting_mode=knitting_mode,
            crown_gather=crown_gather,
            bottom_edge=bottom_edge,
            top_edge=top_edge,
        )

    canonical_grid = patch_to_grid(patch)
    canonical_csv = grid_to_csv(
        canonical_grid,
        name=name or patch.name,
        knitting_mode=patch.knitting_mode,
        bottom_edge=patch.bottom_edge,
        top_edge=patch.top_edge,
    )
    content_hash = patch_content_hash(patch)
    return patch, canonical_grid, canonical_csv, content_hash


class PatchRecord(BaseModel):
    """Hydrated knitting patch record returned by `PatchLibraryService`."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    source: Literal["preset", "user"]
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
    row_live_counts: list[int] = []
    content_hash: str
    row_order: Literal["bottom_to_top"] = "bottom_to_top"
    grid: list[list[str]]
    csv_text: str


class PatchLibraryService:
    """Pure-Python repository for built-in sample patches and user-created knitting charts."""

    def __init__(
        self,
        *,
        presets_dir: str | Path | None = None,
        user_dir: str | Path | None = None,
    ) -> None:
        root = _default_repo_root()
        self.presets_dir = (
            Path(presets_dir) if presets_dir is not None else root / "examples" / "patches"
        )
        self.user_dir = Path(user_dir) if user_dir is not None else root / "library" / "patches"

    def _build_record(self, file_path: Path, source: Literal["preset", "user"]) -> PatchRecord:
        patch = parse_patch_file(file_path)
        header_name = _extract_name_header(file_path)
        display_name = header_name or patch.name or file_path.stem
        grid = patch_to_grid(patch)
        has_cables = any(
            isinstance(cell, CableStartCell) for row in patch.rows for cell in row.cells
        )
        return PatchRecord(
            id=file_path.stem,
            name=display_name,
            source=source,
            path=str(file_path),
            num_rows=patch.num_rows,
            num_cols=patch.num_cols,
            delimiter=patch.delimiter,
            has_cables=has_cables,
            has_shaping=patch.has_shaping,
            knitting_mode=patch.knitting_mode,
            bottom_edge=patch.bottom_edge,
            top_edge=patch.top_edge,
            crown_gather=patch.crown_gather,
            row_live_counts=list(patch.row_live_counts),
            content_hash=patch_content_hash(patch),
            grid=grid,
            csv_text=grid_to_csv(
                grid,
                name=display_name if header_name else None,
                knitting_mode=patch.knitting_mode,
                bottom_edge=patch.bottom_edge,
                top_edge=patch.top_edge,
            ),
        )

    def _read_dir(self, directory: Path, source: Literal["preset", "user"]) -> list[PatchRecord]:
        if not directory.is_dir():
            return []
        records: list[PatchRecord] = []
        for file_path in sorted(directory.iterdir()):
            if not file_path.is_file() or file_path.suffix.lower() not in (".csv", ".tsv", ".txt"):
                continue
            records.append(self._build_record(file_path, source))
        return records

    def list_patches(self) -> list[PatchRecord]:
        """List all user-saved patches followed by built-in preset patches."""
        user_patches = self._read_dir(self.user_dir, "user")
        presets = self._read_dir(self.presets_dir, "preset")
        return [*user_patches, *presets]

    def get_patch(
        self,
        patch_id: str,
        *,
        source: Literal["preset", "user"] | None = None,
    ) -> PatchRecord:
        """Fetch a patch record by id (prefers user library if `source` is omitted)."""
        for rec in self.list_patches():
            if rec.id == patch_id and (source is None or rec.source == source):
                return rec
        raise KeyError(f"Patch '{patch_id}' not found.")

    def load_patch(
        self,
        patch_id: str,
        *,
        source: Literal["preset", "user"] | None = None,
    ) -> Patch:
        """Load and parse a `Patch` domain model from user or preset directories."""
        rec = self.get_patch(patch_id, source=source)
        return parse_patch_file(rec.path, name=rec.id)

    def _existing_ids(self) -> tuple[set[str], set[str]]:
        user_ids = {rec.id for rec in self._read_dir(self.user_dir, "user")}
        preset_ids = {rec.id for rec in self._read_dir(self.presets_dir, "preset")}
        return user_ids, preset_ids

    def generate_unique_user_id(
        self,
        hint: str | None = None,
        *,
        fallback_prefix: str = "my_patch",
    ) -> str:
        """Generate a unique filesystem-safe user patch ID without colliding with presets/users."""
        user_ids, preset_ids = self._existing_ids()
        taken = user_ids | preset_ids
        base = _slugify(hint or "", default=fallback_prefix)
        if base in preset_ids:
            base = f"{base}_custom"
        if base not in taken:
            return base
        idx = 2
        while f"{base}_{idx}" in taken:
            idx += 1
        return f"{base}_{idx}"

    def validate_patch(
        self,
        *,
        grid: Sequence[Sequence[str]] | None = None,
        csv_text: str | None = None,
        name: str | None = None,
        knitting_mode: KnittingMode | None = None,
        crown_gather: bool | None = None,
        bottom_edge: BottomEdgeMode | None = None,
        top_edge: TopEdgeMode | None = None,
    ) -> tuple[Patch, list[list[str]], str, str]:
        """Validate raw grid or CSV text and return `(Patch, grid, csv_text, content_hash)`."""
        return parse_grid_or_csv(
            grid=grid,
            csv_text=csv_text,
            name=name,
            knitting_mode=knitting_mode,
            crown_gather=crown_gather,
            bottom_edge=bottom_edge,
            top_edge=top_edge,
        )

    def save_user_patch(
        self,
        *,
        grid: Sequence[Sequence[str]] | None = None,
        csv_text: str | None = None,
        name: str | None = None,
        patch_id: str | None = None,
        overwrite: bool = True,
        knitting_mode: KnittingMode | None = None,
        crown_gather: bool | None = None,
        bottom_edge: BottomEdgeMode | None = None,
        top_edge: TopEdgeMode | None = None,
    ) -> PatchRecord:
        """Validate and persist a knitting chart CSV into `user_dir`."""
        patch, canonical_grid, _, content_hash = parse_grid_or_csv(
            grid=grid,
            csv_text=csv_text,
            name=name,
            knitting_mode=knitting_mode,
            crown_gather=crown_gather,
            bottom_edge=bottom_edge,
            top_edge=top_edge,
        )

        explicit_id = patch_id.strip() if isinstance(patch_id, str) else ""
        if explicit_id:
            slug = _slugify(explicit_id)
            if not _SLUG_RE.match(slug):
                raise ValueError(f"Invalid patch id '{explicit_id}'.")
        else:
            slug = self.generate_unique_user_id(name)

        display_name = (name or "").strip() or slug
        self.user_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.user_dir / f"{slug}.csv"
        if out_path.exists() and not overwrite:
            raise FileExistsError(f"User patch '{slug}' already exists at {out_path}.")

        canonical_csv = grid_to_csv(
            canonical_grid,
            name=display_name,
            knitting_mode=patch.knitting_mode,
            bottom_edge=patch.bottom_edge,
            top_edge=patch.top_edge,
        )
        out_path.write_text(canonical_csv, encoding="utf-8")

        has_cables = any(
            isinstance(cell, CableStartCell) for row in patch.rows for cell in row.cells
        )
        return PatchRecord(
            id=slug,
            name=display_name,
            source="user",
            path=str(out_path),
            num_rows=patch.num_rows,
            num_cols=patch.num_cols,
            delimiter=",",
            has_cables=has_cables,
            has_shaping=patch.has_shaping,
            knitting_mode=patch.knitting_mode,
            bottom_edge=patch.bottom_edge,
            top_edge=patch.top_edge,
            crown_gather=patch.crown_gather,
            row_live_counts=list(patch.row_live_counts),
            content_hash=content_hash,
            grid=canonical_grid,
            csv_text=canonical_csv,
        )

    def delete_user_patch(self, patch_id: str) -> None:
        """Delete a user-saved patch from `user_dir` (built-in presets are read-only)."""
        slug = _slugify(patch_id)
        for ext in (".csv", ".tsv", ".txt"):
            candidate = self.user_dir / f"{slug}{ext}"
            if candidate.is_file():
                candidate.unlink()
                return
        for rec in self._read_dir(self.presets_dir, "preset"):
            if rec.id == patch_id:
                raise PermissionError(f"Built-in preset patch '{patch_id}' is read-only.")
        raise KeyError(f"User patch '{patch_id}' not found.")
