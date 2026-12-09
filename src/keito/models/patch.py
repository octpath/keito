"""Domain models for knitting patches (SPEC.md Section 3 + Phase 3-2 JIS shaping & circular)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

KnittingMode = Literal["flat", "circular"]
BottomEdgeMode = Literal["open", "cast_on"]
TopEdgeMode = Literal["open", "bind_off", "crown_gather"]


class BasicStitch(StrEnum):
    """Single-cell and multi-stitch-increase symbols viewed from the Right Side (RS).

    Tier 1: k, p, kt, pt, sl, fl
    Tier 2: mb (bobble / knot placeholder slot)
    Phase 3-2:
    - No-stitch mask: `.` (0 -> 0)
    - Knit decreases (2->1, 3->1): k2tog, skp, cdd, k3tog, sk2p
    - Purl decreases (2->1, 3->1): p2tog, ssp, p3tog_c, p3tog, sssp
    - 0->1 increases / yarn-over: yo, m1r, m1l, m1rp, m1lp, m1_loop
    - 1->2 / 1->3 multi-column increases (anchor + `_` continuations):
      inc_r, inc_l, pinc_r, pinc_l, inc3
    """

    # Core stitches (1 -> 1)
    K = "k"
    P = "p"
    KT = "kt"
    PT = "pt"
    SL = "sl"
    FL = "fl"
    MB = "mb"

    # No-stitch masked cell (0 -> 0)
    NO_STITCH = "."

    # Knit decreases (RS knit orientation; JIS naming by which stitch overlaps on top/+Z)
    K2TOG = "k2tog"  # 左上2目一度 (2 -> 1): left parent in front (+Z), leans /
    SKP = "skp"  # 右上2目一度 (2 -> 1): right parent in front (+Z), leans \ (alias: ssk)
    CDD = "cdd"  # 中上3目一度 (3 -> 1): center parent in front (+Z), vertical
    K3TOG = "k3tog"  # 左上3目一度 (3 -> 1): leftmost parent in front (+Z), leans /
    SK2P = "sk2p"  # 右上3目一度 (3 -> 1): rightmost parent in front (+Z), leans \

    # Purl decreases (RS purl bump orientation)
    P2TOG = "p2tog"  # 裏目の左上2目一度 (2 -> 1)
    SSP = "ssp"  # 裏目の右上2目一度 (2 -> 1)
    P3TOG_C = "p3tog_c"  # 裏目の中上3目一度 (3 -> 1)
    P3TOG = "p3tog"  # 裏目の左上3目一度 (3 -> 1)
    SSSP = "sssp"  # 裏目の右上3目一度 (3 -> 1)

    # 0 -> 1 increases & yarn-over
    YO = "yo"  # かけ目 (open eyelet, 0 -> 1)
    M1R = "m1r"  # 右ねじり増し目 (closed twisted bar inc, 0 -> 1)
    M1L = "m1l"  # 左ねじり増し目 (closed twisted bar inc, 0 -> 1)
    M1RP = "m1rp"  # 裏目の右ねじり増し目 (0 -> 1)
    M1LP = "m1lp"  # 裏目の左ねじり増し目 (0 -> 1)
    M1_LOOP = "m1_loop"  # 巻き増し目 (e-loop inc, 0 -> 1)

    # 1 -> 2 / 1 -> 3 multi-column increases (span = 2 or 3 with trailing `_`)
    INC_R = "inc_r"  # 右増し目 (1 -> 2, span 2)
    INC_L = "inc_l"  # 左増し目 (1 -> 2, span 2)
    PINC_R = "pinc_r"  # 裏目の右増し目 (1 -> 2, span 2)
    PINC_L = "pinc_l"  # 裏目の左増し目 (1 -> 2, span 2)
    INC3 = "inc3"  # 1目から3目編み出し (1 -> 3, span 3)


@dataclass(frozen=True)
class StitchSpec:
    """Unified consumption, production, span, and RS-sign specification for a stitch symbol."""

    consume: int
    produce: int
    span_width: int
    rs_sign: int  # +1 knit-family, -1 purl-family, 0 neutral/none


STITCH_SPECS: dict[BasicStitch, StitchSpec] = {
    BasicStitch.K: StitchSpec(1, 1, 1, 1),
    BasicStitch.P: StitchSpec(1, 1, 1, -1),
    BasicStitch.KT: StitchSpec(1, 1, 1, 1),
    BasicStitch.PT: StitchSpec(1, 1, 1, -1),
    BasicStitch.SL: StitchSpec(1, 1, 1, 0),
    BasicStitch.FL: StitchSpec(1, 1, 1, 0),
    BasicStitch.MB: StitchSpec(1, 1, 1, 1),
    BasicStitch.NO_STITCH: StitchSpec(0, 0, 1, 0),
    # Knit decreases
    BasicStitch.K2TOG: StitchSpec(2, 1, 1, 1),
    BasicStitch.SKP: StitchSpec(2, 1, 1, 1),
    BasicStitch.CDD: StitchSpec(3, 1, 1, 1),
    BasicStitch.K3TOG: StitchSpec(3, 1, 1, 1),
    BasicStitch.SK2P: StitchSpec(3, 1, 1, 1),
    # Purl decreases
    BasicStitch.P2TOG: StitchSpec(2, 1, 1, -1),
    BasicStitch.SSP: StitchSpec(2, 1, 1, -1),
    BasicStitch.P3TOG_C: StitchSpec(3, 1, 1, -1),
    BasicStitch.P3TOG: StitchSpec(3, 1, 1, -1),
    BasicStitch.SSSP: StitchSpec(3, 1, 1, -1),
    # 0 -> 1 increases & yarn-over
    BasicStitch.YO: StitchSpec(0, 1, 1, 1),
    BasicStitch.M1R: StitchSpec(0, 1, 1, 1),
    BasicStitch.M1L: StitchSpec(0, 1, 1, 1),
    BasicStitch.M1RP: StitchSpec(0, 1, 1, -1),
    BasicStitch.M1LP: StitchSpec(0, 1, 1, -1),
    BasicStitch.M1_LOOP: StitchSpec(0, 1, 1, 1),
    # 1 -> 2 / 1 -> 3 multi-column increases
    BasicStitch.INC_R: StitchSpec(1, 2, 2, 1),
    BasicStitch.INC_L: StitchSpec(1, 2, 2, 1),
    BasicStitch.PINC_R: StitchSpec(1, 2, 2, -1),
    BasicStitch.PINC_L: StitchSpec(1, 2, 2, -1),
    BasicStitch.INC3: StitchSpec(1, 3, 3, 1),
}

STITCH_ALIASES: dict[str, BasicStitch] = {
    "ssk": BasicStitch.SKP,
}

DECREASE_STITCHES: frozenset[BasicStitch] = frozenset(
    {
        BasicStitch.K2TOG,
        BasicStitch.SKP,
        BasicStitch.CDD,
        BasicStitch.K3TOG,
        BasicStitch.SK2P,
        BasicStitch.P2TOG,
        BasicStitch.SSP,
        BasicStitch.P3TOG_C,
        BasicStitch.P3TOG,
        BasicStitch.SSSP,
    }
)

ZERO_TO_ONE_INCREASES: frozenset[BasicStitch] = frozenset(
    {
        BasicStitch.YO,
        BasicStitch.M1R,
        BasicStitch.M1L,
        BasicStitch.M1RP,
        BasicStitch.M1LP,
        BasicStitch.M1_LOOP,
    }
)

MULTI_SPAN_INCREASES: frozenset[BasicStitch] = frozenset(
    {
        BasicStitch.INC_R,
        BasicStitch.INC_L,
        BasicStitch.PINC_R,
        BasicStitch.PINC_L,
        BasicStitch.INC3,
    }
)

CABLE_ALLOWED_STITCHES: frozenset[BasicStitch] = frozenset(
    {
        BasicStitch.K,
        BasicStitch.P,
        BasicStitch.KT,
        BasicStitch.PT,
        BasicStitch.SL,
        BasicStitch.FL,
    }
)


def get_stitch_spec(stitch: BasicStitch) -> StitchSpec:
    """Return `(consume, produce, span_width, rs_sign)` for any `BasicStitch`."""
    return STITCH_SPECS[stitch]


class CableDirection(StrEnum):
    """Crossing orientation viewed from the Right Side (RS)."""

    LEFT = "CL"  # Left-leaning crossing: bundle moving left passes in front.
    RIGHT = "CR"  # Right-leaning crossing: bundle moving right passes in front.


class CableLayer(StrEnum):
    """Depth ordering of a bundle within a cable crossing (RS view)."""

    FRONT = "front"
    MIDDLE = "middle"
    BACK = "back"


class CableStitchMapping(BaseModel):
    """1-to-1 stitch correspondence across a cable crossing.

    Offsets are 0-based relative to the cable's leftmost column.
    """

    model_config = ConfigDict(frozen=True)

    source_offset: int = Field(ge=0)
    target_offset: int = Field(ge=0)
    stitch: BasicStitch
    layer: CableLayer


class CableOperation(BaseModel):
    """Multi-cell cable crossing such as CL(kk/kk), CR(p/kk), or CL(kk/p/kk).

    Specification (SPEC.md Section 3.2, Japanese RS-view knitting chart convention):
    `bundles` are ALWAYS written in **resulting left-to-right order on the current row (RS)**:
    - 2-bundle `(A, B)`:
      - `CL(A/B)` (left-leaning / 左上交差): `A` ends up on the left by crossing IN FRONT (`+Z`)
        from the right-side source columns; `B` ends up on the right by crossing BEHIND (`-Z`)
        from the left-side source columns. Example: `CL(kk/p)` -> resulting `k, k, p` on this row.
      - `CR(A/B)` (right-leaning / 右上交差): `B` ends up on the right by crossing IN FRONT (`+Z`)
        from the left-side source columns; `A` ends up on the left by crossing BEHIND (`-Z`)
        from the right-side source columns. Example: `CR(p/kk)` -> resulting `p, k, k` on this row.
    - 3-bundle `(A, C, B)`:
      - `C` remains in the middle layer (`MIDDLE`), while `A` (`CL` front / `CR` back) and
        `B` (`CR` front / `CL` back) cross in front of and behind `C`.
    """

    model_config = ConfigDict(frozen=True)

    direction: CableDirection
    bundles: tuple[tuple[BasicStitch, ...], ...]
    raw: str

    @field_validator("bundles")
    @classmethod
    def _validate_bundles(
        cls, bundles: tuple[tuple[BasicStitch, ...], ...]
    ) -> tuple[tuple[BasicStitch, ...], ...]:
        if len(bundles) not in (2, 3):
            raise ValueError(f"Cable must have 2 or 3 bundles, got {len(bundles)}.")
        for idx, bundle in enumerate(bundles):
            if not bundle:
                raise ValueError(f"Cable bundle #{idx + 1} must not be empty.")
            for st in bundle:
                if st not in CABLE_ALLOWED_STITCHES:
                    raise ValueError(f"Stitch '{st.value}' is not supported inside a cable bundle.")
        return bundles

    @property
    def width(self) -> int:
        """Total number of stitch columns occupied by this cable."""
        return sum(len(b) for b in self.bundles)

    @property
    def is_three_way(self) -> bool:
        """Whether this cable has a central fixed bundle."""
        return len(self.bundles) == 3

    @property
    def left_bundle(self) -> tuple[BasicStitch, ...]:
        return self.bundles[0]

    @property
    def center_bundle(self) -> tuple[BasicStitch, ...] | None:
        return self.bundles[1] if len(self.bundles) == 3 else None

    @property
    def right_bundle(self) -> tuple[BasicStitch, ...]:
        return self.bundles[-1]

    def stitch_mappings(self) -> tuple[CableStitchMapping, ...]:
        """Compute the 1-to-1 stitch movement and depth ordering for this cable."""
        left = self.left_bundle
        center = self.center_bundle or ()
        right = self.right_bundle

        left_layer = CableLayer.FRONT if self.direction is CableDirection.LEFT else CableLayer.BACK
        right_layer = CableLayer.BACK if self.direction is CableDirection.LEFT else CableLayer.FRONT

        mappings: list[CableStitchMapping] = []

        left_src_start = len(right) + len(center)
        for i, st in enumerate(left):
            mappings.append(
                CableStitchMapping(
                    source_offset=left_src_start + i,
                    target_offset=i,
                    stitch=st,
                    layer=left_layer,
                )
            )

        center_src_start = len(right)
        center_tgt_start = len(left)
        for i, st in enumerate(center):
            mappings.append(
                CableStitchMapping(
                    source_offset=center_src_start + i,
                    target_offset=center_tgt_start + i,
                    stitch=st,
                    layer=CableLayer.MIDDLE,
                )
            )

        right_tgt_start = len(left) + len(center)
        for i, st in enumerate(right):
            mappings.append(
                CableStitchMapping(
                    source_offset=i,
                    target_offset=right_tgt_start + i,
                    stitch=st,
                    layer=right_layer,
                )
            )

        return tuple(mappings)


class BasicStitchCell(BaseModel):
    """A single-column stitch cell (basic, no-stitch `.`, decrease, or 0->1 increase)."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["stitch"] = "stitch"
    stitch: BasicStitch
    row: int = Field(ge=1)
    col: int = Field(ge=1)
    source_line: int = Field(ge=1)

    @property
    def consume(self) -> int:
        return STITCH_SPECS[self.stitch].consume

    @property
    def produce(self) -> int:
        return STITCH_SPECS[self.stitch].produce

    @property
    def span_width(self) -> int:
        return 1


class CableStartCell(BaseModel):
    """Leftmost cell of a multi-column cable operation."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["cable_start"] = "cable_start"
    cable: CableOperation
    row: int = Field(ge=1)
    col: int = Field(ge=1)
    source_line: int = Field(ge=1)

    @property
    def consume(self) -> int:
        return self.cable.width

    @property
    def produce(self) -> int:
        return self.cable.width

    @property
    def span_width(self) -> int:
        return self.cable.width


class CableContinuationCell(BaseModel):
    """Horizontal continuation placeholder (`_` or legacy `.`) owned by a preceding cable."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["cable_continuation"] = "cable_continuation"
    cable_start_col: int = Field(ge=1)
    offset: int = Field(ge=1)
    placeholder: Literal["_", "."]
    row: int = Field(ge=1)
    col: int = Field(ge=1)
    source_line: int = Field(ge=1)

    @property
    def consume(self) -> int:
        return 0

    @property
    def produce(self) -> int:
        return 0

    @property
    def span_width(self) -> int:
        return 0


class IncreaseStartCell(BaseModel):
    """Leftmost cell of a multi-column 1->2 or 1->3 knitted increase (`inc_r`, `inc3`, etc.)."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["increase_start"] = "increase_start"
    stitch: BasicStitch
    row: int = Field(ge=1)
    col: int = Field(ge=1)
    source_line: int = Field(ge=1)

    @field_validator("stitch")
    @classmethod
    def _validate_multi_increase(cls, stitch: BasicStitch) -> BasicStitch:
        if stitch not in MULTI_SPAN_INCREASES:
            raise ValueError(f"Stitch '{stitch.value}' is not a multi-column increase.")
        return stitch

    @property
    def consume(self) -> int:
        return STITCH_SPECS[self.stitch].consume

    @property
    def produce(self) -> int:
        return STITCH_SPECS[self.stitch].produce

    @property
    def span_width(self) -> int:
        return STITCH_SPECS[self.stitch].span_width


class IncreaseContinuationCell(BaseModel):
    """Horizontal continuation placeholder (`_`) owned by a preceding multi-column increase."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["increase_continuation"] = "increase_continuation"
    increase_start_col: int = Field(ge=1)
    offset: int = Field(ge=1)
    placeholder: Literal["_"] = "_"
    row: int = Field(ge=1)
    col: int = Field(ge=1)
    source_line: int = Field(ge=1)

    @property
    def consume(self) -> int:
        return 0

    @property
    def produce(self) -> int:
        return 0

    @property
    def span_width(self) -> int:
        return 0


PatchCell = Annotated[
    BasicStitchCell
    | CableStartCell
    | CableContinuationCell
    | IncreaseStartCell
    | IncreaseContinuationCell,
    Field(discriminator="kind"),
]


class PatchRow(BaseModel):
    """One horizontal knitting row (course), indexed 1-based from bottom to top."""

    model_config = ConfigDict(frozen=True)

    row_number: int = Field(ge=1)
    source_line: int = Field(ge=1)
    cells: tuple[PatchCell, ...]

    @property
    def width(self) -> int:
        return len(self.cells)

    @property
    def consumed_count(self) -> int:
        return sum(cell.consume for cell in self.cells)

    @property
    def produced_count(self) -> int:
        return sum(cell.produce for cell in self.cells)

    @property
    def is_rs_working_row(self) -> bool:
        """In flat knitting, odd rows are worked on the Right Side (RS), even on WS."""
        return self.row_number % 2 == 1


class Patch(BaseModel):
    """Validated knitting patch supporting shaping (decreases/increases/no-stitch) and circular.

    `rows` is stored in knitting order:
    - `rows[0]` is Row 1 (bottom-most line of the chart file).
    - `rows[-1]` is Row H (top-most line of the chart file).
    All symbols represent stitch appearance viewed from the Right Side (RS).
    """

    model_config = ConfigDict(frozen=True)

    rows: tuple[PatchRow, ...]
    name: str | None = None
    delimiter: Literal[",", "\t", "whitespace"] | None = None
    knitting_mode: KnittingMode = "flat"
    bottom_edge: BottomEdgeMode = "open"
    top_edge: TopEdgeMode = "open"
    crown_gather: bool = False

    @model_validator(mode="before")
    @classmethod
    def _sync_edge_and_crown_fields(cls, data: Any) -> Any:
        """Keep `top_edge` and legacy `crown_gather` in strict sync."""
        if not isinstance(data, dict):
            return data
        out = dict(data)
        has_top = "top_edge" in out and out["top_edge"] is not None
        has_crown = "crown_gather" in out and out["crown_gather"] is not None
        if has_top and has_crown:
            top_val = out["top_edge"]
            crown_val = bool(out["crown_gather"])
            if top_val == "crown_gather" and not crown_val:
                raise ValueError("Conflicting top_edge='crown_gather' and crown_gather=False.")
            if top_val != "crown_gather" and crown_val:
                raise ValueError(f"Conflicting top_edge='{top_val}' and crown_gather=True.")
        elif has_top:
            out["crown_gather"] = out["top_edge"] == "crown_gather"
        elif has_crown:
            out["top_edge"] = "crown_gather" if bool(out["crown_gather"]) else "open"
        return out

    @field_validator("rows")
    @classmethod
    def _validate_non_empty_rectangular(cls, rows: tuple[PatchRow, ...]) -> tuple[PatchRow, ...]:
        if not rows:
            raise ValueError("Patch must contain at least one row.")
        expected_width = rows[0].width
        if expected_width == 0:
            raise ValueError("Patch rows must contain at least one column.")
        for row in rows:
            if row.width != expected_width:
                raise ValueError(
                    f"Row {row.row_number} has {row.width} columns, expected {expected_width}."
                )
        return rows

    @model_validator(mode="after")
    def _validate_stitch_flow_and_mode(self) -> Patch:
        if (self.crown_gather or self.top_edge == "crown_gather") and (
            self.knitting_mode != "circular"
        ):
            raise ValueError(
                "top_edge='crown_gather' (crown_gather=True) requires knitting_mode='circular'."
            )
        for idx, row in enumerate(self.rows):
            if row.produced_count < 1:
                raise ValueError(f"Row {row.row_number} must produce at least 1 live stitch.")
            if idx > 0:
                prev_prod = self.rows[idx - 1].produced_count
                if row.consumed_count != prev_prod:
                    raise ValueError(
                        f"Row {row.row_number} consumes {row.consumed_count} stitch(es), "
                        f"but Row {row.row_number - 1} produced {prev_prod} stitch(es)."
                    )
        return self

    @property
    def num_rows(self) -> int:
        return len(self.rows)

    @property
    def num_cols(self) -> int:
        return self.rows[0].width

    @property
    def shape(self) -> tuple[int, int]:
        """Return `(num_rows, num_cols)`."""
        return (self.num_rows, self.num_cols)

    @property
    def row_live_counts(self) -> tuple[int, ...]:
        """Number of live produced stitches on each row from Row 1 to Row H."""
        return tuple(row.produced_count for row in self.rows)

    @property
    def has_shaping(self) -> bool:
        """True if any cell is a decrease, increase, yarn-over, or no-stitch mask."""
        for row in self.rows:
            for cell in row.cells:
                if isinstance(cell, IncreaseStartCell):
                    return True
                if isinstance(cell, BasicStitchCell) and (
                    cell.stitch is BasicStitch.NO_STITCH
                    or cell.stitch in DECREASE_STITCHES
                    or cell.stitch in ZERO_TO_ONE_INCREASES
                ):
                    return True
        return False

    def get_row(self, row_number: int) -> PatchRow:
        """Fetch a row by 1-based knitting row number (1 = bottom row)."""
        if not (1 <= row_number <= self.num_rows):
            raise IndexError(f"Row {row_number} out of range 1..{self.num_rows}.")
        return self.rows[row_number - 1]

    def get_cell(self, row_number: int, col_number: int) -> PatchCell:
        """Fetch a cell by 1-based knitting coordinates `(row, col)`."""
        row = self.get_row(row_number)
        if not (1 <= col_number <= self.num_cols):
            raise IndexError(f"Column {col_number} out of range 1..{self.num_cols}.")
        return row.cells[col_number - 1]

    def iter_rows_bottom_to_top(self) -> Iterator[PatchRow]:
        """Iterate rows in knitting order (Row 1 -> Row H)."""
        yield from self.rows

    def iter_rows_top_to_bottom(self) -> Iterator[PatchRow]:
        """Iterate rows in visual chart order (Row H -> Row 1)."""
        yield from reversed(self.rows)
