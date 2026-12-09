"""Unit tests for KEITO knitting patch models, parser, and validator."""

from __future__ import annotations

from pathlib import Path

import pytest

from keito.models.patch import (
    BasicStitch,
    BasicStitchCell,
    CableContinuationCell,
    CableDirection,
    CableLayer,
    CableStartCell,
    IncreaseContinuationCell,
    IncreaseStartCell,
)
from keito.parsers import PatchParseError, parse_patch_file, parse_patch_text, validate_patch_text

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples" / "patches"


class TestPatchParserValid:
    def test_spec_sample_csv_bottom_up_coordinates(self) -> None:
        text = """\
# SPEC.md 3.3 sample
p, p, k,         k, k, k, p, p
p, p, k,         k, k, k, p, p
p, p, CL(kk/kk), _, _, _, p, p
p, p, k,         k, k, k, p, p
p, p, k,         k, k, k, p, p
p, p, k,         k, k, k, p, p
"""
        patch = parse_patch_text(text, name="spec_sample")
        assert patch.shape == (6, 8)
        assert patch.delimiter == ","
        assert patch.name == "spec_sample"

        # Bottom-most data line (line 7) is Row 1 (odd -> RS working row).
        row1 = patch.get_row(1)
        assert row1.row_number == 1
        assert row1.source_line == 7
        assert row1.is_rs_working_row is True
        assert isinstance(row1.cells[0], BasicStitchCell)
        assert row1.cells[0].stitch is BasicStitch.P

        # Cable is on file line 4 -> knitting Row 4 (even -> WS working row).
        row4 = patch.get_row(4)
        assert row4.row_number == 4
        assert row4.source_line == 4
        assert row4.is_rs_working_row is False

        cable_cell = patch.get_cell(4, 3)
        assert isinstance(cable_cell, CableStartCell)
        assert cable_cell.cable.direction is CableDirection.LEFT
        assert cable_cell.cable.width == 4
        assert cable_cell.cable.left_bundle == (BasicStitch.K, BasicStitch.K)
        assert cable_cell.cable.right_bundle == (BasicStitch.K, BasicStitch.K)
        assert cable_cell.cable.center_bundle is None

        for offset, col in enumerate((4, 5, 6), start=1):
            cont = patch.get_cell(4, col)
            assert isinstance(cont, CableContinuationCell)
            assert cont.cable_start_col == 3
            assert cont.offset == offset
            assert cont.placeholder == "_"

    def test_tsv_and_whitespace_delimiters_and_dot_placeholder(self) -> None:
        tsv = "k\tkt\tpt\tsl\tmb\nCR(p/kk)\t.\t.\tp\tk\n"
        patch_tsv = parse_patch_text(tsv)
        assert patch_tsv.delimiter == "\t"
        assert patch_tsv.shape == (2, 5)
        assert [c.stitch for c in patch_tsv.get_row(2).cells if isinstance(c, BasicStitchCell)] == [
            BasicStitch.K,
            BasicStitch.KT,
            BasicStitch.PT,
            BasicStitch.SL,
            BasicStitch.MB,
        ]
        cont = patch_tsv.get_cell(1, 2)
        assert isinstance(cont, CableContinuationCell)
        assert cont.placeholder == "."

        ws = "p CL(kt/p) _ k\np k        p k\n"
        patch_ws = parse_patch_text(ws)
        assert patch_ws.delimiter == "whitespace"
        assert patch_ws.shape == (2, 4)
        c2 = patch_ws.get_cell(2, 2)
        assert isinstance(c2, CableStartCell)
        assert c2.cable.left_bundle == (BasicStitch.KT,)
        assert c2.cable.right_bundle == (BasicStitch.P,)

    def test_utf8_bom_and_blank_lines_preserved_line_numbers(self) -> None:
        text = "\ufeff\n# header\n\nk, p\np, k\n"
        patch = parse_patch_text(text)
        assert patch.shape == (2, 2)
        assert patch.get_row(2).source_line == 4
        assert patch.get_row(1).source_line == 5
        assert [r.row_number for r in patch.iter_rows_bottom_to_top()] == [1, 2]
        assert [r.row_number for r in patch.iter_rows_top_to_bottom()] == [2, 1]

    def test_cable_stitch_mappings_2_bundle_and_3_bundle(self) -> None:
        # CR(p/kk): 2 knit stitches move right in front from source [0, 1] -> target [1, 2];
        # 1 purl stitch moves left in back from source [2] -> target [0].
        patch_cr = parse_patch_text("CR(p/kk), _, _")
        cell_cr = patch_cr.get_cell(1, 1)
        assert isinstance(cell_cr, CableStartCell)
        mappings_cr = cell_cr.cable.stitch_mappings()
        assert [(m.source_offset, m.target_offset, m.stitch, m.layer) for m in mappings_cr] == [
            (2, 0, BasicStitch.P, CableLayer.BACK),
            (0, 1, BasicStitch.K, CableLayer.FRONT),
            (1, 2, BasicStitch.K, CableLayer.FRONT),
        ]

        # CL(kk/p/kk): left kk from [3, 4] -> [0, 1] FRONT; center p [2] -> [2] MIDDLE;
        # right kk from [0, 1] -> [3, 4] BACK.
        patch_3way = parse_patch_text("CL(kk/p/kk), _, _, _, _")
        cell_3way = patch_3way.get_cell(1, 1)
        assert isinstance(cell_3way, CableStartCell)
        assert cell_3way.cable.is_three_way is True
        assert cell_3way.cable.width == 5
        mappings_3 = cell_3way.cable.stitch_mappings()
        assert [(m.source_offset, m.target_offset, m.stitch, m.layer) for m in mappings_3] == [
            (3, 0, BasicStitch.K, CableLayer.FRONT),
            (4, 1, BasicStitch.K, CableLayer.FRONT),
            (2, 2, BasicStitch.P, CableLayer.MIDDLE),
            (0, 3, BasicStitch.K, CableLayer.BACK),
            (1, 4, BasicStitch.K, CableLayer.BACK),
        ]

    def test_complex_twisted_and_slipped_cable_tokenization(self) -> None:
        patch = parse_patch_text("CR(ptkt/slk), _, _, _")
        cell = patch.get_cell(1, 1)
        assert isinstance(cell, CableStartCell)
        assert cell.cable.left_bundle == (BasicStitch.PT, BasicStitch.KT)
        assert cell.cable.right_bundle == (BasicStitch.SL, BasicStitch.K)
        assert cell.cable.width == 4


class TestPatchParserValidationErrors:
    def test_empty_or_comments_only_raises(self) -> None:
        with pytest.raises(PatchParseError) as exc_info:
            parse_patch_text("# only a comment\n   \n")
        assert exc_info.value.code == "EMPTY_PATCH"
        assert exc_info.value.line == 1

    def test_column_count_mismatch_reports_line_and_row(self) -> None:
        text = "k, k, k, k\nk, k, k\nk, k, k, k\n"
        with pytest.raises(PatchParseError) as exc_info:
            parse_patch_text(text)
        err = exc_info.value
        assert err.code == "COLUMN_COUNT_MISMATCH"
        assert err.line == 2
        assert err.row == 2
        assert "3 column(s), expected 4" in str(err)

    def test_cable_too_few_placeholders(self) -> None:
        text = (
            "p, k, k, k, k, p\n"
            "p, CL(kk/kk), _, _, k, p\n"  # only 2 '_' instead of 3
        )
        with pytest.raises(PatchParseError) as exc_info:
            parse_patch_text(text)
        err = exc_info.value
        assert err.code == "CABLE_TOO_FEW_PLACEHOLDERS"
        assert err.line == 2
        assert err.row == 1
        assert err.col == 2

    def test_cable_too_many_placeholders(self) -> None:
        text = (
            "p, k, k, k, k, p\n"
            "p, CL(kk/kk), _, _, _, _\n"  # 4 '_' instead of 3
        )
        with pytest.raises(PatchParseError) as exc_info:
            parse_patch_text(text)
        err = exc_info.value
        assert err.code == "CABLE_TOO_MANY_PLACEHOLDERS"
        assert err.line == 2
        assert err.row == 1
        assert err.col == 6

    def test_cable_overflow_past_row_end(self) -> None:
        text = "p, p, k, k\np, p, CL(kk/kk), _\n"
        with pytest.raises(PatchParseError) as exc_info:
            parse_patch_text(text)
        err = exc_info.value
        assert err.code == "CABLE_OVERFLOW"
        assert err.line == 2
        assert err.row == 1
        assert err.col == 3

    def test_orphan_placeholder(self) -> None:
        text = "k, _, k\n"
        with pytest.raises(PatchParseError) as exc_info:
            parse_patch_text(text)
        err = exc_info.value
        assert err.code == "ORPHAN_PLACEHOLDER"
        assert err.line == 1
        assert err.row == 1
        assert err.col == 2

    @pytest.mark.parametrize(
        "bad_cable",
        [
            "CL()",
            "CL(kk)",
            "CL(k/k/k/k)",
            "CL(/kk)",
            "CL(kk/)",
            "CL(kx/kk)",
            "CL(mb/kk)",
            "cl(kk/kk)",
            "CL(kk/kk",
        ],
    )
    def test_malformed_cable_syntax(self, bad_cable: str) -> None:
        issues = validate_patch_text(f"p, {bad_cable}, _, p\n")
        assert len(issues) == 1
        assert issues[0].code == "MALFORMED_CABLE"
        assert issues[0].line == 1
        assert issues[0].col == 2

    def test_unknown_symbol_and_empty_cell(self) -> None:
        with pytest.raises(PatchParseError) as exc_sym:
            parse_patch_text("k, xyz, k\n")
        assert exc_sym.value.code == "UNKNOWN_SYMBOL"
        assert exc_sym.value.col == 2

        with pytest.raises(PatchParseError) as exc_empty:
            parse_patch_text("k, , k\n")
        assert exc_empty.value.code == "EMPTY_CELL"
        assert exc_empty.value.col == 2

    def test_float_stitch_fl_parsed_standalone_and_in_cables(self) -> None:
        patch = parse_patch_text(
            "k, fl, sl, k\nk, CL(k/fl), _, k\nk, k, k, k\n",
            name="float_test",
        )
        assert patch.num_rows == 3
        assert patch.num_cols == 4
        # Top line is Row 3: col 2 = fl, col 3 = sl
        assert patch.get_cell(3, 2).stitch is BasicStitch.FL
        assert patch.get_cell(3, 3).stitch is BasicStitch.SL
        # Row 2 col 2 is CL(k/fl)
        cab = patch.get_cell(2, 2)
        assert isinstance(cab, CableStartCell)
        assert cab.cable.right_bundle == (BasicStitch.FL,)


class TestPhase32ShapingAndCircularMetadata:
    def test_all_jis_decreases_increases_and_no_stitch_parse_with_exact_conservation(self) -> None:
        # Row 1 (bottom): 12 live stitches
        # Row 2: consumes 2+2+3+2+3 = 12 -> produces 5 stitches (k2tog, ssk->skp, cdd, p2tog, sssp)
        # Row 3: consumes 5 (k, k, k, k, k) + 7 x 0->1 increases (yo, m1r, m1l, m1rp, m1lp, m1_loop)
        # Wait: let's test every single symbol cleanly in valid rows!
        text = """\
# name: JIS Full Symbol Test
# knitting_mode: flat
k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k
inc_r, _, inc_l, _, pinc_r, _, pinc_l, _, inc3, _, _, yo, m1r, m1l, m1rp, m1lp, m1_loop, .
k, k, k, k, k, ., ., ., ., ., ., ., ., ., ., ., ., .
k2tog, skp, ssk, cdd, k3tog, sk2p, p2tog, ssp, p3tog_c, p3tog, sssp, ., ., ., ., ., ., .
k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k
"""
        # Row 1: 18k -> prod 18
        # Row 2: 2+2+2+3+3+3+2+2+3+3+3 = 28 -> split into two clean balanced fixtures below!
        _ = text

        # Fixture A: All 10 decreases (+ ssk alias) balanced with `.` no-stitch cells
        # Row 1: 28 k -> prod 28; Row 2: 11 decrease cells -> cons=28, prod=11; Row 3: 11k + 17 `.`
        row1 = ", ".join(["k"] * 28)
        dec_tokens = [
            "k2tog",
            "skp",
            "ssk",
            "cdd",
            "k3tog",
            "sk2p",
            "p2tog",
            "ssp",
            "p3tog_c",
            "p3tog",
            "sssp",
        ]
        row2 = ", ".join(dec_tokens + ["."] * (28 - len(dec_tokens)))
        row3 = ", ".join(["k"] * 11 + ["."] * 17)
        patch_dec = parse_patch_text(f"{row3}\n{row2}\n{row1}\n")
        assert patch_dec.has_shaping is True
        assert patch_dec.row_live_counts == (28, 11, 11)
        # Verify ssk alias resolves to BasicStitch.SKP
        assert patch_dec.get_cell(2, 3).stitch is BasicStitch.SKP
        assert patch_dec.get_cell(2, 12).stitch is BasicStitch.NO_STITCH

        # Fixture B: All 0->1 and 1->2 / 1->3 increases balanced cleanly
        # Row 1: 5k + 12 `.` -> prod 5
        # Row 2: inc_r,_ (1->2), inc_l,_ (1->2), pinc_r,_ (1->2), pinc_l,_ (1->2), inc3,_,_ (1->3),
        #        yo, m1r, m1l, m1rp, m1lp, m1_loop (6 x 0->1) -> cons=5, prod=17 (span=17)
        # Row 3: 17k -> cons=17, prod=17
        inc_row1 = ", ".join(["k"] * 5 + ["."] * 12)
        inc_row2 = (
            "inc_r, _, inc_l, _, pinc_r, _, pinc_l, _, inc3, _, _, "
            "yo, m1r, m1l, m1rp, m1lp, m1_loop"
        )
        inc_row3 = ", ".join(["k"] * 17)
        patch_inc = parse_patch_text(f"{inc_row3}\n{inc_row2}\n{inc_row1}\n")
        assert patch_inc.has_shaping is True
        assert patch_inc.row_live_counts == (5, 17, 17)
        assert isinstance(patch_inc.get_cell(2, 1), IncreaseStartCell)
        assert isinstance(patch_inc.get_cell(2, 2), IncreaseContinuationCell)
        assert isinstance(patch_inc.get_cell(2, 9), IncreaseStartCell)
        assert patch_inc.get_cell(2, 9).produce == 3

    def test_row_stitch_count_mismatch_and_multi_inc_errors_and_headers(self) -> None:
        # Row 2 consumes 5 (k2tog + 3k), but Row 1 produced 4 -> STITCH_COUNT_MISMATCH
        with pytest.raises(PatchParseError) as exc_mis:
            parse_patch_text("k2tog, k, k, k\nk, k, k, k\n")
        assert exc_mis.value.code == "STITCH_COUNT_MISMATCH"
        assert exc_mis.value.row == 2

        # Row with all `.` -> ZERO_LIVE_STITCHES
        with pytest.raises(PatchParseError) as exc_zero:
            parse_patch_text("., ., .\nk, k, k\n")
        assert exc_zero.value.code == "ZERO_LIVE_STITCHES"

        # Multi-column increase placeholder errors
        with pytest.raises(PatchParseError) as exc_few:
            parse_patch_text("inc3, _, k, k\nk, k, ., .\n")
        assert exc_few.value.code == "INCREASE_TOO_FEW_PLACEHOLDERS"

        with pytest.raises(PatchParseError) as exc_ovf:
            parse_patch_text("k, k, inc_r\nk, k, .\n")
        assert exc_ovf.value.code == "INCREASE_OVERFLOW"

        # Circular & crown_gather headers round-trip cleanly; flat+crown_gather rejected
        circ = parse_patch_text(
            "# name: Mini Hat\n# knitting_mode: circular\n# crown_gather: true\n"
            "k, k, k, k\nk, k, k, k\n"
        )
        assert circ.name == "Mini Hat"
        assert circ.knitting_mode == "circular"
        assert circ.crown_gather is True
        assert circ.top_edge == "crown_gather"
        assert circ.bottom_edge == "open"

        with pytest.raises(PatchParseError) as exc_mode:
            parse_patch_text("# knitting_mode: flat\n# crown_gather: true\nk, k\nk, k\n")
        assert exc_mode.value.code == "INVALID_MODE_COMBINATION"

    def test_bottom_edge_and_top_edge_headers_and_crown_sync(self) -> None:
        # Flat cast_on + bind_off headers parse cleanly
        flat_fin = parse_patch_text(
            "# name: Coaster\n# bottom_edge: cast_on\n# top_edge: bind_off\nk, k, k\nk, k, k\n"
        )
        assert flat_fin.knitting_mode == "flat"
        assert flat_fin.bottom_edge == "cast_on"
        assert flat_fin.top_edge == "bind_off"
        assert flat_fin.crown_gather is False

        # Circular cast_on + top_edge: crown_gather syncs crown_gather=True
        hat = parse_patch_text(
            "# knitting_mode: circular\n# bottom_edge: cast_on\n# top_edge: crown_gather\n"
            "k, k, k, k\nk, k, k, k\n"
        )
        assert hat.bottom_edge == "cast_on"
        assert hat.top_edge == "crown_gather"
        assert hat.crown_gather is True

        # Built-in beanie preset uses cast_on + crown_gather
        beanie = parse_patch_file(EXAMPLES_DIR / "beanie_rib_crown_hat.csv")
        assert beanie.knitting_mode == "circular"
        assert beanie.bottom_edge == "cast_on"
        assert beanie.top_edge == "crown_gather"
        assert beanie.crown_gather is True

        # Conflicting top_edge & crown_gather rejected
        with pytest.raises(PatchParseError) as exc_conf:
            parse_patch_text(
                "# knitting_mode: circular\n# top_edge: bind_off\n# crown_gather: true\n"
                "k, k\nk, k\n"
            )
        assert exc_conf.value.code == "INVALID_MODE_COMBINATION"

        # Invalid header value rejected
        with pytest.raises(PatchParseError) as exc_bad:
            parse_patch_text("# bottom_edge: magic\nk, k\nk, k\n")
        assert exc_bad.value.code == "INVALID_HEADER"
