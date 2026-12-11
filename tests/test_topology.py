"""Unit & integration tests for Milestone 1-2: 3D topology generation and Plotly debug HTML."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from keito.cli import main as cli_main
from keito.models.patch import BasicStitch, CableLayer
from keito.parsers import load_yarn_file, load_yarn_yaml, parse_patch_file, parse_patch_text
from keito.render import build_topology_figure, export_topology_html
from keito.topology import (
    TopologyConfig,
    generate_topology,
    inspect_topology,
    min_non_adjacent_segment_distance,
)
from keito.topology.builder import _build_padded_grid, _compute_forward_links

REPO_ROOT = Path(__file__).resolve().parent.parent
ARAN_YARN_PATH = REPO_ROOT / "examples" / "yarns" / "wool_solid_aran.yaml"
PATCH_FILES = sorted((REPO_ROOT / "examples" / "patches").iterdir())

RELATIVE_GAUGE_MELANGE_YAML = """
schema_version: 1
id: relative_melange_dk_inline
name: Relative Gauge Melange DK
color:
  pattern: melange
  colors: ["#3B5249", "#5E7A6E", "#A7B8AE"]
  weights: [0.55, 0.30, 0.15]
  granularity: 0.35
thickness:
  diameter_mm: 2.2
gauge:
  mode: relative
  loop_length_ratio: 11.4
  aspect_ratio: 0.75
surface:
  fuzz:
    density: 0.18
    length_mm: 1.05
  luster:
    roughness: 0.72
    sheen: 0.65
  twist:
    plies: 3
    pitch_mm: 6.5
    direction: Z
    definition: 0.55
"""


@pytest.fixture(scope="module")
def aran_yarn():
    return load_yarn_file(ARAN_YARN_PATH)


@pytest.fixture(scope="module")
def melange_yarn():
    return load_yarn_yaml(RELATIVE_GAUGE_MELANGE_YAML)


class TestTopologyScaleAndPadding:
    def test_gauge_scaling_and_padding_masks(self, aran_yarn, melange_yarn) -> None:
        patch = parse_patch_text("k, p, k\np, k, p\n", name="mini")
        cfg = TopologyConfig(pad_left=2, pad_right=3, pad_bottom=1, pad_top=2, border_style="seed")
        topo = generate_topology(patch, aran_yarn, cfg)

        ng = aran_yarn.normalized_gauge
        assert topo.pitch_x == pytest.approx(ng.stitch_width_mm)
        assert topo.pitch_y == pytest.approx(ng.stitch_height_mm)
        assert topo.depth_z == pytest.approx(
            cfg.depth_z_radius_scale * aran_yarn.thickness.radius_mm
        )
        assert (topo.padded_rows, topo.padded_cols) == (2 + 1 + 2, 3 + 2 + 3)

        # Core points must have valid 1-based patch_row/patch_col and is_dummy=False.
        core_mask = ~topo.is_dummy
        assert np.any(core_mask)
        assert np.all(topo.patch_row[core_mask] >= 1)
        assert np.all(topo.patch_row[core_mask] <= patch.num_rows)
        assert np.all(topo.patch_col[core_mask] >= 1)
        assert np.all(topo.patch_col[core_mask] <= patch.num_cols)
        assert np.all(~topo.is_pinned[core_mask])

        # Dummy points have patch_row == 0 and patch_col == 0; outer ring is pinned.
        assert np.all(topo.patch_row[topo.is_dummy] == 0)
        assert np.all(topo.patch_col[topo.is_dummy] == 0)
        assert np.any(topo.is_pinned)

        # Relative-gauge yarn also generates valid positive scales.
        topo_rel = generate_topology(patch, melange_yarn)
        assert topo_rel.pitch_x > 0.0
        assert topo_rel.pitch_y > 0.0
        assert topo_rel.depth_z > 0.0

    def test_flat_knitting_alternating_x_direction_even_with_odd_bottom_padding(
        self, aran_yarn
    ) -> None:
        patch = parse_patch_text("k, k, k, k\nk, k, k, k\nk, k, k, k\n")
        for pad_bottom in (0, 1, 2):
            topo = generate_topology(
                patch,
                aran_yarn,
                TopologyConfig(pad_left=1, pad_right=1, pad_bottom=pad_bottom, pad_top=1),
            )
            for row_num in (1, 2, 3):
                idx = np.flatnonzero((~topo.is_dummy) & (topo.patch_row == row_num))
                x_start = topo.points[idx[0], 0]
                x_end = topo.points[idx[-1], 0]
                if row_num % 2 == 1:
                    assert x_end > x_start, f"Odd Row {row_num} must run +X (left -> right)"
                else:
                    assert x_end < x_start, f"Even Row {row_num} must run -X (right -> left)"


class TestKnitPurlAndSpecialStitches:
    def test_rs_knit_and_purl_z_orientation_consistent_on_odd_and_even_rows(
        self, aran_yarn
    ) -> None:
        # Col 1 is pure stockinette (k on both odd Row 1 and even Row 2).
        # Col 2 is pure reverse stockinette (p on both odd Row 1 and even Row 2).
        patch = parse_patch_text("k, p\nk, p\nk, p\n")
        topo = generate_topology(patch, aran_yarn)

        for row_num in (1, 2):
            # Knit column: lower legs (around y_row + 0.12..0.34*py) must sit on +Z (RS).
            k_idx = np.flatnonzero(
                (~topo.is_dummy) & (topo.patch_row == row_num) & (topo.patch_col == 1)
            )
            y_base = (topo.pad_bottom + row_num - 1) * topo.pitch_y
            k_pts = topo.points[k_idx]
            k_legs = k_pts[
                (k_pts[:, 1] > y_base + 0.05 * topo.pitch_y)
                & (k_pts[:, 1] < y_base + 0.45 * topo.pitch_y)
            ]
            k_feet = k_pts[k_pts[:, 1] < y_base]
            assert np.all(k_legs[:, 2] > 0.5 * topo.depth_z)
            assert np.all(k_feet[:, 2] < -0.5 * topo.depth_z)

            # Purl column: lower legs on -Z (WS), feet on +Z (RS), consistent on odd & even rows!
            p_idx = np.flatnonzero(
                (~topo.is_dummy) & (topo.patch_row == row_num) & (topo.patch_col == 2)
            )
            p_pts = topo.points[p_idx]
            p_legs = p_pts[
                (p_pts[:, 1] > y_base + 0.05 * topo.pitch_y)
                & (p_pts[:, 1] < y_base + 0.45 * topo.pitch_y)
            ]
            p_feet = p_pts[p_pts[:, 1] < y_base]
            assert np.all(p_legs[:, 2] < -0.5 * topo.depth_z)
            assert np.all(p_feet[:, 2] > 0.5 * topo.depth_z)

        diag = inspect_topology(topo)
        assert not diag.has_non_finite
        assert diag.min_non_adjacent_distance_mm > 0.3 * topo.yarn_radius_mm

    def test_twisted_slip_and_bobble_stitches_are_valid_and_collision_free(self, aran_yarn) -> None:
        patch = parse_patch_text("k,  k,  k,  k,  k\nkt, pt, sl, mb, k\nk,  p,  k,  k,  p\n")
        topo = generate_topology(patch, aran_yarn)
        diag = inspect_topology(topo)
        assert not diag.has_non_finite
        assert diag.min_non_adjacent_distance_mm > 0.25 * topo.yarn_radius_mm

        # Slip stitch at Row 2, Col 3 emits WS float points strictly on -Z.
        sl_idx = np.flatnonzero((~topo.is_dummy) & (topo.patch_row == 2) & (topo.patch_col == 3))
        assert sl_idx.size > 0
        assert all(topo.point_kind[i] == "float" for i in sl_idx)
        assert np.all(topo.points[sl_idx, 2] < -1.5 * topo.depth_z)

        # Row 1, Col 3 loop directly below `sl` must stretch upward to Row 3's crown band.
        below_sl_idx = np.flatnonzero(
            (~topo.is_dummy) & (topo.patch_row == 1) & (topo.patch_col == 3)
        )
        y_row3 = (topo.pad_bottom + 2) * topo.pitch_y
        assert np.max(topo.points[below_sl_idx, 1]) > y_row3

        # Bobble at Row 2, Col 4 creates a marker protruding forward on +Z.
        assert len(topo.bobble_markers) == 1
        marker = topo.bobble_markers[0]
        assert (marker.patch_row, marker.patch_col) == (2, 4)
        assert marker.position_mm[2] > 2.0 * topo.depth_z


class TestCableFrontBackOrdering:
    def test_cl_vs_cr_reverses_front_and_back_bundle_z_coordinates(self, aran_yarn) -> None:
        patch_cl = parse_patch_text(
            "p, k,         k, k, k, p\np, CL(kk/kk), _, _, _, p\np, k,         k, k, k, p\n"
        )
        patch_cr = parse_patch_text(
            "p, k,         k, k, k, p\np, CR(kk/kk), _, _, _, p\np, k,         k, k, k, p\n"
        )
        topo_cl = generate_topology(patch_cl, aran_yarn)
        topo_cr = generate_topology(patch_cr, aran_yarn)

        def _crossing_mean_z(topo, orig_cols: set[int]) -> float:
            idx = [
                i
                for i in range(topo.num_points)
                if topo.point_kind[i] == "cable_cross"
                and int(topo.patch_row[i]) == 1
                and int(topo.patch_col[i]) in orig_cols
            ]
            assert idx, f"Expected cable_cross points for source cols {orig_cols}"
            return float(np.mean(topo.points[idx, 2]))

        # Source cols {4, 5} move LEFT -> cols {2, 3}; source cols {2, 3} move RIGHT -> cols {4, 5}.
        # In CL: left-moving bundle ({4, 5}) is FRONT (+Z), right-moving ({2, 3}) is BACK (-Z).
        cl_left_moving_z = _crossing_mean_z(topo_cl, {4, 5})
        cl_right_moving_z = _crossing_mean_z(topo_cl, {2, 3})
        assert cl_left_moving_z > 1.5 * topo_cl.depth_z
        assert cl_right_moving_z < -1.5 * topo_cl.depth_z
        assert cl_left_moving_z > cl_right_moving_z

        # In CR: right-moving bundle ({2, 3}) is FRONT (+Z), left-moving ({4, 5}) is BACK (-Z).
        cr_left_moving_z = _crossing_mean_z(topo_cr, {4, 5})
        cr_right_moving_z = _crossing_mean_z(topo_cr, {2, 3})
        assert cr_right_moving_z > 1.5 * topo_cr.depth_z
        assert cr_left_moving_z < -1.5 * topo_cr.depth_z
        assert cr_right_moving_z > cr_left_moving_z

    def test_three_bundle_cl_and_cr_have_strict_front_middle_back_z_order(self, aran_yarn) -> None:
        for direction in ("CL", "CR"):
            patch = parse_patch_text(
                "p, k, k, p, k, k, p\n"
                f"p, {direction}(kk/p/kk), _, _, _, _, p\n"
                "p, k, k, p, k, k, p\n"
            )
            topo = generate_topology(patch, aran_yarn)
            diag = inspect_topology(topo)
            assert not diag.has_non_finite
            assert diag.min_non_adjacent_distance_mm > 0.1 * topo.yarn_radius_mm

            z_by_layer: dict[str, list[float]] = {"front": [], "middle": [], "back": []}
            for i in range(topo.num_points):
                if topo.point_kind[i] == "cable_cross" and topo.cable_layer[i] in z_by_layer:
                    z_by_layer[topo.cable_layer[i]].append(float(topo.points[i, 2]))

            assert all(z_by_layer.values())
            z_front = float(np.mean(z_by_layer["front"]))
            z_mid = float(np.mean(z_by_layer["middle"]))
            z_back = float(np.mean(z_by_layer["back"]))
            assert z_front > z_mid > z_back
            assert abs(z_mid) < 0.25 * topo.depth_z

    def test_twisted_cable_cross_has_no_penetration(self, aran_yarn) -> None:
        patch = parse_patch_text("p, kt, p, p\np, CL(kt/p), _, p\np, p, kt, p\n")
        topo = generate_topology(patch, aran_yarn)
        diag = inspect_topology(topo)
        assert not diag.has_non_finite
        assert diag.min_non_adjacent_distance_mm > 0.1 * topo.yarn_radius_mm

    def test_front_float_fl_vs_back_slip_sl_have_opposite_z_signs(self, aran_yarn) -> None:
        """Verify `fl` floats on RS (+Z) while `sl` floats on WS (-Z), both elongating below."""
        patch = parse_patch_text(
            "k, k, k, k, k, k\nk, fl, k, k, sl, k\nk, k, k, k, k, k\n",
            name="fl_vs_sl",
        )
        topo = generate_topology(patch, aran_yarn)
        diag = inspect_topology(topo)
        assert not diag.has_non_finite
        assert diag.min_non_adjacent_distance_mm > 0.1 * topo.yarn_radius_mm

        fl_pts = topo.points[
            [
                i
                for i in range(topo.num_points)
                if topo.point_kind[i] == "float" and int(topo.patch_col[i]) == 2
            ]
        ]
        sl_pts = topo.points[
            [
                i
                for i in range(topo.num_points)
                if topo.point_kind[i] == "float" and int(topo.patch_col[i]) == 5
            ]
        ]
        assert fl_pts.shape[0] > 0 and sl_pts.shape[0] > 0
        # Front float (`fl`) strictly in +Z; back slip (`sl`) strictly in -Z (exact mirror).
        assert np.all(fl_pts[:, 2] > 1.8 * topo.depth_z)
        assert np.all(sl_pts[:, 2] < -1.8 * topo.depth_z)
        assert float(np.mean(fl_pts[:, 2])) == pytest.approx(-float(np.mean(sl_pts[:, 2])))

        # Lower Row 1 stitch in col 2 (under `fl`) elongates vertically to Row 3 just like `sl`.
        row1_fl_col = topo.points[(~topo.is_dummy) & (topo.patch_row == 1) & (topo.patch_col == 2)]
        row1_plain_col = topo.points[
            (~topo.is_dummy) & (topo.patch_row == 1) & (topo.patch_col == 3)
        ]
        assert float(np.max(row1_fl_col[:, 1])) > float(np.max(row1_plain_col[:, 1])) + 0.7 * (
            topo.pitch_y
        )

    @pytest.mark.parametrize("extra_bottom_row", [False, True], ids=["even_rows", "odd_rows"])
    def test_asymmetric_cable_mirror_symmetry_on_odd_and_even_rows(
        self, extra_bottom_row: bool, aran_yarn
    ) -> None:
        # Mirror-symmetric 10-col diamond mini-patch with CL(kk/p) on left & CR(p/kk) on right.
        # extra_bottom_row=False puts cables on EVEN (WS) rows 2 & 4; True puts them on ODD 3 & 5.
        base_rows = (
            "p, p, k, k, p, p, k, k, p, p\n"
            "p, CR(p/kk), _, _, p, p, CL(kk/p), _, _, p\n"
            "p, k, k, p, p, p, p, k, k, p\n"
            "p, CL(kk/p), _, _, p, p, CR(p/kk), _, _, p\n"
            "p, p, k, k, p, p, k, k, p, p\n"
        )
        text = base_rows + ("p, p, k, k, p, p, k, k, p, p\n" if extra_bottom_row else "")
        patch = parse_patch_text(text)
        topo = generate_topology(patch, aran_yarn)
        x_mid = 0.5 * (topo.padded_cols - 1) * topo.pitch_x

        for r in range(1, patch.num_rows + 1):
            for c in range(1, patch.num_cols // 2 + 1):
                c_mir = patch.num_cols + 1 - c
                pts_l = topo.points[
                    (~topo.is_dummy) & (topo.patch_row == r) & (topo.patch_col == c)
                ]
                pts_r = topo.points[
                    (~topo.is_dummy) & (topo.patch_row == r) & (topo.patch_col == c_mir)
                ]
                assert pts_l.shape == pts_r.shape
                pts_r_mir = pts_r[::-1].copy()
                pts_r_mir[:, 0] = 2.0 * x_mid - pts_r_mir[:, 0]
                assert np.allclose(pts_l, pts_r_mir, atol=1e-10)

    def test_aran_diamond_is_mirror_symmetric_and_knit_chains_stay_front_bottom_to_top(
        self, aran_yarn
    ) -> None:
        patch = parse_patch_file(REPO_ROOT / "examples" / "patches" / "aran_diamond_15x12.csv")
        assert patch.shape == (12, 15)
        topo = generate_topology(patch, aran_yarn)
        x_mid = 0.5 * (topo.padded_cols - 1) * topo.pitch_x

        # 1. Exact X-mirror symmetry across all 12 rows (including center column 8 with mb).
        for r in range(1, patch.num_rows + 1):
            for c in range(1, patch.num_cols // 2 + 1):
                c_mir = patch.num_cols + 1 - c
                pts_l = topo.points[
                    (~topo.is_dummy) & (topo.patch_row == r) & (topo.patch_col == c)
                ]
                pts_r = topo.points[
                    (~topo.is_dummy) & (topo.patch_row == r) & (topo.patch_col == c_mir)
                ]
                assert pts_l.shape == pts_r.shape, (
                    f"Row {r} col {c} vs {c_mir} point count mismatch"
                )
                pts_r_mir = pts_r[::-1].copy()
                pts_r_mir[:, 0] = 2.0 * x_mid - pts_r_mir[:, 0]
                assert np.allclose(pts_l, pts_r_mir, atol=1e-10)

        # 2. Trace all 4 diamond-outline knit chains continuously from Row 1 to Row 12:
        #    every stitch must stay BasicStitch.K and every cable crossing must stay FRONT (+Z).
        no_pad = TopologyConfig(pad_left=0, pad_right=0, pad_bottom=0, pad_top=0)
        grid = _build_padded_grid(patch, no_pad)
        links = _compute_forward_links(grid)

        expected_trajectories = {
            # Left outer & inner knit chains (1-based columns, Row 1 -> Row 12)
            6: [6, 6, 5, 5, 4, 4, 4, 4, 5, 5, 6, 6],
            7: [7, 7, 6, 6, 5, 5, 5, 5, 6, 6, 7, 7],
            # Right inner & outer knit chains (exact mirror of 7 and 6)
            9: [9, 9, 10, 10, 11, 11, 11, 11, 10, 10, 9, 9],
            10: [10, 10, 11, 11, 12, 12, 12, 12, 11, 11, 10, 10],
        }
        for start_col_1b, expected_cols in expected_trajectories.items():
            cur_c = start_col_1b - 1
            actual_cols: list[int] = []
            for r in range(patch.num_rows):
                cell = grid[r][cur_c]
                assert cell.stitch is BasicStitch.K, (
                    f"Chain starting at col {start_col_1b} broke at Row {r + 1}, Col {cur_c + 1}"
                )
                actual_cols.append(cur_c + 1)
                if r + 1 < patch.num_rows:
                    lnk = links[(r, cur_c)]
                    if lnk.crossing_layer is not None:
                        assert lnk.crossing_layer is CableLayer.FRONT, (
                            f"Diamond outline chain crossed behind at Row {r + 1} -> {r + 2}"
                        )
                    cur_c = lnk.target_col
            assert actual_cols == expected_cols


class TestExamplePatchesAndPlotlyExport:
    @pytest.mark.parametrize("patch_path", PATCH_FILES, ids=lambda p: p.name)
    def test_all_example_patches_are_finite_continuous_and_non_intersecting(
        self, patch_path: Path, aran_yarn
    ) -> None:
        patch = parse_patch_file(patch_path)
        topo = generate_topology(patch, aran_yarn)
        diag = inspect_topology(topo)

        assert not diag.has_non_finite
        assert diag.min_segment_length_mm > 0.05
        # No disconnected jumps across the patch.
        assert diag.max_segment_length_mm < 2.0 * max(topo.pitch_x, topo.pitch_y)
        # Strictly positive non-adjacent segment clearance (no overlaps / intersections).
        assert diag.min_non_adjacent_distance_mm > 0.1 * topo.yarn_radius_mm

    def test_segment_distance_helper_detects_exact_crossing(self) -> None:
        # Two crossing segments in XY at z=0 separated by an intermediate segment: distance == 0.
        pts = np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 2.0, 0.0],  # seg 0
                [2.0, 0.0, 0.0],  # seg 1
                [0.0, 2.0, 0.0],  # seg 2 crosses seg 0 at (1, 1, 0)
            ],
            dtype=np.float64,
        )
        dist, pair = min_non_adjacent_segment_distance(pts)
        assert dist == pytest.approx(0.0, abs=1e-12)
        assert pair == (0, 2)

    def test_plotly_figure_and_standalone_html_export(self, tmp_path: Path, aran_yarn) -> None:
        patch = parse_patch_file(REPO_ROOT / "examples" / "patches" / "aran_diamond_15x12.csv")
        topo = generate_topology(patch, aran_yarn)

        fig = build_topology_figure(topo)
        assert fig.layout.scene.aspectmode == "data"
        trace_names = [trace.name for trace in fig.data]
        assert "Dummy border / selvedge" in trace_names
        assert "Row 1 (RS →)" in trace_names
        assert "Row 2 (← WS)" in trace_names
        assert "Bobble (mb) placeholder" in trace_names

        hover_texts = [t for trace in fig.data for t in (trace.text or ())]
        assert any("CL(kk/p)" in text for text in hover_texts)
        assert any("CR(p/kk)" in text for text in hover_texts)

        out_html = export_topology_html(topo, tmp_path / "diamond.html")
        assert out_html.exists()
        content = out_html.read_text(encoding="utf-8")
        assert "aspectmode" in content
        assert "CL(kk" in content

    def test_cli_debug_topology_command(self, tmp_path: Path) -> None:
        out_html = tmp_path / "cli_cable.html"
        rc = cli_main(
            [
                "debug-topology",
                "--patch",
                str(REPO_ROOT / "examples" / "patches" / "aran_cable_8x6.csv"),
                "--yarn",
                str(ARAN_YARN_PATH),
                "--out",
                str(out_html),
            ]
        )
        assert rc == 0
        assert out_html.exists()
        assert out_html.stat().st_size > 10_000


BASIC_PATCH_NAMES = (
    "basic_stockinette.csv",
    "basic_garter.csv",
    "basic_rib_1x1.csv",
    "basic_rib_2x2.csv",
)


def _cell_local_points(topo, row_num: int, col_num: int) -> np.ndarray:
    """Return local (dx, dy, z) coordinates of a single core stitch cell in traversal order."""
    idx = np.flatnonzero(
        (~topo.is_dummy) & (topo.patch_row == row_num) & (topo.patch_col == col_num)
    )
    assert idx.size == 13, f"Expected 13 control points for basic stitch ({row_num}, {col_num})"
    pts = topo.points[idx].copy()
    x0 = (topo.pad_left + col_num - 1) * topo.pitch_x
    y0 = (topo.pad_bottom + row_num - 1) * topo.pitch_y
    pts[:, 0] -= x0
    pts[:, 1] -= y0
    return pts


class TestBasicFourPatternsInterlock:
    @pytest.mark.parametrize("patch_name", BASIC_PATCH_NAMES)
    def test_odd_and_even_rows_preserve_loop_symmetry_without_twist(
        self, patch_name: str, aran_yarn
    ) -> None:
        patch = parse_patch_file(REPO_ROOT / "examples" / "patches" / patch_name)
        assert patch.shape == (10, 12)
        topo = generate_topology(patch, aran_yarn)

        for col_num in range(1, patch.num_cols + 1):
            # Compare interior odd Row 3 (+X) vs even Row 4 (-X) so boundary effects are excluded.
            odd_local = _cell_local_points(topo, 3, col_num)
            even_local_rev = _cell_local_points(topo, 4, col_num)[::-1]

            # Neither odd nor even loop may have an unintended twist: left half dx < 0,
            # crown apex dx == 0, right half dx > 0 when oriented left-to-right.
            for loop_lr in (odd_local, even_local_rev):
                assert np.all(loop_lr[:6, 0] < 0.0)
                assert loop_lr[6, 0] == pytest.approx(0.0, abs=1e-12)
                assert np.all(loop_lr[7:, 0] > 0.0)
                # Left-right mirror symmetry in X and Y, identical Z on left/right sides.
                assert np.allclose(loop_lr[:6, 0], -loop_lr[12:6:-1, 0], atol=1e-12)
                assert np.allclose(loop_lr[:6, 1], loop_lr[12:6:-1, 1], atol=1e-12)
                assert np.allclose(loop_lr[:6, 2], loop_lr[12:6:-1, 2], atol=1e-12)

            if patch_name == "basic_garter.csv":
                # In garter stitch, Row 3 (k) and Row 4 (p) have identical XY geometry and exact
                # Z-mirror symmetry; Row 3 and Row 5 (both k) are strictly identical.
                assert np.allclose(odd_local[:, :2], even_local_rev[:, :2], atol=1e-12)
                assert np.allclose(odd_local[:, 2], -even_local_rev[:, 2], atol=1e-12)
                row5_local = _cell_local_points(topo, 5, col_num)
                assert np.allclose(odd_local, row5_local, atol=1e-12)
            else:
                # In stockinette, 1x1 rib, and 2x2 rib, Row 3 and Row 4 carry the same symbol
                # at every column, so reversing the even-row traversal must match exactly in XYZ.
                assert np.allclose(odd_local, even_local_rev, atol=1e-12)

    @pytest.mark.parametrize("patch_name", BASIC_PATCH_NAMES)
    def test_vertical_interlocking_hook_and_z_alternation_every_course(
        self, patch_name: str, aran_yarn
    ) -> None:
        patch = parse_patch_file(REPO_ROOT / "examples" / "patches" / patch_name)
        topo = generate_topology(patch, aran_yarn)

        for r in range(1, patch.num_rows):
            for c in range(1, patch.num_cols + 1):
                lower_idx = np.flatnonzero(
                    (~topo.is_dummy) & (topo.patch_row == r) & (topo.patch_col == c)
                )
                upper_idx = np.flatnonzero(
                    (~topo.is_dummy) & (topo.patch_row == r + 1) & (topo.patch_col == c)
                )
                lower_pts = topo.points[lower_idx]
                upper_pts = topo.points[upper_idx]

                # 1. Y-direction overlap: lower crown apex must sit strictly above upper feet.
                lower_crown_y_max = float(np.max(lower_pts[:, 1]))
                upper_foot_y_min = float(np.min(upper_pts[:, 1]))
                assert lower_crown_y_max > upper_foot_y_min + 0.35 * topo.pitch_y

                # Orient both loops left-to-right for unambiguous feature indexing.
                lower_lr = lower_pts if r % 2 == 1 else lower_pts[::-1]
                upper_lr = upper_pts if (r + 1) % 2 == 1 else upper_pts[::-1]
                x_center = (topo.pad_left + c - 1) * topo.pitch_x

                # 2. X-nesting: upper legs sit inside lower shoulders; upper sinkers outside.
                upper_leg_hw = abs(float(upper_lr[2, 0]) - x_center)
                lower_shoulder_hw = abs(float(lower_lr[4, 0]) - x_center)
                upper_sinker_hw = abs(float(upper_lr[0, 0]) - x_center)
                assert upper_leg_hw < lower_shoulder_hw < upper_sinker_hw

                # 3. Z-alternation (geometric hook): lower shoulder vs upper foot has opposite
                # Z ordering from lower crown vs upper legs (Under-Over-Over-Under interlock).
                z_lower_shoulder = float(np.mean([lower_lr[4, 2], lower_lr[8, 2]]))
                z_upper_foot = float(
                    np.mean([upper_lr[0, 2], upper_lr[1, 2], upper_lr[11, 2], upper_lr[12, 2]])
                )
                z_lower_crown = float(np.mean([lower_lr[5, 2], lower_lr[6, 2], lower_lr[7, 2]]))
                z_upper_leg = float(
                    np.mean([upper_lr[2, 2], upper_lr[3, 2], upper_lr[9, 2], upper_lr[10, 2]])
                )

                dz_foot_band = z_lower_shoulder - z_upper_foot
                dz_crown_band = z_lower_crown - z_upper_leg
                assert abs(dz_foot_band) >= 1.9 * topo.depth_z
                assert abs(dz_crown_band) >= 1.9 * topo.depth_z
                assert dz_foot_band * dz_crown_band < 0.0

                # Verify RS sign convention: k => upper legs in front of lower crown (dz_crown < 0);
                # p => lower crown in front of upper legs (RS purl bump, dz_crown > 0).
                upper_sym = topo.symbol[int(upper_idx[0])]
                if upper_sym == "k":
                    assert dz_foot_band > 0.0
                    assert dz_crown_band < 0.0
                else:
                    assert upper_sym == "p"
                    assert dz_foot_band < 0.0
                    assert dz_crown_band > 0.0

    @pytest.mark.parametrize("patch_name", BASIC_PATCH_NAMES)
    def test_no_abnormal_proximity_on_k_p_transitions(self, patch_name: str, aran_yarn) -> None:
        patch = parse_patch_file(REPO_ROOT / "examples" / "patches" / patch_name)
        topo = generate_topology(patch, aran_yarn)
        diag = inspect_topology(topo)

        assert not diag.has_non_finite
        # Garter (vertical k<->p) and 1x1 / 2x2 rib (horizontal k<->p) must maintain
        # strong non-adjacent clearance (>= 0.50 * yarn_radius_mm).
        assert diag.min_non_adjacent_distance_mm >= 0.50 * topo.yarn_radius_mm
        assert diag.max_segment_length_mm < topo.pitch_x

    def test_upright_omega_keyhole_v_profile_and_crown_interlock_z(self, aran_yarn) -> None:
        """Verify bottom-up knit (`k`) has upright V legs (w_head > 2 * w_neck) & RS interlock."""
        patch = parse_patch_file(REPO_ROOT / "examples" / "patches" / "basic_stockinette.csv")
        topo = generate_topology(patch, aran_yarn)

        for r in (2, 3, 4):
            for c in (3, 5, 7):
                pts = topo.points[(~topo.is_dummy) & (topo.patch_row == r) & (topo.patch_col == c)]
                lr = pts if r % 2 == 1 else pts[::-1]
                x_center = (topo.pad_left + c - 1) * topo.pitch_x

                # Narrow lower V-root (idx 2, 10) flares to wider upper V-shoulder (idx 4, 8)
                w_neck = 0.5 * (abs(float(lr[2, 0]) - x_center) + abs(float(lr[10, 0]) - x_center))
                w_mid = 0.5 * (abs(float(lr[3, 0]) - x_center) + abs(float(lr[9, 0]) - x_center))
                w_head = 0.5 * (abs(float(lr[4, 0]) - x_center) + abs(float(lr[8, 0]) - x_center))
                assert w_neck < w_mid < w_head
                assert w_head > 2.0 * w_neck

                # Row r crown (-Z) sits strictly behind Row r+1 emerging V-root (+Z)
                pts_next = topo.points[
                    (~topo.is_dummy) & (topo.patch_row == r + 1) & (topo.patch_col == c)
                ]
                lr_next = pts_next if (r + 1) % 2 == 1 else pts_next[::-1]
                z_crown_r = float(np.mean(lr[5:8, 2]))
                z_root_next = float(np.mean([lr_next[2, 2], lr_next[10, 2]]))
                assert z_crown_r < -0.9 * topo.depth_z
                assert z_root_next > 0.9 * topo.depth_z
                assert z_root_next - z_crown_r >= 1.9 * topo.depth_z

    def test_edge_border_style_alternates_for_seed_and_garter_without_affecting_stockinette_or_rib(
        self,
    ) -> None:
        """Verify `border_style='edge'` continues k<->p alternation for seed/garter boundaries
        while preserving stockinette, 2x2 rib, single-stitch borders, and cables unchanged.
        """
        cfg = TopologyConfig(pad_left=2, pad_right=2, pad_bottom=2, pad_top=2, border_style="edge")

        # 1. Seed stitch (1x1 moss): all 4 edges + all 4 corners continue strict checkerboard!
        seed_patch = parse_patch_text(
            "p, k, p, k\nk, p, k, p\np, k, p, k\nk, p, k, p\n",
            name="seed_4x4",
        )
        seed_grid = _build_padded_grid(seed_patch, cfg)
        for r in range(len(seed_grid)):
            for c in range(len(seed_grid[0])):
                expected = BasicStitch.K if (r + c) % 2 == 0 else BasicStitch.P
                assert seed_grid[r][c].stitch == expected, (
                    f"Seed border mismatch at padded ({r},{c}): "
                    f"got {seed_grid[r][c].stitch}, expected {expected}"
                )

        # 2. Garter stitch: top/bottom dummy rows alternate k<->p, left/right stay uniform per row.
        garter_patch = parse_patch_text(
            "p, p, p, p\nk, k, k, k\np, p, p, p\nk, k, k, k\n",
            name="garter_4x4",
        )
        garter_grid = _build_padded_grid(garter_patch, cfg)
        for r in range(len(garter_grid)):
            # Core Row 1 (padded r=2) is K -> even padded rows are K, odd padded rows are P.
            expected = BasicStitch.K if r % 2 == 0 else BasicStitch.P
            assert all(cell.stitch == expected for cell in garter_grid[r]), (
                f"Garter padded row {r} did not stay uniform {expected}"
            )

        # 3. Stockinette: every dummy cell stays K (unchanged).
        stock_patch = parse_patch_text(
            "k, k, k, k\nk, k, k, k\nk, k, k, k\nk, k, k, k\n",
            name="stock_4x4",
        )
        stock_grid = _build_padded_grid(stock_patch, cfg)
        assert all(cell.stitch == BasicStitch.K for row in stock_grid for cell in row)

        # 4. 2x2 rib: no vertical or horizontal flipping (cols 0..1 stay K, cols 6..7 stay P).
        rib22_patch = parse_patch_text(
            "\n".join(["k, k, p, p, k, k, p, p"] * 4),
            name="rib22_8x4",
        )
        rib22_grid = _build_padded_grid(rib22_patch, cfg)
        for r in range(len(rib22_grid)):
            row_st = [cell.stitch for cell in rib22_grid[r]]
            assert row_st == [
                BasicStitch.K,
                BasicStitch.K,
                BasicStitch.K,
                BasicStitch.K,
                BasicStitch.P,
                BasicStitch.P,
                BasicStitch.K,
                BasicStitch.K,
                BasicStitch.P,
                BasicStitch.P,
                BasicStitch.P,
                BasicStitch.P,
            ]

        # 5. Single contrasting edge stitch next to solid field (`k, p, p, p`) must NOT flip.
        single_edge = parse_patch_text(
            "\n".join(["k, p, p, p"] * 4),
            name="single_edge",
        )
        single_grid = _build_padded_grid(single_edge, cfg)
        for r in range(len(single_grid)):
            # Left padding extends the `k` border straight out without spuriously alternating.
            assert single_grid[r][0].stitch == BasicStitch.K
            assert single_grid[r][1].stitch == BasicStitch.K
            assert single_grid[r][2].stitch == BasicStitch.K

        # 6. Cable on boundary still extends safely without errors.
        edge_cable = parse_patch_text(
            "CL(k/k), _, k, k\nk, k, k, k\nk, k, k, k\n",
            name="edge_cable",
        )
        cable_grid = _build_padded_grid(edge_cable, cfg)
        assert len(cable_grid) == 3 + 4 and len(cable_grid[0]) == 4 + 4


class TestPhase32ShapingAndCircularTopology:
    def test_jis_k2tog_vs_skp_vs_cdd_front_back_parent_z_ordering(self, aran_yarn) -> None:
        """Strictly verify JIS RS overlap rules:
        - k2tog (左上2目一度): LEFT parent passes IN FRONT (+Z) of RIGHT parent (-Z)
        - skp   (右上2目一度): RIGHT parent passes IN FRONT (+Z) of LEFT parent (-Z)
        - cdd   (中上3目一度): CENTER parent passes IN FRONT (+Z) of LEFT & RIGHT parents (-Z)
        """
        # Row 1: cols 1..4 are k; Row 2: k, k2tog (consumes R1 cols 2 & 3), k, .
        patch_k2tog = parse_patch_text("k, k, k, .\nk, k2tog, k, .\nk, k, k, k\n", name="k2tog")
        topo_k2 = generate_topology(patch_k2tog, aran_yarn)
        p_left = topo_k2.points[
            (~topo_k2.is_dummy) & (topo_k2.patch_row == 1) & (topo_k2.patch_col == 2)
        ]
        p_right = topo_k2.points[
            (~topo_k2.is_dummy) & (topo_k2.patch_row == 1) & (topo_k2.patch_col == 3)
        ]
        # Compare upper leg band (where the two parents overlap entering the decrease)
        assert float(np.max(p_left[:, 2])) > float(np.max(p_right[:, 2])) + 0.8 * topo_k2.depth_z

        patch_skp = parse_patch_text("k, k, k, .\nk, skp, k, .\nk, k, k, k\n", name="skp")
        topo_skp = generate_topology(patch_skp, aran_yarn)
        s_left = topo_skp.points[
            (~topo_skp.is_dummy) & (topo_skp.patch_row == 1) & (topo_skp.patch_col == 2)
        ]
        s_right = topo_skp.points[
            (~topo_skp.is_dummy) & (topo_skp.patch_row == 1) & (topo_skp.patch_col == 3)
        ]
        assert float(np.max(s_right[:, 2])) > float(np.max(s_left[:, 2])) + 0.8 * topo_skp.depth_z

        patch_cdd = parse_patch_text("k, k, k, ., .\nk, cdd, k, ., .\nk, k, k, k, k\n", name="cdd")
        topo_cdd = generate_topology(patch_cdd, aran_yarn)
        c_left = topo_cdd.points[
            (~topo_cdd.is_dummy) & (topo_cdd.patch_row == 1) & (topo_cdd.patch_col == 2)
        ]
        c_mid = topo_cdd.points[
            (~topo_cdd.is_dummy) & (topo_cdd.patch_row == 1) & (topo_cdd.patch_col == 3)
        ]
        c_right = topo_cdd.points[
            (~topo_cdd.is_dummy) & (topo_cdd.patch_row == 1) & (topo_cdd.patch_col == 4)
        ]
        assert float(np.max(c_mid[:, 2])) > float(np.max(c_left[:, 2])) + 0.8 * topo_cdd.depth_z
        assert float(np.max(c_mid[:, 2])) > float(np.max(c_right[:, 2])) + 0.8 * topo_cdd.depth_z

    def test_increases_eyelets_and_circular_cylinder_topology(self, aran_yarn) -> None:
        # 1. Eyelets + bar increases + 1->2 / 1->3 increases build finite 3D topology cleanly
        inc_patch = parse_patch_text(
            "k, k, k, k, k, k, k, k, k\n"
            "k, yo, m1r, m1l, inc_r, _, inc3, _, _\n"
            "k, k, k, ., ., ., ., ., .\n",
            name="inc_mix",
        )
        topo_inc = generate_topology(inc_patch, aran_yarn)
        assert np.all(np.isfinite(topo_inc.points))
        assert "eyelet" in topo_inc.point_kind

        # 2. Circular beanie preset forms a round cylinder/dome with crown_gather ring & no selvedge
        beanie = parse_patch_file(REPO_ROOT / "examples" / "patches" / "beanie_rib_crown_hat.csv")
        topo_hat = generate_topology(beanie, aran_yarn)
        assert topo_hat.knitting_mode == "circular"
        assert topo_hat.crown_gather is True
        assert "selvedge" not in topo_hat.point_kind
        assert "crown_gather" in topo_hat.point_kind
        core_pts = topo_hat.points[~topo_hat.is_dummy]
        x_span = float(core_pts[:, 0].max() - core_pts[:, 0].min())
        z_span = float(core_pts[:, 2].max() - core_pts[:, 2].min())
        assert 0.90 <= x_span / max(z_span, 1e-6) <= 1.10

    def test_circular_flat_rims_and_undecreased_crown_gather_topology(self, aran_yarn) -> None:
        """Verify circular courses stay strictly horizontal (zero 1-row helical notch on Row 1
        and open-top Row H) and un-decreased circular crown_gather builds a smooth closed dome
        with 1-to-1 eyelet-indexed drawstring vertices.
        """
        r0 = aran_yarn.thickness.radius_mm

        # 1. Un-decreased 36x22 stockinette circular beanie (crown_gather=True)
        beanie_36 = parse_patch_text(
            "# knitting_mode: circular\n# crown_gather: true\n"
            + "\n".join([", ".join(["k"] * 36)] * 22)
            + "\n",
            name="stock_36x22_beanie",
        )
        topo_b = generate_topology(beanie_36, aran_yarn)
        assert np.all(np.isfinite(topo_b.points))
        min_d_b, _ = min_non_adjacent_segment_distance(topo_b.points)
        assert min_d_b > 0.08 * r0

        core_b = ~topo_b.is_dummy
        row1_b = core_b & (topo_b.patch_row == 1) & (topo_b.patch_col > 0)
        y_b1 = float(np.mean(topo_b.points[row1_b & (topo_b.patch_col == 1), 1]))
        y_bw = float(np.mean(topo_b.points[row1_b & (topo_b.patch_col == 36), 1]))
        assert abs(y_b1 - y_bw) < 0.10 * topo_b.pitch_y

        skip_b = np.array(
            [k in ("crown_gather", "crown_gather_lead", "bor_step") for k in topo_b.point_kind]
        )
        body_b = core_b & (topo_b.patch_row == 6) & (~skip_b)
        top_b = core_b & (topo_b.patch_row == 22) & (~skip_b)
        r_body_b = float(np.mean(np.hypot(topo_b.points[body_b, 0], topo_b.points[body_b, 2])))
        r_top_b = float(np.mean(np.hypot(topo_b.points[top_b, 0], topo_b.points[top_b, 2])))
        assert r_top_b <= 0.25 * r_body_b

        cg_cols = sorted(
            int(topo_b.padded_col[i])
            for i in range(topo_b.num_points)
            if topo_b.point_kind[i] == "crown_gather"
        )
        assert cg_cols == list(range(36))

        # 2. Open-top 36x20 stockinette circular cylinder (crown_gather=False)
        tube_36 = parse_patch_text(
            "# knitting_mode: circular\n# crown_gather: false\n"
            + "\n".join([", ".join(["k"] * 36)] * 20)
            + "\n",
            name="stock_36x20_tube",
        )
        topo_t = generate_topology(tube_36, aran_yarn)
        assert np.all(np.isfinite(topo_t.points))
        core_t = ~topo_t.is_dummy
        for r_check in (1, 20):
            rm = core_t & (topo_t.patch_row == r_check) & (topo_t.patch_col > 0)
            y_c1 = float(np.mean(topo_t.points[rm & (topo_t.patch_col == 1), 1]))
            y_cw = float(np.mean(topo_t.points[rm & (topo_t.patch_col == 36), 1]))
            assert abs(y_c1 - y_cw) < 0.10 * topo_t.pitch_y

    def test_cast_on_and_bind_off_topology_flat_and_circular(self, aran_yarn) -> None:
        """Verify cast_on and bind_off emit visible non-dummy edges with zero outer dummy
        whiskers and clean initial clearances in both flat and circular modes.
        """
        r0 = aran_yarn.thickness.radius_mm

        # 1. Flat finished 10x8 stockinette (cast_on + bind_off)
        flat_fin = parse_patch_text(
            "# knitting_mode: flat\n# bottom_edge: cast_on\n# top_edge: bind_off\n"
            + "\n".join([", ".join(["k"] * 10)] * 8)
            + "\n",
            name="flat_finished",
        )
        topo_f = generate_topology(flat_fin, aran_yarn)
        assert np.all(np.isfinite(topo_f.points))
        assert topo_f.bottom_edge == "cast_on"
        assert topo_f.top_edge == "bind_off"
        assert int(np.sum(topo_f.is_dummy)) == 0
        assert int(np.sum(topo_f.is_pinned)) == 0
        co_f = [i for i, k in enumerate(topo_f.point_kind) if k == "cast_on"]
        bo_f = [i for i, k in enumerate(topo_f.point_kind) if k == "bind_off"]
        # Flat Long-Tail cast-on: interior/first stitches use 10 pts, last stitch omits wrap
        # past col 0 (9 pts) -> 10 * N - 1 points total.
        assert len(co_f) == 10 * 10 - 1
        assert len(bo_f) == 9 * 17 + 13
        assert all(not topo_f.is_dummy[i] for i in co_f + bo_f)
        min_df, _ = min_non_adjacent_segment_distance(topo_f.points)
        assert min_df > 0.10 * r0

        # 2. Circular finished 24x10 neck warmer (cast_on + bind_off)
        circ_fin = parse_patch_text(
            "# knitting_mode: circular\n# bottom_edge: cast_on\n# top_edge: bind_off\n"
            + "\n".join([", ".join(["k"] * 24)] * 10)
            + "\n",
            name="circ_finished",
        )
        topo_c = generate_topology(circ_fin, aran_yarn)
        assert np.all(np.isfinite(topo_c.points))
        assert int(np.sum(topo_c.is_dummy)) == 0
        co_c = [i for i, k in enumerate(topo_c.point_kind) if k == "cast_on"]
        bo_c = [i for i, k in enumerate(topo_c.point_kind) if k == "bind_off"]
        assert len(co_c) == 24 * 10
        assert len(bo_c) == 24 * 17
        min_dc, _ = min_non_adjacent_segment_distance(topo_c.points)
        assert min_dc > 0.10 * r0
