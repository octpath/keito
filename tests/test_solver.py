"""Unit & physical-validity tests for Milestone 1-3: PyTorch yarn relaxation and JSON cache."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from keito.cli import main as cli_main
from keito.parsers import load_yarn_file, load_yarn_yaml, parse_patch_file, parse_patch_text
from keito.render import build_relaxed_figure, export_relaxed_html
from keito.solver import (
    RelaxedPatchCache,
    SolverConfig,
    build_relaxed_cache,
    compute_slub_radii,
    relax_patch,
    resample_topology,
)
from keito.topology import TopologyConfig, generate_topology

REPO_ROOT = Path(__file__).resolve().parent.parent
ARAN_YARN_PATH = REPO_ROOT / "examples" / "yarns" / "wool_solid_aran.yaml"
TWEED_SLUB_YARN_PATH = REPO_ROOT / "examples" / "yarns" / "donegal_tweed_slub.yaml"


@pytest.fixture(scope="module")
def aran_yarn():
    return load_yarn_file(ARAN_YARN_PATH)


@pytest.fixture(scope="module")
def slub_yarn():
    return load_yarn_file(TWEED_SLUB_YARN_PATH)


class TestResamplingAndSlub:
    def test_resample_bounds_segment_lengths_and_preserves_metadata(self, aran_yarn) -> None:
        patch = parse_patch_file(REPO_ROOT / "examples" / "patches" / "aran_cable_8x6.csv")
        topo = generate_topology(patch, aran_yarn)
        spacing_scale = 0.75
        res = resample_topology(topo, aran_yarn, patch=patch, spacing_radius_scale=spacing_scale)

        seg_lens = np.linalg.norm(np.diff(res.points, axis=0), axis=1)
        assert np.all(np.isfinite(res.points))
        assert np.max(seg_lens) <= spacing_scale * aran_yarn.thickness.radius_mm + 1e-6
        assert np.min(res.rest_lengths) > 0.0
        assert res.num_points > topo.num_points

        core = ~res.is_dummy
        assert np.any(core)
        assert np.all(res.patch_row[core] >= 1)
        assert np.all(res.patch_col[core] >= 1)
        assert np.all(~res.is_pinned[core])

    def test_slub_radii_modulation_and_physics_flag(self, slub_yarn) -> None:
        arc = np.linspace(0.0, 200.0, 400)
        radii = compute_slub_radii(arc, slub_yarn)
        r0 = slub_yarn.thickness.radius_mm
        assert np.std(radii) > 0.05 * r0
        assert np.min(radii) >= 0.25 * r0
        assert np.max(radii) <= (1.0 + slub_yarn.thickness.slub.amplitude + 1e-6) * r0

        # Default tweed sample has affect_physics=False -> collision radii stay uniform.
        patch = parse_patch_text("k, p, k\np, k, p\n")
        topo = generate_topology(patch, slub_yarn)
        res_visual = resample_topology(topo, slub_yarn)
        assert np.std(res_visual.radii_mm) > 0.05 * r0
        assert np.allclose(res_visual.collision_radii_mm, r0)

        # With affect_physics=True -> collision radii inherit slub modulation.
        slub_phys = load_yarn_yaml(
            "schema_version: 1\n"
            "name: Physics Slub\n"
            "color:\n"
            "  pattern: solid\n"
            "  base_color: '#CCCCCC'\n"
            "thickness:\n"
            "  diameter_mm: 3.0\n"
            "  slub:\n"
            "    amplitude: 0.30\n"
            "    pitch_mm: 35.0\n"
            "    irregularity: 0.4\n"
            "    affect_physics: true\n"
            "gauge:\n"
            "  mode: absolute\n"
            "  stitches_per_10cm: 16.0\n"
            "  rows_per_10cm: 22.0\n"
        )
        res_phys = resample_topology(generate_topology(patch, slub_phys), slub_phys)
        assert np.std(res_phys.collision_radii_mm) > 0.05 * slub_phys.thickness.radius_mm


class TestRelaxationPhysicsAndInterlock:
    def test_cpu_fallback_and_interlock_survival(self, aran_yarn) -> None:
        patch = parse_patch_text("k, k, k, k\np, p, p, p\nk, k, k, k\np, p, p, p\n", name="garter4")
        topo_cfg = TopologyConfig(pad_left=1, pad_right=1, pad_bottom=1, pad_top=1)
        sol_cfg = SolverConfig(device="cpu", iterations=180)
        _, result = relax_patch(patch, aran_yarn, topology_config=topo_cfg, solver_config=sol_cfg)

        m = result.metrics
        assert m.device == "cpu"
        assert np.all(np.isfinite(result.relaxed_points))
        assert m.final_min_dist_r > m.initial_min_dist_r
        # Physical lateral core radius is decoupled from visual radius via pitch-relative cap.
        r_core_eff = min(
            result.resampled.yarn_radius_mm,
            sol_cfg.max_contact_xy_pitch_x_ratio * result.resampled.pitch_x,
        )
        assert m.final_min_dist_r >= 1.05
        assert m.final_min_dist_r * result.resampled.yarn_radius_mm / r_core_eff >= 1.30

        # Verify loops remain vertically interlocked (no slip-out) across every core pair.
        pts = result.relaxed_points
        res = result.resampled
        for r in range(1, patch.num_rows):
            for c in range(1, patch.num_cols + 1):
                lower = pts[(~res.is_dummy) & (res.patch_row == r) & (res.patch_col == c)]
                upper = pts[(~res.is_dummy) & (res.patch_row == r + 1) & (res.patch_col == c)]
                assert float(np.max(lower[:, 1])) > float(np.min(upper[:, 1])) + 0.1 * res.pitch_y

    def test_rib_and_aran_show_draw_in_and_relief_compared_to_stockinette(self, aran_yarn) -> None:
        stock_patch = parse_patch_file(REPO_ROOT / "examples" / "patches" / "basic_stockinette.csv")
        rib22_patch = parse_patch_file(REPO_ROOT / "examples" / "patches" / "basic_rib_2x2.csv")
        cable_patch = parse_patch_file(REPO_ROOT / "examples" / "patches" / "aran_cable_8x6.csv")

        sol_cfg = SolverConfig(device="auto", iterations=450)
        _, stock_res = relax_patch(stock_patch, aran_yarn, solver_config=sol_cfg)
        _, rib22_res = relax_patch(rib22_patch, aran_yarn, solver_config=sol_cfg)
        _, cable_res = relax_patch(cable_patch, aran_yarn, solver_config=sol_cfg)

        # Every swatch resolves initial closeness cleanly without tunneling (measured against both
        # visual radius and decoupled physical core radius).
        r_vis = stock_res.resampled.yarn_radius_mm
        r_core_eff = min(r_vis, sol_cfg.max_contact_xy_pitch_x_ratio * stock_res.resampled.pitch_x)
        assert stock_res.metrics.final_min_dist_r >= 1.05
        assert stock_res.metrics.final_min_dist_r * r_vis / r_core_eff >= 1.30
        assert rib22_res.metrics.final_min_dist_r >= 1.00
        assert rib22_res.metrics.final_min_dist_r * r_vis / r_core_eff >= 1.25
        assert cable_res.metrics.final_min_dist_r >= 0.88
        assert cable_res.metrics.final_min_dist_r * r_vis / r_core_eff >= 1.10
        assert cable_res.metrics.final_min_dist_r > 3.5 * cable_res.metrics.initial_min_dist_r

        # 2x2 rib draws in horizontally and develops stronger Z relief than flat stockinette.
        assert rib22_res.metrics.core_draw_in_ratio > stock_res.metrics.core_draw_in_ratio + 0.02
        assert rib22_res.metrics.core_z_std_relaxed_mm > stock_res.metrics.core_z_std_relaxed_mm

        # Aran cable draws in horizontally and puffs out thicker in Z than flat stockinette.
        assert cable_res.metrics.core_draw_in_ratio > stock_res.metrics.core_draw_in_ratio + 0.02
        assert (
            cable_res.metrics.core_z_thickness_relaxed_mm
            > stock_res.metrics.core_z_thickness_relaxed_mm
        )
        assert cable_res.metrics.core_z_std_relaxed_mm > stock_res.metrics.core_z_std_relaxed_mm

    def test_stockinette_stays_flat_without_out_of_plane_buckling(self, aran_yarn) -> None:
        """Verify 8x14 all-knit stockinette lies flat (no rib-like vertical corrugation)."""
        stock_8x14 = parse_patch_text(
            "\n".join([", ".join(["k"] * 8)] * 14),
            name="stock_8x14",
        )
        rib22 = parse_patch_file(REPO_ROOT / "examples" / "patches" / "basic_rib_2x2.csv")
        cable = parse_patch_file(REPO_ROOT / "examples" / "patches" / "aran_cable_8x6.csv")

        sol_cfg = SolverConfig(device="auto", iterations=450)
        _, s_res = relax_patch(stock_8x14, aran_yarn, solver_config=sol_cfg)
        _, r_res = relax_patch(rib22, aran_yarn, solver_config=sol_cfg)
        _, c_res = relax_patch(cable, aran_yarn, solver_config=sol_cfg)

        # Measure per-column mean-Z spread on stockinette (should stay tiny, < 0.8mm).
        pts = s_res.relaxed_points
        info = s_res.resampled
        core = ~info.is_dummy
        col_means = [
            float(np.mean(pts[core & (info.patch_col == c), 2]))
            for c in range(1, stock_8x14.num_cols + 1)
        ]
        col_z_span = max(col_means) - min(col_means)
        assert col_z_span < 0.8, f"Stockinette buckled across columns: {col_means}"

        # Centerline Z thickness stays realistic (< 2.5 * d) and clearly flatter than rib/cable.
        diameter = aran_yarn.thickness.diameter_mm
        assert s_res.metrics.core_z_thickness_relaxed_mm < 2.5 * diameter
        assert s_res.metrics.core_z_std_relaxed_mm < 1.05
        assert s_res.metrics.core_z_std_relaxed_mm < r_res.metrics.core_z_std_relaxed_mm - 0.18
        assert s_res.metrics.core_z_std_relaxed_mm < c_res.metrics.core_z_std_relaxed_mm - 0.30
        assert (
            r_res.metrics.core_z_thickness_relaxed_mm
            > 1.45 * s_res.metrics.core_z_thickness_relaxed_mm
        )
        assert (
            c_res.metrics.core_z_thickness_relaxed_mm
            > 2.0 * s_res.metrics.core_z_thickness_relaxed_mm
        )

    def test_front_float_fl_stays_on_rs_and_sl_stays_on_ws_after_relaxation(
        self, aran_yarn
    ) -> None:
        patch = parse_patch_text(
            "k, k, k, k, k, k, k, k\n"
            "k, fl, fl, k, k, sl, sl, k\n"
            "k, k, k, k, k, k, k, k\n"
            "k, k, k, k, k, k, k, k\n",
            name="fl_sl_relax",
        )
        _, res = relax_patch(patch, aran_yarn, solver_config=SolverConfig(iterations=240))
        pts = res.relaxed_points
        info = res.resampled
        fl_mask = np.array([s.startswith("fl") for s in info.symbol])
        sl_mask = np.array([s.startswith("sl") for s in info.symbol])
        assert np.any(fl_mask) and np.any(sl_mask)
        # After relaxation, `fl` stays clearly in front (+Z) and `sl` stays behind (-Z).
        # Note: the 2 boundary transition points connect to adjacent stitches' sinkers near z~0;
        # all interior float points must sit well in front (+Z) of the knit plane.
        fl_z = pts[fl_mask, 2]
        sl_z = pts[sl_mask, 2]
        assert float(np.mean(fl_z)) > 1.5
        assert float(np.min(fl_z[1:-1])) > 0.8
        assert float(np.min(fl_z)) > -0.25
        assert float(np.mean(sl_z)) < -1.0
        assert float(np.max(sl_z[1:-1])) < -0.5
        assert float(np.max(sl_z)) < -0.15

    def test_plump_bulky_stockinette_stays_flat_without_buckling(self) -> None:
        """Verify bulky `plump=True` yarn (15x20, 3.87mm) stays flat without Euler buckling."""
        plump_yarn = load_yarn_yaml(
            "schema_version: 1\n"
            "name: Plump Bulky\n"
            "color:\n"
            "  pattern: solid\n"
            "  base_color: '#6C849A'\n"
            "thickness:\n"
            "  diameter_mm: 3.87\n"
            "  plump: true\n"
            "gauge:\n"
            "  mode: absolute\n"
            "  stitches_per_10cm: 15.0\n"
            "  rows_per_10cm: 20.0\n"
        )
        stock = parse_patch_file(REPO_ROOT / "examples" / "patches" / "basic_stockinette.csv")
        _, res = relax_patch(stock, plump_yarn, solver_config=SolverConfig(iterations=300))
        pts = res.relaxed_points
        info = res.resampled
        core = ~info.is_dummy
        col_means = [
            float(np.mean(pts[core & (info.patch_col == c), 2]))
            for c in range(1, stock.num_cols + 1)
        ]
        assert max(col_means) - min(col_means) < 0.8
        assert res.metrics.core_z_thickness_relaxed_mm < 2.2 * plump_yarn.thickness.diameter_mm

    @pytest.mark.parametrize(
        ("label_yaml", "sts", "rows"),
        [
            (
                "ball_weight_g: 20\nball_length_m: 29\nspinning_style: standard\n"
                "fibers: [{fiber: wool, percent: 100}]\n",
                17.0,
                24.0,
            ),
            (
                "ball_weight_g: 25\nball_length_m: 44\nspinning_style: bulky\n"
                "fibers: [{fiber: acrylic, percent: 85}, {fiber: wool, percent: 15}]\n",
                15.0,
                20.0,
            ),
            (
                "ball_weight_g: 40\nball_length_m: 95\nspinning_style: crisp\n"
                "fibers: [{fiber: cotton, percent: 100}]\n",
                23.0,
                31.0,
            ),
        ],
    )
    def test_commercial_label_estimated_yarns_relax_flat_without_penetration(
        self, label_yaml: str, sts: float, rows: float
    ) -> None:
        """All 3 contrasting commercial label yarns relax cleanly without buckling or tunneling."""
        import yaml

        from keito.models.yarn import LabelSpecConfig, compute_label_physics

        label = LabelSpecConfig.model_validate(yaml.safe_load(label_yaml))
        est = compute_label_physics(label, stitches_per_10cm=sts, rows_per_10cm=rows)
        yarn = load_yarn_yaml(
            "schema_version: 1\n"
            "name: Label Case\n"
            "color:\n"
            "  pattern: solid\n"
            "  base_color: '#5B7692'\n"
            "thickness:\n"
            f"  diameter_mm: {est.estimated_diameter_mm}\n"
            f"  plump: {'true' if est.plump else 'false'}\n"
            f"  compressibility: {est.compressibility}\n"
            f"  elasticity: {est.elasticity}\n"
            "gauge:\n"
            "  mode: absolute\n"
            f"  stitches_per_10cm: {sts}\n"
            f"  rows_per_10cm: {rows}\n"
        )
        stock = parse_patch_file(REPO_ROOT / "examples" / "patches" / "basic_stockinette.csv")
        _, res = relax_patch(stock, yarn, solver_config=SolverConfig(iterations=280))
        pts = res.relaxed_points
        info = res.resampled
        core = ~info.is_dummy
        col_means = [
            float(np.mean(pts[core & (info.patch_col == c), 2]))
            for c in range(1, stock.num_cols + 1)
        ]
        assert np.all(np.isfinite(pts))
        assert max(col_means) - min(col_means) < 0.8
        # Check physical clearance against the decoupled effective core radius (even at 58% fill).
        sol_default = SolverConfig()
        r_vis = res.resampled.yarn_radius_mm
        r_core_eff = min(r_vis, sol_default.max_contact_xy_pitch_x_ratio * res.resampled.pitch_x)
        assert res.metrics.final_min_dist_r >= 0.72
        assert res.metrics.final_min_dist_r * r_vis / r_core_eff >= 1.15

    def test_large_dense_stockinette_uniform_edge_to_edge_no_shingling(self) -> None:
        """Verify large commercial-fill (52%) stockinette relaxes uniformly from left edge through
        center to right edge without right-edge compression, period-doubling, or leg shingling.
        """
        worsted52 = load_yarn_yaml(
            "schema_version: 1\n"
            "name: Commercial Worsted 52%\n"
            "color:\n"
            "  pattern: solid\n"
            "  base_color: '#E6DDD0'\n"
            "thickness:\n"
            "  diameter_mm: 2.74\n"
            "gauge:\n"
            "  mode: absolute\n"
            "  stitches_per_10cm: 19.0\n"
            "  rows_per_10cm: 26.0\n"
        )
        n_cols, n_rows = 28, 18
        patch = parse_patch_text(
            "\n".join([", ".join(["k"] * n_cols)] * n_rows),
            name="stock_28x18",
        )
        _, res = relax_patch(patch, worsted52, solver_config=SolverConfig(iterations=400))
        pts = res.relaxed_points
        info = res.resampled
        core = ~info.is_dummy
        r0 = info.yarn_radius_mm
        px, py = info.pitch_x, info.pitch_y

        # 1. Flat across all columns (no Z corrugation / buckling)
        col_z = [float(np.mean(pts[core & (info.patch_col == c), 2])) for c in range(1, n_cols + 1)]
        assert max(col_z) - min(col_z) < 0.25, f"Column Z buckling detected: {col_z}"

        # 2. Uniform column X spacing edge-to-edge (no right-edge vertical compression)
        col_x = [float(np.mean(pts[core & (info.patch_col == c), 0])) for c in range(1, n_cols + 1)]
        spacings = np.diff(col_x) / px
        left4 = float(np.mean(spacings[:4]))
        right4 = float(np.mean(spacings[-4:]))
        assert abs(left4 - right4) < 0.06, (
            f"Edge spacing asymmetry: L4={left4:.3f}, R4={right4:.3f}"
        )
        assert float(np.min(spacings)) >= 0.90, (
            f"Column compression detected: min={spacings.min():.3f}"
        )
        assert float(np.max(spacings)) <= 1.12, (
            f"Column expansion detected: max={spacings.max():.3f}"
        )

        # 3. Uniform upright V opening & strict left-right leg symmetry (no shingling / grain wall)
        w_ups: list[float] = []
        z_asyms: list[float] = []
        y_asyms: list[float] = []
        for r in range(2, n_rows):
            for c in range(1, n_cols + 1):
                p = pts[core & (info.patch_row == r) & (info.patch_col == c)]
                xc = float(np.mean(p[:, 0]))
                front = p[p[:, 2] > 0.20 * r0]
                left_f = front[front[:, 0] < xc]
                right_f = front[front[:, 0] > xc]
                assert len(left_f) >= 2 and len(right_f) >= 2
                y_mid = 0.5 * (float(np.min(front[:, 1])) + float(np.max(front[:, 1])))
                ll = left_f[left_f[:, 1] <= y_mid]
                ul = left_f[left_f[:, 1] > y_mid]
                lr = right_f[right_f[:, 1] <= y_mid]
                ur = right_f[right_f[:, 1] > y_mid]
                if len(ll) and len(ul) and len(lr) and len(ur):
                    w_low = (float(np.mean(lr[:, 0])) - float(np.mean(ll[:, 0]))) / px
                    w_up = (float(np.mean(ur[:, 0])) - float(np.mean(ul[:, 0]))) / px
                    assert w_up > w_low + 0.14
                    w_ups.append(w_up)
                    z_asyms.append(abs(float(np.mean(ul[:, 2])) - float(np.mean(ur[:, 2]))) / r0)
                    y_asyms.append(abs(float(np.mean(ul[:, 1])) - float(np.mean(ur[:, 1]))) / py)

        assert float(np.std(w_ups)) < 0.05, (
            f"Period-doubling detected: std(w_up)={np.std(w_ups):.3f}"
        )
        assert float(np.mean(z_asyms)) < 0.06, f"Leg Z shingling: mean={np.mean(z_asyms):.3f}r"
        assert float(np.max(z_asyms)) < 0.30, f"Localized Z defect: max={np.max(z_asyms):.3f}r"
        assert float(np.mean(y_asyms)) < 0.05, f"Leg Y skew: mean={np.mean(y_asyms):.3f}py"

    def test_lace_eyelets_and_circular_crown_gather_beanie_physics(self, aran_yarn) -> None:
        """Verify Phase 3-2 lace eyelets stay flat & non-penetrating, and circular beanie
        stays 3D round (not flattened to Z=0) with a tightly cinched crown gather top.
        """
        # 1. Lace eyelet motif (flat)
        lace = parse_patch_file(REPO_ROOT / "examples" / "patches" / "lace_eyelets_motif.csv")
        _, lace_res = relax_patch(lace, aran_yarn, solver_config=SolverConfig(iterations=240))
        assert np.all(np.isfinite(lace_res.relaxed_points))
        assert lace_res.metrics.final_min_dist_r >= 0.85

        # 2. Compact 24x12 circular beanie with 2x2 rib brim + 6-spoke crown decreases + gather
        brim = ", ".join(["k", "k", "p", "p"] * 6)
        body = ", ".join(["k"] * 24)
        dec1 = ", ".join(["k", "k", "k2tog", "."] * 6)  # 24 -> 18
        r18 = ", ".join(["k", "k", "k", "."] * 6)
        dec2 = ", ".join(["k", "k2tog", ".", "."] * 6)  # 18 -> 12
        dec3 = ", ".join(["k2tog", ".", ".", "."] * 6)  # 12 -> 6
        mini_hat_csv = (
            "# name: Mini Test Beanie\n# knitting_mode: circular\n# crown_gather: true\n"
            + "\n".join([dec3, dec2, r18, dec1, body, body, brim, brim])
            + "\n"
        )
        mini_hat = parse_patch_text(mini_hat_csv)
        _, hat_res = relax_patch(mini_hat, aran_yarn, solver_config=SolverConfig(iterations=260))
        pts = hat_res.relaxed_points
        info = hat_res.resampled
        assert np.all(np.isfinite(pts))
        assert hat_res.metrics.final_min_dist_r >= 0.70

        core = ~info.is_dummy
        core_pts = pts[core]
        x_span = float(core_pts[:, 0].max() - core_pts[:, 0].min())
        z_span = float(core_pts[:, 2].max() - core_pts[:, 2].min())
        # Must stay round in 3D (X span ~= Z span), NEVER squashed onto Z=0 plane!
        assert 0.85 <= x_span / max(z_span, 1e-6) <= 1.15
        assert z_span > 25.0

        # Crown gather cinches top row radius strictly smaller than brim radius
        brim_pts = pts[core & (info.patch_row == 1)]
        top_pts = pts[core & (info.patch_row == mini_hat.num_rows)]
        r_brim = float(np.mean(np.hypot(brim_pts[:, 0], brim_pts[:, 2])))
        r_top = float(np.mean(np.hypot(top_pts[:, 0], top_pts[:, 2])))
        assert r_top < 0.48 * r_brim, (
            f"Crown failed to cinch: r_top={r_top:.1f}, r_brim={r_brim:.1f}"
        )

    def test_undecreased_circular_crown_gather_and_flat_rims(self, aran_yarn) -> None:
        """Regression test for the 3 circular failure modes:
        1. Row 1 (and open-top Row H) must be strictly horizontal with zero 1-row helical notch.
        2. Un-decreased circular beanie (36x22 all k, crown_gather=True) must close the actual
           final-row STITCH vertices to <= 25% of body radius (not just the drawstring!).
        3. Every top-row stitch crown stays physically coupled to its drawstring eyelet (no
           slip-out / interior yarn ball / unraveled top rows).
        """
        r0 = aran_yarn.thickness.radius_mm

        # A. Un-decreased 36x22 stockinette circular beanie (crown_gather=True)
        beanie_36 = parse_patch_text(
            "# knitting_mode: circular\n# crown_gather: true\n"
            + "\n".join([", ".join(["k"] * 36)] * 22)
            + "\n",
            name="stock_36x22_beanie",
        )
        _, b_res = relax_patch(beanie_36, aran_yarn, solver_config=SolverConfig(iterations=320))
        pts = b_res.relaxed_points
        info = b_res.resampled
        assert np.all(np.isfinite(pts))

        core = ~info.is_dummy
        core_pts = pts[core]
        x_span = float(core_pts[:, 0].max() - core_pts[:, 0].min())
        z_span = float(core_pts[:, 2].max() - core_pts[:, 2].min())
        assert 0.85 <= x_span / max(z_span, 1e-6) <= 1.15

        # 1. Flat Row 1 bottom rim (col 1 vs col 36)
        row1 = core & (info.patch_row == 1) & (info.patch_col > 0)
        y_c1 = float(np.mean(pts[row1 & (info.patch_col == 1), 1]))
        y_cw = float(np.mean(pts[row1 & (info.patch_col == 36), 1]))
        assert abs(y_c1 - y_cw) < 0.25 * info.pitch_y, (
            f"Row 1 helical notch detected: |y(c1)-y(c36)|={abs(y_c1 - y_cw):.2f}mm"
        )

        # 2. Final-row STITCH vertices (excluding drawstring & BOR) close to <= 25% of body radius
        skip_kinds = np.array(
            [k in ("crown_gather", "crown_gather_lead", "bor_step") for k in info.point_kind]
        )
        body_mask = core & (info.patch_row == 6) & (~skip_kinds)
        top_st_mask = core & (info.patch_row == 22) & (~skip_kinds)
        r_body = float(np.mean(np.hypot(pts[body_mask, 0], pts[body_mask, 2])))
        r_top_st = float(np.mean(np.hypot(pts[top_st_mask, 0], pts[top_st_mask, 2])))
        assert r_top_st <= 0.25 * r_body, (
            f"Un-decreased beanie top failed to close: R_top={r_top_st:.2f}mm vs "
            f"R_body={r_body:.2f}mm ({100 * r_top_st / r_body:.1f}%)"
        )

        # 3. Bidirectional eyelet coupling: zero slip-out between every top stitch and drawstring
        gather_by_col: dict[int, int] = {}
        top_by_col: dict[int, list[int]] = {}
        top_pr = info.padded_rows - 1
        for i_pt in range(info.num_points):
            pk = info.point_kind[i_pt]
            pc = int(info.padded_col[i_pt])
            if pc < 0:
                continue
            if pk == "crown_gather" and pc not in gather_by_col:
                gather_by_col[pc] = i_pt
            elif int(info.padded_row[i_pt]) == top_pr and pk not in (
                "crown_gather_lead",
                "bor_step",
                "float",
            ):
                top_by_col.setdefault(pc, []).append(i_pt)

        assert len(gather_by_col) == 36
        max_sep = 0.0
        for col_k, g_idx in gather_by_col.items():
            s_pts = top_by_col[col_k]
            lo = len(s_pts) // 4
            hi = max(lo + 1, (3 * len(s_pts)) // 4)
            c_idx = min(
                s_pts[lo:hi],
                key=lambda idx: float(np.linalg.norm(info.points[idx] - info.points[g_idx])),
            )
            max_sep = max(max_sep, float(np.linalg.norm(pts[c_idx] - pts[g_idx])))
        assert max_sep < 2.2 * r0, (
            f"Drawstring slipped from top stitch: max_sep={max_sep / r0:.2f}r"
        )

        # B. Open-top 36x16 stockinette circular cylinder (crown_gather=False)
        tube_36 = parse_patch_text(
            "# knitting_mode: circular\n# crown_gather: false\n"
            + "\n".join([", ".join(["k"] * 36)] * 16)
            + "\n",
            name="stock_36x16_tube",
        )
        _, t_res = relax_patch(tube_36, aran_yarn, solver_config=SolverConfig(iterations=260))
        t_pts = t_res.relaxed_points
        t_info = t_res.resampled
        t_core = ~t_info.is_dummy
        assert np.all(np.isfinite(t_pts))
        assert t_res.metrics.final_min_dist_r >= 0.90
        for r_check in (1, 16):
            rm = t_core & (t_info.patch_row == r_check) & (t_info.patch_col > 0)
            yt1 = float(np.mean(t_pts[rm & (t_info.patch_col == 1), 1]))
            ytw = float(np.mean(t_pts[rm & (t_info.patch_col == 36), 1]))
            assert abs(yt1 - ytw) < 0.25 * t_info.pitch_y, (
                f"Open-top tube Row {r_check} notch: |y(c1)-y(c36)|={abs(yt1 - ytw):.2f}mm"
            )
        t_skip = np.array([k == "bor_step" for k in t_info.point_kind])
        r_bot_t = float(
            np.mean(
                np.hypot(
                    t_pts[t_core & (t_info.patch_row == 5) & (~t_skip), 0],
                    t_pts[t_core & (t_info.patch_row == 5) & (~t_skip), 2],
                )
            )
        )
        r_top_t = float(
            np.mean(
                np.hypot(
                    t_pts[t_core & (t_info.patch_row == 16) & (~t_skip), 0],
                    t_pts[t_core & (t_info.patch_row == 16) & (~t_skip), 2],
                )
            )
        )
        assert 0.90 <= r_top_t / r_bot_t <= 1.10

    def test_cast_on_and_bind_off_relaxation_flat_and_circular(self, aran_yarn) -> None:
        """Verify cast_on and bind_off stay interlocked with Row 1 / Row H, remain flat without
        curl collapse in flat mode, and stay 360-degree horizontal in circular mode.
        """
        r0 = aran_yarn.thickness.radius_mm

        # 1. Flat 12x12 stockinette finished piece (cast_on + bind_off)
        flat_stock = parse_patch_text(
            "# knitting_mode: flat\n# bottom_edge: cast_on\n# top_edge: bind_off\n"
            + "\n".join([", ".join(["k"] * 12)] * 12)
            + "\n",
            name="flat_stock_finished",
        )
        _, f_res = relax_patch(flat_stock, aran_yarn, solver_config=SolverConfig(iterations=300))
        f_pts = f_res.relaxed_points
        f_info = f_res.resampled
        assert np.all(np.isfinite(f_pts))
        assert f_res.metrics.final_min_dist_r >= 0.95
        # Must stay flat (no stockinette edge curl collapse; PSSO braided chain adds ~1r relief)
        stitch_mask = np.array([k == "stitch" for k in f_info.point_kind])
        stitch_z_span = float(np.max(f_pts[stitch_mask, 2]) - np.min(f_pts[stitch_mask, 2]))
        assert stitch_z_span < 4.5 * r0
        assert f_res.metrics.core_z_std_relaxed_mm < 1.3 * r0
        assert f_res.metrics.core_z_thickness_relaxed_mm < 6.0 * r0

        # Cast-on & bind-off stay tightly coupled to Row 1 and Row 12 (zero detachment)
        co_idx = np.array([k == "cast_on" for k in f_info.point_kind])
        bo_idx = np.array([k == "bind_off" for k in f_info.point_kind])
        r1_idx = (f_info.padded_row == 0) & (~co_idx)
        rtop_idx = (f_info.padded_row == f_info.padded_rows - 1) & (~bo_idx)
        assert abs(float(np.mean(f_pts[co_idx, 1])) - float(np.min(f_pts[r1_idx, 1]))) < (
            1.2 * f_info.pitch_y
        )
        assert abs(float(np.mean(f_pts[bo_idx, 1])) - float(np.max(f_pts[rtop_idx, 1]))) < (
            1.2 * f_info.pitch_y
        )

        # 2. Circular 28x14 neck warmer (cast_on + bind_off)
        circ_nw = parse_patch_text(
            "# knitting_mode: circular\n# bottom_edge: cast_on\n# top_edge: bind_off\n"
            + "\n".join([", ".join(["k"] * 28)] * 14)
            + "\n",
            name="circ_neckwarmer_finished",
        )
        _, c_res = relax_patch(circ_nw, aran_yarn, solver_config=SolverConfig(iterations=300))
        c_pts = c_res.relaxed_points
        c_info = c_res.resampled
        assert np.all(np.isfinite(c_pts))
        assert c_res.metrics.final_min_dist_r >= 0.95
        # Both cast-on (Row 1) and bind-off (Row 14) circular rims remain strictly horizontal
        for kind_check in ("cast_on", "bind_off"):
            km = np.array([k == kind_check for k in c_info.point_kind])
            y_c1 = float(np.mean(c_pts[km & (c_info.patch_col == 1), 1]))
            y_cw = float(np.mean(c_pts[km & (c_info.patch_col == 28), 1]))
            assert abs(y_c1 - y_cw) < 0.25 * c_info.pitch_y, (
                f"Circular {kind_check} rim step: |y(c1)-y(c28)|={abs(y_c1 - y_cw):.2f}mm"
            )

    def test_alternating_kp_bulky_bind_off_continuity_and_clearance(self) -> None:
        """Alternating k/p PSSO 2-legged bind-off on bulky yarn must maintain clean initial
        clearances (>= 0.50 r0) against both Row H and self-links, converge with zero penetration
        (>= 1.05 r0), keep the horizontal braid balanced in Z, and match swatch width.
        """
        import torch

        from keito.solver.relax import _closest_segment_params

        bulky = load_yarn_file(REPO_ROOT / "examples" / "yarns" / "undyed_heather_bulky.yaml")
        seed_patch = parse_patch_file(REPO_ROOT / "examples" / "patches" / "seed_swatch_10x10.csv")
        cfg = SolverConfig(device="auto", iterations=220)
        _, res = relax_patch(seed_patch, bulky, solver_config=cfg)
        rs = res.resampled
        r0 = bulky.thickness.radius_mm

        bo_segs = [
            i
            for i in range(rs.num_points - 1)
            if rs.point_kind[i] == "bind_off" or rs.point_kind[i + 1] == "bind_off"
        ]
        r_top_segs = [
            i
            for i in range(rs.num_points - 1)
            if rs.patch_row[i] == seed_patch.num_rows and rs.point_kind[i] == "stitch"
        ]
        arc_mid = 0.5 * (rs.arc_lengths[:-1] + rs.arc_lengths[1:])
        excl = cfg.exclusion_arc_scale * r0

        def min_seg_dist_r(pts: np.ndarray, sa: list[int], sb: list[int], same: bool) -> float:
            pair_a, pair_b = [], []
            for idx_a, a in enumerate(sa):
                for b in sb[(idx_a + 1 if same else 0) :]:
                    if abs(arc_mid[a] - arc_mid[b]) >= excl:
                        pair_a.append(a)
                        pair_b.append(b)
            ta = torch.tensor(pair_a, dtype=torch.long)
            tb = torch.tensor(pair_b, dtype=torch.long)
            pt = torch.tensor(pts, dtype=torch.float32)
            p0, p1 = pt[ta], pt[ta + 1]
            q0, q1 = pt[tb], pt[tb + 1]
            s_p, t_p = _closest_segment_params(p0, p1, q0, q1)
            diff = (p0 + s_p.unsqueeze(-1) * (p1 - p0)) - (q0 + t_p.unsqueeze(-1) * (q1 - q0))
            return float(torch.min(torch.linalg.norm(diff, dim=-1)).item()) / r0

        # 1. Clean initial clearances (zero piercing against Row H or adjacent PSSO links)
        init_bo_rH = min_seg_dist_r(rs.points, bo_segs, r_top_segs, same=False)
        init_bo_bo = min_seg_dist_r(rs.points, bo_segs, bo_segs, same=True)
        assert init_bo_rH >= 0.50, f"Initial bind_off vs Row H piercing: {init_bo_rH:.3f}r"
        assert init_bo_bo >= 0.50, f"Initial bind_off self-piercing: {init_bo_bo:.3f}r"

        # 2. After relaxation: finite and non-penetrating (>= 1.05 r0)
        rel_pts = res.relaxed_points
        assert np.all(np.isfinite(rel_pts))
        rel_bo_rH = min_seg_dist_r(rel_pts, bo_segs, r_top_segs, same=False)
        rel_bo_bo = min_seg_dist_r(rel_pts, bo_segs, bo_segs, same=True)
        assert rel_bo_rH >= 1.05, f"Relaxed bind_off vs Row H clearance: {rel_bo_rH:.3f}r"
        assert rel_bo_bo >= 1.05, f"Relaxed bind_off self clearance: {rel_bo_bo:.3f}r"

        # 3. Balanced top horizontal braid across k/p columns and accurate swatch width match
        bo_mask = np.array([k == "bind_off" for k in rs.point_kind])
        bo_y_med = float(np.median(rel_pts[bo_mask, 1]))
        top_braid = bo_mask & (rel_pts[:, 1] >= bo_y_med)
        col_mean_z = [
            float(np.mean(rel_pts[top_braid & (rs.patch_col == c), 2]))
            for c in range(1, seed_patch.num_cols + 1)
            if np.any(top_braid & (rs.patch_col == c))
        ]
        assert float(np.std(col_mean_z)) < 0.30 * r0, (
            f"bind_off top braid Z split across k/p columns: std_z={np.std(col_mean_z) / r0:.3f}r"
        )
        mid_mask = np.array(
            [
                k == "stitch" and 4 <= r <= 7
                for k, r in zip(rs.point_kind, rs.patch_row, strict=True)
            ]
        )
        bo_w = float(np.max(rel_pts[bo_mask, 0]) - np.min(rel_pts[bo_mask, 0]))
        mid_w = float(np.max(rel_pts[mid_mask, 0]) - np.min(rel_pts[mid_mask, 0]))
        assert 0.95 <= bo_w / mid_w <= 1.05, f"bind_off width distortion: {bo_w / mid_w:.3f}"

        # 4. Long-Tail cast-on: clean initial/relaxed clearances, s-independent horizontal bottom
        # cord (zero k/p Z drop-out), and rectangular width match.
        co_segs = [
            i
            for i in range(rs.num_points - 1)
            if rs.point_kind[i] in ("cast_on", "cast_on_join")
            or rs.point_kind[i + 1] in ("cast_on", "cast_on_join")
        ]
        r1_segs = [
            i
            for i in range(rs.num_points - 1)
            if rs.patch_row[i] == 1 and rs.point_kind[i] == "stitch"
        ]
        init_co_r1 = min_seg_dist_r(rs.points, co_segs, r1_segs, same=False)
        init_co_co = min_seg_dist_r(rs.points, co_segs, co_segs, same=True)
        assert init_co_r1 >= 0.50, f"Initial cast_on vs Row 1 clearance: {init_co_r1:.3f}r"
        assert init_co_co >= 0.50, f"Initial cast_on self clearance: {init_co_co:.3f}r"

        rel_co_r1 = min_seg_dist_r(rel_pts, co_segs, r1_segs, same=False)
        rel_co_co = min_seg_dist_r(rel_pts, co_segs, co_segs, same=True)
        assert rel_co_r1 >= 1.05, f"Relaxed cast_on vs Row 1 clearance: {rel_co_r1:.3f}r"
        assert rel_co_co >= 1.05, f"Relaxed cast_on self clearance: {rel_co_co:.3f}r"

        co_mask = np.array([k == "cast_on" for k in rs.point_kind])
        co_y_q35 = float(np.quantile(rel_pts[co_mask, 1], 0.35))
        bot_cord = co_mask & (rel_pts[:, 1] <= co_y_q35)
        co_col_mean_z = [
            float(np.mean(rel_pts[bot_cord & (rs.patch_col == c), 2]))
            for c in range(1, seed_patch.num_cols + 1)
            if np.any(bot_cord & (rs.patch_col == c))
        ]
        co_col_max_z = [
            float(np.max(rel_pts[bot_cord & (rs.patch_col == c), 2]))
            for c in range(1, seed_patch.num_cols + 1)
            if np.any(bot_cord & (rs.patch_col == c))
        ]
        assert min(co_col_max_z) > 0.50 * r0, (
            f"cast_on front cord missing under purl: min_max_z={min(co_col_max_z) / r0:.3f}r"
        )
        assert float(np.std(co_col_mean_z)) < 0.35 * r0, (
            f"cast_on bottom cord Z split across k/p: std_z={np.std(co_col_mean_z) / r0:.3f}r"
        )
        co_all_mask = np.array([k in ("cast_on", "cast_on_join") for k in rs.point_kind])
        co_w = float(np.max(rel_pts[co_all_mask, 0]) - np.min(rel_pts[co_all_mask, 0]))
        assert 0.95 <= co_w / mid_w <= 1.05, f"cast_on width distortion: {co_w / mid_w:.3f}"

    def test_relaxed_knit_has_upright_v_shape_interlock_and_no_shingling(self, aran_yarn) -> None:
        """Verify relaxed knit stitches stay upright V (width_upper > width_lower), centered on
        column c, interlocked (row r crown behind row r+1 root), and symmetric without shingling.
        """
        stock_12x10 = parse_patch_file(REPO_ROOT / "examples" / "patches" / "basic_stockinette.csv")
        _, res = relax_patch(stock_12x10, aran_yarn, solver_config=SolverConfig(iterations=400))
        pts = res.relaxed_points
        info = res.resampled
        r0 = info.yarn_radius_mm
        px, py = info.pitch_x, info.pitch_y
        core = ~info.is_dummy

        w_lows: list[float] = []
        w_ups: list[float] = []
        z_asyms: list[float] = []
        center_errs: list[float] = []
        crown_vs_root_z: list[float] = []

        for r in range(3, stock_12x10.num_rows - 2):
            for c in range(3, stock_12x10.num_cols - 1):
                p = pts[core & (info.patch_row == r) & (info.patch_col == c)]
                xc = float(np.mean(p[:, 0]))

                # Visible RS (+Z) front legs split cleanly into lower half vs upper half per side
                front = p[p[:, 2] > 0.25 * r0]
                left_f = front[front[:, 0] < xc]
                right_f = front[front[:, 0] > xc]
                assert len(left_f) >= 2 and len(right_f) >= 2
                y_mid = 0.5 * (float(np.min(front[:, 1])) + float(np.max(front[:, 1])))
                ll = left_f[left_f[:, 1] <= y_mid]
                ul = left_f[left_f[:, 1] > y_mid]
                lr = right_f[right_f[:, 1] <= y_mid]
                ur = right_f[right_f[:, 1] > y_mid]
                assert len(ll) > 0 and len(lr) > 0 and len(ul) > 0 and len(ur) > 0

                w_low = (float(np.mean(lr[:, 0])) - float(np.mean(ll[:, 0]))) / px
                w_up = (float(np.mean(ur[:, 0])) - float(np.mean(ul[:, 0]))) / px
                assert w_up > w_low + 0.12, (
                    f"Stitch ({r},{c}) is not an upright V: w_low={w_low:.3f}, w_up={w_up:.3f}"
                )
                w_lows.append(w_low)
                w_ups.append(w_up)

                # Upright V centered on column c (midpoint of upper legs aligns with stitch center)
                v_mid_x = 0.5 * (float(np.mean(ul[:, 0])) + float(np.mean(ur[:, 0])))
                center_errs.append(abs(v_mid_x - xc) / px)

                # Anti-shingling: left & right front legs share symmetric +Z height
                z_asyms.append(abs(float(np.mean(ll[:, 2])) - float(np.mean(lr[:, 2]))) / r0)
                z_asyms.append(abs(float(np.mean(ul[:, 2])) - float(np.mean(ur[:, 2]))) / r0)

                # Interlock Z relation: Row r crown apex sits strictly behind (-Z) Row r+1 root (+Z)
                p_next = pts[core & (info.patch_row == r + 1) & (info.patch_col == c)]
                crown = p[
                    (p[:, 1] >= float(np.max(p[:, 1])) - 0.25 * py)
                    & (np.abs(p[:, 0] - xc) <= 0.25 * px)
                ]
                next_front = p_next[p_next[:, 2] > 0.25 * r0]
                next_root = next_front[
                    next_front[:, 1] <= float(np.min(next_front[:, 1])) + 0.45 * py
                ]
                assert len(crown) > 0 and len(next_root) > 0
                assert float(np.mean(crown[:, 2])) < float(np.mean(next_root[:, 2])) - 0.8 * r0
                crown_vs_root_z.append(
                    (float(np.mean(next_root[:, 2])) - float(np.mean(crown[:, 2]))) / r0
                )

        assert float(np.mean(w_ups)) > 1.45 * float(np.mean(w_lows))
        assert float(np.mean(center_errs)) < 0.05
        assert float(np.mean(z_asyms)) < 0.25, (
            f"Excessive leg shingling asymmetry: {np.mean(z_asyms):.2f}r"
        )
        assert float(np.mean(crown_vs_root_z)) > 1.0


class TestCacheReskinningAndRelaxedHtml:
    def test_cache_json_round_trip_and_instant_reskin(self, tmp_path: Path, aran_yarn) -> None:
        patch = parse_patch_text("k, k, mb, k\nk, CL(k/k), _, k\nk, k, k, k\n", name="mini_cable")
        topo_cfg = TopologyConfig(pad_left=1, pad_right=1, pad_bottom=1, pad_top=1)
        sol_cfg = SolverConfig(device="auto", iterations=120)
        _, result = relax_patch(patch, aran_yarn, topology_config=topo_cfg, solver_config=sol_cfg)

        cache = build_relaxed_cache(patch, aran_yarn, result, topology_config=topo_cfg)
        json_path = cache.to_json_file(tmp_path / "mini_cable.json")
        loaded = RelaxedPatchCache.from_json_file(json_path)

        assert loaded.num_points == cache.num_points
        assert len(loaded.bobble_markers) == 1
        assert np.allclose(loaded.points_array(), result.relaxed_points, atol=1e-4)

        # Recolor with identical thickness & gauge -> instant reskin succeeds without re-running!
        recolored_yarn = load_yarn_yaml(
            "schema_version: 1\n"
            "id: crimson_aran\n"
            "name: Crimson Merino Aran\n"
            "color:\n"
            "  pattern: solid\n"
            "  base_color: '#9B2226'\n"
            "thickness:\n"
            "  diameter_mm: 2.6\n"
            "  slub:\n"
            "    amplitude: 0.2\n"
            "    affect_physics: false\n"
            "gauge:\n"
            "  mode: absolute\n"
            "  stitches_per_10cm: 18.0\n"
            "  rows_per_10cm: 24.0\n"
        )
        reskinned = loaded.reskin_with_yarn(recolored_yarn)
        assert reskinned.yarn_id == "crimson_aran"
        assert reskinned.points == loaded.points
        assert np.std(reskinned.radii_array()) > 0.05

        # Incompatible thickness -> reskin must refuse cleanly.
        heavier_yarn = load_yarn_file(TWEED_SLUB_YARN_PATH)
        with pytest.raises(ValueError, match="physics_cache_key differs"):
            loaded.reskin_with_yarn(heavier_yarn)

        # Relaxed Plotly figure has interactive heatmap / row / initial / overlay toggles.
        fig = build_relaxed_figure(loaded)
        assert fig.layout.scene.aspectmode == "data"
        button_labels = [b.label for b in fig.layout.updatemenus[0].buttons]
        assert "Relaxed: Z-Depth Heatmap" in button_labels
        assert "Relaxed: Row Colors" in button_labels
        assert "Initial (Pre-Relax)" in button_labels
        assert "Compare Overlay" in button_labels

        html_path = export_relaxed_html(loaded, tmp_path / "mini_cable.html")
        assert html_path.exists()
        assert html_path.stat().st_size > 10_000

    def test_cli_relax_subcommand(self, tmp_path: Path) -> None:
        patch_file = tmp_path / "tiny.csv"
        patch_file.write_text("k, p, k\np, k, p\n", encoding="utf-8")
        out_json = tmp_path / "tiny.json"
        out_html = tmp_path / "tiny.html"

        rc = cli_main(
            [
                "relax",
                "--patch",
                str(patch_file),
                "--yarn",
                str(ARAN_YARN_PATH),
                "--iterations",
                "80",
                "--pad",
                "1",
                "--out-json",
                str(out_json),
                "--out-html",
                str(out_html),
            ]
        )
        assert rc == 0
        assert out_json.exists()
        assert out_html.exists()
        loaded = RelaxedPatchCache.from_json_file(out_json)
        assert loaded.metrics.iterations == 80
