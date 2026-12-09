"""Unit tests for KEITO yarn YAML schema, gauge normalization, and physics cache key."""

from __future__ import annotations

import math

import pytest

from keito.models.yarn import (
    PLUMP_DIAMETER_TO_WIDTH_RATIO,
    PLUMP_LOOP_LENGTH_RATIO,
    SIMPLE_STYLE_SPECS,
    STANDARD_ASPECT_RATIO,
    STANDARD_DIAMETER_TO_WIDTH_RATIO,
    STANDARD_LOOP_LENGTH_RATIO,
    AbsoluteGaugeConfig,
    FiberBlendItem,
    GradientColorConfig,
    GradientStop,
    LabelSpecConfig,
    MelangeColorConfig,
    RelativeGaugeConfig,
    SolidColorConfig,
    TweedColorConfig,
    compute_label_physics,
    compute_simple_gauge_spec,
    estimate_yarn_from_label,
    normalize_gauge,
    recommended_diameter_for_gauge,
)
from keito.parsers import YarnConfigError, load_yarn_yaml


def _base_yaml(*, color_block: str, gauge_block: str, thickness_block: str | None = None) -> str:
    thickness = thickness_block or "  diameter_mm: 2.6\n"
    return (
        "schema_version: 1\n"
        "name: Test Yarn\n"
        "color:\n"
        f"{color_block}"
        "thickness:\n"
        f"{thickness}"
        "gauge:\n"
        f"{gauge_block}"
    )


class TestYarnColorAndThicknessSchema:
    def test_solid_melange_tweed_color_models(self) -> None:
        solid_yaml = _base_yaml(
            color_block="  pattern: solid\n  base_color: '#abc123'\n  variation: 0.08\n",
            gauge_block="  mode: absolute\n  stitches_per_10cm: 18\n  rows_per_10cm: 24\n",
        )
        solid = load_yarn_yaml(solid_yaml)
        assert isinstance(solid.color, SolidColorConfig)
        assert solid.color.base_color == "#ABC123"
        assert solid.thickness.radius_mm == pytest.approx(1.3)
        assert solid.thickness.diameter_mm == pytest.approx(2.6)

        melange_yaml = _base_yaml(
            color_block=(
                "  pattern: melange\n"
                "  colors: ['#112233', '#445566', '#778899']\n"
                "  weights: [2, 1, 1]\n"
                "  granularity: 0.8\n"
            ),
            gauge_block="  mode: absolute\n  stitches_per_10cm: 20\n  rows_per_10cm: 26\n",
            thickness_block="  radius_mm: 1.2\n",
        )
        melange = load_yarn_yaml(melange_yaml)
        assert isinstance(melange.color, MelangeColorConfig)
        assert melange.color.normalized_weights == pytest.approx((0.5, 0.25, 0.25))
        assert melange.thickness.diameter_mm == pytest.approx(2.4)

        tweed_yaml = _base_yaml(
            color_block=(
                "  pattern: tweed\n"
                "  base_color: '#d8ccb8'\n"
                "  nep_colors: ['#aa3322', '#224466']\n"
                "  nep_size_mm: 1.6\n"
                "  nep_frequency: 0.3\n"
            ),
            gauge_block="  mode: relative\n  loop_length_ratio: 9.0\n  aspect_ratio: 0.75\n",
            thickness_block=(
                "  diameter_mm: 3.0\n"
                "  slub:\n"
                "    amplitude: 0.25\n"
                "    pitch_mm: 40.0\n"
                "    irregularity: 0.4\n"
                "    affect_physics: true\n"
            ),
        )
        tweed = load_yarn_yaml(tweed_yaml)
        assert isinstance(tweed.color, TweedColorConfig)
        assert tweed.color.normalized_nep_weights == pytest.approx((0.5, 0.5))
        assert tweed.thickness.slub.is_enabled is True
        assert tweed.thickness.slub.affect_physics is True

    def test_radius_and_diameter_mutually_exclusive(self) -> None:
        bad = _base_yaml(
            color_block="  pattern: solid\n  base_color: '#FFFFFF'\n",
            gauge_block="  mode: absolute\n  stitches_per_10cm: 18\n  rows_per_10cm: 24\n",
            thickness_block="  radius_mm: 1.5\n  diameter_mm: 3.0\n",
        )
        with pytest.raises(YarnConfigError, match="not both"):
            load_yarn_yaml(bad)


class TestGaugeNormalizationAndCacheKey:
    @pytest.mark.parametrize(
        ("diameter_mm", "sts", "rows"),
        [
            (1.2, 32.0, 42.0),  # fingering sock
            (2.5, 18.0, 24.0),  # aran wool
            (4.5, 12.0, 16.0),  # bulky wool
            (2.0, 20.0, 20.0 / (math.pi / 4.0)),  # exact critical alpha == pi/4 (A == 0)
            (2.0, 22.0, 20.0),  # tall aspect ratio (alpha > 1)
        ],
    )
    def test_absolute_and_relative_gauge_round_trip(
        self, diameter_mm: float, sts: float, rows: float
    ) -> None:
        abs_cfg = AbsoluteGaugeConfig(stitches_per_10cm=sts, rows_per_10cm=rows)
        ng_abs = normalize_gauge(abs_cfg, diameter_mm)

        rel_cfg = RelativeGaugeConfig(
            loop_length_ratio=ng_abs.loop_length_ratio,
            aspect_ratio=ng_abs.aspect_ratio,
        )
        ng_rel = normalize_gauge(rel_cfg, diameter_mm)

        assert ng_rel.stitch_width_ratio == pytest.approx(ng_abs.stitch_width_ratio, rel=1e-12)
        assert ng_rel.stitch_height_ratio == pytest.approx(ng_abs.stitch_height_ratio, rel=1e-12)
        assert ng_rel.stitch_width_mm == pytest.approx(ng_abs.stitch_width_mm, rel=1e-12)
        assert ng_rel.stitch_height_mm == pytest.approx(ng_abs.stitch_height_mm, rel=1e-12)
        assert ng_rel.stitches_per_10cm == pytest.approx(sts, rel=1e-12)
        assert ng_rel.rows_per_10cm == pytest.approx(rows, rel=1e-12)
        assert ng_rel.loop_length_mm == pytest.approx(ng_abs.loop_length_mm, rel=1e-12)

    def test_physics_cache_key_reusable_across_visual_changes_and_gauge_modes(self) -> None:
        yarn_abs = load_yarn_yaml(
            _base_yaml(
                color_block="  pattern: solid\n  base_color: '#EFE6D5'\n",
                gauge_block="  mode: absolute\n  stitches_per_10cm: 18.0\n  rows_per_10cm: 24.0\n",
                thickness_block="  diameter_mm: 2.5\n",
            )
        )
        ng = yarn_abs.normalized_gauge

        # Different color, surface, name, non-physics slub, AND specified via relative gauge!
        yarn_recolored = load_yarn_yaml(
            "schema_version: 1\n"
            "name: Recolored Variant\n"
            "color:\n"
            "  pattern: melange\n"
            "  colors: ['#112233', '#99AABB']\n"
            "  granularity: 0.9\n"
            "thickness:\n"
            "  radius_mm: 1.25\n"
            "  slub:\n"
            "    amplitude: 0.2\n"
            "    affect_physics: false\n"
            "gauge:\n"
            "  mode: relative\n"
            f"  loop_length_ratio: {ng.loop_length_ratio:.10f}\n"
            f"  aspect_ratio: {ng.aspect_ratio:.10f}\n"
            "surface:\n"
            "  fuzz:\n"
            "    density: 0.9\n"
            "    length_mm: 4.0\n"
            "  luster:\n"
            "    roughness: 0.2\n"
            "    sheen: 1.0\n"
        )
        assert yarn_abs.physics_cache_key() == yarn_recolored.physics_cache_key()

        # Enabling affect_physics on slub must change the physics cache key.
        yarn_phys_slub = load_yarn_yaml(
            _base_yaml(
                color_block="  pattern: solid\n  base_color: '#EFE6D5'\n",
                gauge_block="  mode: absolute\n  stitches_per_10cm: 18.0\n  rows_per_10cm: 24.0\n",
                thickness_block=(
                    "  diameter_mm: 2.5\n  slub:\n    amplitude: 0.2\n    affect_physics: true\n"
                ),
            )
        )
        assert yarn_phys_slub.physics_cache_key() != yarn_abs.physics_cache_key()


class TestYarnValidationErrors:
    def test_invalid_hex_color(self) -> None:
        bad = _base_yaml(
            color_block="  pattern: solid\n  base_color: '#GGGGGG'\n",
            gauge_block="  mode: absolute\n  stitches_per_10cm: 18\n  rows_per_10cm: 24\n",
        )
        with pytest.raises(YarnConfigError, match="Invalid hex color"):
            load_yarn_yaml(bad)

    def test_melange_color_count_and_weight_mismatch(self) -> None:
        too_few = _base_yaml(
            color_block="  pattern: melange\n  colors: ['#112233']\n",
            gauge_block="  mode: absolute\n  stitches_per_10cm: 18\n  rows_per_10cm: 24\n",
        )
        with pytest.raises(YarnConfigError):
            load_yarn_yaml(too_few)

        bad_weights = _base_yaml(
            color_block=(
                "  pattern: melange\n  colors: ['#112233', '#445566']\n  weights: [0.5, 0.3, 0.2]\n"
            ),
            gauge_block="  mode: absolute\n  stitches_per_10cm: 18\n  rows_per_10cm: 24\n",
        )
        with pytest.raises(YarnConfigError, match="must match color count"):
            load_yarn_yaml(bad_weights)

    def test_unknown_yaml_key_rejected(self) -> None:
        typo = (
            _base_yaml(
                color_block="  pattern: solid\n  base_color: '#FFFFFF'\n",
                gauge_block="  mode: absolute\n  stitches_per_10cm: 18\n  rows_per_10cm: 24\n",
            )
            + "surface:\n  luster:\n    rougness: 0.5\n"
        )
        with pytest.raises(YarnConfigError, match="Extra inputs are not permitted"):
            load_yarn_yaml(typo)

    def test_loop_length_below_geometric_minimum_rejected(self) -> None:
        bad = _base_yaml(
            color_block="  pattern: solid\n  base_color: '#FFFFFF'\n",
            gauge_block="  mode: relative\n  loop_length_ratio: 3.2\n  aspect_ratio: 0.75\n",
        )
        with pytest.raises(YarnConfigError):
            load_yarn_yaml(bad)

    def test_invalid_yaml_syntax(self) -> None:
        with pytest.raises(YarnConfigError, match="Invalid YAML syntax"):
            load_yarn_yaml("name: [unclosed\n")

    def test_japanese_commercial_yarn_weight_gauge_calibration(self) -> None:
        """Auto-gauge (lambda=8.07, alpha=0.74) matches Japanese commercial yarn label ranges."""
        expectations = [
            (2.0, (25.0, 27.0), (34.0, 36.0)),  # 中細
            (2.3, (22.0, 23.5), (29.0, 31.5)),  # 合太
            (2.7, (18.0, 20.0), (24.5, 27.0)),  # 並太
            (3.2, (16.0, 17.0), (21.5, 23.0)),  # アラン
            (3.9, (13.0, 14.0), (17.5, 19.0)),  # 極太
        ]
        rel = RelativeGaugeConfig(
            loop_length_ratio=STANDARD_LOOP_LENGTH_RATIO,
            aspect_ratio=STANDARD_ASPECT_RATIO,
        )
        for diam, (s_lo, s_hi), (r_lo, r_hi) in expectations:
            ng = normalize_gauge(rel, diameter_mm=diam)
            assert s_lo <= ng.stitches_per_10cm <= s_hi
            assert r_lo <= ng.rows_per_10cm <= r_hi
            assert diam / ng.stitch_width_mm == pytest.approx(
                STANDARD_DIAMETER_TO_WIDTH_RATIO, abs=0.01
            )

        assert recommended_diameter_for_gauge(19.0) == pytest.approx(2.74, abs=0.02)
        assert recommended_diameter_for_gauge(17.0, plump=False) == pytest.approx(3.06, abs=0.02)
        assert recommended_diameter_for_gauge(15.0, plump=True) == pytest.approx(3.87, abs=0.02)

        # Plump auto-gauge matches 58% fill ratio
        ng_plump = normalize_gauge(
            RelativeGaugeConfig(
                loop_length_ratio=PLUMP_LOOP_LENGTH_RATIO,
                aspect_ratio=STANDARD_ASPECT_RATIO,
            ),
            diameter_mm=3.87,
        )
        assert 3.87 / ng_plump.stitch_width_mm == pytest.approx(
            PLUMP_DIAMETER_TO_WIDTH_RATIO, abs=0.01
        )

    def test_plump_flag_backward_compatibility_and_cache_key(self) -> None:
        base_yaml = _base_yaml(
            color_block="  pattern: solid\n  base_color: '#6C849A'\n",
            gauge_block="  mode: absolute\n  stitches_per_10cm: 15\n  rows_per_10cm: 20\n",
            thickness_block="  diameter_mm: 3.8\n",
        )
        plump_yaml = _base_yaml(
            color_block="  pattern: solid\n  base_color: '#6C849A'\n",
            gauge_block="  mode: absolute\n  stitches_per_10cm: 15\n  rows_per_10cm: 20\n",
            thickness_block="  diameter_mm: 3.8\n  plump: true\n",
        )
        y_std = load_yarn_yaml(base_yaml)
        y_plump = load_yarn_yaml(plump_yaml)
        assert y_std.thickness.plump is False
        assert y_plump.thickness.plump is True
        assert y_std.physics_cache_key() != y_plump.physics_cache_key()


class TestCommercialLabelPhysicsAndContinuousMechanics:
    def test_label_spec_list_and_dict_fibers_normalize_to_100_percent(self) -> None:
        from_list = LabelSpecConfig(
            ball_weight_g=25.0,
            ball_length_m=44.0,
            fibers=[
                FiberBlendItem(fiber="acrylic", percent=85.0),
                FiberBlendItem(fiber="wool", percent=15.0),
            ],
            spinning_style="bulky",
        )
        from_dict = LabelSpecConfig.model_validate(
            {
                "ball_weight_g": 25.0,
                "ball_length_m": 44.0,
                "fibers": {"acrylic": 42.5, "wool": 7.5},
                "spinning_style": "bulky",
            }
        )
        assert from_list.normalized_fibers["acrylic"] == pytest.approx(0.85, abs=1e-4)
        assert from_list.normalized_fibers["wool"] == pytest.approx(0.15, abs=1e-4)
        assert from_dict.normalized_fibers["acrylic"] == pytest.approx(0.85, abs=1e-4)
        assert from_dict.normalized_fibers["wool"] == pytest.approx(0.15, abs=1e-4)

        with pytest.raises(ValueError):
            LabelSpecConfig(ball_weight_g=0.0, ball_length_m=44.0)

    def test_three_commercial_yarn_label_estimates(self) -> None:
        # 1. Dense wool: 20g/29m, Wool 100%, standard, 17x24
        wool_est = compute_label_physics(
            LabelSpecConfig(
                ball_weight_g=20.0,
                ball_length_m=29.0,
                fibers=[FiberBlendItem(fiber="wool", percent=100.0)],
                spinning_style="standard",
            ),
            stitches_per_10cm=17.0,
            rows_per_10cm=24.0,
        )
        # 2. Bulky acrylic-wool: 25g/44m, Acrylic 85% + Wool 15%, bulky, 15x20
        bulky_est = estimate_yarn_from_label(
            LabelSpecConfig(
                ball_weight_g=25.0,
                ball_length_m=44.0,
                fibers=[
                    FiberBlendItem(fiber="acrylic", percent=85.0),
                    FiberBlendItem(fiber="wool", percent=15.0),
                ],
                spinning_style="bulky",
            ),
            stitches_per_10cm=15.0,
            rows_per_10cm=20.0,
        )
        # 3. Crisp cotton: 40g/95m, Cotton 100%, crisp, 23x31
        cotton_est = compute_label_physics(
            LabelSpecConfig(
                ball_weight_g=40.0,
                ball_length_m=95.0,
                fibers=[FiberBlendItem(fiber="cotton", percent=100.0)],
                spinning_style="crisp",
            ),
            stitches_per_10cm=23.0,
            rows_per_10cm=31.0,
        )
        # 4. Brushed mohair-alpaca blend for fuzz ordering check
        mohair_est = compute_label_physics(
            LabelSpecConfig(
                ball_weight_g=25.0,
                ball_length_m=100.0,
                fibers=[
                    FiberBlendItem(fiber="mohair", percent=60.0),
                    FiberBlendItem(fiber="alpaca", percent=40.0),
                ],
                spinning_style="bulky",
            ),
            stitches_per_10cm=18.0,
            rows_per_10cm=24.0,
        )

        # Linear density & core diameter sanity
        assert wool_est.tex == pytest.approx(689.7, abs=0.5)
        assert wool_est.meters_per_gram == pytest.approx(1.45, abs=0.02)
        assert bulky_est.tex == pytest.approx(568.2, abs=0.5)
        assert bulky_est.meters_per_gram == pytest.approx(1.76, abs=0.02)
        assert cotton_est.tex == pytest.approx(421.1, abs=0.5)
        assert cotton_est.avg_fiber_density_g_cm3 == pytest.approx(1.54, abs=0.01)

        # Air porosity, compressibility, elasticity, and surface ordering
        assert bulky_est.air_fraction > wool_est.air_fraction
        assert bulky_est.air_category == "bulky"
        assert bulky_est.plump is True
        assert wool_est.plump is False
        assert cotton_est.plump is False

        assert bulky_est.compressibility > wool_est.compressibility > cotton_est.compressibility
        assert wool_est.elasticity > cotton_est.elasticity
        assert mohair_est.fuzz_density > wool_est.fuzz_density > cotton_est.fuzz_density
        assert cotton_est.twist_definition > wool_est.twist_definition > bulky_est.twist_definition

    def test_label_physics_guards_extreme_gauges(self) -> None:
        # Thin lace yarn on wide gauge shouldn't turn into a 5mm rope
        lace_est = compute_label_physics(
            LabelSpecConfig(
                ball_weight_g=25.0,
                ball_length_m=220.0,
                fibers=[FiberBlendItem(fiber="wool", percent=100.0)],
                spinning_style="crisp",
            ),
            stitches_per_10cm=10.0,
            rows_per_10cm=14.0,
        )
        assert lace_est.estimated_diameter_mm <= 4.25 * lace_est.core_diameter_mm + 0.02

        # Heavy roving on very tight gauge respects solid core floor >= 1.35 * d_core
        heavy_est = compute_label_physics(
            LabelSpecConfig(
                ball_weight_g=100.0,
                ball_length_m=40.0,
                fibers=[FiberBlendItem(fiber="wool", percent=100.0)],
                spinning_style="standard",
            ),
            stitches_per_10cm=40.0,
            rows_per_10cm=52.0,
        )
        assert heavy_est.estimated_diameter_mm >= 1.35 * heavy_est.core_diameter_mm - 0.02
        assert 0.0 <= heavy_est.air_fraction <= 0.99

    def test_continuous_mechanics_backward_compat_and_cache_key(self) -> None:
        legacy = load_yarn_yaml(
            _base_yaml(
                color_block="  pattern: solid\n  base_color: '#6C849A'\n",
                gauge_block="  mode: absolute\n  stitches_per_10cm: 18\n  rows_per_10cm: 24\n",
                thickness_block="  diameter_mm: 2.8\n",
            )
        )
        assert legacy.label_spec is None
        assert legacy.thickness.compressibility is None
        assert legacy.thickness.elasticity is None
        assert legacy.thickness.effective_compressibility == pytest.approx(0.35)
        assert legacy.thickness.effective_elasticity == pytest.approx(0.72)

        # Adding label_spec alone (without changing mechanics/diameter/gauge) keeps cache key
        with_label = load_yarn_yaml(
            _base_yaml(
                color_block="  pattern: solid\n  base_color: '#6C849A'\n",
                gauge_block="  mode: absolute\n  stitches_per_10cm: 18\n  rows_per_10cm: 24\n",
                thickness_block="  diameter_mm: 2.8\n",
            )
            + "label_spec:\n"
            "  ball_weight_g: 25\n"
            "  ball_length_m: 44\n"
            "  spinning_style: standard\n"
            "  fibers:\n"
            "    - fiber: wool\n"
            "      percent: 100\n"
        )
        assert with_label.label_spec is not None
        assert with_label.physics_cache_key() == legacy.physics_cache_key()

        # Changing compressibility or elasticity changes physics_cache_key
        high_comp = load_yarn_yaml(
            _base_yaml(
                color_block="  pattern: solid\n  base_color: '#6C849A'\n",
                gauge_block="  mode: absolute\n  stitches_per_10cm: 18\n  rows_per_10cm: 24\n",
                thickness_block="  diameter_mm: 2.8\n  compressibility: 0.90\n",
            )
        )
        low_elas = load_yarn_yaml(
            _base_yaml(
                color_block="  pattern: solid\n  base_color: '#6C849A'\n",
                gauge_block="  mode: absolute\n  stitches_per_10cm: 18\n  rows_per_10cm: 24\n",
                thickness_block="  diameter_mm: 2.8\n  elasticity: 0.15\n",
            )
        )
        assert high_comp.physics_cache_key() != legacy.physics_cache_key()
        assert low_elas.physics_cache_key() != legacy.physics_cache_key()
        assert high_comp.physics_cache_key() != low_elas.physics_cache_key()

    def test_label_physics_preserves_recommended_diameter_on_manual_override(self) -> None:
        """Manual diameter_mm override updates applied metrics without clobbering recommended."""
        spec = LabelSpecConfig(
            ball_weight_g=25.0,
            ball_length_m=44.0,
            fibers=[
                FiberBlendItem(fiber="acrylic", percent=85.0),
                FiberBlendItem(fiber="wool", percent=15.0),
            ],
            spinning_style="bulky",
        )
        pure = compute_label_physics(spec, stitches_per_10cm=15.0, rows_per_10cm=20.0)
        assert pure.recommended_diameter_mm == pytest.approx(pure.estimated_diameter_mm, abs=1e-6)

        overridden = compute_label_physics(
            spec, stitches_per_10cm=15.0, rows_per_10cm=20.0, diameter_mm=4.40
        )
        # Pure recommendation MUST remain untouched by the manual override!
        assert overridden.recommended_diameter_mm == pytest.approx(
            pure.recommended_diameter_mm, abs=1e-6
        )
        assert overridden.estimated_diameter_mm == pytest.approx(4.40, abs=1e-4)
        assert overridden.air_fraction > pure.air_fraction
        assert overridden.fill_ratio > pure.fill_ratio

    def test_compute_simple_gauge_spec_matches_specs_for_all_styles(self) -> None:
        for style, spec in SIMPLE_STYLE_SPECS.items():
            res = compute_simple_gauge_spec(19.0, style)
            expected_d = round((100.0 / 19.0) * spec["fill_ratio"], 2)
            assert res["diameter_mm"] == pytest.approx(expected_d, abs=1e-6)
            assert res["fill_ratio"] == pytest.approx(spec["fill_ratio"], abs=1e-6)
            assert res["compressibility"] == pytest.approx(spec["compressibility"], abs=1e-6)
            assert res["elasticity"] == pytest.approx(spec["elasticity"], abs=1e-6)
            assert res["plump"] is spec["plump"]

        # Verify crisp < standard < bulky diameter & compressibility ordering
        c_res = compute_simple_gauge_spec(18.0, "crisp")
        s_res = compute_simple_gauge_spec(18.0, "standard")
        b_res = compute_simple_gauge_spec(18.0, "bulky")
        assert c_res["diameter_mm"] < s_res["diameter_mm"] < b_res["diameter_mm"]
        assert c_res["compressibility"] < s_res["compressibility"] < b_res["compressibility"]


class TestGradientColorConfig:
    def test_gradient_validation_effective_stops_and_yaml_roundtrip(self) -> None:
        grad_yaml = _base_yaml(
            color_block=(
                "  pattern: gradient\n"
                "  stops:\n"
                "    - color: '#C65A3A'\n"
                "      length_m: 4.0\n"
                "    - color: '#E0A44B'\n"
                "      length_m: 6.0\n"
                "    - color: '#36546D'\n"
                "      length_m: 5.0\n"
                "  transition: 0.5\n"
                "  repeat_mode: ping_pong\n"
                "  start_offset: 0.25\n"
                "  variation: 0.04\n"
            ),
            gauge_block="  mode: absolute\n  stitches_per_10cm: 18\n  rows_per_10cm: 24\n",
        )
        yarn = load_yarn_yaml(grad_yaml)
        assert isinstance(yarn.color, GradientColorConfig)
        assert yarn.color.raw_total_length_m == pytest.approx(15.0)
        # ping_pong with 3 stops expands A,B,C -> A,B,C,B (4+6+5+6 = 21.0m, no doubled ends)
        assert [s.color for s in yarn.color.effective_stops] == [
            "#C65A3A",
            "#E0A44B",
            "#36546D",
            "#E0A44B",
        ]
        assert yarn.color.effective_cycle_length_m == pytest.approx(21.0)
        assert yarn.color.effective_cycle_length_mm == pytest.approx(21000.0)

        # ping_pong with 2 stops stays identical to cycle (no duplicate stops)
        two_stop = GradientColorConfig(
            stops=(
                GradientStop(color="#AA0000", length_m=5.0),
                GradientStop(color="#0000AA", length_m=5.0),
            ),
            repeat_mode="ping_pong",
        )
        assert len(two_stop.effective_stops) == 2
        assert two_stop.effective_cycle_length_m == pytest.approx(10.0)

        # Invalid stop counts & out-of-range values rejected
        with pytest.raises(ValueError):
            GradientColorConfig(stops=(GradientStop(color="#112233", length_m=5.0),))
        with pytest.raises(ValueError):
            GradientColorConfig(
                stops=tuple(GradientStop(color="#112233", length_m=1.0) for _ in range(11))
            )
        with pytest.raises(ValueError):
            GradientColorConfig(
                stops=(
                    GradientStop(color="#112233", length_m=5.0),
                    GradientStop(color="#445566", length_m=5.0),
                ),
                start_offset=1.0,
            )

    def test_gradient_does_not_change_physics_cache_key(self) -> None:
        solid = load_yarn_yaml(
            _base_yaml(
                color_block="  pattern: solid\n  base_color: '#FFFFFF'\n",
                gauge_block="  mode: absolute\n  stitches_per_10cm: 18\n  rows_per_10cm: 24\n",
            )
        )
        grad1 = load_yarn_yaml(
            _base_yaml(
                color_block=(
                    "  pattern: gradient\n"
                    "  stops:\n"
                    "    - color: '#C65A3A'\n"
                    "      length_m: 3.5\n"
                    "    - color: '#36546D'\n"
                    "      length_m: 3.5\n"
                    "  transition: 0.4\n"
                    "  repeat_mode: cycle\n"
                ),
                gauge_block="  mode: absolute\n  stitches_per_10cm: 18\n  rows_per_10cm: 24\n",
            )
        )
        grad2 = load_yarn_yaml(
            _base_yaml(
                color_block=(
                    "  pattern: gradient\n"
                    "  stops:\n"
                    "    - color: '#27475E'\n"
                    "      length_m: 125.0\n"
                    "    - color: '#D9B372'\n"
                    "      length_m: 125.0\n"
                    "    - color: '#B85C4B'\n"
                    "      length_m: 125.0\n"
                    "  transition: 0.8\n"
                    "  repeat_mode: clamp\n"
                    "  start_offset: 0.3\n"
                ),
                gauge_block="  mode: absolute\n  stitches_per_10cm: 18\n  rows_per_10cm: 24\n",
            )
        )
        assert grad1.physics_cache_key() == solid.physics_cache_key()
        assert grad2.physics_cache_key() == solid.physics_cache_key()
