"""Tests for Milestone 1-4: texture generation, Headless Blender 4.2 rendering, and batch CLI."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from keito.cli import main as cli_main
from keito.models.yarn import GradientColorConfig, GradientStop
from keito.parsers import load_yarn_file, load_yarn_yaml, parse_patch_text
from keito.render import (
    RenderConfig,
    generate_yarn_textures,
    render_relaxed_cache,
    resolve_blender_executable,
    run_batch_comparison,
)
from keito.render.textures import (
    _compute_ply_height_and_normal,
    _deterministic_seed,
    evaluate_gradient_srgb,
)
from keito.solver import SolverConfig, build_relaxed_cache, relax_patch
from keito.topology import TopologyConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
SOLID_YARN = REPO_ROOT / "examples" / "yarns" / "wool_solid_aran.yaml"
WORSTED_SOLID_YARN = REPO_ROOT / "examples" / "yarns" / "worsted_wool_solid.yaml"
SHORT_GRADIENT_YARN = REPO_ROOT / "examples" / "yarns" / "short_gradient_worsted.yaml"
MELANGE_YARN = REPO_ROOT / "examples" / "yarns" / "undyed_heather_bulky.yaml"
TWEED_YARN = REPO_ROOT / "examples" / "yarns" / "donegal_tweed_slub.yaml"
SLUB_YARN = REPO_ROOT / "examples" / "yarns" / "handspun_slub_aran.yaml"
MOHAIR_YARN = REPO_ROOT / "examples" / "yarns" / "brushed_alpaca_mohair_aran.yaml"
AUTUMN_GRADIENT_YARN = REPO_ROOT / "examples" / "yarns" / "variegated_autumn_dk.yaml"
CAKE_GRADIENT_YARN = REPO_ROOT / "examples" / "yarns" / "long_gradient_cake_dk.yaml"


class TestYarnTextureGeneration:
    @pytest.mark.parametrize(
        "yarn_path",
        [
            SOLID_YARN,
            MELANGE_YARN,
            TWEED_YARN,
            SLUB_YARN,
            AUTUMN_GRADIENT_YARN,
            CAKE_GRADIENT_YARN,
        ],
        ids=lambda p: p.stem,
    )
    def test_generates_valid_deterministic_pngs_for_all_color_patterns(
        self, tmp_path: Path, yarn_path: Path
    ) -> None:
        yarn = load_yarn_file(yarn_path)
        tex1 = generate_yarn_textures(yarn, tmp_path / "a", resolution=128)
        tex2 = generate_yarn_textures(yarn, tmp_path / "b", resolution=128)

        assert tex1.albedo_path.exists()
        assert tex1.normal_path.exists()
        alb1 = tex1.albedo_path.read_bytes()
        nrm1 = tex1.normal_path.read_bytes()
        assert alb1.startswith(b"\x89PNG\r\n\x1a\n")
        assert nrm1.startswith(b"\x89PNG\r\n\x1a\n")
        # Deterministic RNG seeding yields byte-identical outputs.
        assert alb1 == tex2.albedo_path.read_bytes()
        assert nrm1 == tex2.normal_path.read_bytes()

    def test_s_twist_and_z_twist_produce_opposite_normal_slopes(self) -> None:
        base = (
            "schema_version: 1\n"
            "name: Twist Test\n"
            "color:\n  pattern: solid\n  base_color: '#CCCCCC'\n"
            "thickness:\n  diameter_mm: 2.5\n"
            "gauge:\n  mode: absolute\n  stitches_per_10cm: 18\n  rows_per_10cm: 24\n"
            "surface:\n  twist:\n    plies: 3\n    pitch_mm: 8.0\n    definition: 0.8\n"
        )
        yarn_s = load_yarn_yaml(base + "    direction: S\n")
        yarn_z = load_yarn_yaml(base + "    direction: Z\n")

        coords = np.linspace(0.0, 1.0, 128, endpoint=False, dtype=np.float32)
        u, v = np.meshgrid(coords, coords)
        _, nrm_s = _compute_ply_height_and_normal(
            u, v, yarn_s, np.random.default_rng(_deterministic_seed(yarn_s))
        )
        _, nrm_z = _compute_ply_height_and_normal(
            u, v, yarn_z, np.random.default_rng(_deterministic_seed(yarn_z))
        )

        # Normal map blue channel (Z) stays predominantly > 128 (outward-pointing hemisphere).
        assert float(np.mean(nrm_s[:, :, 2])) > 200.0
        assert float(np.mean(nrm_z[:, :, 2])) > 200.0
        # S-twist (u - v) has negative nx*ny correlation; Z-twist (u + v) has positive correlation.
        nx_s = nrm_s[:, :, 0].astype(float) - 127.5
        ny_s = nrm_s[:, :, 1].astype(float) - 127.5
        nx_z = nrm_z[:, :, 0].astype(float) - 127.5
        ny_z = nrm_z[:, :, 1].astype(float) - 127.5
        assert float(np.mean(nx_s * ny_s)) < 0.0
        assert float(np.mean(nx_z * ny_z)) > 0.0
        assert float(np.mean(np.abs(nrm_s.astype(float) - nrm_z.astype(float)))) > 5.0

    def test_gradient_oklab_evaluator_cycle_ping_pong_clamp_and_transitions(self) -> None:
        stops = (
            GradientStop(color="#E03030", length_m=1.0),
            GradientStop(color="#20B060", length_m=1.0),
            GradientStop(color="#2050D0", length_m=1.0),
        )
        # 1. Crisp transition=0.0 -> pure step colors & exact wrapping
        crisp = GradientColorConfig(stops=stops, transition=0.0, repeat_mode="cycle")
        rgb = evaluate_gradient_srgb(np.array([500.0, 1500.0, 2500.0, 3500.0]), crisp)
        assert rgb[0, 0] > 0.8 and rgb[0, 1] < 0.3  # Red
        assert rgb[1, 1] > 0.6 and rgb[1, 0] < 0.2  # Green
        assert rgb[2, 2] > 0.7 and rgb[2, 0] < 0.2  # Blue
        assert np.allclose(rgb[0], rgb[3], atol=1e-4)  # Wrapped cycle == Stop 0

        # 2. transition=0.5 -> center 50% pure solid; boundary Oklab blend stays vivid (no gray)
        mid = GradientColorConfig(stops=stops, transition=0.5, repeat_mode="cycle")
        rgb_mid = evaluate_gradient_srgb(np.array([500.0, 1000.0, 1500.0]), mid)
        assert np.allclose(rgb_mid[0], rgb[0], atol=1e-4)
        assert np.allclose(rgb_mid[2], rgb[1], atol=1e-4)
        # Midpoint between red and green in Oklab keeps warm yellow-amber luminance/chroma
        assert float(np.max(rgb_mid[1]) - np.min(rgb_mid[1])) > 0.25

        # 3. ping_pong expands A(1m)->B(1m)->C(1m)->B(1m) = 4m cycle
        pp = GradientColorConfig(stops=stops, transition=0.0, repeat_mode="ping_pong")
        rgb_pp = evaluate_gradient_srgb(np.array([500.0, 1500.0, 2500.0, 3500.0, 4500.0]), pp)
        assert np.allclose(rgb_pp[1], rgb_pp[3], atol=1e-4)  # B on return leg
        assert np.allclose(rgb_pp[0], rgb_pp[4], atol=1e-4)  # Back to A at 4.5m

        # 4. clamp holds first color at 0 and last color past total length
        cl = GradientColorConfig(stops=stops, transition=0.5, repeat_mode="clamp")
        rgb_cl = evaluate_gradient_srgb(np.array([0.0, 3000.0, 9000.0]), cl)
        assert np.allclose(rgb_cl[0], rgb[0], atol=1e-4)  # No wrap bleed at start
        assert np.allclose(rgb_cl[1], rgb[2], atol=1e-4)  # Pure last stop at end
        assert np.allclose(rgb_cl[2], rgb[2], atol=1e-4)  # Clamped beyond total length

        # 5. start_offset=0.5 shifts cycle halfway
        shifted = GradientColorConfig(
            stops=(stops[0], stops[2]), transition=0.0, repeat_mode="cycle", start_offset=0.5
        )
        rgb_sh = evaluate_gradient_srgb(np.array([200.0, 1200.0]), shifted)
        assert np.allclose(rgb_sh[0], rgb[2], atol=1e-4)  # Starts in stop 1 (Blue)
        assert np.allclose(rgb_sh[1], rgb[0], atol=1e-4)  # Second half is stop 0 (Red)


class TestHeadlessBlenderIntegration:
    def test_blender_executable_is_available(self) -> None:
        exe = resolve_blender_executable()
        assert Path(exe).is_file()

    def test_render_relaxed_cache_outputs_valid_glb_and_webp_with_bobble_and_slub(
        self, tmp_path: Path
    ) -> None:
        patch = parse_patch_text(
            "p, k, k, p\np, CL(k/k), _, p\np, mb, k, p\n",
            name="tiny_bobble_cable",
        )
        yarn = load_yarn_file(SLUB_YARN)
        topo_cfg = TopologyConfig(pad_left=1, pad_right=1, pad_bottom=1, pad_top=1)
        sol_cfg = SolverConfig(device="auto", iterations=60)
        _, relax_res = relax_patch(patch, yarn, topology_config=topo_cfg, solver_config=sol_cfg)
        cache = build_relaxed_cache(patch, yarn, relax_res, topology_config=topo_cfg)

        ren_cfg = RenderConfig(
            width=320,
            samples=8,
            texture_resolution=128,
            enable_fuzz=True,
            export_glb=True,
            render_front=True,
            render_angled=True,
        )
        out = render_relaxed_cache(cache, yarn, tmp_path / "out", config=ren_cfg)

        assert out.glb is not None and out.glb.exists()
        assert out.front_webp is not None and out.front_webp.exists()
        assert out.angled_webp is not None and out.angled_webp.exists()
        assert out.back_webp is not None and out.back_webp.exists()
        assert out.top_webp is None

        glb_bytes = out.glb.read_bytes()
        assert glb_bytes[:4] == b"glTF"
        assert len(glb_bytes) < 2 * 1024 * 1024

        front_bytes = out.front_webp.read_bytes()
        angled_bytes = out.angled_webp.read_bytes()
        back_bytes = out.back_webp.read_bytes()
        assert front_bytes[:4] == b"RIFF" and front_bytes[8:12] == b"WEBP"
        assert angled_bytes[:4] == b"RIFF" and angled_bytes[8:12] == b"WEBP"
        assert back_bytes[:4] == b"RIFF" and back_bytes[8:12] == b"WEBP"
        assert out.fuzz_applied is True
        assert out.fuzz_count is not None and out.fuzz_count > 0
        # SLUB_YARN has density=0.20 <= 0.25 -> fast single-layer path (no compositor overhead).
        assert out.halo_compositor_used is False
        assert out.cycles_backend in ("OPTIX", "CUDA", "CPU")

        # Verify CLI `preview` reskinning directly from saved cache JSON without re-relaxing.
        cache_file = cache.to_json_file(tmp_path / "saved_cache.json")
        rc = cli_main(
            [
                "preview",
                "--cache",
                str(cache_file),
                "--out-dir",
                str(tmp_path / "cli_preview"),
                "--width",
                "256",
                "--samples",
                "4",
                "--no-angled",
                "--no-fuzz",
            ]
        )
        assert rc == 0
        assert (tmp_path / "cli_preview" / "tiny_bobble_cable__handspun_slub_aran.glb").exists()
        assert (
            tmp_path / "cli_preview" / "tiny_bobble_cable__handspun_slub_aran_front.webp"
        ).exists()

    def test_batch_comparison_reuses_physics_cache_for_matching_yarns_and_writes_catalog(
        self, tmp_path: Path
    ) -> None:
        patch = parse_patch_text("p, k, k, p\np, CL(k/k), _, p\np, k, k, p\n", name="mini_batch")
        yarns = [
            load_yarn_file(WORSTED_SOLID_YARN),
            load_yarn_file(SHORT_GRADIENT_YARN),  # identical physics_cache_key -> instant reskin!
            load_yarn_file(TWEED_YARN),  # different diameter & gauge -> separate relaxation!
        ]
        batch_res = run_batch_comparison(
            patch,
            yarns,
            tmp_path / "batch_out",
            topology_config=TopologyConfig(pad_left=1, pad_right=1, pad_bottom=1, pad_top=1),
            solver_config=SolverConfig(device="auto", iterations=50),
            render_config=RenderConfig(
                width=256,
                samples=4,
                texture_resolution=128,
                enable_fuzz=False,
                render_angled=False,
            ),
        )

        assert batch_res.physics_runs == 2
        assert batch_res.cache_hits == 1
        assert len(batch_res.entries) == 3

        by_id = {e.yarn_id: e for e in batch_res.entries}
        assert by_id["worsted_wool_solid"].reused_physics_cache is False
        assert by_id["short_gradient_worsted"].reused_physics_cache is True
        assert by_id["short_gradient_worsted"].relax_seconds == 0.0
        assert by_id["donegal_tweed_slub"].reused_physics_cache is False

        assert batch_res.catalog_html.exists()
        html_text = batch_res.catalog_html.read_text(encoding="utf-8")
        assert "[並太] 定番ストレートウール（ブラウン）" in html_text
        assert "[並太] ショートピッチ段染めウール（3m周期）" in html_text
        assert "[アラン] ドネガル風ネップツイード（オートミール）" in html_text
        assert html_text.count("Physics Cache Reused") >= 1
        assert ".glb" in html_text
        assert "_front.webp" in html_text

    def test_high_fuzz_yarn_activates_two_layer_compositor_halo(self, tmp_path: Path) -> None:
        patch = parse_patch_text("p, k, k, p\np, k, k, p\n", name="tiny_mohair")
        mohair = load_yarn_file(MOHAIR_YARN)
        topo_cfg = TopologyConfig(pad_left=1, pad_right=1, pad_bottom=1, pad_top=1)
        sol_cfg = SolverConfig(device="auto", iterations=40)
        _, relax_res = relax_patch(patch, mohair, topology_config=topo_cfg, solver_config=sol_cfg)
        cache = build_relaxed_cache(patch, mohair, relax_res, topology_config=topo_cfg)

        out = render_relaxed_cache(
            cache,
            mohair,
            tmp_path / "mohair_out",
            config=RenderConfig(
                width=256,
                samples=4,
                texture_resolution=128,
                enable_fuzz=True,
                export_glb=False,
                render_front=True,
                render_angled=False,
            ),
        )
        assert out.fuzz_applied is True
        assert out.halo_compositor_used is True
        assert out.front_webp is not None and out.front_webp.exists()
        assert out.front_webp.read_bytes()[:4] == b"RIFF"

    def test_gradient_yarn_exports_glb_color0_and_renders_webp(self, tmp_path: Path) -> None:
        patch = parse_patch_text("k,k,k,k,k,k\nk,k,k,k,k,k\nk,k,k,k,k,k\n", name="tiny_grad")
        yarn = load_yarn_file(AUTUMN_GRADIENT_YARN)
        topo_cfg = TopologyConfig(pad_left=1, pad_right=1, pad_bottom=1, pad_top=1)
        sol_cfg = SolverConfig(device="auto", iterations=40)
        _, relax_res = relax_patch(patch, yarn, topology_config=topo_cfg, solver_config=sol_cfg)
        cache = build_relaxed_cache(patch, yarn, relax_res, topology_config=topo_cfg)

        # Verify RelaxedPatchCache serializes `estimated_yarn_length_m` and reloads cleanly
        cache_json = cache.to_json_file(tmp_path / "grad_cache.json")
        cache_dict = json.loads(cache_json.read_text(encoding="utf-8"))
        assert cache_dict["estimated_yarn_length_m"] == pytest.approx(
            cache.estimated_yarn_length_m, abs=1e-4
        )
        assert cache_dict["estimated_yarn_length_m"] > 0.0
        reloaded_cache = type(cache).from_json_file(cache_json)
        assert reloaded_cache.estimated_yarn_length_m == pytest.approx(
            cache.estimated_yarn_length_m, abs=1e-4
        )

        out = render_relaxed_cache(
            cache,
            yarn,
            tmp_path / "grad_out",
            config=RenderConfig(
                width=256,
                samples=4,
                texture_resolution=128,
                enable_fuzz=True,
                export_glb=True,
                render_front=True,
                render_angled=False,
            ),
        )
        assert out.front_webp is not None and out.front_webp.exists()
        assert out.glb is not None and out.glb.exists()
        assert out.estimated_yarn_length_m is not None and out.estimated_yarn_length_m > 0.0

        # Verify catalog HTML supports GradientColorConfig swatches and displays Estimated Yarn
        from keito.render.catalog import CatalogEntry, write_comparison_catalog

        cat_html = write_comparison_catalog(
            patch=patch,
            entries=[
                CatalogEntry(
                    yarn=yarn,
                    cache=cache,
                    reused_physics_cache=False,
                    relax_seconds=0.5,
                    front_webp=out.front_webp,
                    angled_webp=None,
                    glb=out.glb,
                    render_seconds=out.total_seconds,
                    cycles_backend=out.cycles_backend,
                )
            ],
            output_path=tmp_path / "grad_catalog.html",
        )
        cat_text = cat_html.read_text(encoding="utf-8")
        assert "swatch-grad" in cat_text
        assert "linear-gradient(90deg," in cat_text
        assert "Estimated Yarn" in cat_text
        assert f"{cache.estimated_yarn_length_m:.2f} m" in cat_text

        # Verify glTF 2.0 JSON embeds BOTH vertex color COLOR_0 and tiled baseColorTexture
        raw = out.glb.read_bytes()
        assert raw[:4] == b"glTF"
        chunk_len = struct.unpack("<I", raw[12:16])[0]
        gltf = json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))
        attrs = [
            prim.get("attributes", {})
            for mesh in gltf.get("meshes", [])
            for prim in mesh.get("primitives", [])
        ]
        assert any("COLOR_0" in a for a in attrs)
        assert any(
            "baseColorTexture" in m.get("pbrMetallicRoughness", {})
            for m in gltf.get("materials", [])
        )

    def test_circular_multiview_renders_four_views_and_catalog(self, tmp_path: Path) -> None:
        patch = parse_patch_text(
            "# knitting_mode: circular\n"
            "# bottom_edge: cast_on\n"
            "# top_edge: crown_gather\n"
            "k2tog, ., k, k, k2tog, ., k, k, k2tog, ., k, k\n"
            "k, k, k, k, k, k, k, k, k, k, k, k\n"
            "k, k, k, k, k, k, k, k, k, k, k, k\n"
            "k, p, k, p, k, p, k, p, k, p, k, p\n",
            name="mini_beanie",
        )
        yarn = load_yarn_file(SOLID_YARN)
        topo_cfg = TopologyConfig(pad_left=1, pad_right=1, pad_bottom=1, pad_top=1)
        sol_cfg = SolverConfig(device="auto", iterations=50)
        _, relax_res = relax_patch(patch, yarn, topology_config=topo_cfg, solver_config=sol_cfg)
        cache = build_relaxed_cache(patch, yarn, relax_res, topology_config=topo_cfg)

        out = render_relaxed_cache(
            cache,
            yarn,
            tmp_path / "circ_out",
            config=RenderConfig(
                width=256,
                samples=4,
                texture_resolution=128,
                enable_fuzz=False,
                export_glb=False,
                render_front=True,
                render_angled=True,
                render_back=True,
                render_top=True,
            ),
        )
        for view_path in (out.front_webp, out.angled_webp, out.back_webp, out.top_webp):
            assert view_path is not None and view_path.exists()
            raw = view_path.read_bytes()
            assert raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"

        from keito.render.catalog import CatalogEntry, write_comparison_catalog

        cat_html = write_comparison_catalog(
            patch=patch,
            entries=[
                CatalogEntry(
                    yarn=yarn,
                    cache=cache,
                    reused_physics_cache=False,
                    relax_seconds=0.5,
                    front_webp=out.front_webp,
                    angled_webp=out.angled_webp,
                    back_webp=out.back_webp,
                    top_webp=out.top_webp,
                    glb=None,
                    render_seconds=out.total_seconds,
                    cycles_backend=out.cycles_backend,
                )
            ],
            output_path=tmp_path / "circ_catalog.html",
        )
        text = cat_html.read_text(encoding="utf-8")
        assert "_front.webp" in text
        assert "_angled.webp" in text
        assert "_back.webp" in text
        assert "_top.webp" in text
        assert "Top / Crown" in text
