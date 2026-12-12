"""Unit tests for UI-independent services (`keito.services`) and runtime logging hooks."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

from keito.cli import main as cli_main
from keito.logging_utils import LogEvent
from keito.parsers import load_yarn_file, load_yarn_yaml
from keito.render.blender_runner import RenderOutput
from keito.services import (
    MAX_CHART_COLS,
    FastStrandPreviewService,
    PatchLibraryService,
    RecipeImages,
    RecipePdfConfig,
    SwatchPreviewService,
    YarnLibraryService,
    auto_align_no_stitch_grid,
    collect_used_legend_entries,
    delete_column_safe,
    delete_columns_safe,
    duplicate_columns_left_safe,
    export_yarn_yaml,
    extract_columns_safe,
    generate_recipe_pdf,
    grid_to_csv,
    insert_column_safe,
    insert_row_inheriting_no_stitch,
    parse_grid_or_csv,
    paste_columns_left_safe,
    patch_service,
    pdf_service,
    plan_gradient_cycle_swatch,
    resize_grid_inheriting_no_stitch,
    strand_preview,
    swatch_service,
    write_recipe_pdf,
    yarn_service,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_YARNS = REPO_ROOT / "examples" / "yarns"
EXAMPLES_PATCHES = REPO_ROOT / "examples" / "patches"


def test_services_have_zero_web_framework_dependencies() -> None:
    """Ensure the service layer stays 100% UI/HTTP-framework agnostic."""
    forbidden = {"fastapi", "starlette", "uvicorn", "flask", "streamlit"}
    for mod in (yarn_service, patch_service, strand_preview, swatch_service, pdf_service):
        source = inspect.getsource(mod)
        tree = ast.parse(source)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert not (imported & forbidden), (
            f"{mod.__name__} imported web deps: {imported & forbidden}"
        )


def test_yarn_library_presets_and_user_crud(tmp_path: Path) -> None:
    svc = YarnLibraryService(presets_dir=EXAMPLES_YARNS, user_dir=tmp_path / "user_yarns")
    initial = svc.list_yarns()
    assert len(initial) >= 6
    assert all(r.source == "preset" for r in initial)

    base = svc.get_yarn("wool_solid_aran")
    assert base.source == "preset"

    # Modify color only -> save as user yarn
    draft = base.config.model_dump(mode="json")
    draft["name"] = "My Midnight Wool"
    draft["color"] = {"pattern": "solid", "base_color": "#1e3a5f", "variation": 0.04}

    saved = svc.save_user_yarn(draft, yarn_id="my_midnight_wool")
    assert saved.source == "user"
    assert saved.id == "my_midnight_wool"
    assert Path(saved.path).is_file()

    # Round-trip exported YAML through parser
    parsed_back = load_yarn_yaml(export_yarn_yaml(saved.config))
    assert parsed_back.name == "My Midnight Wool"
    assert parsed_back.physics_cache_key() == base.physics_cache_key

    # Cache compatibility: color-only change -> reuse True; diameter change -> reuse False
    compat_same = svc.check_cache_compatibility(saved.config, reference_key=base.physics_cache_key)
    assert compat_same.can_reuse_physics is True

    draft_thick = dict(draft)
    draft_thick["thickness"] = {"diameter_mm": 4.2}
    thick_yarn, _, _ = svc.validate_yarn_dict(draft_thick)
    compat_diff = svc.check_cache_compatibility(thick_yarn, reference_key=base.physics_cache_key)
    assert compat_diff.can_reuse_physics is False

    # User yarn appears before presets
    listed = svc.list_yarns()
    assert listed[0].id == "my_midnight_wool"
    assert listed[0].source == "user"

    # Built-in presets are read-only
    with pytest.raises(PermissionError):
        svc.delete_user_yarn("wool_solid_aran")

    # Deleting user yarn succeeds
    svc.delete_user_yarn("my_midnight_wool")
    with pytest.raises(KeyError):
        svc.get_yarn("my_midnight_wool")


def test_save_user_yarn_auto_id_for_presets_and_japanese_names(tmp_path: Path) -> None:
    svc = YarnLibraryService(presets_dir=EXAMPLES_YARNS, user_dir=tmp_path / "user_yarns")
    base = svc.get_yarn("wool_solid_aran")

    # Saving from preset with yarn_id=None creates `<preset>_custom`, never collides with preset
    draft1 = base.config.model_dump(mode="json")
    saved1 = svc.save_user_yarn(draft1, yarn_id=None)
    assert saved1.source == "user"
    assert saved1.id == "wool_solid_aran_custom"

    # Saving a second time without explicit ID creates `<preset>_custom_2`
    saved2 = svc.save_user_yarn(draft1, yarn_id=None)
    assert saved2.id == "wool_solid_aran_custom_2"

    # Saving Japanese-only names with id=None generates sequential safe slugs
    jp_draft = base.config.model_dump(mode="json")
    jp_draft["id"] = None
    jp_draft["name"] = "ふわふわモヘアピンク"
    jp1 = svc.save_user_yarn(jp_draft, yarn_id=None)
    jp2 = svc.save_user_yarn(jp_draft, yarn_id=None)
    assert jp1.id == "my_yarn"
    assert jp2.id == "my_yarn_2"


def test_patch_library_crud_auto_id_and_csv_roundtrip(tmp_path: Path) -> None:
    svc = PatchLibraryService(presets_dir=EXAMPLES_PATCHES, user_dir=tmp_path / "user_patches")
    initial = svc.list_patches()
    assert len(initial) >= 12
    assert all(r.source == "preset" for r in initial)
    full_hat = svc.get_patch("cabled_beanie_96x56")
    assert full_hat.num_cols == 96
    assert full_hat.num_rows == 56
    assert full_hat.knitting_mode == "circular"
    assert full_hat.bottom_edge == "cast_on"
    assert full_hat.top_edge == "crown_gather"
    assert full_hat.has_cables is True

    diamond = svc.get_patch("aran_diamond_15x12")
    assert diamond.num_rows == 12
    assert diamond.num_cols == 15
    assert diamond.has_cables is True
    # Knitting order (bottom-to-top): Row 7 Col 8 -> grid[6][7] is bobble `mb`
    assert diamond.grid[6][7] == "mb"

    # Grid <-> CSV roundtrip preserves exact content_hash
    csv_out = grid_to_csv(diamond.grid, name="テストダイヤ")
    _, rt_grid, _, rt_hash = parse_grid_or_csv(csv_text=csv_out)
    assert rt_grid == diamond.grid
    assert rt_hash == diamond.content_hash

    # Save with Japanese-only name auto-generates safe unique IDs and preserves display name
    saved1 = svc.save_user_patch(grid=diamond.grid, name="アラン模様カスタム", patch_id=None)
    assert saved1.source == "user"
    assert saved1.id == "my_patch"
    assert saved1.name == "アラン模様カスタム"
    assert Path(saved1.path).is_file()

    # Reload from disk preserves Japanese display name from `# name:` comment header
    reloaded = svc.get_patch("my_patch")
    assert reloaded.name == "アラン模様カスタム"
    assert reloaded.grid == diamond.grid

    # Second Japanese save gets sequential suffix
    saved2 = svc.save_user_patch(grid=diamond.grid, name="アラン模様カスタム2", patch_id=None)
    assert saved2.id == "my_patch_2"

    # Saving with preset name hint avoids colliding with preset
    saved3 = svc.save_user_patch(grid=diamond.grid, name="aran_diamond_15x12", patch_id=None)
    assert saved3.id == "aran_diamond_15x12_custom"

    # Built-in preset cannot be deleted
    with pytest.raises(PermissionError):
        svc.delete_user_patch("aran_diamond_15x12")

    # Deleting user patch succeeds
    svc.delete_user_patch("my_patch")
    with pytest.raises(KeyError):
        svc.get_patch("my_patch")


def test_column_insert_and_delete_preserve_or_safely_decompose_cables() -> None:
    base_grid = [
        ["p", "CL(kk/kk)", "_", "_", "_", "p"],
        ["p", "k", "k", "k", "k", "p"],
    ]

    # 1. Insert OUTSIDE cable (left of col 1, or right of col 4) -> cable remains intact!
    g_left, broken_l = insert_column_safe(base_grid, 1, fill_symbol="p")
    assert broken_l == 0
    assert g_left[0] == ["p", "p", "CL(kk/kk)", "_", "_", "_", "p"]
    parse_grid_or_csv(grid=g_left)

    g_right, broken_r = insert_column_safe(base_grid, 5, fill_symbol="p")
    assert broken_r == 0
    assert g_right[0] == ["p", "CL(kk/kk)", "_", "_", "_", "p", "p"]
    parse_grid_or_csv(grid=g_right)

    # 2. Insert INSIDE cable span (between anchor and `_`, idx=2..4) -> safely decomposes to `k`!
    for split_idx in (2, 3, 4):
        g_split, broken_s = insert_column_safe(base_grid, split_idx, fill_symbol="k")
        assert broken_s == 1
        assert "_" not in g_split[0]
        assert g_split[0] == ["p", "k", "k", "k", "k", "k", "p"]
        parse_grid_or_csv(grid=g_split)

    # 3. Delete OUTSIDE cable (col 0 or col 5) -> cable remains intact!
    g_del_out, broken_do = delete_column_safe(base_grid, 0)
    assert broken_do == 0
    assert g_del_out[0] == ["CL(kk/kk)", "_", "_", "_", "p"]
    parse_grid_or_csv(grid=g_del_out)

    # 4. Delete any column inside cable (anchor col 1 or `_` cols 2..4) -> decomposes safely!
    for hit_idx in (1, 2, 3, 4):
        g_del_hit, broken_dh = delete_column_safe(base_grid, hit_idx)
        assert broken_dh == 1
        assert "_" not in g_del_hit[0]
        assert g_del_hit[0] == ["p", "k", "k", "k", "p"]
        parse_grid_or_csv(grid=g_del_hit)


def test_multi_column_duplicate_left_paste_left_and_delete_with_cables() -> None:
    """Verify multi-column repeat left, copy/paste left, and bulk delete preserve full cables
    inside selection while safely decomposing any cable split across a selection/paste boundary.
    """
    # 6-col aran motif: p, CL(kk/kk) [cols 1..4], p
    base_grid = [
        ["p", "CL(kk/kk)", "_", "_", "_", "p"],
        ["p", "k", "k", "k", "k", "p"],
    ]

    # 1. Duplicate LEFT with FULL cable inside selection [0..5] -> both copies keep cable intact!
    dup_full, broken_df = duplicate_columns_left_safe(base_grid, 0, 5)
    assert broken_df == 0
    assert len(dup_full[0]) == 12
    assert dup_full[0] == [
        "p",
        "CL(kk/kk)",
        "_",
        "_",
        "_",
        "p",
        "p",
        "CL(kk/kk)",
        "_",
        "_",
        "_",
        "p",
    ]
    parse_grid_or_csv(grid=dup_full)

    # Duplicate LEFT on inner cable range [1..4] only -> inserts exact cable immediately to the left
    dup_cable, broken_dc = duplicate_columns_left_safe(base_grid, 1, 4)
    assert broken_dc == 0
    assert dup_cable[0] == ["p", "CL(kk/kk)", "_", "_", "_", "CL(kk/kk)", "_", "_", "_", "p"]
    parse_grid_or_csv(grid=dup_cable)

    # 2. Duplicate LEFT when LEFT boundary splits cable [2..5] -> both copy & original decompose!
    dup_split_l, broken_sl = duplicate_columns_left_safe(base_grid, 2, 5)
    assert broken_sl == 1
    assert len(dup_split_l[0]) == 10
    assert "_" not in dup_split_l[0]
    assert dup_split_l[0] == ["p", "k", "k", "k", "k", "p", "k", "k", "k", "p"]
    parse_grid_or_csv(grid=dup_split_l)

    # 3. Duplicate LEFT when RIGHT boundary splits cable [0..2] -> copy gets `k`, original intact!
    dup_split_r, broken_sr = duplicate_columns_left_safe(base_grid, 0, 2)
    assert broken_sr == 1
    assert len(dup_split_r[0]) == 9
    assert dup_split_r[0] == ["p", "k", "k", "p", "CL(kk/kk)", "_", "_", "_", "p"]
    parse_grid_or_csv(grid=dup_split_r)

    # 4. Duplicate LEFT exceeding max_cols raises ValueError cleanly (no corrupt grid)
    wide_row = ["k"] * MAX_CHART_COLS
    with pytest.raises(ValueError, match="exceeds maximum"):
        duplicate_columns_left_safe([wide_row], 0, 1)

    # 5. Extract & Paste LEFT: full cable block pasted leftward into a wider 10-col canvas
    copied_block, broken_ex = extract_columns_safe(base_grid, 0, 5)
    assert broken_ex == 0
    assert copied_block == base_grid

    canvas = [["k"] * 10, ["p"] * 10]
    # Target right col = 7 -> overwrites cols [2..7] leftward
    pasted, p_start, p_end, broken_p = paste_columns_left_safe(canvas, copied_block, 7)
    assert (p_start, p_end) == (2, 7)
    assert broken_p == 0
    assert len(pasted[0]) == 10
    assert pasted[0] == ["k", "k", "p", "CL(kk/kk)", "_", "_", "_", "p", "k", "k"]
    parse_grid_or_csv(grid=pasted)

    # 6. Paste LEFT overlapping an existing cable boundary -> safely decomposes destination cable!
    # Existing cable is at [3..6]; paste 2 plain cols ["p", "p"] ending at col 4 -> hits [3..4]
    pasted_hit, ps2, pe2, broken_p2 = paste_columns_left_safe(
        pasted, [["p", "p"], ["k", "k"]], target_right_col=4
    )
    assert (ps2, pe2) == (3, 4)
    assert broken_p2 == 1
    assert "_" not in pasted_hit[0]
    assert pasted_hit[0] == ["k", "k", "p", "p", "p", "k", "k", "p", "k", "k"]
    parse_grid_or_csv(grid=pasted_hit)

    # 7. Paste LEFT overflowing past col 0 -> auto-expands left up to max_cols!
    pasted_exp, ps_e, pe_e, broken_e = paste_columns_left_safe(
        canvas, copied_block, target_right_col=2
    )
    assert len(pasted_exp[0]) == 13  # needed 3 extra columns on the left
    assert (ps_e, pe_e) == (0, 5)
    assert broken_e == 0
    assert pasted_exp[0][:6] == base_grid[0]
    parse_grid_or_csv(grid=pasted_exp)

    # 8. Paste LEFT capped at max_cols truncates cleanly without leaving orphan `_`
    near_max = [["k"] * (MAX_CHART_COLS - 1), ["k"] * (MAX_CHART_COLS - 1)]
    pasted_cap, ps_c, pe_c, broken_c = paste_columns_left_safe(
        near_max, copied_block, target_right_col=2, max_cols=MAX_CHART_COLS
    )
    assert len(pasted_cap[0]) == MAX_CHART_COLS
    assert (ps_c, pe_c) == (0, 3)
    assert broken_c == 1  # cable inside copied_block was truncated on left -> decomposed to `k`
    assert "_" not in pasted_cap[0]
    parse_grid_or_csv(grid=pasted_cap)

    # 9. Extract across a split cable boundary converts partial cable to `k` without mutating source
    partial_block, broken_part = extract_columns_safe(base_grid, 2, 5)
    assert broken_part == 1
    assert partial_block[0] == ["k", "k", "k", "p"]
    assert base_grid[0][1] == "CL(kk/kk)"  # original untouched

    # 10. Bulk delete columns: full cable inside range deletes cleanly (0 broken); split decomposes
    del_whole, broken_dw = delete_columns_safe(base_grid, 1, 4)
    assert broken_dw == 0
    assert del_whole[0] == ["p", "p"]
    parse_grid_or_csv(grid=del_whole)

    del_split, broken_ds = delete_columns_safe(base_grid, 3, 5)
    assert broken_ds == 1
    assert "_" not in del_split[0]
    assert del_split[0] == ["p", "k", "k"]
    parse_grid_or_csv(grid=del_split)

    with pytest.raises(ValueError, match="Cannot delete all"):
        delete_columns_safe(base_grid, 0, 5)


def test_auto_align_no_stitch_multi_inc_protection_and_circular_persistence(
    tmp_path: Path,
) -> None:
    """Verify automatic `.` staircase balancing, lace cancellation, pure increase expansion,
    multi-column increase span safety, and circular/crown_gather metadata persistence.
    """
    # 1. Decrease placed on Row 2 -> auto-align creates `.` staircase from Row 2..Row 4!
    grid = [["k"] * 6 for _ in range(4)]
    grid[1][2] = "k2tog"
    aligned = auto_align_no_stitch_grid(grid, preferred_col=2, start_row=1)
    patch, _, _, _ = parse_grid_or_csv(grid=aligned)
    assert patch.row_live_counts == (6, 5, 5, 5)
    assert aligned[1].count(".") == 1
    assert aligned[2].count(".") == 1
    assert aligned[3].count(".") == 1

    # 2. Place `yo` on the same Row 2 -> cancels k2tog and restores all `.` back to `k`!
    yo_col = next(c for c, t in enumerate(aligned[1]) if t == "k")
    aligned[1][yo_col] = "yo"
    cancelled = auto_align_no_stitch_grid(aligned, preferred_col=yo_col, start_row=1)
    patch_cancel, _, _, _ = parse_grid_or_csv(grid=cancelled)
    assert patch_cancel.row_live_counts == (6, 6, 6, 6)
    assert all("." not in row for row in cancelled)

    # 3. Pure increase (`m1r`) with no available `.` expands left with `.` below row r!
    pure = [["k"] * 4 for _ in range(3)]
    pure[1][1] = "m1r"
    expanded = auto_align_no_stitch_grid(pure, preferred_col=1, start_row=1)
    assert len(expanded[0]) == 5
    patch_exp, _, _, _ = parse_grid_or_csv(grid=expanded)
    assert patch_exp.row_live_counts == (4, 5, 5)
    assert expanded[0][0] == "."

    # 4. Column insert/duplicate/delete protect multi-column increases (`inc3, _, _`) like cables!
    inc_grid = [
        ["k", "k", "k", ".", "."],
        ["k", "inc3", "_", "_", "k"],
        ["k", "k", "k", "k", "k"],
    ]
    g_split, brk = insert_column_safe(inc_grid, 2, fill_symbol="k")
    assert brk == 1
    assert "_" not in g_split[1]

    g_dup, brk_d = duplicate_columns_left_safe(inc_grid, 1, 3)
    assert brk_d == 0
    assert g_dup[1] == ["k", "inc3", "_", "_", "inc3", "_", "_", "k"]

    # 5. Circular + cast_on/crown_gather metadata round-trips cleanly via PatchLibraryService
    svc = PatchLibraryService(presets_dir=EXAMPLES_PATCHES, user_dir=tmp_path / "user_patches")
    beanie_rec = svc.get_patch("beanie_rib_crown_hat")
    assert beanie_rec.knitting_mode == "circular"
    assert beanie_rec.bottom_edge == "cast_on"
    assert beanie_rec.top_edge == "crown_gather"
    assert beanie_rec.crown_gather is True
    assert beanie_rec.row_live_counts[0] == 48
    assert beanie_rec.row_live_counts[-1] == 6

    saved = svc.save_user_patch(
        grid=beanie_rec.grid,
        name="マイニット帽",
        knitting_mode="circular",
        bottom_edge="cast_on",
        top_edge="crown_gather",
    )
    reloaded = svc.get_patch(saved.id)
    assert reloaded.knitting_mode == "circular"
    assert reloaded.bottom_edge == "cast_on"
    assert reloaded.top_edge == "crown_gather"
    assert reloaded.crown_gather is True
    assert "# knitting_mode: circular" in reloaded.csv_text
    assert "# bottom_edge: cast_on" in reloaded.csv_text
    assert "# top_edge: crown_gather" in reloaded.csv_text

    # 6. Cache key & content hash distinguish open vs cast_on/bind_off on identical grids
    from keito.parsers.yarn_loader import load_yarn_file
    from keito.solver.cache import compute_simulation_cache_key

    yarn = load_yarn_file(EXAMPLES_YARNS / "wool_solid_aran.yaml")
    base_g = [["k"] * 6 for _ in range(4)]
    p_open, _, _, h_open = parse_grid_or_csv(grid=base_g, bottom_edge="open", top_edge="open")
    p_co, _, _, h_co = parse_grid_or_csv(grid=base_g, bottom_edge="cast_on", top_edge="open")
    p_both, _, _, h_both = parse_grid_or_csv(
        grid=base_g, bottom_edge="cast_on", top_edge="bind_off"
    )
    assert len({h_open, h_co, h_both}) == 3
    k_open = compute_simulation_cache_key(p_open, yarn)
    k_co = compute_simulation_cache_key(p_co, yarn)
    k_both = compute_simulation_cache_key(p_both, yarn)
    assert len({k_open, k_co, k_both}) == 3


def test_swatch_service_in_memory_patch_and_content_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    render_calls = 0

    def _fake_render_relaxed_cache(cache, yarn, out_dir, *, stem, config=None, on_progress=None):
        nonlocal render_calls
        render_calls += 1
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        front = out_path / f"{stem}_front.webp"
        front.write_bytes(f"RIFFfakewebp_{render_calls}".encode())
        return RenderOutput(
            front_webp=front,
            angled_webp=None,
            glb=None,
            cycles_backend="MOCK",
            total_seconds=0.02,
            front_bytes=front.stat().st_size,
            angled_bytes=None,
            glb_bytes=None,
            fuzz_applied=False,
        )

    monkeypatch.setattr(swatch_service, "render_relaxed_cache", _fake_render_relaxed_cache)

    svc = SwatchPreviewService(
        patches_dir=EXAMPLES_PATCHES,
        user_patches_dir=tmp_path / "user_patches",
        work_dir=tmp_path / "work",
    )
    grid = [
        ["k", "k", "k", "k"],
        ["k", "CL(k/k)", "_", "k"],
        ["k", "k", "k", "k"],
        ["k", "k", "k", "k"],
    ]
    patch_a, _, _, hash_a = parse_grid_or_csv(grid=grid, name="draft_a")
    patch_b, _, _, hash_b = parse_grid_or_csv(grid=grid, name="draft_b")
    assert hash_a == hash_b

    yarn_a = load_yarn_file(EXAMPLES_YARNS / "worsted_wool_solid.yaml")
    yarn_b = load_yarn_file(EXAMPLES_YARNS / "short_gradient_worsted.yaml")

    # Legacy unversioned cache files must never be reused after SIMULATION_CACHE_VERSION bump.
    svc.cache_dir.mkdir(parents=True, exist_ok=True)
    legacy_file = svc.cache_dir / f"p_{hash_a[:12]}__{yarn_a.physics_cache_key()[:16]}.json"
    legacy_file.write_text("{}", encoding="utf-8")
    assert svc.has_physics_cache_for_patch(patch_a, yarn_a) is False

    res1 = svc.render_patch_swatch(
        patch_a,
        yarn_a,
        patch_label="unsaved_draft_1",
        iterations=30,
        device="cpu",
        render_angled=False,
        export_glb=False,
    )
    assert res1.reused_physics_cache is False
    assert render_calls == 1

    # Same grid content + same yarn physics key -> content-addressed cache HIT, fresh render!
    res2 = svc.render_patch_swatch(
        patch_b,
        yarn_b,
        patch_label="unsaved_draft_2",
        iterations=30,
        device="cpu",
        render_angled=False,
        export_glb=False,
    )
    assert res2.reused_physics_cache is True
    assert res2.relax_seconds == 0.0
    assert render_calls == 2

    # Explicit re-render with identical inputs still regenerates `.webp` when reuse is disabled.
    res3 = svc.render_patch_swatch(
        patch_a,
        yarn_a,
        patch_label="unsaved_draft_1",
        iterations=30,
        device="cpu",
        render_angled=False,
        export_glb=False,
        reuse_existing_renders=False,
    )
    assert res3.reused_physics_cache is True
    assert render_calls == 3


def test_fast_strand_preview_generates_png_and_reflects_fuzz() -> None:
    svc = FastStrandPreviewService(width=320, height=100, texture_res=128)
    solid = load_yarn_file(EXAMPLES_YARNS / "worsted_wool_solid.yaml")
    melange = load_yarn_file(EXAMPLES_YARNS / "undyed_heather_bulky.yaml")
    tweed = load_yarn_file(EXAMPLES_YARNS / "donegal_tweed_slub.yaml")
    mohair = load_yarn_file(EXAMPLES_YARNS / "brushed_alpaca_mohair_aran.yaml")

    for yarn in (solid, melange, tweed, mohair):
        png = svc.render_png_bytes(yarn)
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(png) > 1000

    rgb_solid = svc.render_rgb(solid)
    rgb_mohair = svc.render_rgb(mohair)
    assert rgb_solid.shape == (100, 320, 3)
    # Outer band (y=20..30) should be brighter on high-fuzz mohair than on sleek solid wool
    outer_solid = float(np.mean(rgb_solid[20:30, :, :]))
    outer_mohair = float(np.mean(rgb_mohair[20:30, :, :]))
    assert outer_mohair > outer_solid + 3.0


def test_swatch_service_cache_reuse_and_progress_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Create a tiny 4x4 patch so CPU/GPU relaxation completes in < 1s
    patches_dir = tmp_path / "patches"
    patches_dir.mkdir()
    (patches_dir / "tiny_4x4.csv").write_text(
        "k,k,k,k\nk,p,p,k\nk,p,p,k\nk,k,k,k\n", encoding="utf-8"
    )

    def _fake_render_relaxed_cache(cache, yarn, out_dir, *, stem, config=None, on_progress=None):
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        front = out_path / f"{stem}_front.webp"
        angled = out_path / f"{stem}_angled.webp"
        glb = out_path / f"{stem}.glb"
        front.write_bytes(b"RIFFfakewebp")
        angled.write_bytes(b"RIFFfakewebp")
        glb.write_bytes(b"glTFfake")
        return RenderOutput(
            front_webp=front,
            angled_webp=angled,
            glb=glb,
            cycles_backend="MOCK",
            total_seconds=0.05,
            front_bytes=front.stat().st_size,
            angled_bytes=angled.stat().st_size,
            glb_bytes=glb.stat().st_size,
            fuzz_applied=True,
        )

    monkeypatch.setattr(swatch_service, "render_relaxed_cache", _fake_render_relaxed_cache)

    svc = SwatchPreviewService(patches_dir=patches_dir, work_dir=tmp_path / "work")
    listed = svc.list_patches()
    assert len(listed) == 1
    assert listed[0].id == "tiny_4x4"

    yarn_a = load_yarn_file(EXAMPLES_YARNS / "worsted_wool_solid.yaml")
    yarn_b = load_yarn_file(EXAMPLES_YARNS / "short_gradient_worsted.yaml")
    assert yarn_a.physics_cache_key() == yarn_b.physics_cache_key()

    events_1: list[LogEvent] = []
    res1 = svc.render_swatch(
        "tiny_4x4",
        yarn_a,
        iterations=40,
        device="cpu",
        on_progress=events_1.append,
    )
    assert res1.reused_physics_cache is False
    assert any(e.stage == "solver" for e in events_1)
    assert any(e.stage == "topology" for e in events_1)

    # Same physics key, different color -> memory cache HIT (zero relaxation!)
    events_2: list[LogEvent] = []
    res2 = svc.render_swatch(
        "tiny_4x4",
        yarn_b,
        iterations=40,
        device="cpu",
        on_progress=events_2.append,
    )
    assert res2.reused_physics_cache is True
    assert res2.relax_seconds == 0.0
    assert not any(e.stage == "solver" for e in events_2)

    # New service instance -> disk cache HIT
    svc_fresh = SwatchPreviewService(patches_dir=patches_dir, work_dir=tmp_path / "work")
    assert svc_fresh.has_physics_cache("tiny_4x4", yarn_b) is True
    res3 = svc_fresh.render_swatch("tiny_4x4", yarn_b, iterations=40, device="cpu")
    assert res3.reused_physics_cache is True


def test_cli_debug_emits_structured_logs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    patch_file = tmp_path / "mini.csv"
    patch_file.write_text("k,k,k,k\nk,k,k,k\nk,k,k,k\nk,k,k,k\n", encoding="utf-8")
    out_json = tmp_path / "mini.json"

    rc = cli_main(
        [
            "relax",
            "--debug",
            "--patch",
            str(patch_file),
            "--yarn",
            str(EXAMPLES_YARNS / "wool_solid_aran.yaml"),
            "--out-json",
            str(out_json),
            "--no-html",
            "--device",
            "cpu",
            "--iterations",
            "40",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "[TOPOLOGY]" in captured.err
    assert "[SOLVER  ]" in captured.err
    assert "iter " in captured.err
    assert "yarn_length=" in captured.out
    assert out_json.is_file()


def test_directional_no_stitch_alignment_and_row_extension_inheritance() -> None:
    """Verify JIS directional `.` absorption (k2tog->right, skp->left, cdd->both, k3tog->2R,
    sk2p->2L), panel-wall isolation, misplaced `.` repair, and row-extension `.` inheritance.
    """
    w = 30

    def jp(st_num: int) -> int:
        return w - st_num  # Japanese 1-based right-to-left stitch -> 0-based col index

    # 1. Multi-repeat 30-col chart with existing `.` panel walls at JP 10 (c=20) & JP 16 (c=14)
    base_row = ["k"] * w
    base_row[jp(10)] = "."
    base_row[jp(16)] = "."
    grid = [list(base_row) for _ in range(4)]

    # Place k2tog at interior JP 18 (c=12) on Row 2 (idx=1) -> must gray out RIGHT JP 17 (c=13)!
    g_k2 = [list(r) for r in grid]
    g_k2[1][jp(18)] = "k2tog"
    aligned_k2 = auto_align_no_stitch_grid(g_k2, preferred_col=jp(18), start_row=1)
    assert aligned_k2[1][jp(17)] == "."
    assert aligned_k2[1][jp(19)] == "k"
    assert aligned_k2[2][jp(17)] == "."
    assert aligned_k2[3][jp(17)] == "."
    parse_grid_or_csv(grid=aligned_k2)

    # Place skp at JP 24 (c=6) on Row 2 -> must gray out LEFT JP 25 (c=5)!
    g_skp = [list(r) for r in aligned_k2]
    g_skp[1][jp(24)] = "skp"
    aligned_skp = auto_align_no_stitch_grid(g_skp, preferred_col=jp(24), start_row=1)
    assert aligned_skp[1][jp(25)] == "."
    assert aligned_skp[1][jp(23)] == "k"
    assert aligned_skp[3][jp(25)] == "."
    parse_grid_or_csv(grid=aligned_skp)

    # Place cdd at center JP 5 (c=25) on Row 2 -> must gray out BOTH JP 4 (c=26) & JP 6 (c=24)!
    g_cdd = [list(r) for r in aligned_skp]
    g_cdd[1][jp(5)] = "cdd"
    aligned_cdd = auto_align_no_stitch_grid(g_cdd, preferred_col=jp(5), start_row=1)
    assert aligned_cdd[1][jp(4)] == "."
    assert aligned_cdd[1][jp(6)] == "."
    assert aligned_cdd[3][jp(4)] == "." and aligned_cdd[3][jp(6)] == "."
    parse_grid_or_csv(grid=aligned_cdd)

    # Place k3tog (2 right) & sk2p (2 left) on clean 16-col chart
    g_3 = [["k"] * 16 for _ in range(3)]
    g_3[1][10] = "k3tog"
    a_k3 = auto_align_no_stitch_grid(g_3, preferred_col=10, start_row=1)
    assert a_k3[1][11] == "." and a_k3[1][12] == "." and a_k3[1][9] == "k"
    parse_grid_or_csv(grid=a_k3)

    g_s3 = [["k"] * 16 for _ in range(3)]
    g_s3[1][6] = "sk2p"
    a_s3 = auto_align_no_stitch_grid(g_s3, preferred_col=6, start_row=1)
    assert a_s3[1][5] == "." and a_s3[1][4] == "." and a_s3[1][7] == "k"
    parse_grid_or_csv(grid=a_s3)

    # Panel wall isolation: k2tog right next to r-1 `.` wall at JP 16 (c=14) stays inside left panel
    g_wall = [list(base_row) for _ in range(3)]
    g_wall[1][jp(17)] = "k2tog"  # c=13; right neighbor c=14 is existing `.` wall from Row 1!
    a_wall = auto_align_no_stitch_grid(g_wall, preferred_col=jp(17), start_row=1)
    assert a_wall[1][jp(18)] == "."  # falls back inside own panel (c=12)
    assert a_wall[1][jp(15)] == "k"  # NEVER steals across the `.` wall into right panel (c=15)!
    parse_grid_or_csv(grid=a_wall)

    # 2. Repair misplaced `.` (JP 19 wrongly `.` while k2tog is at JP 18)
    g_wrong = [list(base_row) for _ in range(4)]
    g_wrong[1][jp(18)] = "k2tog"
    for rr in (1, 2, 3):
        g_wrong[rr][jp(19)] = "."

    # 2A: Full re-align (`✨ 目なしを自動整列`) fixes JP 19 -> `k` and JP 17 -> `.` on rows 1..3
    repaired_all = auto_align_no_stitch_grid(g_wrong, start_row=1, realign_existing=True)
    for rr in (1, 2, 3):
        assert repaired_all[rr][jp(19)] == "k"
        assert repaired_all[rr][jp(17)] == "."
    parse_grid_or_csv(grid=repaired_all)

    # 2B: Live repair by painting `k` over JP 19 on Row 2 (`protected_col=jp(19)`)
    g_paint = [list(r) for r in g_wrong]
    g_paint[1][jp(19)] = "k"
    repaired_live = auto_align_no_stitch_grid(
        g_paint, preferred_col=jp(19), start_row=1, protected_col=jp(19)
    )
    for rr in (1, 2, 3):
        assert repaired_live[rr][jp(19)] == "k"
        assert repaired_live[rr][jp(17)] == "."
    parse_grid_or_csv(grid=repaired_live)

    # 3. Row insertion & upward resize immediately inherit `.` from top decrease row (0 mismatch)
    top_dec = [["k"] * 10, ["k"] * 10]
    top_dec[1][4] = "k2tog"
    top_dec = auto_align_no_stitch_grid(top_dec, preferred_col=4, start_row=1)
    assert top_dec[1][5] == "."

    # 3A: Insert row above top row
    inserted = insert_row_inheriting_no_stitch(top_dec, insert_idx=2, fill_symbol="k")
    assert len(inserted) == 3
    assert inserted[2][5] == "."
    assert inserted[2].count(".") == 1
    patch_ins, _, _, _ = parse_grid_or_csv(grid=inserted)
    assert patch_ins.row_live_counts == (10, 9, 9)

    # 3B: Resize upward from 2 rows to 5 rows
    resized = resize_grid_inheriting_no_stitch(top_dec, new_cols=10, new_rows=5, fill_symbol="k")
    assert len(resized) == 5
    for rr in (2, 3, 4):
        assert resized[rr][5] == "."
    patch_rsz, _, _, _ = parse_grid_or_csv(grid=resized)
    assert patch_rsz.row_live_counts == (10, 9, 9, 9, 9)

    # 3C: Deleting the decrease row restores orphaned `.` rows above back to `k`
    deleted = [resized[0], *resized[2:]]
    restored_after_del = auto_align_no_stitch_grid(deleted, start_row=1)
    assert all("." not in row for row in restored_after_del)
    patch_del, _, _, _ = parse_grid_or_csv(grid=restored_after_del)
    assert patch_del.row_live_counts == (10, 10, 10, 10)


def test_all_example_yarns_zero_drift_yaml_roundtrip_and_strand_preview() -> None:
    """Every built-in preset round-trips with zero drift (incl. tweed nep_weights)
    and renders cleanly through FastStrandPreviewService without double-softening.
    """
    svc = YarnLibraryService(presets_dir=EXAMPLES_YARNS)
    preview = FastStrandPreviewService(width=320, height=100, texture_res=128)
    records = svc.list_yarns()
    assert len(records) >= 6

    for rec in records:
        yaml_text = export_yarn_yaml(rec.config)
        reloaded = load_yarn_yaml(yaml_text)
        assert reloaded.physics_cache_key() == rec.physics_cache_key
        assert reloaded.thickness.diameter_mm == pytest.approx(
            rec.config.thickness.diameter_mm, abs=1e-6
        )
        if rec.config.color.pattern == "tweed":
            assert reloaded.color.pattern == "tweed"
            assert reloaded.color.nep_weights == rec.config.color.nep_weights

        png_bytes = preview.render_png_bytes(reloaded)
        assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(png_bytes) > 1000

    # Specifically verify donegal_tweed_slub preserves explicit non-uniform nep_weights
    donegal = load_yarn_file(EXAMPLES_YARNS / "donegal_tweed_slub.yaml")
    assert donegal.color.pattern == "tweed"
    assert donegal.color.nep_weights == pytest.approx([0.45, 0.35, 0.20], abs=1e-4)

    # Verify single softening in strand_preview produces distinct shading for low vs high comp
    base = svc.get_yarn("wool_solid_aran").config
    crisp_dict = base.model_dump(mode="json")
    crisp_dict["thickness"]["compressibility"] = 0.18
    bulky_dict = base.model_dump(mode="json")
    bulky_dict["thickness"]["compressibility"] = 0.85
    crisp_yarn, _, _ = svc.validate_yarn_dict(crisp_dict)
    bulky_yarn, _, _ = svc.validate_yarn_dict(bulky_dict)
    img_crisp = preview.render_rgb(crisp_yarn)
    img_bulky = preview.render_rgb(bulky_yarn)
    assert img_crisp.shape == img_bulky.shape
    assert float(np.mean(np.abs(img_crisp.astype(np.float32) - img_bulky.astype(np.float32)))) > 0.1


def test_gradient_condensed_strand_preview_and_one_cycle_stockinette_planner() -> None:
    """Verify condensed 1-cycle strand preview and automatic/manual 1-cycle swatch planning."""
    autumn = load_yarn_file(EXAMPLES_YARNS / "variegated_autumn_dk.yaml")
    cake = load_yarn_file(EXAMPLES_YARNS / "long_gradient_cake_dk.yaml")
    solid = load_yarn_file(EXAMPLES_YARNS / "wool_solid_aran.yaml")

    # 1. Condensed single-strand preview spans full gradient cycle (left vs right distinct colors)
    preview = FastStrandPreviewService(width=320, height=100, texture_res=128)
    rgb_c = preview.render_rgb(cake)
    mid_y = rgb_c.shape[0] // 2
    left_band = rgb_c[mid_y - 4 : mid_y + 4, 20:50].mean(axis=(0, 1))
    right_band = rgb_c[mid_y - 4 : mid_y + 4, 270:300].mean(axis=(0, 1))
    # Long gradient cake transitions from deep blue (left) -> warm terracotta (right)
    assert float(left_band[2]) > float(left_band[0])
    assert float(right_band[0]) > float(right_band[2])

    # 2. Middle-pitch 14m variegated yarn -> auto chooses 1/1 real scale within comfort swatch
    plan_a, prev_a, patch_a = plan_gradient_cycle_swatch(autumn, scale_mode="auto")
    assert plan_a.scale_denominator == 1
    assert plan_a.clipped_to_max is False
    assert 12 <= plan_a.cols <= 44 and 10 <= plan_a.rows <= 32
    assert patch_a.num_cols == plan_a.cols and patch_a.num_rows == plan_a.rows
    assert prev_a.physics_cache_key() == autumn.physics_cache_key()

    # 3. Ultra-long 375m cake yarn -> auto scales to 1/20 without mutating original yarn!
    orig_lengths = [s.length_m for s in cake.color.stops]
    plan_c, prev_c, patch_c = plan_gradient_cycle_swatch(cake, scale_mode="auto")
    assert plan_c.scale_denominator == 20
    assert plan_c.scaled_cycle_length_m == pytest.approx(18.75, abs=0.01)
    assert plan_c.clipped_to_max is False
    assert 12 <= plan_c.cols <= 44 and 10 <= plan_c.rows <= 32
    assert [s.length_m for s in cake.color.stops] == orig_lengths
    assert prev_c.color.effective_cycle_length_m == pytest.approx(18.75, abs=0.05)
    assert prev_c.physics_cache_key() == cake.physics_cache_key()
    assert patch_c.num_cols == plan_c.cols and patch_c.num_rows == plan_c.rows

    # 4. Manual 1/1 on 375m clips cleanly to max chart size (120x100) with warning flag
    plan_clip, _, patch_clip = plan_gradient_cycle_swatch(cake, scale_mode="1")
    assert plan_clip.scale_denominator == 1
    assert plan_clip.clipped_to_max is True
    assert plan_clip.cols == 120 and plan_clip.rows == 100
    assert patch_clip.num_cols == 120 and patch_clip.num_rows == 100
    assert "上限サイズ" in plan_clip.summary_label

    # 5. Non-gradient yarn rejected cleanly
    with pytest.raises(ValueError, match="gradient"):
        plan_gradient_cycle_swatch(solid, scale_mode="auto")


def _make_dummy_webp(
    path: Path, color: tuple[int, int, int], size: tuple[int, int] = (160, 120)
) -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, color)
    im.save(path, format="WEBP")
    return path


def _count_pdf_pages(pdf_bytes: bytes) -> int:
    import re

    # ReportLab emits `/Type /Page\n` (distinct from `/Type /Pages`)
    return len(re.findall(rb"/Type\s*/Page\b(?!s)", pdf_bytes))


def test_recipe_pdf_service_flat_circular_large_and_all_jis_symbols(tmp_path: Path) -> None:
    """Verify pure-vector 2-page Recipe PDF on flat, circular, 64x50, and all JIS symbols."""
    from keito.parsers import parse_patch_file, parse_patch_text

    solid_yarn = load_yarn_file(EXAMPLES_YARNS / "wool_solid_aran.yaml")
    grad_yarn = load_yarn_file(EXAMPLES_YARNS / "variegated_autumn_dk.yaml")
    tweed_yarn = load_yarn_file(EXAMPLES_YARNS / "donegal_tweed_slub.yaml")

    imgs = RecipeImages(
        front=_make_dummy_webp(tmp_path / "f.webp", (210, 195, 175)),
        angled=_make_dummy_webp(tmp_path / "a.webp", (190, 180, 165)),
        back=_make_dummy_webp(tmp_path / "b.webp", (180, 170, 160)),
        top=_make_dummy_webp(tmp_path / "t.webp", (175, 185, 195), size=(160, 160)),
    )

    # 1. Flat cable + bobble patch
    aran = parse_patch_file(EXAMPLES_PATCHES / "aran_diamond_15x12.csv")
    pdf_flat = generate_recipe_pdf(
        aran,
        solid_yarn,
        images=imgs,
        estimated_yarn_length_m=4.28,
        relaxed_width_mm=83.1,
    )
    assert pdf_flat.startswith(b"%PDF-")
    assert _count_pdf_pages(pdf_flat) == 2
    aran_legend = {e.key for e in collect_used_legend_entries(aran)}
    assert {"k", "p", "mb", "CL(kk/p)", "CR(p/kk)"} <= aran_legend

    # 2. Circular hat with shaping & Oklab gradient yarn
    hat = parse_patch_file(EXAMPLES_PATCHES / "beanie_rib_crown_hat.csv")
    pdf_hat_path = write_recipe_pdf(
        tmp_path / "hat_recipe.pdf",
        hat,
        grad_yarn,
        images=imgs,
        estimated_yarn_length_m=24.9,
    )
    pdf_hat = pdf_hat_path.read_bytes()
    assert pdf_hat.startswith(b"%PDF-")
    assert _count_pdf_pages(pdf_hat) == 2

    # 3. Large 64x50 chart fits cleanly on 1 chart page (2 pages total, never split)
    large_rows = "\n".join([", ".join(["k", "p"] * 32) for _ in range(50)])
    large_patch = parse_patch_text(large_rows, name="大判チェック 64x50")
    pdf_large = generate_recipe_pdf(large_patch, tweed_yarn, images=imgs)
    assert pdf_large.startswith(b"%PDF-")
    assert _count_pdf_pages(pdf_large) == 2

    # 4. Balanced 24-col chart containing every JIS symbol (basic, 10 decreases,
    #    6 zero-to-one increases, 5 multi-col increases, `.`, 2-bundle & 3-bundle cables)
    row1 = ["k"] * 24  # produce 24
    # Row 2: 4x(2->1) + 2x(3->1) = consume 14/prod 6 + 10 k + 8 `.` => consume 24, prod 16
    row2 = ["k2tog", "skp", "p2tog", "ssp", "cdd", "k3tog"] + ["k"] * 10 + ["."] * 8
    # Row 3: 4x(3->1) + 4 k + 6x(0->1) + 10 `.` => consume 16, prod 14
    row3 = [
        "sk2p",
        "p3tog_c",
        "p3tog",
        "sssp",
        "k",
        "k",
        "k",
        "k",
        "yo",
        "m1r",
        "m1l",
        "m1rp",
        "m1lp",
        "m1_loop",
    ] + ["."] * 10
    # Row 4: 4x(1->2) + 1x(1->3) [consume 5, prod 11] + 9 k + 4 `.` => consume 14, prod 20
    row4 = (
        [
            "inc_r",
            "_",
            "inc_l",
            "_",
            "pinc_r",
            "_",
            "pinc_l",
            "_",
            "inc3",
            "_",
            "_",
        ]
        + ["k"] * 9
        + ["."] * 4
    )
    # Row 5: basic + 2-bundle + 3-bundle cables (consume 20, prod 20) + 4 `.`
    row5 = [
        "k",
        "p",
        "kt",
        "pt",
        "sl",
        "fl",
        "mb",
        "CL(k/k)",
        "_",
        "CR(kk/p/kk)",
        "_",
        "_",
        "_",
        "_",
        "k",
        "p",
        "k",
        "p",
        "k",
        "p",
        ".",
        ".",
        ".",
        ".",
    ]
    all_csv = "\n".join(", ".join(r) for r in (row5, row4, row3, row2, row1))
    all_patch = parse_patch_text(all_csv, name="JIS全記号テスト")
    pdf_all = generate_recipe_pdf(
        all_patch,
        solid_yarn,
        images=imgs,
        config=RecipePdfConfig(blank_k=True, page2_orientation="landscape"),
    )
    assert pdf_all.startswith(b"%PDF-")
    assert _count_pdf_pages(pdf_all) == 2
    legend_keys = {e.key for e in collect_used_legend_entries(all_patch, blank_k=True)}
    for sym in (
        "k",
        "p",
        "kt",
        "pt",
        "sl",
        "fl",
        "mb",
        ".",
        "k2tog",
        "skp",
        "cdd",
        "k3tog",
        "sk2p",
        "p2tog",
        "ssp",
        "p3tog_c",
        "p3tog",
        "sssp",
        "yo",
        "m1r",
        "m1l",
        "m1rp",
        "m1lp",
        "m1_loop",
        "inc_r",
        "inc_l",
        "pinc_r",
        "pinc_l",
        "inc3",
        "CL(k/k)",
        "CR(kk/p/kk)",
    ):
        assert sym in legend_keys, f"Symbol {sym} missing from auto-extracted PDF legend"


def test_cli_pdf_subcommand_writes_two_page_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `keito pdf --patch ... --yarn ... -o ...` end-to-end with fast mocked Blender."""
    import keito.cli as cli_mod

    def _fake_render(cache, yarn, out_dir, *, stem, config=None, on_progress=None):
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        front = _make_dummy_webp(out_path / f"{stem}_front.webp", (215, 200, 180))
        angled = _make_dummy_webp(out_path / f"{stem}_angled.webp", (195, 180, 165))
        back = _make_dummy_webp(out_path / f"{stem}_back.webp", (185, 175, 160))
        return RenderOutput(
            front_webp=front,
            angled_webp=angled,
            back_webp=back,
            top_webp=None,
            glb=None,
            cycles_backend="MOCK_OPTIX",
            total_seconds=0.02,
            front_bytes=front.stat().st_size,
            angled_bytes=angled.stat().st_size,
            back_bytes=back.stat().st_size,
            fuzz_applied=False,
            estimated_yarn_length_m=cache.estimated_yarn_length_m,
        )

    monkeypatch.setattr(cli_mod, "render_relaxed_cache", _fake_render)
    out_pdf = tmp_path / "cli_recipe.pdf"
    rc = cli_main(
        [
            "pdf",
            "--patch",
            str(EXAMPLES_PATCHES / "basic_rib_1x1.csv"),
            "--yarn",
            str(EXAMPLES_YARNS / "wool_solid_aran.yaml"),
            "--quality",
            "preview",
            "--iterations",
            "50",
            "--work-dir",
            str(tmp_path / "work"),
            "-o",
            str(out_pdf),
        ]
    )
    assert rc == 0
    assert out_pdf.is_file()
    raw = out_pdf.read_bytes()
    assert raw.startswith(b"%PDF-")
    assert _count_pdf_pages(raw) == 2
