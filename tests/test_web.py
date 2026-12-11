"""Integration tests for the KEITO Studio FastAPI web adapter (`keito.web`)."""

from __future__ import annotations

import re
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from keito.render.blender_runner import RenderOutput
from keito.services import (
    FastStrandPreviewService,
    PatchLibraryService,
    SwatchPreviewService,
    YarnLibraryService,
    swatch_service,
)
from keito.web import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_YARNS = REPO_ROOT / "examples" / "yarns"
EXAMPLES_PATCHES = REPO_ROOT / "examples" / "patches"


def _make_client(tmp_path: Path, *, patches_dir: Path | None = None) -> TestClient:
    patch_svc = PatchLibraryService(
        presets_dir=patches_dir or EXAMPLES_PATCHES,
        user_dir=tmp_path / "user_patches",
    )
    swatch_svc = SwatchPreviewService(
        patch_service=patch_svc,
        work_dir=tmp_path / "studio_work",
    )
    app = create_app(
        yarn_service=YarnLibraryService(
            presets_dir=EXAMPLES_YARNS,
            user_dir=tmp_path / "user_yarns",
        ),
        patch_service=patch_svc,
        strand_service=FastStrandPreviewService(width=320, height=100, texture_res=128),
        swatch_service=swatch_svc,
    )
    return TestClient(app)


def test_static_ui_and_health(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    res = client.get("/")
    assert res.status_code == 200
    assert "KEITO Studio" in res.text
    assert "model-viewer" in res.text
    # Ensure preview images start hidden so no broken <img> icon is shown on load
    assert 'id="strandPreviewImg" alt="1本糸リアルタイムプレビュー" hidden' in res.text
    assert 'id="swatchFrontImg"' in res.text and 'alt="正面レンダリング"' in res.text
    assert 'id="swatchAngledImg"' in res.text and 'alt="斜めレンダリング"' in res.text
    assert 'id="swatchBackImg"' in res.text and 'id="swatchTopImg"' in res.text
    assert 'id="chartFrontImg"' in res.text and 'id="chartAngledImg"' in res.text
    assert 'id="chartBackImg"' in res.text and 'id="chartTopImg"' in res.text
    assert 'id="btnChartExportPdf"' in res.text and 'id="btnChartViewerExportPdf"' in res.text
    assert 'id="yarnTabBack"' in res.text and 'id="yarnTabTop"' in res.text
    assert 'id="chartTabBack"' in res.text and 'id="chartTabTop"' in res.text
    assert 'id="imageLightboxModal"' in res.text

    css_res = client.get("/static/style.css")
    assert css_res.status_code == 200
    assert "[hidden]" in css_res.text and "display: none !important" in css_res.text

    js_res = client.get("/static/app.js")
    assert js_res.status_code == 200
    assert "surf.slub" not in js_res.text
    assert "thick.slub" in js_res.text
    assert "undyed_heather_bulky" in js_res.text
    assert "aran_twin_cables_14x10" in js_res.text

    # Ensure unambiguous delete labels, column ops, 10x10 new-chart default, and Japanese weights
    assert "編み図を削除" in res.text
    assert "1段削除" in res.text
    assert "← 左に1目挿入" in res.text
    assert "→ 右に1目挿入" in res.text
    assert "1目削除" in res.text
    assert 'id="chartColClipBadge"' in res.text
    assert 'id="btnColCopy"' in res.text
    assert 'id="btnColPasteLeft"' in res.text
    assert 'id="btnColRepeatLeft"' in res.text
    assert "左に複製（リピート）" in res.text
    assert "← 左へ貼付" in res.text
    # Phase 3-2 & 3-3: Shaping, auto no-stitch, circular mode & cast-on/bind-off/crown controls
    assert 'id="btnModeFlat"' in res.text
    assert 'id="btnModeCircular"' in res.text
    assert 'id="btnBottomOpen"' in res.text
    assert 'id="btnBottomCastOn"' in res.text
    assert 'id="btnTopOpen"' in res.text
    assert 'id="btnTopBindOff"' in res.text
    assert 'id="btnTopCrownGather"' in res.text
    assert 'id="chartAutoNoStitch"' in res.text
    assert 'id="btnAutoAlignNoStitch"' in res.text
    assert 'id="chartLiveCountBadge"' in res.text
    assert 'id="chartModeBadge"' in res.text
    assert "＋ 新規編み図" in res.text
    assert "-- 新規編み図（既存パターンを選択して読込） --" in res.text
    assert 'data-weight-preset="worsted"' in res.text
    assert "ゲージ標準の太さをセット" in res.text
    # Redesigned 4-card + 3-mode Yarn Library DOM assertions
    for expected_id in (
        "cardBasic",
        "cardColor",
        "cardSpec",
        "cardSurface",
        "specModeSeg",
        "specPanelLabel",
        "specPanelSimple",
        "specPanelManual",
        "labelGaugeStitches",
        "labelGaugeRows",
        "labelOverrideDiameter",
        "labelDiameterSlider",
        "labelDiameterInput",
        "btnLabelResetDiameter",
        "btnApplyLabelSurface",
        "simpleGaugeStitches",
        "simpleGaugeRows",
        "simpleStyleSeg",
        "simpleSummaryBox",
        "manualDiameterInput",
        "manualGaugeModeSeg",
        "physCompressibility",
        "physElasticity",
        "slubEnabled",
        "slubControlsGroup",
        "surfaceVisualBadge",
        "colorGradientBox",
        "gradientRibbonCanvas",
        "gradientStopList",
        "gradientRepeatSeg",
        "gradientTransition",
        "gradientStartOffset",
        "gradientVariation",
        "gradientPreviewScale",
        "btnRenderGradientCycle",
        "btnGradientEqualize",
        "btnAddGradientStop",
        "gradientPreviewBanner",
        "strandCycleHint",
    ):
        assert f'id="{expected_id}"' in res.text, f"Missing redesigned DOM id: {expected_id}"

    # Verify all 5 legacy conflicting checkboxes are completely removed from HTML and JS
    for removed_id in (
        "yarnPlump",
        "chkSyncDiameterToGauge",
        "chkAutoApplyLabel",
        "labelEnabled",
        "useRelativeGauge",
    ):
        assert f'id="{removed_id}"' not in res.text, f"Legacy id still in HTML: {removed_id}"
        assert f'"{removed_id}"' not in js_res.text, f"Legacy id still in app.js: {removed_id}"

    # Automated DOM contract: EVERY $("...") / getElementById("...") in app.js MUST exist in HTML!
    html_ids = set(re.findall(r'id="([^"]+)"', res.text))
    js_referenced_ids = set(re.findall(r'\$\("([^"]+)"\)', js_res.text)) | set(
        re.findall(r'getElementById\("([^"]+)"\)', js_res.text)
    )
    missing_ids = sorted(js_referenced_ids - html_ids)
    assert not missing_ids, f"app.js references missing HTML IDs: {missing_ids}"

    assert "SIMPLE_STYLE_SPECS" in js_res.text
    assert "createColorController" in js_res.text
    assert "resetTransientEditorState" in js_res.text
    assert "updateTightnessHintNow" in js_res.text
    assert "refreshLabelFiberPercents" in js_res.text
    # Phase 3-1: Full-width 2-tier layout, side palette, zoom controls, large viewer & JIS naming
    assert 'id="chartStudioGrid"' in res.text
    assert 'id="btnChartLayoutToggle"' in res.text
    assert 'id="chartSidePalette"' in res.text
    assert 'id="btnToggleSidePalette"' in res.text
    assert 'id="chartColsInput"' in res.text and 'max="120"' in res.text
    assert 'id="chartRowsInput"' in res.text and 'max="100"' in res.text
    assert 'id="chartZoomSlider"' in res.text
    assert 'id="btnZoomFit"' in res.text
    assert 'id="btnZoomReset"' in res.text
    assert 'id="chartLargeSizeHint"' in res.text
    assert 'id="chartLogDetails"' in res.text
    assert 'data-view="split"' in res.text
    assert "すべて表目" in res.text
    assert "すべて裏目" in res.text
    assert ">全k<" not in res.text
    assert ">全p<" not in res.text
    # Size / zoom toolbar must appear ABOVE the side JIS symbol palette
    assert res.text.index('class="chart-toolbar"') < res.text.index('id="chartSidePalette"')

    chart_js_res = client.get("/static/chart_editor.js")
    assert chart_js_res.status_code == 200
    assert "insertColumnInGrid" in chart_js_res.text
    assert "deleteColumnInGrid" in chart_js_res.text
    assert "deleteColumnsInGrid" in chart_js_res.text
    assert "extractColumnsFromGrid" in chart_js_res.text
    assert "duplicateColumnsLeftInGrid" in chart_js_res.text
    assert "pasteColumnsLeftInGrid" in chart_js_res.text
    assert "選択${count}段を削除" in chart_js_res.text
    assert "選択${colCount}目を削除" in chart_js_res.text
    assert "右から${jpRight}〜${jpLeft}目目（${colCount}目）" in chart_js_res.text
    assert "autoAlignNoStitchGrid" in chart_js_res.text
    assert "computeRowStitchCounts" in chart_js_res.text
    assert "renderMultiIncreaseSvg" in chart_js_res.text
    for std_p32 in (
        "左上2目一度",
        "右上2目一度",
        "中上3目一度",
        "左上3目一度",
        "右上3目一度",
        "裏目の左上2目一度",
        "かけ目",
        "右ねじり増し目",
        "左ねじり増し目",
        "巻き増し目",
        "右増し目",
        "左増し目",
        "1目から3目編み出し",
        "目なし",
    ):
        assert std_p32 in chart_js_res.text, f"Missing Phase 3-2 JIS label: {std_p32}"
    assert "DEFAULT_NEW_ROWS = 10" in chart_js_res.text
    assert "DEFAULT_NEW_COLS = 10" in chart_js_res.text
    assert "MAX_COLS = 120" in chart_js_res.text
    assert "MAX_ROWS = 100" in chart_js_res.text
    assert "resetToNewChart" in chart_js_res.text
    assert "SYMBOL_CATEGORIES" in chart_js_res.text
    assert "fitGridToViewport" in chart_js_res.text
    assert "scheduleDirtyRowsFlush" in chart_js_res.text
    assert '<use href="#${symDomId(' in chart_js_res.text
    assert 'token: "fl"' in chart_js_res.text
    # Ensure Chart Editor telemetry displays estimated yarn consumption consistently with Yarn tab
    assert "estimated_yarn_length_m" in chart_js_res.text
    assert "消費糸長: 約 " in chart_js_res.text
    # JIS L 0201 standard knitting terminology
    for std_name in (
        "表目",
        "裏目",
        "ねじり目",
        "裏ねじり目",
        "すべり目",
        "浮き目",
        "玉編み",
        "左上1目交差",
        "右上1目交差",
        "左上2目交差",
        "右上2目交差",
        "左上3目交差",
        "右上3目交差",
        "左上2目×裏1目",
        "右上裏1目×2目",
    ):
        assert std_name in chart_js_res.text, f"Missing JIS label: {std_name}"

    # Verify every $("...") DOM ID referenced by app.js & chart_editor.js exists in index.html
    html_ids = set(re.findall(r'id="([^"]+)"', res.text))
    app_refs = set(re.findall(r'\$\("([^"]+)"\)', js_res.text))
    chart_refs = set(re.findall(r'\$\("([^"]+)"\)', chart_js_res.text))
    missing_ids = sorted((app_refs | chart_refs) - html_ids)
    assert not missing_ids, f"Missing DOM IDs in index.html: {missing_ids}"

    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert "cuda_available" in body
    assert "blender_available" in body


def _simulate_app_js_roundtrip(record: dict) -> dict:
    """Mirror `app.js` populateFormFromRecord -> buildYarnPayloadFromForm field mapping."""
    cfg = record["config"]
    thick = cfg["thickness"]
    slub = thick.get("slub") or {}
    g = cfg["gauge"]
    c = cfg["color"]
    surf = cfg["surface"]

    diameter = round(float(thick.get("diameter_mm", thick["radius_mm"] * 2.0)), 4)
    if c["pattern"] == "solid":
        color_obj = {
            "pattern": "solid",
            "base_color": c["base_color"].lower(),
            "variation": float(c.get("variation", 0.05)),
        }
    elif c["pattern"] == "melange":
        cols = list(c["colors"])[:4]
        raw_w = list(c.get("weights") or [1.0 / len(cols)] * len(cols))[: len(cols)]
        tot = sum(raw_w) or 1.0
        color_obj = {
            "pattern": "melange",
            "colors": [col.lower() for col in cols],
            "weights": [round(w / tot, 4) for w in raw_w],
            "granularity": float(c.get("granularity", 0.35)),
        }
    elif c["pattern"] == "gradient":
        color_obj = {
            "pattern": "gradient",
            "stops": [
                {"color": s["color"].lower(), "length_m": float(s["length_m"])}
                for s in list(c["stops"])[:10]
            ],
            "transition": float(c.get("transition", 0.45)),
            "repeat_mode": c.get("repeat_mode", "cycle"),
            "start_offset": float(c.get("start_offset", 0.0)),
            "variation": float(c.get("variation", 0.04)),
        }
    else:
        assert c["pattern"] == "tweed"
        color_obj = {
            "pattern": "tweed",
            "base_color": c["base_color"].lower(),
            "base_variation": float(c.get("base_variation", 0.04)),
            "nep_colors": [col.lower() for col in list(c["nep_colors"])[:3]],
            "nep_size_mm": float(c.get("nep_size_mm", 1.5)),
            "nep_frequency": float(c.get("nep_frequency", 0.25)),
        }
        if c.get("nep_weights") and len(c["nep_weights"]) == len(color_obj["nep_colors"]):
            color_obj["nep_weights"] = [round(float(w), 4) for w in c["nep_weights"]]

    if g["mode"] == "absolute":
        gauge_obj = {
            "mode": "absolute",
            "stitches_per_10cm": float(g["stitches_per_10cm"]),
            "rows_per_10cm": float(g["rows_per_10cm"]),
        }
    else:
        gauge_obj = {
            "mode": "relative",
            "loop_length_ratio": float(g["loop_length_ratio"]),
            "aspect_ratio": float(g["aspect_ratio"]),
        }

    return {
        "schema_version": 1,
        "id": None,
        "name": cfg["name"],
        "description": cfg.get("description") or "",
        "thickness": {
            "diameter_mm": diameter,
            "slub": {
                "amplitude": float(slub.get("amplitude", 0.0)),
                "pitch_mm": float(slub.get("pitch_mm", 30.0)),
                "irregularity": float(slub.get("irregularity", 0.3)),
                "affect_physics": bool(slub.get("affect_physics", False)),
            },
        },
        "gauge": gauge_obj,
        "color": color_obj,
        "surface": {
            "twist": {
                "plies": int(surf["twist"]["plies"]),
                "direction": surf["twist"]["direction"],
                "pitch_mm": float(surf["twist"]["pitch_mm"]),
                "definition": float(surf["twist"]["definition"]),
            },
            "fuzz": {
                "density": float(surf["fuzz"]["density"]),
                "length_mm": float(surf["fuzz"]["length_mm"]),
            },
            "luster": {
                "roughness": float(surf["luster"]["roughness"]),
                "sheen": float(surf["luster"]["sheen"]),
            },
        },
    }


def test_all_presets_schema_roundtrip_strand_and_save(tmp_path: Path) -> None:
    """Verify every built-in preset matches app.js schema & passes validate/strand/save."""
    client = _make_client(tmp_path)
    yarns = client.get("/api/yarns").json()["yarns"]
    assert len(yarns) >= 6

    for rec in yarns:
        cfg = rec["config"]
        # Assert canonical schema locations expected by app.js
        assert "slub" in cfg["thickness"]
        assert "slub" not in cfg["surface"]
        assert cfg["gauge"]["mode"] in ("absolute", "relative")
        if cfg["color"]["pattern"] == "melange":
            assert isinstance(cfg["color"]["granularity"], (int, float))

        payload = _simulate_app_js_roundtrip(rec)

        val_res = client.post("/api/yarns/validate", json={"yarn": payload})
        assert val_res.status_code == 200, f"validate failed for {rec['id']}: {val_res.text}"
        val_cfg = val_res.json()["config"]
        orig_d = float(
            cfg["thickness"].get("diameter_mm") or float(cfg["thickness"]["radius_mm"]) * 2.0
        )
        val_d = float(
            val_cfg["thickness"].get("diameter_mm")
            or float(val_cfg["thickness"]["radius_mm"]) * 2.0
        )
        assert val_d == pytest.approx(orig_d, abs=0.01)
        if cfg["color"]["pattern"] == "tweed" and cfg["color"].get("nep_weights"):
            assert val_cfg["color"]["nep_weights"] == pytest.approx(
                cfg["color"]["nep_weights"], abs=1e-3
            )

        strand_res = client.post("/api/preview/strand", json={"yarn": payload})
        assert strand_res.status_code == 200, f"strand failed for {rec['id']}: {strand_res.text}"
        assert strand_res.content.startswith(b"\x89PNG\r\n\x1a\n")

        # Save as new user yarn with auto-generated ID (like clicking "別名でマイ糸に保存")
        payload_save = dict(payload, id=rec["id"], name=f"{payload['name']}（カスタム）")
        save_res = client.post("/api/yarns", json={"yarn": payload_save, "yarn_id": None})
        assert save_res.status_code == 200, f"save failed for {rec['id']}: {save_res.text}"
        assert save_res.json()["source"] == "user"
        assert save_res.json()["id"] != rec["id"]


def test_yarn_api_crud_validate_and_strand_preview(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # List built-in presets
    res = client.get("/api/yarns")
    assert res.status_code == 200
    yarns = res.json()["yarns"]
    assert len(yarns) >= 10
    # Presets are ordered from thickest to thinnest effective thickness
    preset_radii = [y["config"]["thickness"]["radius_mm"] for y in yarns if y["source"] == "preset"]
    assert preset_radii == sorted(preset_radii, reverse=True)
    worsted = next(y for y in yarns if y["id"] == "worsted_wool_solid")

    # Validate endpoint returns normalized gauge + YAML + cache compatibility
    val_res = client.post(
        "/api/yarns/validate",
        json={"yarn": worsted["config"], "reference_key": worsted["physics_cache_key"]},
    )
    assert val_res.status_code == 200
    val_data = val_res.json()
    assert val_data["valid"] is True
    assert val_data["cache"]["can_reuse_physics"] is True
    assert "diameter_mm:" in val_data["yaml_text"]

    # Invalid yarn returns 422
    bad_res = client.post("/api/yarns/validate", json={"yarn": {"name": "Broken"}})
    assert bad_res.status_code == 422

    # Save new user yarn (with `plump: true` roundtrip)
    custom = dict(worsted["config"])
    custom["name"] = "Studio Test Mint"
    custom["thickness"] = {
        "diameter_mm": 3.8,
        "plump": True,
        "slub": worsted["config"]["thickness"]["slub"],
    }
    custom["color"] = {"pattern": "solid", "base_color": "#74c69d", "variation": 0.03}
    save_res = client.post(
        "/api/yarns",
        json={"yarn": custom, "yarn_id": "studio_test_mint", "overwrite": True},
    )
    assert save_res.status_code == 200
    assert save_res.json()["source"] == "user"
    assert save_res.json()["id"] == "studio_test_mint"
    assert save_res.json()["config"]["thickness"]["plump"] is True

    # Fetch saved yarn
    get_res = client.get("/api/yarns/studio_test_mint")
    assert get_res.status_code == 200
    assert get_res.json()["config"]["name"] == "Studio Test Mint"
    assert get_res.json()["config"]["thickness"]["plump"] is True

    # Fast single-strand PNG preview
    strand_res = client.post("/api/preview/strand", json={"yarn": custom})
    assert strand_res.status_code == 200
    assert strand_res.headers["content-type"] == "image/png"
    assert "x-render-ms" in strand_res.headers
    assert strand_res.content.startswith(b"\x89PNG\r\n\x1a\n")

    # Cannot delete read-only preset
    del_preset = client.delete("/api/yarns/worsted_wool_solid")
    assert del_preset.status_code == 403

    # Can delete user yarn
    del_user = client.delete("/api/yarns/studio_test_mint")
    assert del_user.status_code == 200
    assert client.get("/api/yarns/studio_test_mint").status_code == 404


def test_swatch_job_sse_and_asset_serving(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    patches_dir = tmp_path / "patches"
    patches_dir.mkdir()
    (patches_dir / "tiny_swatch.csv").write_text(
        "k,k,k,k\nk,k,k,k\nk,k,k,k\nk,k,k,k\n", encoding="utf-8"
    )

    def _fake_render_relaxed_cache(cache, yarn, out_dir, *, stem, config=None, on_progress=None):
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        front = out_path / f"{stem}_front.webp"
        angled = out_path / f"{stem}_angled.webp"
        glb = out_path / f"{stem}.glb"
        front.write_bytes(b"RIFFfrontwebp")
        angled.write_bytes(b"RIFFangledwebp")
        glb.write_bytes(b"glTFbinarypayload")
        return RenderOutput(
            front_webp=front,
            angled_webp=angled,
            glb=glb,
            cycles_backend="MOCK_OPTIX",
            total_seconds=0.04,
            front_bytes=front.stat().st_size,
            angled_bytes=angled.stat().st_size,
            glb_bytes=glb.stat().st_size,
            fuzz_applied=False,
        )

    monkeypatch.setattr(swatch_service, "render_relaxed_cache", _fake_render_relaxed_cache)

    client = _make_client(tmp_path, patches_dir=patches_dir)

    patches_res = client.get("/api/patches")
    assert patches_res.status_code == 200
    assert patches_res.json()["patches"][0]["id"] == "tiny_swatch"

    yarn_cfg = client.get("/api/yarns/wool_solid_aran").json()["config"]
    start_res = client.post(
        "/api/preview/swatch",
        json={
            "patch_id": "tiny_swatch",
            "yarn": yarn_cfg,
            "samples": 16,
            "width": 256,
            "iterations": 50,
        },
    )
    assert start_res.status_code == 200
    job_id = start_res.json()["job_id"]

    # Stream SSE until completion
    sse_res = client.get(f"/api/jobs/{job_id}/events")
    assert sse_res.status_code == 200
    assert "event: log" in sse_res.text
    assert "event: done" in sse_res.text

    # Poll final snapshot
    for _ in range(20):
        snap = client.get(f"/api/jobs/{job_id}").json()
        if snap["status"] == "done":
            break
        time.sleep(0.05)
    assert snap["status"] == "done"
    result = snap["result"]
    assert result is not None
    assert result["front_url"].startswith("/assets/")
    assert result["glb_url"].startswith("/assets/")

    # Serve generated WebP & GLB assets with proper MIME types
    front_asset = client.get(result["front_url"])
    assert front_asset.status_code == 200
    assert front_asset.headers["content-type"] == "image/webp"

    glb_asset = client.get(result["glb_url"])
    assert glb_asset.status_code == 200
    assert glb_asset.headers["content-type"] == "model/gltf-binary"


def test_patch_crud_and_in_memory_swatch_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _fake_render_relaxed_cache(cache, yarn, out_dir, *, stem, config=None, on_progress=None):
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        front = out_path / f"{stem}_front.webp"
        angled = out_path / f"{stem}_angled.webp"
        glb = out_path / f"{stem}.glb"
        front.write_bytes(b"RIFFfrontwebp")
        angled.write_bytes(b"RIFFangledwebp")
        glb.write_bytes(b"glTFbinarypayload")
        return RenderOutput(
            front_webp=front,
            angled_webp=angled,
            glb=glb,
            cycles_backend="MOCK_OPTIX",
            total_seconds=0.03,
            front_bytes=front.stat().st_size,
            angled_bytes=angled.stat().st_size,
            glb_bytes=glb.stat().st_size,
            fuzz_applied=False,
        )

    monkeypatch.setattr(swatch_service, "render_relaxed_cache", _fake_render_relaxed_cache)
    client = _make_client(tmp_path)

    # Fetch preset detail (full grid + CSV)
    det = client.get("/api/patches/aran_diamond_15x12")
    assert det.status_code == 200
    det_body = det.json()
    assert det_body["num_rows"] == 12
    assert det_body["num_cols"] == 15
    assert det_body["grid"][6][7] == "mb"

    # Validate valid (including `fl` front float) and invalid grids
    draft_grid = [
        ["p", "k", "k", "p"],
        ["p", "fl", "sl", "p"],
        ["p", "CL(k/k)", "_", "p"],
        ["p", "k", "k", "p"],
        ["p", "CR(k/k)", "_", "p"],
    ]
    v_ok = client.post("/api/patches/validate", json={"grid": draft_grid, "name": "テスト交差"})
    assert v_ok.status_code == 200
    assert v_ok.json()["valid"] is True
    assert v_ok.json()["has_cables"] is True

    v_bad = client.post("/api/patches/validate", json={"grid": [["k", "_", "k", "k"]]})
    assert v_bad.status_code == 422

    # Save user patch with Japanese name (auto ID)
    saved = client.post(
        "/api/patches",
        json={"grid": draft_grid, "name": "なわ編み試作", "patch_id": None},
    )
    assert saved.status_code == 200
    saved_body = saved.json()
    assert saved_body["source"] == "user"
    assert saved_body["id"] == "my_patch"
    assert saved_body["name"] == "なわ編み試作"

    # Cannot delete preset
    assert client.delete("/api/patches/aran_diamond_15x12").status_code == 403

    # Trigger 3D swatch preview directly from unsaved in-memory `patch_grid`
    yarn_cfg = client.get("/api/yarns/worsted_wool_solid").json()["config"]
    start_res = client.post(
        "/api/preview/swatch",
        json={
            "patch_grid": draft_grid,
            "patch_name": "unsaved_editor_chart",
            "yarn": yarn_cfg,
            "samples": 16,
            "width": 256,
            "iterations": 50,
        },
    )
    assert start_res.status_code == 200
    job_id = start_res.json()["job_id"]
    sse = client.get(f"/api/jobs/{job_id}/events")
    assert sse.status_code == 200
    assert "event: done" in sse.text

    # Second preview of identical grid with matching-physics gradient yarn reports cache reuse!
    reskin_cfg = client.get("/api/yarns/short_gradient_worsted").json()["config"]
    start_res2 = client.post(
        "/api/preview/swatch",
        json={
            "patch_grid": draft_grid,
            "patch_name": "unsaved_editor_chart_reskin",
            "yarn": reskin_cfg,
            "samples": 16,
            "width": 256,
            "iterations": 50,
        },
    )
    assert start_res2.status_code == 200
    assert start_res2.json()["will_reuse_physics_cache"] is True

    # Delete user patch cleanly
    assert client.delete("/api/patches/my_patch").status_code == 200
    assert client.get("/api/patches/my_patch").status_code == 404

    # Default unsaved 10x10 all-knit ('k') new chart works directly for 3D preview & save
    default_10x10 = [["k"] * 10 for _ in range(10)]
    preview_10x10 = client.post(
        "/api/preview/swatch",
        json={
            "patch_grid": default_10x10,
            "patch_name": "draft",
            "yarn": yarn_cfg,
            "samples": 16,
            "width": 256,
            "iterations": 50,
        },
    )
    assert preview_10x10.status_code == 200
    sse_10 = client.get(f"/api/jobs/{preview_10x10.json()['job_id']}/events")
    assert sse_10.status_code == 200
    assert "event: done" in sse_10.text

    save_10x10 = client.post(
        "/api/patches",
        json={"grid": default_10x10, "name": "マイ編み図", "patch_id": None},
    )
    assert save_10x10.status_code == 200
    assert save_10x10.json()["num_rows"] == 10
    assert save_10x10.json()["num_cols"] == 10


def test_commercial_label_estimate_and_persistence_api(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # 1. Estimate bulky acrylic-wool blend (25g/44m, 15x20)
    est_res = client.post(
        "/api/yarns/estimate-label",
        json={
            "label_spec": {
                "ball_weight_g": 25.0,
                "ball_length_m": 44.0,
                "spinning_style": "bulky",
                "fibers": [
                    {"fiber": "acrylic", "percent": 85},
                    {"fiber": "wool", "percent": 15},
                ],
            },
            "stitches_per_10cm": 15.0,
            "rows_per_10cm": 20.0,
        },
    )
    assert est_res.status_code == 200
    est = est_res.json()
    assert est["tex"] == pytest.approx(568.2, abs=0.5)
    assert est["air_category"] == "bulky"
    assert est["plump"] is True
    assert est["compressibility"] > 0.75

    # 2. Invalid label spec returns 422
    bad_est = client.post(
        "/api/yarns/estimate-label",
        json={"label_spec": {"ball_weight_g": -5.0, "ball_length_m": 44.0}},
    )
    assert bad_est.status_code == 422

    # 3. Save & reload yarn with label_spec + continuous compressibility/elasticity
    yarn_payload = {
        "schema_version": 1,
        "name": "市販バルキー並太テスト",
        "color": {"pattern": "solid", "base_color": "#5b7692", "variation": 0.05},
        "thickness": {
            "diameter_mm": est["estimated_diameter_mm"],
            "plump": est["plump"],
            "compressibility": est["compressibility"],
            "elasticity": est["elasticity"],
        },
        "gauge": {"mode": "absolute", "stitches_per_10cm": 15.0, "rows_per_10cm": 20.0},
        "label_spec": {
            "ball_weight_g": 25.0,
            "ball_length_m": 44.0,
            "spinning_style": "bulky",
            "fibers": [
                {"fiber": "acrylic", "percent": 85},
                {"fiber": "wool", "percent": 15},
            ],
        },
    }
    val_res = client.post("/api/yarns/validate", json={"yarn": yarn_payload})
    assert val_res.status_code == 200
    val_body = val_res.json()
    assert val_body["label_physics"] is not None
    assert val_body["label_physics"]["air_category"] == "bulky"

    save_res = client.post(
        "/api/yarns",
        json={"yarn": yarn_payload, "yarn_id": "bulky_label_test", "overwrite": True},
    )
    assert save_res.status_code == 200
    loaded = client.get("/api/yarns/bulky_label_test")
    assert loaded.status_code == 200
    cfg = loaded.json()["config"]
    assert cfg["label_spec"]["ball_weight_g"] == 25.0
    assert cfg["label_spec"]["ball_length_m"] == 44.0
    assert cfg["label_spec"]["spinning_style"] == "bulky"
    assert cfg["thickness"]["compressibility"] == pytest.approx(est["compressibility"], abs=1e-3)
    assert cfg["thickness"]["elasticity"] == pytest.approx(est["elasticity"], abs=1e-3)


def test_large_64x64_chart_validation_and_persistence(tmp_path: Path) -> None:
    """Verify 64x64 large knitting charts validate, save, and reload cleanly."""
    client = _make_client(tmp_path)
    # Build a 64x64 chart with repeating 2x2 cables every 8th row
    grid: list[list[str]] = []
    for r in range(64):
        if r % 8 == 3:
            row = ["p", "p", "CL(kk/kk)", "_", "_", "_", "p", "p"] * 8
        else:
            row = ["p", "p", "k", "k", "k", "k", "p", "p"] * 8
        grid.append(row)

    val = client.post("/api/patches/validate", json={"grid": grid, "name": "64x64 アラン試作"})
    assert val.status_code == 200
    body = val.json()
    assert body["valid"] is True
    assert body["num_cols"] == 64
    assert body["num_rows"] == 64
    assert body["has_cables"] is True

    saved = client.post("/api/patches", json={"grid": grid, "name": "64x64 アラン試作"})
    assert saved.status_code == 200
    rec = client.get(f"/api/patches/{saved.json()['id']}")
    assert rec.status_code == 200
    assert rec.json()["num_cols"] == 64
    assert rec.json()["num_rows"] == 64


def test_phase32_circular_and_lace_presets_api_roundtrip(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # Built-in beanie & lace presets load via API with shaping & circular metadata
    beanie = client.get("/api/patches/beanie_rib_crown_hat")
    assert beanie.status_code == 200
    b_body = beanie.json()
    assert b_body["knitting_mode"] == "circular"
    assert b_body["bottom_edge"] == "cast_on"
    assert b_body["top_edge"] == "crown_gather"
    assert b_body["crown_gather"] is True
    assert b_body["has_shaping"] is True
    assert b_body["row_live_counts"][0] == 48
    assert b_body["row_live_counts"][-1] == 6

    lace = client.get("/api/patches/lace_eyelets_motif")
    assert lace.status_code == 200
    l_body = lace.json()
    assert l_body["knitting_mode"] == "flat"
    assert l_body["bottom_edge"] == "open"
    assert l_body["top_edge"] == "open"
    assert l_body["crown_gather"] is False
    assert l_body["has_shaping"] is True

    # Validate & save circular + crown_gather chart via POST /api/patches (legacy crown_gather)
    val = client.post(
        "/api/patches/validate",
        json={
            "grid": b_body["grid"],
            "name": "APIテスト帽",
            "knitting_mode": "circular",
            "crown_gather": True,
        },
    )
    assert val.status_code == 200
    assert val.json()["knitting_mode"] == "circular"
    assert val.json()["top_edge"] == "crown_gather"
    assert val.json()["crown_gather"] is True

    saved = client.post(
        "/api/patches",
        json={
            "grid": b_body["grid"],
            "name": "APIテスト帽",
            "knitting_mode": "circular",
            "bottom_edge": "cast_on",
            "top_edge": "crown_gather",
        },
    )
    assert saved.status_code == 200
    assert saved.json()["knitting_mode"] == "circular"
    assert saved.json()["bottom_edge"] == "cast_on"
    assert saved.json()["top_edge"] == "crown_gather"
    assert saved.json()["crown_gather"] is True

    # Phase 3-3: Flat cast_on + bind_off round-trip via validate & save API
    coaster_grid = [["k"] * 6 for _ in range(4)]
    val_co = client.post(
        "/api/patches/validate",
        json={
            "grid": coaster_grid,
            "name": "コースター",
            "knitting_mode": "flat",
            "bottom_edge": "cast_on",
            "top_edge": "bind_off",
        },
    )
    assert val_co.status_code == 200
    assert val_co.json()["bottom_edge"] == "cast_on"
    assert val_co.json()["top_edge"] == "bind_off"
    assert "# bottom_edge: cast_on" in val_co.json()["csv_text"]
    assert "# top_edge: bind_off" in val_co.json()["csv_text"]

    saved_co = client.post(
        "/api/patches",
        json={
            "grid": coaster_grid,
            "name": "コースター",
            "knitting_mode": "flat",
            "bottom_edge": "cast_on",
            "top_edge": "bind_off",
        },
    )
    assert saved_co.status_code == 200
    reloaded_co = client.get(f"/api/patches/{saved_co.json()['id']}")
    assert reloaded_co.status_code == 200
    assert reloaded_co.json()["bottom_edge"] == "cast_on"
    assert reloaded_co.json()["top_edge"] == "bind_off"

    # Directional no-stitch auto-align & row-extension `.` inheritance wired in chart_editor.js
    chart_js = client.get("/static/chart_editor.js")
    assert chart_js.status_code == 200
    assert "DECREASE_ABSORB_SPECS" in chart_js.text
    assert "makeInheritedRow" in chart_js.text
    assert "realignExisting: true" in chart_js.text
    assert "protectedCol:" in chart_js.text


def test_estimate_label_and_validate_preserve_recommended_diameter(tmp_path: Path) -> None:
    """Verify `/api/yarns/estimate-label` and `/api/yarns/validate` never clobber
    `recommended_diameter_mm` when a manual fine-tuned `diameter_mm` is supplied.
    """
    client = _make_client(tmp_path)
    label_spec = {
        "ball_weight_g": 25.0,
        "ball_length_m": 44.0,
        "spinning_style": "bulky",
        "fibers": [
            {"fiber": "acrylic", "percent": 85.0},
            {"fiber": "wool", "percent": 15.0},
        ],
    }

    pure_res = client.post(
        "/api/yarns/estimate-label",
        json={"label_spec": label_spec, "stitches_per_10cm": 15.0, "rows_per_10cm": 20.0},
    )
    assert pure_res.status_code == 200
    pure = pure_res.json()
    assert pure["recommended_diameter_mm"] == pytest.approx(pure["estimated_diameter_mm"], abs=1e-6)

    fine_res = client.post(
        "/api/yarns/estimate-label",
        json={
            "label_spec": label_spec,
            "stitches_per_10cm": 15.0,
            "rows_per_10cm": 20.0,
            "diameter_mm": 4.35,
        },
    )
    assert fine_res.status_code == 200
    fine = fine_res.json()
    assert fine["recommended_diameter_mm"] == pytest.approx(
        pure["recommended_diameter_mm"], abs=1e-6
    )
    assert fine["estimated_diameter_mm"] == pytest.approx(4.35, abs=1e-4)
    assert fine["air_fraction"] > pure["air_fraction"]

    # Validate endpoint returns the same un-clobbered recommended_diameter_mm
    base = client.get("/api/yarns/wool_solid_aran").json()["config"]
    yarn_payload = dict(base)
    yarn_payload["thickness"] = {
        "diameter_mm": 4.35,
        "plump": True,
        "compressibility": fine["compressibility"],
        "elasticity": fine["elasticity"],
        "slub": base["thickness"]["slub"],
    }
    yarn_payload["gauge"] = {"mode": "absolute", "stitches_per_10cm": 15.0, "rows_per_10cm": 20.0}
    yarn_payload["label_spec"] = label_spec

    val_res = client.post("/api/yarns/validate", json={"yarn": yarn_payload})
    assert val_res.status_code == 200
    lp = val_res.json()["label_physics"]
    assert lp["recommended_diameter_mm"] == pytest.approx(pure["recommended_diameter_mm"], abs=1e-6)
    assert lp["estimated_diameter_mm"] == pytest.approx(4.35, abs=1e-4)


def test_gradient_cycle_preview_api_and_job_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `/api/preview/gradient-cycle` plans auto-scaled stockinette and completes job."""

    def _fake_render_relaxed_cache(cache, yarn, out_dir, *, stem, config=None, on_progress=None):
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        front = out_path / f"{stem}_front.webp"
        angled = out_path / f"{stem}_angled.webp"
        glb = out_path / f"{stem}.glb"
        front.write_bytes(b"RIFFfrontwebp")
        angled.write_bytes(b"RIFFangledwebp")
        glb.write_bytes(b"glTFbinarypayload")
        return RenderOutput(
            front_webp=front,
            angled_webp=angled,
            glb=glb,
            cycles_backend="MOCK_OPTIX",
            total_seconds=0.03,
            front_bytes=front.stat().st_size,
            angled_bytes=angled.stat().st_size,
            glb_bytes=glb.stat().st_size,
            fuzz_applied=False,
            estimated_yarn_length_m=18.8,
        )

    monkeypatch.setattr(swatch_service, "render_relaxed_cache", _fake_render_relaxed_cache)

    client = _make_client(tmp_path)

    # Non-gradient yarn returns 422
    solid_cfg = client.get("/api/yarns/wool_solid_aran").json()["config"]
    bad = client.post(
        "/api/preview/gradient-cycle",
        json={"yarn": solid_cfg, "scale_mode": "auto"},
    )
    assert bad.status_code == 422

    # Long-pitch 375m cake yarn auto-plans 1/20 and completes via SSE job endpoint
    cake_cfg = client.get("/api/yarns/long_gradient_cake_dk").json()["config"]
    res = client.post(
        "/api/preview/gradient-cycle",
        json={
            "yarn": cake_cfg,
            "scale_mode": "auto",
            "samples": 16,
            "width": 256,
            "iterations": 50,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["plan"]["scale_denominator"] == 20
    assert body["plan"]["actual_cycle_length_m"] == pytest.approx(375.0)
    assert body["plan"]["clipped_to_max"] is False

    job_id = body["job_id"]
    sse = client.get(f"/api/jobs/{job_id}/events")
    assert sse.status_code == 200
    snap = client.get(f"/api/jobs/{job_id}").json()
    assert snap["status"] == "done"
    assert snap["result"]["estimated_yarn_length_m"] == pytest.approx(18.8)
    assert snap["result"]["gradient_plan"]["scale_denominator"] == 20


def test_recipe_pdf_export_api_and_multiview_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `/api/export/recipe-pdf` returns valid 2-page PDF and reuses existing renders."""
    from PIL import Image

    render_calls = 0

    def _fake_render_relaxed_cache(cache, yarn, out_dir, *, stem, config=None, on_progress=None):
        nonlocal render_calls
        render_calls += 1
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        front = out_path / f"{stem}_front.webp"
        angled = out_path / f"{stem}_angled.webp"
        back = out_path / f"{stem}_back.webp"
        top = out_path / f"{stem}_top.webp" if cache.knitting_mode == "circular" else None
        glb = out_path / f"{stem}.glb"
        for p, col in (
            (front, (215, 195, 175)),
            (angled, (195, 180, 165)),
            (back, (185, 170, 155)),
        ):
            Image.new("RGB", (128, 96), col).save(p, format="WEBP")
        if top is not None:
            Image.new("RGB", (128, 128), (170, 185, 195)).save(top, format="WEBP")
        glb.write_bytes(b"glTFmock")
        return RenderOutput(
            front_webp=front,
            angled_webp=angled,
            back_webp=back,
            top_webp=top,
            glb=glb,
            cycles_backend="MOCK_OPTIX",
            total_seconds=0.02,
            front_bytes=front.stat().st_size,
            angled_bytes=angled.stat().st_size,
            back_bytes=back.stat().st_size,
            top_bytes=top.stat().st_size if top else None,
            glb_bytes=glb.stat().st_size,
            fuzz_applied=False,
            estimated_yarn_length_m=cache.estimated_yarn_length_m,
        )

    monkeypatch.setattr(swatch_service, "render_relaxed_cache", _fake_render_relaxed_cache)

    client = _make_client(tmp_path)
    solid_cfg = client.get("/api/yarns/wool_solid_aran").json()["config"]
    payload = {
        "patch_grid": [
            ["k", "p", "k", "p", "k", "p"],
            ["p", "k", "p", "k", "p", "k"],
            ["k", "p", "k", "p", "k", "p"],
            ["p", "k", "p", "k", "p", "k"],
        ],
        "patch_name": "かのこ模様スウォッチ",
        "knitting_mode": "flat",
        "bottom_edge": "cast_on",
        "top_edge": "bind_off",
        "yarn": solid_cfg,
        "samples": 16,
        "width": 256,
        "iterations": 50,
        "blank_k": False,
    }

    # 1st call renders multi-view + builds 2-page PDF
    res1 = client.post("/api/export/recipe-pdf", json=payload)
    assert res1.status_code == 200
    assert res1.headers["content-type"] == "application/pdf"
    assert "filename*=UTF-8''" in res1.headers["content-disposition"]
    assert res1.content.startswith(b"%PDF-")
    assert len(re.findall(rb"/Type\s*/Page\b(?!s)", res1.content)) == 2
    assert render_calls == 1

    # 2nd call with identical chart + yarn + quality reuses on-disk renders (0 extra Blender runs!)
    res2 = client.post("/api/export/recipe-pdf", json=payload)
    assert res2.status_code == 200
    assert res2.content.startswith(b"%PDF-")
    assert render_calls == 1
