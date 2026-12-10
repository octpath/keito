"""Pure-Python tablet-friendly Knitting Recipe PDF generator (ReportLab + embedded JP TrueType).

Produces a crisp, pinch-zoom-friendly 2-page PDF with zero emojis (no tofu boxes):
- **Page 1 (A4 Portrait)**:
  - Recipe Header (patch title, knitting mode badge, date)
  - Structured Spec Summary Card (dimensions, live stitch range, knitting mode, edge finishes,
    yarn name, pure-vector color bar [solid / melange / tweed / Oklab gradient], diameter & 10cm
    gauge, optional label weight/length/fiber blend, estimated yarn length in meters)
  - Multi-View 3D Render Gallery (Flat: Front / Angled / Back + Size & Notes card;
    Circular: 2x2 grid of Front / Angled / Back / Top Crown)
- **Page 2 (Auto A4 Portrait or A4 Landscape)**:
  - 1-page fit-all pure-vector JIS L 0201 knitting chart (never split across pages):
    grid, 5-stitch / 5-row bold guides, right-to-left column ruler, bottom-to-top row ruler
    (with live stitch count annotations for shaped charts), slate-gray + hatched no-stitch `.`
    cells, merged multi-column spans for cables & multi-stitch increases, and pure-vector paths
    for every JIS stitch symbol
  - Auto-extracted Legend showing miniature vector JIS icons + standard Japanese JIS names
    for every symbol actually used in the chart.
"""

from __future__ import annotations

import datetime as dt
import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from reportlab.lib.colors import Color, HexColor
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas

from keito.models.patch import (
    BasicStitch,
    BasicStitchCell,
    CableDirection,
    CableOperation,
    CableStartCell,
    IncreaseStartCell,
    Patch,
)
from keito.models.yarn import (
    GradientColorConfig,
    MelangeColorConfig,
    SolidColorConfig,
    TweedColorConfig,
    YarnConfig,
)
from keito.render.textures import evaluate_gradient_linear_rgb, linear_to_srgb
from keito.services.swatch_service import SwatchPreviewResult

# ---------------------------------------------------------------------------
# Typography & Font Registration (TrueType Japanese font -> zero tofu)
# ---------------------------------------------------------------------------

FONT_REGULAR = "KeitoJP"
FONT_MONO = "KeitoJPMono"

_FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf",
    "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    "/usr/share/fonts/truetype/takao-gothic/TakaoPGothic.ttf",
    "/usr/share/fonts/truetype/takao-gothic/TakaoGothic.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)

_MONO_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf",
    "/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf",
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)

_REGISTERED_FONTS: dict[str, Path] = {}


def resolve_japanese_font_path(*, mono: bool = False) -> Path:
    """Locate an installed Japanese TrueType font compatible with ReportLab TTFont."""
    env_font = os.environ.get("KEITO_PDF_FONT")
    if env_font:
        p = Path(env_font)
        if p.is_file():
            return p
    candidates = _MONO_CANDIDATES if mono else _FONT_CANDIDATES
    for raw in candidates:
        p = Path(raw)
        if p.is_file():
            return p
    raise FileNotFoundError(
        "Japanese TrueType font not found for PDF generation. "
        "Install 'fonts-ipafont-gothic' or set KEITO_PDF_FONT=/path/to/font.ttf."
    )


def ensure_pdf_fonts() -> tuple[str, str]:
    """Register proportional and fixed-width Japanese TrueType fonts with ReportLab."""
    if FONT_REGULAR not in pdfmetrics.getRegisteredFontNames():
        reg_path = resolve_japanese_font_path(mono=False)
        pdfmetrics.registerFont(TTFont(FONT_REGULAR, str(reg_path)))
        _REGISTERED_FONTS[FONT_REGULAR] = reg_path
    if FONT_MONO not in pdfmetrics.getRegisteredFontNames():
        mono_path = resolve_japanese_font_path(mono=True)
        pdfmetrics.registerFont(TTFont(FONT_MONO, str(mono_path)))
        _REGISTERED_FONTS[FONT_MONO] = mono_path
    return FONT_REGULAR, FONT_MONO


# ---------------------------------------------------------------------------
# Color Palette & Standard Japanese JIS Labels
# ---------------------------------------------------------------------------

COL_INK = HexColor("#1F242D")
COL_INK_MUTED = HexColor("#586273")
COL_INK_SUBTLE = HexColor("#7A8494")
COL_ACCENT = HexColor("#B85A34")
COL_ACCENT_SOFT = HexColor("#F6EAE2")
COL_CARD_BG = HexColor("#F8F6F1")
COL_CHART_BG = HexColor("#FAF8F4")
COL_BORDER = HexColor("#D8D3C8")
COL_GRID_MINOR = HexColor("#BEB7AA")
COL_GRID_MAJOR = HexColor("#4E5664")
COL_PURL_MARK = HexColor("#B84A27")
COL_NOSTITCH_BG = HexColor("#CDD3DE")
COL_NOSTITCH_HATCH = HexColor("#8F99AB")
COL_IMAGE_BG = HexColor("#1B1F27")
COL_WHITE = HexColor("#FFFFFF")

CELL_ASPECT_H_OVER_W = 30.0 / 36.0  # Matches Studio UNIT_W=36, UNIT_H=30

FIBER_NAMES_JP: dict[str, str] = {
    "wool": "ウール",
    "acrylic": "アクリル",
    "cotton": "コットン",
    "alpaca": "アルパカ",
    "mohair": "モヘア",
    "linen": "リネン",
    "silk": "シルク",
    "nylon": "ナイロン",
}

REPEAT_MODE_JP: dict[str, str] = {
    "cycle": "循環",
    "ping_pong": "折り返し",
    "clamp": "片道・1玉完結",
}

STITCH_NAMES_JP: dict[BasicStitch, str] = {
    BasicStitch.K: "表目",
    BasicStitch.P: "裏目",
    BasicStitch.KT: "ねじり目",
    BasicStitch.PT: "裏ねじり目",
    BasicStitch.SL: "すべり目",
    BasicStitch.FL: "浮き目",
    BasicStitch.MB: "玉編み",
    BasicStitch.NO_STITCH: "目なし（領域マスク）",
    BasicStitch.K2TOG: "左上2目一度",
    BasicStitch.SKP: "右上2目一度",
    BasicStitch.CDD: "中上3目一度",
    BasicStitch.K3TOG: "左上3目一度",
    BasicStitch.SK2P: "右上3目一度",
    BasicStitch.P2TOG: "裏目の左上2目一度",
    BasicStitch.SSP: "裏目の右上2目一度",
    BasicStitch.P3TOG_C: "裏目の中上3目一度",
    BasicStitch.P3TOG: "裏目の左上3目一度",
    BasicStitch.SSSP: "裏目の右上3目一度",
    BasicStitch.YO: "かけ目",
    BasicStitch.M1R: "右ねじり増し目",
    BasicStitch.M1L: "左ねじり増し目",
    BasicStitch.M1RP: "裏目の右ねじり増し目",
    BasicStitch.M1LP: "裏目の左ねじり増し目",
    BasicStitch.M1_LOOP: "巻き増し目",
    BasicStitch.INC_R: "右増し目（1目→2目）",
    BasicStitch.INC_L: "左増し目（1目→2目）",
    BasicStitch.PINC_R: "裏目の右増し目（1目→2目）",
    BasicStitch.PINC_L: "裏目の左増し目（1目→2目）",
    BasicStitch.INC3: "1目から3目編み出し",
}

STITCH_LEGEND_ORDER: tuple[BasicStitch, ...] = (
    BasicStitch.K,
    BasicStitch.P,
    BasicStitch.KT,
    BasicStitch.PT,
    BasicStitch.SL,
    BasicStitch.FL,
    BasicStitch.MB,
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
    BasicStitch.YO,
    BasicStitch.M1R,
    BasicStitch.M1L,
    BasicStitch.M1RP,
    BasicStitch.M1LP,
    BasicStitch.M1_LOOP,
    BasicStitch.INC_R,
    BasicStitch.INC_L,
    BasicStitch.PINC_R,
    BasicStitch.PINC_L,
    BasicStitch.INC3,
    BasicStitch.NO_STITCH,
)

CABLE_PRESET_NAMES_JP: dict[str, str] = {
    "CL(k/k)": "左上1目交差",
    "CR(k/k)": "右上1目交差",
    "CL(kk/kk)": "左上2目交差",
    "CR(kk/kk)": "右上2目交差",
    "CL(kkk/kkk)": "左上3目交差",
    "CR(kkk/kkk)": "右上3目交差",
    "CL(kk/p)": "左上2目×裏1目交差",
    "CR(p/kk)": "右上裏1目×2目交差",
    "CR(kk/p)": "右上2目×裏1目交差",
    "CL(p/kk)": "左上裏1目×2目交差",
}


def describe_cable_jp(cable: CableOperation) -> str:
    """Return standard Japanese JIS name for any 2- or 3-bundle cable operation."""
    if cable.raw in CABLE_PRESET_NAMES_JP:
        return CABLE_PRESET_NAMES_JP[cable.raw]
    dir_jp = "左上" if cable.direction is CableDirection.LEFT else "右上"
    parts: list[str] = []
    for bundle in cable.bundles:
        if all(st is BasicStitch.K for st in bundle):
            parts.append(f"表{len(bundle)}目")
        elif all(st is BasicStitch.P for st in bundle):
            parts.append(f"裏{len(bundle)}目")
        else:
            parts.append(f"{len(bundle)}目")
    return f"{dir_jp}交差（{'×'.join(parts)}）"


# ---------------------------------------------------------------------------
# Public Configuration & Input Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RecipeImages:
    """Paths to multi-view rendered 3D preview images for Page 1."""

    front: Path | str | None = None
    angled: Path | str | None = None
    back: Path | str | None = None
    top: Path | str | None = None

    @classmethod
    def from_swatch_result(cls, result: SwatchPreviewResult) -> RecipeImages:
        return cls(
            front=Path(result.front_webp) if result.front_webp else None,
            angled=Path(result.angled_webp) if result.angled_webp else None,
            back=Path(result.back_webp) if result.back_webp else None,
            top=Path(result.top_webp) if result.top_webp else None,
        )


@dataclass(frozen=True)
class RecipePdfConfig:
    """Formatting options for generated Knitting Recipe PDFs."""

    blank_k: bool = False
    page2_orientation: Literal["auto", "portrait", "landscape"] = "auto"
    date_label: str | None = None


@dataclass(frozen=True)
class LegendEntry:
    """One auto-extracted legend item for Page 2."""

    key: str
    label_jp: str
    kind: Literal["basic", "multi_inc", "cable"]
    stitch: BasicStitch | None = None
    cable: CableOperation | None = None
    span_width: int = 1


# ---------------------------------------------------------------------------
# Drawing Utilities
# ---------------------------------------------------------------------------


def _fit_text(
    c: rl_canvas.Canvas, text: str, font_name: str, font_size: float, max_w: float
) -> str:
    """Truncate text cleanly with ellipsis if its rendered width exceeds `max_w`."""
    if not text:
        return ""
    if pdfmetrics.stringWidth(text, font_name, font_size) <= max_w:
        return text
    ell = "..."
    ell_w = pdfmetrics.stringWidth(ell, font_name, font_size)
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if pdfmetrics.stringWidth(text[:mid], font_name, font_size) + ell_w <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + ell


def _draw_rounded_card(
    c: rl_canvas.Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    radius: float = 6.0,
    fill: Color | None = COL_CARD_BG,
    stroke: Color | None = COL_BORDER,
    stroke_width: float = 0.7,
) -> None:
    c.saveState()
    if fill is not None:
        c.setFillColor(fill)
    if stroke is not None:
        c.setStrokeColor(stroke)
        c.setLineWidth(stroke_width)
    c.roundRect(x, y, w, h, radius, stroke=1 if stroke is not None else 0, fill=1 if fill else 0)
    c.restoreState()


def _load_pil_image_reader(path: Path | str | None) -> tuple[ImageReader, int, int] | None:
    """Load WebP/PNG/JPEG via Pillow into a ReportLab ImageReader, returning `(reader, w, h)`."""
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    with Image.open(p) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=92, subsampling=0)
        buf.seek(0)
        return ImageReader(buf), w, h


def _draw_vector_yarn_color_bar(
    c: rl_canvas.Canvas,
    yarn: YarnConfig,
    x: float,
    y: float,
    w: float,
    h: float,
) -> str:
    """Draw a pure-vector yarn color swatch bar and return a concise Japanese color summary."""
    cfg = yarn.color
    c.saveState()
    # Clip to rounded bar rect
    clip_path = c.beginPath()
    clip_path.roundRect(x, y, w, h, 3.0)
    c.clipPath(clip_path, stroke=0, fill=0)

    summary = ""
    if isinstance(cfg, SolidColorConfig):
        c.setFillColor(HexColor(cfg.base_color))
        c.rect(x, y, w, h, stroke=0, fill=1)
        summary = f"単色 ({cfg.base_color.upper()})"
    elif isinstance(cfg, MelangeColorConfig):
        weights = cfg.weights or tuple(1.0 / len(cfg.colors) for _ in cfg.colors)
        total_w = sum(weights) or 1.0
        cursor = x
        for col, wt in zip(cfg.colors, weights, strict=True):
            seg_w = w * (wt / total_w)
            c.setFillColor(HexColor(col))
            c.rect(cursor, y, seg_w + 0.5, h, stroke=0, fill=1)
            cursor += seg_w
        summary = f"杢 / メランジ ({len(cfg.colors)}色)"
    elif isinstance(cfg, TweedColorConfig):
        c.setFillColor(HexColor(cfg.base_color))
        c.rect(x, y, w, h, stroke=0, fill=1)
        # Deterministic vector nep dots across the bar
        neps = list(cfg.nep_colors)
        n_dots = max(6, min(18, int(round(8 + 12 * cfg.nep_frequency))))
        for idx in range(n_dots):
            fx = (idx + 0.5) / n_dots
            fy = 0.28 + 0.44 * ((idx * 37 % 11) / 10.0)
            c.setFillColor(HexColor(neps[idx % len(neps)]))
            c.circle(x + fx * w, y + fy * h, max(1.3, min(2.3, h * 0.19)), stroke=0, fill=1)
        summary = f"ツイード (地色 + ネップ{len(neps)}色)"
    else:
        assert isinstance(cfg, GradientColorConfig)
        n_strips = 72
        total_mm = max(cfg.effective_cycle_length_m * 1000.0, 1.0)
        s_grid = np.linspace(0.0, total_mm, n_strips, endpoint=False)
        lin_rgb = evaluate_gradient_linear_rgb(s_grid, cfg)
        srgb = np.clip(linear_to_srgb(lin_rgb), 0.0, 1.0)
        strip_w = w / n_strips
        for idx in range(n_strips):
            r, g, b = float(srgb[idx, 0]), float(srgb[idx, 1]), float(srgb[idx, 2])
            c.setFillColorRGB(r, g, b)
            c.rect(x + idx * strip_w, y, strip_w + 0.4, h, stroke=0, fill=1)
        mode_jp = REPEAT_MODE_JP.get(cfg.repeat_mode, cfg.repeat_mode)
        summary = f"段染め {len(cfg.stops)}色 ({mode_jp} / {cfg.effective_cycle_length_m:.1f}m)"

    c.restoreState()
    # Crisp outer outline around the color bar
    c.saveState()
    c.setStrokeColor(COL_BORDER)
    c.setLineWidth(0.6)
    c.roundRect(x, y, w, h, 3.0, stroke=1, fill=0)
    c.restoreState()
    return summary


# ---------------------------------------------------------------------------
# Pure-Vector JIS L 0201 Knitting Symbol Renderers (Matches Studio SVG 1:1)
# ---------------------------------------------------------------------------


def _draw_single_jis_symbol(
    c: rl_canvas.Canvas,
    stitch: BasicStitch,
    cell_x: float,
    cell_y: float,
    cell_w: float,
    cell_h: float,
    *,
    blank_k: bool = False,
) -> None:
    """Draw any single-column JIS knitting symbol as pure ReportLab vector paths."""
    if stitch is BasicStitch.K and blank_k:
        return

    def tx(x_svg: float) -> float:
        return cell_x + (x_svg / 36.0) * cell_w

    def ty(y_svg: float) -> float:
        return cell_y + ((30.0 - y_svg) / 30.0) * cell_h

    sw = max(0.32, min(1.55, cell_w * (2.25 / 36.0)))

    c.saveState()
    c.setLineCap(1)  # Round cap
    c.setLineJoin(1)  # Round join
    c.setStrokeColor(COL_INK)
    c.setFillColor(COL_INK)
    c.setLineWidth(sw)

    if stitch is BasicStitch.K:
        c.line(tx(18), ty(5), tx(18), ty(25))

    elif stitch is BasicStitch.P:
        c.line(tx(7), ty(15), tx(29), ty(15))

    elif stitch is BasicStitch.KT:
        p = c.beginPath()
        p.moveTo(tx(18), ty(4))
        p.curveTo(tx(18), ty(11), tx(24), ty(14), tx(24), ty(19))
        p.curveTo(tx(24), ty(23.5), tx(19), ty(25.5), tx(14), ty(23))
        p.curveTo(tx(11), ty(21.5), tx(12), ty(16.5), tx(16), ty(14))
        p.lineTo(tx(22), ty(25))
        c.drawPath(p, stroke=1, fill=0)
        c.line(tx(18), ty(4), tx(18), ty(12))

    elif stitch is BasicStitch.PT:
        c.line(tx(6), ty(15), tx(30), ty(15))
        c.setLineWidth(sw * 0.86)
        p = c.beginPath()
        p.moveTo(tx(18), ty(6))
        p.curveTo(tx(23), ty(10), tx(23), ty(19), tx(18), ty(22))
        p.curveTo(tx(13), ty(24), tx(12), ty(19), tx(16), ty(16))
        p.lineTo(tx(23), ty(25))
        c.drawPath(p, stroke=1, fill=0)

    elif stitch is BasicStitch.SL:
        p = c.beginPath()
        p.moveTo(tx(9), ty(7))
        p.lineTo(tx(18), ty(23))
        p.lineTo(tx(27), ty(7))
        c.drawPath(p, stroke=1, fill=0)

    elif stitch is BasicStitch.FL:
        p = c.beginPath()
        p.moveTo(tx(9), ty(8))
        p.lineTo(tx(18), ty(24))
        p.lineTo(tx(27), ty(8))
        c.drawPath(p, stroke=1, fill=0)
        c.setLineWidth(sw * 1.12)
        c.line(tx(6), ty(13), tx(30), ty(13))

    elif stitch is BasicStitch.MB:
        p = c.beginPath()
        p.moveTo(tx(18), ty(5))
        p.curveTo(tx(10), ty(9), tx(10), ty(21), tx(18), ty(25))
        p.curveTo(tx(26), ty(21), tx(26), ty(9), tx(18), ty(5))
        p.close()
        c.setFillColor(COL_ACCENT_SOFT)
        c.setLineWidth(sw * 0.9)
        c.drawPath(p, stroke=1, fill=1)
        c.setLineWidth(sw * 0.8)
        c.line(tx(18), ty(5.5), tx(18), ty(24.5))
        c.setFillColor(COL_INK)
        r_dot = max(0.45, cell_w * (2.2 / 36.0))
        c.circle(tx(18), ty(15), r_dot, stroke=0, fill=1)

    elif stitch is BasicStitch.NO_STITCH:
        inset = min(0.35, cell_w * 0.025)
        c.setFillColor(COL_NOSTITCH_BG)
        c.rect(
            cell_x + inset,
            cell_y + inset,
            max(0.1, cell_w - 2 * inset),
            max(0.1, cell_h - 2 * inset),
            stroke=0,
            fill=1,
        )
        c.setStrokeColor(COL_NOSTITCH_HATCH)
        c.setLineWidth(max(0.22, sw * 0.5))
        c.line(tx(4), ty(26), tx(16), ty(4))
        c.line(tx(14), ty(26), tx(26), ty(4))
        c.line(tx(24), ty(26), tx(34), ty(8))

    # --- Decreases (Knit & Purl) ---
    elif stitch in (BasicStitch.K2TOG, BasicStitch.P2TOG):
        c.line(tx(8), ty(25), tx(27), ty(5))
        c.line(tx(28), ty(25), tx(18), ty(15))
        if stitch is BasicStitch.P2TOG:
            c.setStrokeColor(COL_PURL_MARK)
            c.setLineWidth(sw * 1.05)
            c.line(tx(9), ty(15), tx(27), ty(15))

    elif stitch in (BasicStitch.SKP, BasicStitch.SSP):
        c.line(tx(28), ty(25), tx(9), ty(5))
        c.line(tx(8), ty(25), tx(18), ty(15))
        if stitch is BasicStitch.SSP:
            c.setStrokeColor(COL_PURL_MARK)
            c.setLineWidth(sw * 1.05)
            c.line(tx(9), ty(15), tx(27), ty(15))

    elif stitch in (BasicStitch.CDD, BasicStitch.P3TOG_C):
        c.line(tx(18), ty(5), tx(18), ty(25))
        c.line(tx(7), ty(25), tx(18), ty(13))
        c.line(tx(29), ty(25), tx(18), ty(13))
        if stitch is BasicStitch.P3TOG_C:
            c.setStrokeColor(COL_PURL_MARK)
            c.setLineWidth(sw * 1.05)
            c.line(tx(8), ty(12), tx(28), ty(12))

    elif stitch in (BasicStitch.K3TOG, BasicStitch.P3TOG):
        c.line(tx(7), ty(25), tx(28), ty(5))
        c.setLineWidth(sw * 0.94)
        c.line(tx(18), ty(25), tx(18), ty(15))
        c.line(tx(29), ty(25), tx(22), ty(11))
        if stitch is BasicStitch.P3TOG:
            c.setStrokeColor(COL_PURL_MARK)
            c.setLineWidth(sw * 1.05)
            c.line(tx(8), ty(14), tx(28), ty(14))

    elif stitch in (BasicStitch.SK2P, BasicStitch.SSSP):
        c.line(tx(29), ty(25), tx(8), ty(5))
        c.setLineWidth(sw * 0.94)
        c.line(tx(18), ty(25), tx(18), ty(15))
        c.line(tx(7), ty(25), tx(14), ty(11))
        if stitch is BasicStitch.SSSP:
            c.setStrokeColor(COL_PURL_MARK)
            c.setLineWidth(sw * 1.05)
            c.line(tx(8), ty(14), tx(28), ty(14))

    # --- 0 -> 1 Increases & Yarn-Over ---
    elif stitch is BasicStitch.YO:
        r_yo = min(cell_w, cell_h) * (7.5 / 30.0)
        c.circle(tx(18), ty(15), r_yo, stroke=1, fill=0)

    elif stitch in (BasicStitch.M1R, BasicStitch.M1RP):
        c.setLineWidth(sw * 0.94)
        p = c.beginPath()
        p.moveTo(tx(11), ty(24))
        p.curveTo(tx(11), ty(16), tx(25), ty(16), tx(25), ty(8))
        p.curveTo(tx(25), ty(5), tx(19), ty(5), tx(17), ty(10))
        p.curveTo(tx(15), ty(15), tx(22), ty(20), tx(26), ty(24))
        c.drawPath(p, stroke=1, fill=0)
        if stitch is BasicStitch.M1RP:
            c.setStrokeColor(COL_PURL_MARK)
            c.setLineWidth(sw * 1.05)
            c.line(tx(7), ty(11), tx(29), ty(11))

    elif stitch in (BasicStitch.M1L, BasicStitch.M1LP):
        c.setLineWidth(sw * 0.94)
        p = c.beginPath()
        p.moveTo(tx(25), ty(24))
        p.curveTo(tx(25), ty(16), tx(11), ty(16), tx(11), ty(8))
        p.curveTo(tx(11), ty(5), tx(17), ty(5), tx(19), ty(10))
        p.curveTo(tx(21), ty(15), tx(14), ty(20), tx(10), ty(24))
        c.drawPath(p, stroke=1, fill=0)
        if stitch is BasicStitch.M1LP:
            c.setStrokeColor(COL_PURL_MARK)
            c.setLineWidth(sw * 1.05)
            c.line(tx(7), ty(11), tx(29), ty(11))

    elif stitch is BasicStitch.M1_LOOP:
        c.setLineWidth(sw * 0.94)
        p = c.beginPath()
        p.moveTo(tx(9), ty(23))
        p.curveTo(tx(15), ty(23), tx(25), ty(18), tx(25), ty(11))
        p.curveTo(tx(25), ty(6), tx(15), ty(6), tx(15), ty(12))
        p.curveTo(tx(15), ty(18), tx(22), ty(23), tx(28), ty(23))
        c.drawPath(p, stroke=1, fill=0)

    c.restoreState()


def _draw_multi_increase_symbol(
    c: rl_canvas.Canvas,
    stitch: BasicStitch,
    x: float,
    y: float,
    cell_w: float,
    cell_h: float,
    span_width: int,
    *,
    mask_grid: bool = True,
) -> None:
    """Draw multi-column 1->2 or 1->3 JIS increase symbol across `span_width` columns."""
    total_w = span_width * cell_w
    sw = max(0.32, min(1.55, cell_w * (2.2 / 36.0)))
    y_b = y + cell_h * (4.5 / 30.0)
    y_t = y + cell_h * (25.5 / 30.0)
    y_mid = y + cell_h * 0.5
    is_purl = stitch in (BasicStitch.PINC_R, BasicStitch.PINC_L)

    c.saveState()
    if mask_grid:
        inset = min(0.45, cell_w * 0.03)
        c.setFillColor(COL_CHART_BG)
        c.rect(
            x + inset,
            y + inset,
            max(0.1, total_w - 2 * inset),
            max(0.1, cell_h - 2 * inset),
            stroke=0,
            fill=1,
        )

    c.setLineCap(1)
    c.setLineJoin(1)
    c.setStrokeColor(COL_INK)
    c.setLineWidth(sw)

    if stitch in (BasicStitch.INC_R, BasicStitch.PINC_R):
        x_l = x + cell_w * 0.5
        x_r = x + cell_w * 1.5
        c.line(x_l, y_b, x_l, y_t)
        c.line(x_l, y_b, x_r, y_t)
        if is_purl:
            bar = cell_w * (7.0 / 36.0)
            c.setStrokeColor(COL_PURL_MARK)
            c.line(x_l - bar, y_mid, x_l + bar, y_mid)
            c.line(x_r - bar, y_mid, x_r + bar, y_mid)
    elif stitch in (BasicStitch.INC_L, BasicStitch.PINC_L):
        x_l = x + cell_w * 0.5
        x_r = x + cell_w * 1.5
        c.line(x_r, y_b, x_r, y_t)
        c.line(x_r, y_b, x_l, y_t)
        if is_purl:
            bar = cell_w * (7.0 / 36.0)
            c.setStrokeColor(COL_PURL_MARK)
            c.line(x_l - bar, y_mid, x_l + bar, y_mid)
            c.line(x_r - bar, y_mid, x_r + bar, y_mid)
    else:
        # inc3: 1 -> 3 fan (\ | /)
        x_c = x + total_w * 0.5
        c.line(x_c, y_b, x + cell_w * 0.5, y_t)
        c.line(x_c, y_b, x_c, y_t)
        c.line(x_c, y_b, x + total_w - cell_w * 0.5, y_t)

    c.restoreState()


def _draw_cable_band(
    c: rl_canvas.Canvas,
    bundle: tuple[BasicStitch, ...],
    src_start: int,
    tgt_start: int,
    x: float,
    y: float,
    cell_w: float,
    cell_h: float,
    *,
    is_front: bool,
) -> None:
    """Draw one diagonal ribbon band of a JIS cable symbol."""
    n = len(bundle)
    pad = cell_w * min(4.5 / 36.0, 0.14)
    y_b = y + cell_h * (2.2 / 30.0)
    y_t = y + cell_h * (27.8 / 30.0)
    x_b0 = x + src_start * cell_w + pad
    x_b1 = x + (src_start + n) * cell_w - pad
    x_t0 = x + tgt_start * cell_w + pad
    x_t1 = x + (tgt_start + n) * cell_w - pad

    has_purl = any(st in (BasicStitch.P, BasicStitch.PT) for st in bundle)
    fill_col = HexColor("#EFECE4") if has_purl else COL_CHART_BG
    sw_edge = max(0.32, min(1.45, cell_w * (2.1 / 36.0)))

    poly = c.beginPath()
    poly.moveTo(x_b0, y_b)
    poly.lineTo(x_t0, y_t)
    poly.lineTo(x_t1, y_t)
    poly.lineTo(x_b1, y_b)
    poly.close()

    c.saveState()
    c.setLineCap(1)
    c.setLineJoin(1)
    if is_front:
        # Crisp paper-color knockout stroke so the front ribbon cleanly breaks the back ribbon
        c.setFillColor(fill_col)
        c.setStrokeColor(COL_CHART_BG)
        c.setLineWidth(sw_edge * 2.0)
        c.drawPath(poly, stroke=1, fill=1)
    else:
        c.setFillColor(fill_col)
        c.drawPath(poly, stroke=0, fill=1)

    # Outer ribbon edges
    c.setStrokeColor(COL_INK)
    c.setLineWidth(sw_edge)
    c.line(x_b0, y_b, x_t0, y_t)
    c.line(x_b1, y_b, x_t1, y_t)

    # Internal stitch dividers for multi-stitch bundles
    if n > 1:
        c.setStrokeColor(HexColor("#5B6370"))
        c.setLineWidth(max(0.22, sw_edge * 0.5))
        for i in range(1, n):
            frac = i / n
            ix_b = x_b0 + (x_b1 - x_b0) * frac
            ix_t = x_t0 + (x_t1 - x_t0) * frac
            c.line(ix_b, y_b, ix_t, y_t)

    # Internal stitch marks (p, kt, pt, sl, fl)
    slot_w = (x_t1 - x_t0) / n
    half_bar = min(cell_w * (7.5 / 36.0), max(cell_w * (3.5 / 36.0), slot_w * 0.34))
    for i, st in enumerate(bundle):
        f_mid = (i + 0.5) / n
        mx_b = x_b0 + (x_b1 - x_b0) * f_mid
        mx_t = x_t0 + (x_t1 - x_t0) * f_mid
        t_pos = 0.5 if is_front else 0.14
        px = mx_t + (mx_b - mx_t) * t_pos
        py = y_t + (y_b - y_t) * t_pos

        if st in (BasicStitch.P, BasicStitch.PT):
            c.setStrokeColor(COL_PURL_MARK)
            c.setLineWidth(sw_edge * 1.08)
            c.line(px - half_bar, py, px + half_bar, py)
        if st in (BasicStitch.KT, BasicStitch.PT):
            c.setStrokeColor(COL_INK)
            c.setLineWidth(max(0.25, sw_edge * 0.65))
            r_tw = cell_w * (2.2 / 36.0)
            c.circle(px, py - cell_h * (3.2 / 30.0), r_tw, stroke=1, fill=0)
        if st in (BasicStitch.SL, BasicStitch.FL):
            c.setStrokeColor(COL_INK)
            c.setLineWidth(max(0.25, sw_edge * 0.72))
            dx = cell_w * (3.5 / 36.0)
            dy = cell_h * (2.5 / 30.0)
            p_v = c.beginPath()
            p_v.moveTo(px - dx, py + dy)
            p_v.lineTo(px, py - dy)
            p_v.lineTo(px + dx, py + dy)
            c.drawPath(p_v, stroke=1, fill=0)

    c.restoreState()


def _draw_cable_symbol(
    c: rl_canvas.Canvas,
    cable: CableOperation,
    x: float,
    y: float,
    cell_w: float,
    cell_h: float,
    *,
    mask_grid: bool = True,
) -> None:
    """Draw a 2-bundle or 3-bundle JIS cable crossing across `cable.width` columns."""
    total_w = cable.width * cell_w
    if mask_grid:
        c.saveState()
        inset = min(0.45, cell_w * 0.03)
        c.setFillColor(COL_CHART_BG)
        c.rect(
            x + inset,
            y + inset,
            max(0.1, total_w - 2 * inset),
            max(0.1, cell_h - 2 * inset),
            stroke=0,
            fill=1,
        )
        c.restoreState()

    left = cable.left_bundle
    center = cable.center_bundle or ()
    right = cable.right_bundle

    left_src = len(right) + len(center)
    left_tgt = 0
    center_src = len(right)
    center_tgt = len(left)
    right_src = 0
    right_tgt = len(left) + len(center)

    if cable.direction is CableDirection.LEFT:
        _draw_cable_band(c, right, right_src, right_tgt, x, y, cell_w, cell_h, is_front=False)
        if center:
            _draw_cable_band(c, center, center_src, center_tgt, x, y, cell_w, cell_h, is_front=True)
        _draw_cable_band(c, left, left_src, left_tgt, x, y, cell_w, cell_h, is_front=True)
    else:
        _draw_cable_band(c, left, left_src, left_tgt, x, y, cell_w, cell_h, is_front=False)
        if center:
            _draw_cable_band(c, center, center_src, center_tgt, x, y, cell_w, cell_h, is_front=True)
        _draw_cable_band(c, right, right_src, right_tgt, x, y, cell_w, cell_h, is_front=True)


# ---------------------------------------------------------------------------
# Legend Extraction
# ---------------------------------------------------------------------------


def collect_used_legend_entries(patch: Patch, *, blank_k: bool = False) -> list[LegendEntry]:
    """Extract ordered, unique JIS symbol legend entries actually used in `patch`."""
    used_basic: set[BasicStitch] = set()
    used_multi: set[BasicStitch] = set()
    used_cables: dict[str, CableOperation] = {}

    for row in patch.rows:
        for cell in row.cells:
            if isinstance(cell, BasicStitchCell):
                used_basic.add(cell.stitch)
            elif isinstance(cell, IncreaseStartCell):
                used_multi.add(cell.stitch)
            elif isinstance(cell, CableStartCell):
                used_cables.setdefault(cell.cable.raw, cell.cable)

    entries: list[LegendEntry] = []
    # Basic, decreases, 0->1 increases, no-stitch in clean canonical order
    for st in STITCH_LEGEND_ORDER:
        if st in used_basic:
            lbl = STITCH_NAMES_JP.get(st, st.value)
            if st is BasicStitch.K and blank_k:
                lbl = "表目（空白表示）"
            entries.append(
                LegendEntry(key=st.value, label_jp=lbl, kind="basic", stitch=st, span_width=1)
            )
        elif st in used_multi:
            lbl = STITCH_NAMES_JP.get(st, st.value)
            span = 3 if st is BasicStitch.INC3 else 2
            entries.append(
                LegendEntry(
                    key=st.value, label_jp=lbl, kind="multi_inc", stitch=st, span_width=span
                )
            )

    # Cables sorted by width then raw token
    for raw_key in sorted(used_cables.keys(), key=lambda k: (used_cables[k].width, k)):
        cab = used_cables[raw_key]
        entries.append(
            LegendEntry(
                key=cab.raw,
                label_jp=describe_cable_jp(cab),
                kind="cable",
                cable=cab,
                span_width=cab.width,
            )
        )
    return entries


# ---------------------------------------------------------------------------
# Page 1: Header + Spec Summary + Multi-View 3D Gallery (A4 Portrait)
# ---------------------------------------------------------------------------


def _edge_label_jp(edge: str) -> str:
    return {
        "open": "切りっぱなし",
        "cast_on": "作り目",
        "bind_off": "伏せ目",
        "crown_gather": "帽子絞り",
    }.get(edge, edge)


def _format_label_spec_jp(yarn: YarnConfig) -> str | None:
    ls = yarn.label_spec
    if ls is None:
        return None
    blend_parts = [
        f"{FIBER_NAMES_JP.get(item.fiber, item.fiber)}{int(round(item.percent))}%"
        for item in ls.normalized_fibers()
    ]
    blend_txt = "・".join(blend_parts)
    return f"{ls.ball_weight_g:g}g / {ls.ball_length_m:g}m ({blend_txt})"


def _draw_image_tile(
    c: rl_canvas.Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    caption: str,
    loaded: tuple[ImageReader, int, int] | None,
    font_reg: str,
) -> None:
    """Draw a clean rounded gallery card with aspect-preserving image and bottom caption."""
    cap_h = 18.0
    _draw_rounded_card(
        c, x, y, w, h, radius=6.0, fill=COL_WHITE, stroke=COL_BORDER, stroke_width=0.7
    )

    # Image viewport area inside the card
    pad = 4.0
    img_x = x + pad
    img_y = y + cap_h + 2.0
    img_w = max(10.0, w - 2 * pad)
    img_h = max(10.0, h - cap_h - pad - 2.0)

    # Subtle warm studio mat behind the image (avoids heavy dark letterbox bars)
    _draw_rounded_card(
        c, img_x, img_y, img_w, img_h, radius=4.0, fill=HexColor("#F2EFE9"), stroke=None
    )

    if loaded is not None:
        reader, px_w, px_h = loaded
        scale = min(img_w / max(px_w, 1), img_h / max(px_h, 1))
        draw_w = px_w * scale
        draw_h = px_h * scale
        dx = img_x + (img_w - draw_w) * 0.5
        dy = img_y + (img_h - draw_h) * 0.5
        c.drawImage(reader, dx, dy, width=draw_w, height=draw_h, mask="auto")
        c.saveState()
        c.setStrokeColor(COL_BORDER)
        c.setLineWidth(0.5)
        c.rect(dx, dy, draw_w, draw_h, stroke=1, fill=0)
        c.restoreState()
    else:
        c.saveState()
        c.setFont(font_reg, 8.5)
        c.setFillColor(COL_INK_SUBTLE)
        c.drawCentredString(img_x + img_w * 0.5, img_y + img_h * 0.5 - 3.0, "画像未生成")
        c.restoreState()

    # Caption bar
    c.saveState()
    c.setFont(font_reg, 8.5)
    c.setFillColor(COL_INK)
    c.drawCentredString(x + w * 0.5, y + 5.5, caption)
    c.restoreState()


def _draw_flat_notes_tile(
    c: rl_canvas.Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    patch: Patch,
    yarn: YarnConfig,
    estimated_yarn_length_m: float | None,
    relaxed_width_mm: float | None,
    font_reg: str,
) -> None:
    """Balanced 4th card in flat 2x2 gallery with finished size estimate & chart reading guide."""
    _draw_rounded_card(
        c, x, y, w, h, radius=6.0, fill=COL_CARD_BG, stroke=COL_BORDER, stroke_width=0.7
    )

    ng = yarn.normalized_gauge
    est_w_cm = (
        relaxed_width_mm / 10.0
        if relaxed_width_mm is not None and relaxed_width_mm > 0
        else (patch.num_cols * 10.0 / ng.stitches_per_10cm)
    )
    est_h_cm = patch.num_rows * 10.0 / ng.rows_per_10cm

    pad_x = 12.0
    cur_y = y + h - 20.0
    c.saveState()
    c.setFont(font_reg, 9.5)
    c.setFillColor(COL_ACCENT)
    c.drawString(x + pad_x, cur_y, "仕上がり目安・編み図の読み方")

    cur_y -= 6.0
    c.setStrokeColor(COL_BORDER)
    c.setLineWidth(0.5)
    c.line(x + pad_x, cur_y, x + w - pad_x, cur_y)

    lines: list[tuple[str, str]] = [
        ("仕上がり寸法目安", f"幅 約 {est_w_cm:.1f} cm × 高さ 約 {est_h_cm:.1f} cm"),
        (
            "標準ゲージ換算",
            f"{ng.stitches_per_10cm:.1f}目 × {ng.rows_per_10cm:.1f}段 / 10cm",
        ),
    ]
    if estimated_yarn_length_m is not None and estimated_yarn_length_m > 0:
        yarn_str = f"約 {estimated_yarn_length_m:.2f} m"
        if yarn.label_spec is not None and yarn.label_spec.ball_length_m > 0:
            balls = estimated_yarn_length_m / yarn.label_spec.ball_length_m
            yarn_str += f"（約 {balls:.2f} 玉相当）"
        lines.append(("推定消費糸長", yarn_str))

    cur_y -= 15.0
    for label, val in lines:
        c.setFont(font_reg, 7.6)
        c.setFillColor(COL_INK_MUTED)
        c.drawString(x + pad_x, cur_y, label)
        cur_y -= 11.5
        c.setFont(font_reg, 8.8)
        c.setFillColor(COL_INK)
        c.drawString(x + pad_x, cur_y, _fit_text(c, val, font_reg, 8.8, w - 2 * pad_x))
        cur_y -= 15.0

    # Chart reading notes at bottom of card
    cur_y = max(cur_y - 2.0, y + 48.0)
    c.setFont(font_reg, 7.5)
    c.setFillColor(COL_INK_MUTED)
    notes = (
        "・編み図（2ページ目）は常に表面(RS)から見た記号です。",
        "・最下行が1段目、目数は右端が1目目（右→左）です。",
        "・消費糸長は編み地本体分です（作り目余り糸・糸始末分除く）。",
    )
    for note in notes:
        if cur_y < y + 10.0:
            break
        c.drawString(x + pad_x, cur_y, _fit_text(c, note, font_reg, 7.5, w - 2 * pad_x))
        cur_y -= 11.0
    c.restoreState()


def _draw_page1(
    c: rl_canvas.Canvas,
    *,
    patch: Patch,
    yarn: YarnConfig,
    images: RecipeImages,
    estimated_yarn_length_m: float | None,
    relaxed_width_mm: float | None,
    config: RecipePdfConfig,
    font_reg: str,
    font_mono: str,
) -> None:
    page_w, page_h = A4
    margin = 34.0
    content_w = page_w - 2 * margin

    # Clean white background
    c.setFillColor(COL_WHITE)
    c.rect(0, 0, page_w, page_h, stroke=0, fill=1)

    # ------------------------------------------------------------------ #
    # 1. Header Strip                                                    #
    # ------------------------------------------------------------------ #
    top_y = page_h - margin
    title_text = (patch.name or "KEITO 編み物レシピ").strip()
    date_str = config.date_label or dt.date.today().strftime("%Y-%m-%d")

    is_circular = patch.knitting_mode == "circular"
    mode_badge_text = "輪編み / Circular" if is_circular else "平編み / Flat"
    badge_w = pdfmetrics.stringWidth(mode_badge_text, font_reg, 8.5) + 18.0
    badge_h = 18.0
    badge_x = page_w - margin - badge_w
    badge_y = top_y - 18.0
    _draw_rounded_card(
        c,
        badge_x,
        badge_y,
        badge_w,
        badge_h,
        radius=9.0,
        fill=COL_ACCENT_SOFT,
        stroke=COL_ACCENT,
        stroke_width=0.7,
    )
    c.setFont(font_reg, 8.5)
    c.setFillColor(COL_ACCENT)
    c.drawCentredString(badge_x + badge_w * 0.5, badge_y + 5.5, mode_badge_text)

    # Title + Subtitle
    title_max_w = content_w - badge_w - 14.0
    c.setFont(font_reg, 17.5)
    c.setFillColor(COL_INK)
    c.drawString(margin, top_y - 14.0, _fit_text(c, title_text, font_reg, 17.5, title_max_w))

    c.setFont(font_reg, 8.2)
    c.setFillColor(COL_INK_MUTED)
    c.drawString(margin, top_y - 28.0, f"KEITO Knitting Recipe  |  Generated {date_str}")

    rule_y = top_y - 36.0
    c.setStrokeColor(COL_ACCENT)
    c.setLineWidth(1.2)
    c.line(margin, rule_y, page_w - margin, rule_y)

    # ------------------------------------------------------------------ #
    # 2. Spec Summary Card (2 columns)                                   #
    # ------------------------------------------------------------------ #
    spec_h = 152.0
    spec_y = rule_y - 12.0 - spec_h
    _draw_rounded_card(
        c, margin, spec_y, content_w, spec_h, radius=7.0, fill=COL_CARD_BG, stroke=COL_BORDER
    )

    col_gap = 18.0
    col_w = (content_w - 24.0 - col_gap) * 0.5
    left_x = margin + 12.0
    right_x = left_x + col_w + col_gap

    # Vertical divider between left & right columns
    c.setStrokeColor(COL_BORDER)
    c.setLineWidth(0.6)
    c.line(
        left_x + col_w + col_gap * 0.5,
        spec_y + 10.0,
        left_x + col_w + col_gap * 0.5,
        spec_y + spec_h - 10.0,
    )

    # Left Column: Pattern Specs
    c.setFont(font_reg, 9.5)
    c.setFillColor(COL_ACCENT)
    c.drawString(left_x, spec_y + spec_h - 19.0, "編み図仕様（パターン）")

    live_counts = patch.row_live_counts
    dim_str = f"{patch.num_cols}目 × {patch.num_rows}段"
    if patch.has_shaping and (min(live_counts) != max(live_counts)):
        dim_str += f"（生きた目数: {live_counts[0]}目 → {live_counts[-1]}目）"

    mode_str = "輪編み（円筒・全段表から）" if is_circular else "平編み（往復編み）"
    edge_str = (
        f"下端: {_edge_label_jp(patch.bottom_edge)} ／ 上端: {_edge_label_jp(patch.top_edge)}"
    )

    if estimated_yarn_length_m is not None and estimated_yarn_length_m > 0:
        yarn_len_str = f"約 {estimated_yarn_length_m:.2f} m"
    else:
        yarn_len_str = "—（物理計算後に算出）"

    left_rows: list[tuple[str, str, bool]] = [
        ("サイズ", dim_str, False),
        ("編み方", mode_str, False),
        ("端処理", edge_str, False),
        ("推定消費糸長", yarn_len_str, True),
    ]
    ly = spec_y + spec_h - 38.0
    label_col_w = 64.0
    for lbl, val, emphasize in left_rows:
        c.setFont(font_reg, 8.0)
        c.setFillColor(COL_INK_MUTED)
        c.drawString(left_x, ly, lbl)
        val_font_sz = 9.5 if emphasize else 8.4
        c.setFont(font_reg, val_font_sz)
        c.setFillColor(COL_ACCENT if emphasize else COL_INK)
        c.drawString(
            left_x + label_col_w,
            ly,
            _fit_text(c, val, font_reg, val_font_sz, col_w - label_col_w),
        )
        ly -= 22.0

    # Footnote under estimated yarn length
    c.setFont(font_reg, 7.0)
    c.setFillColor(COL_INK_SUBTLE)
    c.drawString(
        left_x,
        spec_y + 11.0,
        _fit_text(
            c,
            "※消費糸長は編み地本体分（作り目の余り糸・糸始末分は含みません）",
            font_reg,
            7.0,
            col_w,
        ),
    )

    # Right Column: Yarn Specs + Pure-Vector Color Bar
    c.setFont(font_reg, 9.5)
    c.setFillColor(COL_ACCENT)
    c.drawString(right_x, spec_y + spec_h - 19.0, "使用毛糸（糸設定）")

    ng = yarn.normalized_gauge
    ry = spec_y + spec_h - 37.0
    c.setFont(font_reg, 8.0)
    c.setFillColor(COL_INK_MUTED)
    c.drawString(right_x, ry, "毛糸名")
    c.setFont(font_reg, 8.8)
    c.setFillColor(COL_INK)
    c.drawString(
        right_x + 48.0,
        ry,
        _fit_text(c, yarn.name, font_reg, 8.8, col_w - 48.0),
    )

    # Vector Color Bar row
    ry -= 22.0
    c.setFont(font_reg, 8.0)
    c.setFillColor(COL_INK_MUTED)
    c.drawString(right_x, ry + 2.0, "カラー")
    bar_x = right_x + 48.0
    bar_w = 88.0
    bar_h = 12.0
    color_summary = _draw_vector_yarn_color_bar(c, yarn, bar_x, ry - 1.0, bar_w, bar_h)
    c.setFont(font_reg, 7.6)
    c.setFillColor(COL_INK)
    c.drawString(
        bar_x + bar_w + 6.0,
        ry + 2.0,
        _fit_text(c, color_summary, font_reg, 7.6, col_w - 48.0 - bar_w - 6.0),
    )

    # Gauge & diameter
    ry -= 21.0
    c.setFont(font_reg, 8.0)
    c.setFillColor(COL_INK_MUTED)
    c.drawString(right_x, ry, "太さ・ゲージ")
    c.setFont(font_reg, 8.1)
    c.setFillColor(COL_INK)
    gauge_txt = (
        f"約{yarn.thickness.diameter_mm:.2f}mm / "
        f"{ng.stitches_per_10cm:.1f}目×{ng.rows_per_10cm:.1f}段 (10cm)"
    )
    c.drawString(right_x + 56.0, ry, _fit_text(c, gauge_txt, font_reg, 8.1, col_w - 56.0))

    # Twist & Mechanics
    ry -= 20.0
    c.setFont(font_reg, 8.0)
    c.setFillColor(COL_INK_MUTED)
    c.drawString(right_x, ry, "撚り・物性")
    c.setFont(font_reg, 8.0)
    c.setFillColor(COL_INK)
    tw = yarn.surface.twist
    mech_txt = (
        f"{tw.plies}本撚り({tw.direction}撚り) / "
        f"潰れやすさ {yarn.thickness.effective_compressibility:.2f} / "
        f"弾性 {yarn.thickness.effective_elasticity:.2f}"
    )
    c.drawString(right_x + 56.0, ry, _fit_text(c, mech_txt, font_reg, 8.0, col_w - 56.0))

    # Optional Label Spec
    label_txt = _format_label_spec_jp(yarn)
    if label_txt:
        ry -= 20.0
        c.setFont(font_reg, 8.0)
        c.setFillColor(COL_INK_MUTED)
        c.drawString(right_x, ry, "市販ラベル")
        c.setFont(font_reg, 7.9)
        c.setFillColor(COL_INK)
        c.drawString(right_x + 56.0, ry, _fit_text(c, label_txt, font_reg, 7.9, col_w - 56.0))

    # ------------------------------------------------------------------ #
    # 3. Multi-View 3D Gallery                                           #
    # ------------------------------------------------------------------ #
    gal_title_y = spec_y - 22.0
    c.setFont(font_reg, 10.5)
    c.setFillColor(COL_INK)
    c.drawString(margin, gal_title_y, "3D完成予想プレビュー（多視点レンダリング）")

    c.setFont(font_reg, 7.8)
    c.setFillColor(COL_INK_MUTED)
    view_note = (
        "正面・斜め・背面（180°）・真上（頭頂）の4視点"
        if is_circular
        else "表（正面）・斜め（立体凹凸）・裏（裏面）の3視点"
    )
    c.drawRightString(page_w - margin, gal_title_y + 1.0, view_note)

    footer_y = 22.0
    gal_top = gal_title_y - 8.0
    gal_bottom = footer_y + 16.0
    gal_h = max(200.0, gal_top - gal_bottom)

    tile_gap = 10.0
    tile_w = (content_w - tile_gap) * 0.5
    tile_h = (gal_h - tile_gap) * 0.5

    front_img = _load_pil_image_reader(images.front)
    angled_img = _load_pil_image_reader(images.angled)
    back_img = _load_pil_image_reader(images.back)
    top_img = _load_pil_image_reader(images.top)

    row1_y = gal_bottom + tile_h + tile_gap
    row2_y = gal_bottom
    col1_x = margin
    col2_x = margin + tile_w + tile_gap

    if is_circular:
        _draw_image_tile(c, col1_x, row1_y, tile_w, tile_h, "正面（手前側）", front_img, font_reg)
        _draw_image_tile(
            c, col2_x, row1_y, tile_w, tile_h, "斜め俯瞰（立体形状）", angled_img, font_reg
        )
        _draw_image_tile(
            c, col1_x, row2_y, tile_w, tile_h, "背面（180°反対側・段切替）", back_img, font_reg
        )
        _draw_image_tile(c, col2_x, row2_y, tile_w, tile_h, "真上（頭頂・上口）", top_img, font_reg)
    else:
        _draw_image_tile(
            c, col1_x, row1_y, tile_w, tile_h, "表（正面・編み図比較）", front_img, font_reg
        )
        _draw_image_tile(
            c, col2_x, row1_y, tile_w, tile_h, "斜め（立体凹凸）", angled_img, font_reg
        )
        _draw_image_tile(c, col1_x, row2_y, tile_w, tile_h, "裏（裏面）", back_img, font_reg)
        _draw_flat_notes_tile(
            c,
            col2_x,
            row2_y,
            tile_w,
            tile_h,
            patch,
            yarn,
            estimated_yarn_length_m,
            relaxed_width_mm,
            font_reg,
        )

    # ------------------------------------------------------------------ #
    # 4. Page 1 Footer                                                   #
    # ------------------------------------------------------------------ #
    c.setFont(font_mono, 7.5)
    c.setFillColor(COL_INK_SUBTLE)
    c.drawString(margin, footer_y - 4.0, "KEITO — Knit Editable Image & Texture Orchestrator")
    c.drawRightString(page_w - margin, footer_y - 4.0, "Page 1 / 2")


# ---------------------------------------------------------------------------
# Page 2: Auto-Oriented 1-Page Fit-All Pure-Vector JIS Chart + Auto Legend
# ---------------------------------------------------------------------------


def _legend_layout_metrics(
    entries: list[LegendEntry], avail_w: float
) -> tuple[int, int, float, float]:
    """Compute `(cols, rows, row_h, total_h)` for the Page 2 auto-extracted symbol legend."""
    if not entries:
        return 1, 0, 0.0, 0.0
    min_item_w = 132.0
    cols = max(2, min(5, int(avail_w // min_item_w)))
    n_rows = (len(entries) + cols - 1) // cols
    row_h = 19.0
    total_h = 20.0 + n_rows * row_h + 8.0  # title + rows + bottom pad
    return cols, n_rows, row_h, total_h


def _choose_page2_size(
    patch: Patch,
    legend_entries: list[LegendEntry],
    orientation: Literal["auto", "portrait", "landscape"],
) -> tuple[float, float]:
    """Select A4 Portrait or A4 Landscape to maximize chart cell size on a single page."""
    if orientation == "portrait":
        return A4
    if orientation == "landscape":
        return landscape(A4)

    margin = 28.0
    header_h = 28.0
    footer_h = 16.0
    ruler_x = 46.0  # left + right rulers (extra space for shaped live counts)
    ruler_y = 28.0  # top + bottom rulers

    def best_cell_w(page_size: tuple[float, float]) -> float:
        pw, ph = page_size
        cw_avail = pw - 2 * margin - ruler_x
        _, _, _, leg_h = _legend_layout_metrics(legend_entries, pw - 2 * margin)
        ch_avail = ph - 2 * margin - header_h - footer_h - leg_h - 10.0 - ruler_y
        if cw_avail <= 0 or ch_avail <= 0:
            return 0.0
        max_w_by_cols = cw_avail / patch.num_cols
        max_w_by_rows = (ch_avail / patch.num_rows) / CELL_ASPECT_H_OVER_W
        return min(max_w_by_cols, max_w_by_rows)

    port_w = best_cell_w(A4)
    land_w = best_cell_w(landscape(A4))
    return landscape(A4) if land_w > port_w * 1.02 else A4


def _should_label_tick(num_1based: int, total: int, step_px: float) -> bool:
    """Adaptive ruler numbering so 10x10 shows every index and 64x64 / 120x100 never overlap."""
    if step_px >= 10.5:
        return True
    if step_px >= 6.0:
        return num_1based == 1 or num_1based == total or num_1based % 5 == 0
    return num_1based == 1 or num_1based == total or num_1based % 10 == 0


def _draw_page2(
    c: rl_canvas.Canvas,
    *,
    patch: Patch,
    legend_entries: list[LegendEntry],
    config: RecipePdfConfig,
    font_reg: str,
    font_mono: str,
) -> None:
    page_w, page_h = _choose_page2_size(patch, legend_entries, config.page2_orientation)
    c.setPageSize((page_w, page_h))

    c.setFillColor(COL_WHITE)
    c.rect(0, 0, page_w, page_h, stroke=0, fill=1)

    margin = 28.0
    content_w = page_w - 2 * margin
    top_y = page_h - margin

    # ------------------------------------------------------------------ #
    # 1. Chart Page Header                                               #
    # ------------------------------------------------------------------ #
    title_text = (patch.name or "KEITO 編み図").strip()
    c.setFont(font_reg, 12.0)
    c.setFillColor(COL_INK)
    header_left = f"{title_text} — JIS編み図（{patch.num_cols}目 × {patch.num_rows}段）"
    c.drawString(margin, top_y - 11.0, _fit_text(c, header_left, font_reg, 12.0, content_w * 0.62))

    c.setFont(font_reg, 7.8)
    c.setFillColor(COL_INK_MUTED)
    c.drawRightString(
        page_w - margin,
        top_y - 10.5,
        "最下行＝1段目 ／ 右端＝1目目（右→左） ／ 常に表面(RS)から見た記号",
    )
    c.setStrokeColor(COL_BORDER)
    c.setLineWidth(0.7)
    c.line(margin, top_y - 18.0, page_w - margin, top_y - 18.0)

    # ------------------------------------------------------------------ #
    # 2. Reserve Legend Area at Bottom                                   #
    # ------------------------------------------------------------------ #
    footer_y = 16.0
    leg_cols, leg_rows, leg_row_h, leg_h = _legend_layout_metrics(legend_entries, content_w)
    # Cap legend height to at most 26% of page height so the chart stays dominant
    max_leg_h = page_h * 0.26
    if leg_h > max_leg_h and leg_rows > 0:
        leg_row_h = max(13.0, (max_leg_h - 24.0) / leg_rows)
        leg_h = 20.0 + leg_rows * leg_row_h + 6.0

    leg_y = footer_y + 10.0
    chart_area_bottom = leg_y + leg_h + (10.0 if leg_h > 0 else 0.0)
    chart_area_top = top_y - 24.0

    # ------------------------------------------------------------------ #
    # 3. Compute 1-Page Fit-All Cell Geometry                            #
    # ------------------------------------------------------------------ #
    has_varying_counts = patch.has_shaping and (
        min(patch.row_live_counts) != max(patch.row_live_counts)
    )
    ruler_left = 22.0
    ruler_right = 44.0 if has_varying_counts else 22.0
    ruler_top = 15.0
    ruler_bottom = 15.0

    avail_grid_w = max(40.0, content_w - ruler_left - ruler_right)
    avail_grid_h = max(40.0, (chart_area_top - chart_area_bottom) - ruler_top - ruler_bottom)

    cell_w = min(
        28.0,  # Comfortable cap for small swatches
        avail_grid_w / patch.num_cols,
        (avail_grid_h / patch.num_rows) / CELL_ASPECT_H_OVER_W,
    )
    cell_h = cell_w * CELL_ASPECT_H_OVER_W

    grid_w = patch.num_cols * cell_w
    grid_h = patch.num_rows * cell_h

    # Center horizontally (accounting for left/right ruler asymmetry) and vertically
    total_block_w = ruler_left + grid_w + ruler_right
    grid_x = margin + (content_w - total_block_w) * 0.5 + ruler_left
    total_block_h = ruler_bottom + grid_h + ruler_top
    grid_y = (
        chart_area_bottom
        + ((chart_area_top - chart_area_bottom) - total_block_h) * 0.5
        + ruler_bottom
    )

    # ------------------------------------------------------------------ #
    # 4. Draw Pure-Vector Chart Background, Grid Lines & Symbols         #
    # ------------------------------------------------------------------ #
    c.saveState()
    c.setFillColor(COL_CHART_BG)
    c.rect(grid_x, grid_y, grid_w, grid_h, stroke=0, fill=1)

    # Minor grid lines
    minor_lw = max(0.2, min(0.55, cell_w * 0.025))
    major_lw = max(0.55, min(1.25, cell_w * 0.055))
    frame_lw = max(0.75, min(1.5, cell_w * 0.068))

    c.setStrokeColor(COL_GRID_MINOR)
    c.setLineWidth(minor_lw)
    for col_idx in range(1, patch.num_cols):
        jp_boundary = patch.num_cols - col_idx  # stitches from right edge
        if jp_boundary % 5 == 0:
            continue
        lx = grid_x + col_idx * cell_w
        c.line(lx, grid_y, lx, grid_y + grid_h)
    for row_idx in range(1, patch.num_rows):
        if row_idx % 5 == 0:
            continue
        ly = grid_y + row_idx * cell_h
        c.line(grid_x, ly, grid_x + grid_w, ly)

    # Major 5-stitch / 5-row bold guide lines (counted from right edge & bottom edge)
    c.setStrokeColor(COL_GRID_MAJOR)
    c.setLineWidth(major_lw)
    for col_idx in range(1, patch.num_cols):
        jp_boundary = patch.num_cols - col_idx
        if jp_boundary % 5 == 0:
            lx = grid_x + col_idx * cell_w
            c.line(lx, grid_y, lx, grid_y + grid_h)
    for row_idx in range(1, patch.num_rows):
        if row_idx % 5 == 0:
            ly = grid_y + row_idx * cell_h
            c.line(grid_x, ly, grid_x + grid_w, ly)
    c.restoreState()

    # Draw every cell symbol (bottom row = row index 0 -> grid_y)
    for r_idx, row in enumerate(patch.rows):
        cy = grid_y + r_idx * cell_h
        for c_idx, cell in enumerate(row.cells):
            cx = grid_x + c_idx * cell_w
            if isinstance(cell, BasicStitchCell):
                _draw_single_jis_symbol(
                    c, cell.stitch, cx, cy, cell_w, cell_h, blank_k=config.blank_k
                )
            elif isinstance(cell, IncreaseStartCell):
                _draw_multi_increase_symbol(
                    c, cell.stitch, cx, cy, cell_w, cell_h, cell.span_width, mask_grid=True
                )
            elif isinstance(cell, CableStartCell):
                _draw_cable_symbol(c, cell.cable, cx, cy, cell_w, cell_h, mask_grid=True)
            # Continuation cells are already covered by their start cell's merged span.

    # Outer crisp frame drawn last so edge masks never clip the border
    c.saveState()
    c.setStrokeColor(COL_INK)
    c.setLineWidth(frame_lw)
    c.rect(grid_x, grid_y, grid_w, grid_h, stroke=1, fill=0)
    c.restoreState()

    # ------------------------------------------------------------------ #
    # 5. Rulers (Right-to-Left Cols, Bottom-to-Top Rows, Live Counts)    #
    # ------------------------------------------------------------------ #
    ruler_font_sz = max(5.2, min(8.0, cell_h * 0.52))
    c.saveState()
    c.setFont(font_mono, ruler_font_sz)
    for c_idx in range(patch.num_cols):
        jp_col = patch.num_cols - c_idx  # rightmost = 1
        if not _should_label_tick(jp_col, patch.num_cols, cell_w):
            continue
        is_major = jp_col == 1 or jp_col % 5 == 0
        c.setFillColor(COL_INK if is_major else COL_INK_MUTED)
        cx_mid = grid_x + (c_idx + 0.5) * cell_w
        c.drawCentredString(cx_mid, grid_y - ruler_font_sz - 3.0, str(jp_col))
        c.drawCentredString(cx_mid, grid_y + grid_h + 3.5, str(jp_col))

    prev_live: int | None = None
    for r_idx, row in enumerate(patch.rows):
        row_num = r_idx + 1
        live = row.produced_count
        show_row_num = _should_label_tick(row_num, patch.num_rows, cell_h)
        changed = has_varying_counts and (prev_live is None or live != prev_live)
        cy_mid = grid_y + (r_idx + 0.5) * cell_h - ruler_font_sz * 0.35

        if show_row_num:
            is_major = row_num == 1 or row_num % 5 == 0
            c.setFillColor(COL_INK if is_major else COL_INK_MUTED)
            c.drawRightString(grid_x - 4.0, cy_mid, str(row_num))
            c.drawString(grid_x + grid_w + 4.0, cy_mid, str(row_num))

        if changed:
            c.setFillColor(COL_ACCENT)
            c.setFont(font_reg, max(5.0, min(6.8, ruler_font_sz * 0.88)))
            c.drawString(grid_x + grid_w + 19.0, cy_mid, f"({live}目)")
            c.setFont(font_mono, ruler_font_sz)
        prev_live = live
    c.restoreState()

    # ------------------------------------------------------------------ #
    # 6. Auto-Extracted Vector Symbol Legend                             #
    # ------------------------------------------------------------------ #
    if legend_entries and leg_h > 0:
        _draw_rounded_card(
            c, margin, leg_y, content_w, leg_h, radius=6.0, fill=COL_CARD_BG, stroke=COL_BORDER
        )
        c.saveState()
        c.setFont(font_reg, 8.2)
        c.setFillColor(COL_ACCENT)
        c.drawString(margin + 10.0, leg_y + leg_h - 13.0, "使用記号の凡例（自動抽出）")

        item_w = (content_w - 20.0) / leg_cols
        icon_h = min(14.0, leg_row_h - 4.0)
        icon_unit_w = icon_h / CELL_ASPECT_H_OVER_W

        for idx, entry in enumerate(legend_entries):
            row_i = idx // leg_cols
            col_i = idx % leg_cols
            ix = margin + 10.0 + col_i * item_w
            iy = leg_y + leg_h - 18.0 - (row_i + 1) * leg_row_h + (leg_row_h - icon_h) * 0.5

            # Icon box (wider for cables / multi-column increases)
            box_w = min(
                38.0,
                icon_unit_w * min(entry.span_width, 3) * (0.78 if entry.span_width > 1 else 1.0),
            )
            c.setFillColor(COL_CHART_BG)
            c.setStrokeColor(COL_GRID_MINOR)
            c.setLineWidth(0.5)
            c.rect(ix, iy, box_w, icon_h, stroke=1, fill=1)

            if entry.kind == "basic" and entry.stitch is not None:
                _draw_single_jis_symbol(
                    c, entry.stitch, ix, iy, box_w, icon_h, blank_k=config.blank_k
                )
            elif entry.kind == "multi_inc" and entry.stitch is not None:
                _draw_multi_increase_symbol(
                    c,
                    entry.stitch,
                    ix,
                    iy,
                    box_w / entry.span_width,
                    icon_h,
                    entry.span_width,
                    mask_grid=False,
                )
            elif entry.kind == "cable" and entry.cable is not None:
                _draw_cable_symbol(
                    c,
                    entry.cable,
                    ix,
                    iy,
                    box_w / entry.cable.width,
                    icon_h,
                    mask_grid=False,
                )

            # Label text next to icon
            label_x = ix + box_w + 5.0
            label_max_w = item_w - box_w - 10.0
            label_fs = max(6.8, min(8.0, leg_row_h * 0.44))
            c.setFont(font_reg, label_fs)
            c.setFillColor(COL_INK)
            c.drawString(
                label_x,
                iy + icon_h * 0.5 - label_fs * 0.34,
                _fit_text(c, entry.label_jp, font_reg, label_fs, label_max_w),
            )
        c.restoreState()

    # ------------------------------------------------------------------ #
    # 7. Page 2 Footer                                                   #
    # ------------------------------------------------------------------ #
    c.setFont(font_mono, 7.5)
    c.setFillColor(COL_INK_SUBTLE)
    c.drawString(margin, footer_y - 4.0, "KEITO — Pure-Vector JIS L 0201 Knitting Chart")
    c.drawRightString(page_w - margin, footer_y - 4.0, "Page 2 / 2")


# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------


def generate_recipe_pdf(
    patch: Patch,
    yarn: YarnConfig,
    *,
    images: RecipeImages | None = None,
    swatch_result: SwatchPreviewResult | None = None,
    estimated_yarn_length_m: float | None = None,
    relaxed_width_mm: float | None = None,
    config: RecipePdfConfig | None = None,
) -> bytes:
    """Generate a 2-page tablet-friendly Knitting Recipe PDF and return raw PDF bytes."""
    font_reg, font_mono = ensure_pdf_fonts()
    cfg = config or RecipePdfConfig()

    resolved_images = images
    if resolved_images is None and swatch_result is not None:
        resolved_images = RecipeImages.from_swatch_result(swatch_result)
    if resolved_images is None:
        resolved_images = RecipeImages()

    est_len = estimated_yarn_length_m
    if est_len is None and swatch_result is not None:
        est_len = swatch_result.estimated_yarn_length_m

    rel_w = relaxed_width_mm
    if rel_w is None and swatch_result is not None:
        rel_w = swatch_result.metrics.core_width_relaxed_mm

    buf = io.BytesIO()
    c = rl_canvas.Canvas(buf, pagesize=A4)
    c.setTitle(f"{patch.name or 'KEITO'} - Knitting Recipe")
    c.setAuthor("KEITO")
    c.setSubject("Knitting Recipe & Pure-Vector JIS Knitting Chart")

    # Page 1: Summary + Multi-View 3D Gallery (A4 Portrait)
    _draw_page1(
        c,
        patch=patch,
        yarn=yarn,
        images=resolved_images,
        estimated_yarn_length_m=est_len,
        relaxed_width_mm=rel_w,
        config=cfg,
        font_reg=font_reg,
        font_mono=font_mono,
    )
    c.showPage()

    # Page 2: Auto-Oriented 1-Page Pure-Vector JIS Chart + Auto Legend
    legend_entries = collect_used_legend_entries(patch, blank_k=cfg.blank_k)
    _draw_page2(
        c,
        patch=patch,
        legend_entries=legend_entries,
        config=cfg,
        font_reg=font_reg,
        font_mono=font_mono,
    )
    c.showPage()
    c.save()
    return buf.getvalue()


def write_recipe_pdf(
    output_path: str | Path,
    patch: Patch,
    yarn: YarnConfig,
    *,
    images: RecipeImages | None = None,
    swatch_result: SwatchPreviewResult | None = None,
    estimated_yarn_length_m: float | None = None,
    relaxed_width_mm: float | None = None,
    config: RecipePdfConfig | None = None,
) -> Path:
    """Generate and write a 2-page Knitting Recipe PDF to `output_path`."""
    pdf_bytes = generate_recipe_pdf(
        patch,
        yarn,
        images=images,
        swatch_result=swatch_result,
        estimated_yarn_length_m=estimated_yarn_length_m,
        relaxed_width_mm=relaxed_width_mm,
        config=config,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pdf_bytes)
    return out
