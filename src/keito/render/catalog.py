"""HTML comparison catalog generator for multi-yarn KEITO batch renders."""

from __future__ import annotations

import html
import os
from dataclasses import dataclass
from pathlib import Path

from keito.models.patch import Patch
from keito.models.yarn import (
    GradientColorConfig,
    MelangeColorConfig,
    SolidColorConfig,
    TweedColorConfig,
    YarnConfig,
)
from keito.solver.cache import RelaxedPatchCache


@dataclass(frozen=True)
class CatalogEntry:
    yarn: YarnConfig
    cache: RelaxedPatchCache
    reused_physics_cache: bool
    relax_seconds: float
    front_webp: Path | None
    angled_webp: Path | None
    glb: Path | None
    render_seconds: float
    cycles_backend: str | None
    back_webp: Path | None = None
    top_webp: Path | None = None


def _color_swatches_html(yarn: YarnConfig) -> str:
    cfg = yarn.color
    if isinstance(cfg, SolidColorConfig):
        colors = [cfg.base_color]
    elif isinstance(cfg, MelangeColorConfig):
        colors = list(cfg.colors)
    elif isinstance(cfg, GradientColorConfig):
        eff = cfg.effective_stops
        total = max(cfg.effective_cycle_length_m, 1e-6)
        css_stops: list[str] = []
        acc = 0.0
        for s in eff:
            mid_pct = ((acc + 0.5 * s.length_m) / total) * 100.0
            css_stops.append(f"{html.escape(s.color)} {mid_pct:.1f}%")
            acc += s.length_m
        grad_css = f"linear-gradient(90deg, {', '.join(css_stops)})"
        title = html.escape(
            f"Gradient ({cfg.repeat_mode}, {cfg.effective_cycle_length_m:.1f}m): "
            + " → ".join(s.color for s in cfg.stops)
        )
        dots = "".join(
            f'<span class="swatch-dot" style="background:{html.escape(s.color)}" '
            f'title="{html.escape(s.color)} ({s.length_m:.1f}m)"></span>'
            for s in cfg.stops[:5]
        )
        return (
            f'<span class="swatch-group">'
            f'<span class="swatch-grad" style="background:{grad_css}" title="{title}"></span>'
            f"{dots}</span>"
        )
    else:
        assert isinstance(cfg, TweedColorConfig)
        colors = [cfg.base_color, *cfg.nep_colors]

    pills = "".join(
        f'<span class="swatch-dot" style="background:{html.escape(c)}" '
        f'title="{html.escape(c)}"></span>'
        for c in colors
    )
    return f'<span class="swatch-group">{pills}</span>'


def _format_bytes(path: Path | None) -> str:
    if path is None or not path.exists():
        return "—"
    size = path.stat().st_size
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.2f} MB"
    return f"{size / 1024:.1f} KB"


def _rel_href(target: Path, base_dir: Path) -> str:
    return html.escape(os.path.relpath(target, base_dir))


def write_comparison_catalog(
    *,
    patch: Patch,
    entries: list[CatalogEntry],
    output_path: str | Path,
) -> Path:
    """Generate a standalone responsive HTML comparison catalog for multi-yarn batch results."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    base_dir = out.parent
    patch_title = html.escape(patch.name or "patch")

    cards_html: list[str] = []
    for entry in entries:
        yarn = entry.yarn
        ng = yarn.normalized_gauge
        m = entry.cache.metrics
        slub = yarn.thickness.slub

        cache_badge = (
            '<span class="badge badge-hit">⚡ Physics Cache Reused (0.0s)</span>'
            if entry.reused_physics_cache
            else f'<span class="badge badge-sim">🧮 Simulated ({entry.relax_seconds:.2f}s)</span>'
        )
        slub_badge = (
            f'<span class="badge badge-slub">Slub ±{int(round(slub.amplitude * 100))}%'
            f"{' [phys]' if slub.affect_physics else ' [visual]'}</span>"
            if slub.is_enabled
            else ""
        )

        is_circular = entry.cache.knitting_mode == "circular"
        img_blocks: list[str] = []
        if entry.front_webp and entry.front_webp.exists():
            href = _rel_href(entry.front_webp, base_dir)
            front_lbl = "Front" if is_circular else "Front Ortho (RS)"
            img_blocks.append(
                f'<figure><img src="{href}" alt="{front_lbl} render" loading="lazy"/>'
                f"<figcaption>{front_lbl} ({_format_bytes(entry.front_webp)})</figcaption></figure>"
            )
        if entry.angled_webp and entry.angled_webp.exists():
            href = _rel_href(entry.angled_webp, base_dir)
            img_blocks.append(
                f'<figure><img src="{href}" alt="Angled perspective render" loading="lazy"/>'
                f"<figcaption>Angled 3/4 ({_format_bytes(entry.angled_webp)})</figcaption></figure>"
            )
        if entry.back_webp and entry.back_webp.exists():
            href = _rel_href(entry.back_webp, base_dir)
            back_lbl = "Back (180°)" if is_circular else "Back Ortho (WS)"
            img_blocks.append(
                f'<figure><img src="{href}" alt="{back_lbl} render" loading="lazy"/>'
                f"<figcaption>{back_lbl} ({_format_bytes(entry.back_webp)})</figcaption></figure>"
            )
        if entry.top_webp and entry.top_webp.exists():
            href = _rel_href(entry.top_webp, base_dir)
            img_blocks.append(
                f'<figure><img src="{href}" alt="Top crown render" loading="lazy"/>'
                f"<figcaption>Top / Crown ({_format_bytes(entry.top_webp)})</figcaption></figure>"
            )

        glb_link = (
            f'<a class="glb-link" href="{_rel_href(entry.glb, base_dir)}" download>'
            f"⬇ Download 3D .glb ({_format_bytes(entry.glb)})</a>"
            if entry.glb and entry.glb.exists()
            else '<span class="muted">No .glb</span>'
        )

        cards_html.append(
            f"""
            <article class="card">
              <header class="card-header">
                <div>
                  <h2>{html.escape(yarn.name)}</h2>
                  <p class="desc">{html.escape(yarn.description or yarn.id or "")}</p>
                </div>
                {_color_swatches_html(yarn)}
              </header>
              <div class="badges">
                <span class="badge">{html.escape(yarn.color.pattern)}</span>
                <span class="badge">Ø {yarn.thickness.diameter_mm:.2f} mm</span>
                <span class="badge">
                  {yarn.surface.twist.plies}-ply {yarn.surface.twist.direction}
                </span>
                {slub_badge}
                {cache_badge}
              </div>
              <div class="images">
                {"".join(img_blocks)}
              </div>
              <dl class="metrics">
                <div>
                  <dt>Standard Gauge</dt>
                  <dd>{ng.stitches_per_10cm:.1f} sts × {ng.rows_per_10cm:.1f} rows / 10cm</dd>
                </div>
                <div>
                  <dt>Loop Ratio / Aspect</dt>
                  <dd>λ={ng.loop_length_ratio:.2f} / α={ng.aspect_ratio:.2f}</dd>
                </div>
                <div>
                  <dt>Core Width (Draw-in)</dt>
                  <dd>{m.core_width_relaxed_mm:.1f} mm ({m.core_draw_in_ratio * 100:+.1f}%)</dd>
                </div>
                <div>
                  <dt>Z Relief (Thick / σ)</dt>
                  <dd>
                    {m.core_z_thickness_relaxed_mm:.1f} / {m.core_z_std_relaxed_mm:.2f} mm
                  </dd>
                </div>
                <div>
                  <dt>Estimated Yarn</dt>
                  <dd>{entry.cache.estimated_yarn_length_m:.2f} m</dd>
                </div>
                <div>
                  <dt>Min Clearance</dt>
                  <dd>{m.final_min_dist_mm:.2f} mm ({m.final_min_dist_r:.2f}r)</dd>
                </div>
                <div>
                  <dt>Render ({html.escape(entry.cycles_backend or "GLB")})</dt>
                  <dd>{entry.render_seconds:.2f}s</dd>
                </div>
              </dl>
              <footer class="card-footer">{glb_link}</footer>
            </article>
            """
        )

    doc = f"""<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>KEITO Yarn Comparison Catalog — {patch_title}</title>
  <style>
    :root {{
      --bg: #111317;
      --card: #1a1e25;
      --border: #2a303b;
      --text: #edf1f7;
      --muted: #98a2b3;
      --accent: #f6ad55;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 24px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text);
    }}
    .page-header {{
      max-width: 1440px; margin: 0 auto 24px;
      display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap;
      border-bottom: 1px solid var(--border); padding-bottom: 14px; gap: 12px;
    }}
    .page-header h1 {{ margin: 0; font-size: 1.45rem; }}
    .page-header .meta {{ color: var(--muted); font-size: 0.92rem; }}
    .grid {{
      max-width: 1440px; margin: 0 auto;
      display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 20px;
    }}
    .card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 18px; display: flex; flex-direction: column; gap: 12px;
    }}
    .card-header {{
      display: flex; justify-content: space-between; align-items: flex-start; gap: 12px;
    }}
    .card-header h2 {{ margin: 0; font-size: 1.12rem; }}
    .desc {{ margin: 4px 0 0; color: var(--muted); font-size: 0.85rem; }}
    .swatch-group {{ display: flex; gap: 5px; flex-shrink: 0; }}
    .swatch-dot {{
      width: 18px; height: 18px; border-radius: 50%;
      border: 1px solid rgba(255,255,255,0.35); display: inline-block;
    }}
    .swatch-grad {{
      width: 68px; height: 18px; border-radius: 999px;
      border: 1px solid rgba(255,255,255,0.35); display: inline-block;
    }}
    .badges {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .badge {{
      font-size: 0.76rem; padding: 3px 8px; border-radius: 999px;
      background: #252b36; color: #d5dce6; border: 1px solid var(--border);
    }}
    .badge-hit {{ background: #19382d; color: #6ee7b7; border-color: #27634d; }}
    .badge-sim {{ background: #1d2d44; color: #93c5fd; border-color: #2c4a73; }}
    .badge-slub {{ background: #3b2a19; color: #fcd34d; border-color: #6b4b26; }}
    .images {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
    .images figure {{
      margin: 0; background: #0f1216; border: 1px solid var(--border);
      border-radius: 8px; overflow: hidden;
    }}
    .images img {{ width: 100%; height: auto; display: block; }}
    .images figcaption {{
      padding: 6px 8px; font-size: 0.76rem; color: var(--muted); text-align: center;
    }}
    .metrics {{
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px;
      margin: 0; padding: 10px; background: #14181f; border-radius: 8px;
      font-size: 0.80rem;
    }}
    .metrics dt {{ color: var(--muted); font-size: 0.72rem; }}
    .metrics dd {{ margin: 2px 0 0; font-weight: 600; }}
    .card-footer {{ display: flex; justify-content: flex-end; }}
    .glb-link {{
      color: var(--accent); text-decoration: none; font-size: 0.85rem; font-weight: 600;
      padding: 6px 12px; border-radius: 6px; border: 1px solid rgba(246,173,85,0.35);
    }}
    .glb-link:hover {{ background: rgba(246,173,85,0.12); }}
    .muted {{ color: var(--muted); font-size: 0.82rem; }}
  </style>
</head>
<body>
  <header class="page-header">
    <h1>KEITO — Yarn Comparison Catalog: {patch_title}</h1>
    <div class="meta">
      Patch: {patch.num_rows} rows × {patch.num_cols} cols | {len(entries)} yarns rendered
    </div>
  </header>
  <main class="grid">
    {"".join(cards_html)}
  </main>
</body>
</html>
"""
    out.write_text(doc, encoding="utf-8")
    return out
