"""Ultra-fast pure-NumPy real-time horizontal single-strand yarn preview generator."""

from __future__ import annotations

import math

import numpy as np

from keito.models.yarn import (
    GradientColorConfig,
    MelangeColorConfig,
    SolidColorConfig,
    TweedColorConfig,
    YarnConfig,
)
from keito.render.textures import (
    _compute_albedo_rgb,
    _compute_ply_height_and_normal,
    _deterministic_seed,
    _hex_to_rgb01,
    encode_rgb_png_bytes,
    evaluate_gradient_srgb,
)
from keito.solver.resample import compute_slub_radii


def _bilinear_sample(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Periodic bilinear sampling of an (H, W, 3) float32 texture at UV in [0, 1)."""
    h, w, _ = tex.shape
    fx = (u % 1.0) * w
    fy = (v % 1.0) * h

    x0 = np.floor(fx).astype(np.int32) % w
    y0 = np.floor(fy).astype(np.int32) % h
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h

    wx = (fx - np.floor(fx)).astype(np.float32)[:, :, None]
    wy = (fy - np.floor(fy)).astype(np.float32)[:, :, None]

    c00 = tex[y0, x0]
    c10 = tex[y0, x1]
    c01 = tex[y1, x0]
    c11 = tex[y1, x1]

    top = c00 * (1.0 - wx) + c10 * wx
    bot = c01 * (1.0 - wx) + c11 * wx
    return top * (1.0 - wy) + bot * wy


def _yarn_halo_rgb01(yarn: YarnConfig) -> np.ndarray:
    cfg = yarn.color
    if isinstance(cfg, SolidColorConfig):
        base = _hex_to_rgb01(cfg.base_color)
    elif isinstance(cfg, MelangeColorConfig):
        cols = np.stack([_hex_to_rgb01(c) for c in cfg.colors], axis=0)
        weights = np.asarray(cfg.normalized_weights, dtype=np.float32)[:, None]
        base = np.sum(cols * weights, axis=0)
    elif isinstance(cfg, GradientColorConfig):
        base = _hex_to_rgb01(cfg.stops[0].color)
    else:
        assert isinstance(cfg, TweedColorConfig)
        base = _hex_to_rgb01(cfg.base_color)
    # Soft lifted tone matching the translucent rim-lit fiber halo in Cycles.
    return np.clip(0.68 * base + 0.32, 0.0, 1.0).astype(np.float32)


class FastStrandPreviewService:
    """Generates a shaded horizontal single-strand yarn PNG in tens of milliseconds (no Blender)."""

    def __init__(
        self,
        *,
        width: int = 640,
        height: int = 180,
        span_mm: float = 54.0,
        texture_res: int = 256,
    ) -> None:
        self.width = width
        self.height = height
        self.span_mm = span_mm
        self.texture_res = texture_res

        coords = np.linspace(0.0, 1.0, texture_res, endpoint=False, dtype=np.float32)
        self._tex_u, self._tex_v = np.meshgrid(coords, coords)

        # Physical coordinate grid in mm (X: 0..span_mm, Y: centered vertically).
        self._mm_per_px = span_mm / width
        self._x_mm = (np.arange(width, dtype=np.float32) + 0.5) * self._mm_per_px
        self._y_mm = ((np.arange(height, dtype=np.float32) + 0.5) - 0.5 * height) * self._mm_per_px
        # Gentle organic S-wave centerline so the yarn looks natural rather than ruler-straight.
        self._y_wave = (0.85 * np.sin(2.0 * math.pi * self._x_mm / span_mm)).astype(np.float32)

        # Precompute subtle studio charcoal gradient backdrop.
        gy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
        top_bg = np.array([0.13, 0.145, 0.175], dtype=np.float32)[None, None, :]
        bot_bg = np.array([0.085, 0.095, 0.115], dtype=np.float32)[None, None, :]
        bg = top_bg * (1.0 - gy) + bot_bg * gy
        bg = np.broadcast_to(bg, (height, width, 3)).copy()

        # Subtle bottom millimeter scale ticks (every 5 mm, major every 10 mm).
        for mm_mark in range(5, int(span_mm), 5):
            px_x = int(round(mm_mark / self._mm_per_px))
            if 0 <= px_x < width:
                tick_h = 8 if mm_mark % 10 == 0 else 4
                bg[height - tick_h : height - 1, px_x, :] += 0.09
        self._backdrop = np.clip(bg, 0.0, 1.0)

    def render_rgb(self, yarn: YarnConfig) -> np.ndarray:
        """Render an `(H, W, 3)` uint8 preview of a single horizontal yarn strand."""
        rng = np.random.default_rng(_deterministic_seed(yarn))
        ply_ridge, normal_u8 = _compute_ply_height_and_normal(self._tex_u, self._tex_v, yarn, rng)
        albedo_u8 = _compute_albedo_rgb(self._tex_u, self._tex_v, ply_ridge, yarn, rng)

        albedo_f = albedo_u8.astype(np.float32) / 255.0
        normal_f = (normal_u8.astype(np.float32) / 255.0) * 2.0 - 1.0

        # Slub-modulated local radius along the horizontal strand.
        radii_x = compute_slub_radii(self._x_mm.astype(np.float64), yarn).astype(np.float32)
        dy = self._y_mm[:, None] - self._y_wave[None, :]  # (H, W)
        abs_dy = np.abs(dy)
        r_map = radii_x[None, :]  # (1, W)

        # Start from studio backdrop + soft drop shadow beneath the strand.
        canvas = self._backdrop.copy()
        shadow_dy = self._y_mm[:, None] - (self._y_wave[None, :] + 0.55 * r_map + 1.1)
        shadow_sigma = np.maximum(0.85 * r_map, 1.2)
        shadow = np.exp(-0.5 * (shadow_dy / shadow_sigma) ** 2).astype(np.float32)
        canvas *= 1.0 - 0.36 * shadow[:, :, None]

        # For gradient yarns, condense 1 full effective cycle across the preview strand width
        # so the user immediately sees the entire colorway, transitions, twist, and fuzz together.
        is_gradient = isinstance(yarn.color, GradientColorConfig)
        grad_x_arc_mm: np.ndarray | None = None
        grad_halo_row: np.ndarray | None = None
        if is_gradient:
            assert isinstance(yarn.color, GradientColorConfig)
            cycle_mm = yarn.color.effective_cycle_length_mm
            grad_x_arc_mm = (
                self._x_mm.astype(np.float64) / max(self.span_mm, 1e-6)
            ) * cycle_mm  # (W,)
            grad_halo_srgb = evaluate_gradient_srgb(grad_x_arc_mm, yarn.color)  # (W, 3)
            grad_halo_row = np.clip(0.68 * grad_halo_srgb + 0.32, 0.0, 1.0).astype(np.float32)[
                None, :, :
            ]

        # 1. Soft brushed fuzz halo veil outside the yarn silhouette (smooth two-scale mist).
        fuzz = yarn.surface.fuzz
        if fuzz.density > 0.001 and fuzz.length_mm > 0.01:
            dist_out = np.maximum(0.0, abs_dy - 0.85 * r_map)
            halo_reach = max(0.35, fuzz.length_mm * (0.55 + 0.55 * fuzz.density))
            # Two-scale Gaussian cloud: dense inner halo + soft translucent outer aura.
            inner_env = np.exp(-0.5 * (dist_out / (0.34 * halo_reach)) ** 2).astype(np.float32)
            outer_env = np.exp(-0.5 * (dist_out / (0.72 * halo_reach)) ** 2).astype(np.float32)
            halo_env = 0.65 * inner_env + 0.35 * outer_env
            # Zero out inside solid core; preserve smooth halo across silhouette & outside.
            outer_fade = np.clip((abs_dy - 0.72 * r_map) / np.maximum(0.35 * r_map, 0.25), 0.0, 1.0)
            # Gentle organic lengthwise undulation (no periodic striping).
            x_norm = self._x_mm[None, :] / max(self.span_mm, 1.0)
            organic = (
                0.92
                + 0.05 * np.sin(2.0 * math.pi * (3.0 * x_norm + 0.17))
                + 0.03 * np.cos(2.0 * math.pi * (7.0 * x_norm - 0.41))
            ).astype(np.float32)
            high_fuzz = float(np.clip((fuzz.density - 0.20) / 0.80, 0.0, 1.0))
            halo_alpha = np.clip(
                halo_env * outer_fade * organic * (0.12 + 0.54 * (high_fuzz**0.85)),
                0.0,
                0.64,
            ).astype(np.float32)
            halo_col = (
                grad_halo_row
                if grad_halo_row is not None
                else _yarn_halo_rgb01(yarn)[None, None, :]
            )
            canvas = canvas * (1.0 - halo_alpha[:, :, None]) + halo_col * halo_alpha[:, :, None]

        # 2. Cylindrical yarn body with tangent-space ply normal lighting & luster sheen.
        aa_mm = 1.15 * self._mm_per_px
        body_alpha = np.clip((r_map + 0.5 * aa_mm - abs_dy) / aa_mm, 0.0, 1.0).astype(np.float32)

        sin_theta = np.clip(dy / np.maximum(r_map, 1e-4), -0.999, 0.999)
        cos_theta = np.sqrt(np.maximum(1.0 - sin_theta * sin_theta, 1e-5))
        theta = np.arcsin(sin_theta)  # [-pi/2, +pi/2]

        # Map front half of cylinder circumference to u in [0, 0.5] and arc length to v.
        u_map = ((theta / (2.0 * math.pi)) + 0.25).astype(np.float32)
        pitch_mm = max(yarn.surface.twist.pitch_mm, 0.5)
        v_map = np.broadcast_to((self._x_mm / pitch_mm).astype(np.float32)[None, :], dy.shape)

        alb = _bilinear_sample(albedo_f, u_map, v_map)
        if is_gradient:
            assert isinstance(yarn.color, GradientColorConfig) and grad_x_arc_mm is not None
            plies = max(1, yarn.surface.twist.plies)
            t_sign = 1.0 if yarn.surface.twist.direction == "Z" else -1.0
            ply_wave = np.sin(2.0 * math.pi * plies * (u_map + t_sign * v_map))
            fib_wave = np.sin(2.0 * math.pi * (plies * 3.0 * u_map - t_sign * 2.3 * v_map) + 1.37)
            jitter = (0.65 * ply_wave + 0.35 * fib_wave).astype(np.float64)
            arc_grid = np.broadcast_to(grad_x_arc_mm[None, :], dy.shape)
            grad_srgb = evaluate_gradient_srgb(
                arc_grid,
                yarn.color,
                jitter_phase=jitter,
                jitter_fraction=0.06,
            )
            alb = alb * grad_srgb
        ts_n = _bilinear_sample(normal_f, u_map, v_map)

        # `textures.py` already applies continuous compressibility softness (`def_scale`) to the
        # generated normal map; match Blender Cycles' Normal Map strength (`0.65 + 0.55 * def`)
        # directly here so twist definition is never softened twice.
        n_strength = 0.65 + 0.55 * float(yarn.surface.twist.definition)
        tx = ts_n[:, :, 0] * n_strength
        ty = ts_n[:, :, 1] * n_strength
        tz = np.maximum(ts_n[:, :, 2], 0.2)

        # Transform tangent-space normal to view-space cylinder normal (X: strand, Y: down, Z: out).
        # Tangent T=(1,0,0), Bitangent B=(0, cos_t, -sin_t), Cylinder Normal N=(0, sin_t, cos_t).
        nx = ty
        ny = tx * cos_theta + tz * sin_theta
        nz = -tx * sin_theta + tz * cos_theta
        inv_n = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
        nx *= inv_n
        ny *= inv_n
        nz *= inv_n

        # Studio 3-point lighting matching the Blender Cycles rig.
        def _dot_light(lx: float, ly: float, lz: float) -> np.ndarray:
            ln = math.sqrt(lx * lx + ly * ly + lz * lz)
            return np.clip((nx * lx + ny * ly + nz * lz) / ln, 0.0, 1.0)

        key_diff = _dot_light(-0.42, -0.58, 0.70)
        fill_diff = _dot_light(0.55, 0.40, 0.73)
        rim_diff = _dot_light(0.25, -0.82, 0.52)

        rough = float(yarn.surface.luster.roughness)
        sheen = float(yarn.surface.luster.sheen)

        # Specular highlight (Blinn-Phong half vector for key light, sharp when roughness is low).
        hx, hy, hz = -0.42, -0.58, 1.70
        h_inv = 1.0 / math.sqrt(hx * hx + hy * hy + hz * hz)
        ndoth = np.clip((nx * hx + ny * hy + nz * hz) * h_inv, 0.0, 1.0)
        shininess = 4.0 + 44.0 * ((1.0 - rough) ** 2)
        spec = (0.04 + 0.34 * ((1.0 - rough) ** 1.6)) * np.power(ndoth, shininess)

        # Microfiber grazing-angle sheen (cloth rim scatter).
        grazing = np.power(np.clip(1.0 - np.maximum(nz, 0.0), 0.0, 1.0), 2.2)
        sheen_term = sheen * 0.42 * grazing * (0.45 + 0.55 * rim_diff)

        lit = alb * (0.22 + 0.88 * key_diff + 0.24 * fill_diff)[:, :, None]
        lit += spec[:, :, None] * np.array([1.0, 0.98, 0.95], dtype=np.float32)
        lit += sheen_term[:, :, None] * (0.65 * alb + 0.35)

        # Soft ACES-like shoulder tone mapping to prevent highlight clipping on pale yarns.
        lit = np.clip(lit / (0.85 + 0.35 * lit), 0.0, 1.0)

        # Composite yarn body over backdrop + outer fuzz halo.
        out = canvas * (1.0 - body_alpha[:, :, None]) + lit * body_alpha[:, :, None]

        # Subtle translucent surface haze on plush brushed yarns without washing out twist detail.
        if fuzz.density > 0.30 and fuzz.length_mm > 0.01:
            hf = float(np.clip((fuzz.density - 0.30) / 0.70, 0.0, 1.0))
            edge_veil = body_alpha * np.power(grazing, 1.2) * (0.28 * hf)
            halo_col = (
                grad_halo_row
                if grad_halo_row is not None
                else _yarn_halo_rgb01(yarn)[None, None, :]
            )
            out = out * (1.0 - edge_veil[:, :, None]) + halo_col * edge_veil[:, :, None]

        return np.clip(np.round(out * 255.0), 0.0, 255.0).astype(np.uint8)

    def render_png_bytes(self, yarn: YarnConfig) -> bytes:
        """Render the single-strand preview directly to PNG bytes in memory."""
        return encode_rgb_png_bytes(self.render_rgb(yarn))
