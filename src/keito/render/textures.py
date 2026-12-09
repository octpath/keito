"""Seamless 2D yarn albedo (solid/melange/tweed/gradient) and ply-twist normal map generator."""

from __future__ import annotations

import hashlib
import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from keito.models.yarn import (
    GradientColorConfig,
    MelangeColorConfig,
    SolidColorConfig,
    TweedColorConfig,
    YarnConfig,
)


@dataclass(frozen=True)
class GeneratedYarnTextures:
    """Paths and dimensions of dynamically generated seamless yarn texture PNGs."""

    albedo_path: Path
    normal_path: Path
    resolution: int


def _hex_to_rgb01(hex_color: str) -> np.ndarray:
    h = hex_color.lstrip("#")
    return np.array(
        [int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0],
        dtype=np.float32,
    )


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB [0, 1] array to linear RGB [0, 1]."""
    c = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    """Convert linear RGB [0, 1] array to sRGB [0, 1]."""
    c = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def linear_rgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert linear RGB (..., 3) to perceptual Oklab (..., 3)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    l_lin = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_lin = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_lin = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_ = np.cbrt(np.maximum(l_lin, 0.0))
    m_ = np.cbrt(np.maximum(m_lin, 0.0))
    s_ = np.cbrt(np.maximum(s_lin, 0.0))
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([L, a, b_], axis=-1)


def oklab_to_linear_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert Oklab (..., 3) back to clipped linear RGB [0, 1] (..., 3)."""
    L, a, b_ = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * b_
    m_ = L - 0.1055613458 * a - 0.0638541728 * b_
    s_ = L - 0.0894841775 * a - 1.2914855480 * b_
    l_lin = l_ * l_ * l_
    m_lin = m_ * m_ * m_
    s_lin = s_ * s_ * s_
    r = +4.0767416621 * l_lin - 3.3077115913 * m_lin + 0.2309699292 * s_lin
    g = -1.2684380046 * l_lin + 2.6097574011 * m_lin - 0.3413193965 * s_lin
    b = -0.0041960863 * l_lin - 0.7034186147 * m_lin + 1.7076147010 * s_lin
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)


def evaluate_gradient_linear_rgb(
    arc_lengths_mm: np.ndarray,
    color_cfg: GradientColorConfig,
    *,
    jitter_phase: np.ndarray | None = None,
    jitter_fraction: float = 0.08,
) -> np.ndarray:
    """Evaluate perceptual Oklab-blended linear RGB (..., 3) along yarn arc length (mm).

    Supports `cycle`, `ping_pong`, and `clamp` repeat modes, `start_offset`, `transition`
    blending width in `[0, 1]`, and optional ply-phase fiber jitter across transitions.
    """
    eff_stops = color_cfg.effective_stops
    m = len(eff_stops)
    lengths_mm = np.asarray([s.length_m * 1000.0 for s in eff_stops], dtype=np.float64)
    total_mm = float(np.sum(lengths_mm))
    ends = np.cumsum(lengths_mm)

    stop_srgb = np.stack([_hex_to_rgb01(s.color) for s in eff_stops], axis=0)
    stop_oklab = linear_rgb_to_oklab(srgb_to_linear(stop_srgb))  # (M, 3)

    s_in = np.asarray(arc_lengths_mm, dtype=np.float64)
    orig_shape = s_in.shape
    s_flat = s_in.reshape(-1) + float(color_cfg.start_offset) * total_mm
    periodic = color_cfg.repeat_mode in ("cycle", "ping_pong")
    tau = float(color_cfg.transition)

    u = np.mod(s_flat, total_mm) if periodic else np.clip(s_flat, 0.0, total_mm)

    # Apply subtle ply-phase / fiber-level arc-length jitter across transition zones
    # so dyed color changes look organically blended across plies rather than airbrushed.
    if jitter_phase is not None and tau > 1e-6 and jitter_fraction > 0.0:
        j_flat = np.asarray(jitter_phase, dtype=np.float64).reshape(-1)
        base_seg = np.clip(np.searchsorted(ends, u, side="right"), 0, m - 1)
        delta_s = (jitter_fraction * tau * lengths_mm[base_seg]) * j_flat
        u = np.mod(u + delta_s, total_mm) if periodic else np.clip(u + delta_s, 0.0, total_mm)

    seg_idx = np.clip(np.searchsorted(ends, u, side="right"), 0, m - 1)
    lab = stop_oklab[seg_idx].copy()

    if tau > 1e-6:
        # Disjoint interior boundary transition bands [b - w_l, b + w_r]
        for i in range(m - 1):
            b = float(ends[i])
            w_l = 0.5 * tau * float(lengths_mm[i])
            w_r = 0.5 * tau * float(lengths_mm[i + 1])
            width = w_l + w_r
            if width <= 1e-9:
                continue
            lo = b - w_l
            hi = b + w_r
            mask = (u >= lo) & (u <= hi)
            if np.any(mask):
                t = np.clip((u[mask] - lo) / width, 0.0, 1.0)
                f = t * t * (3.0 - 2.0 * t)
                lab[mask] = (1.0 - f[:, None]) * stop_oklab[i] + f[:, None] * stop_oklab[i + 1]

        # Periodic wrap boundary (M-1 -> 0 across total_mm == 0)
        if periodic:
            w_l = 0.5 * tau * float(lengths_mm[m - 1])
            w_r = 0.5 * tau * float(lengths_mm[0])
            width = w_l + w_r
            if width > 1e-9:
                lo_wrap = total_mm - w_l
                mask_left = u >= lo_wrap
                if np.any(mask_left):
                    t = np.clip((u[mask_left] - lo_wrap) / width, 0.0, 1.0)
                    f = t * t * (3.0 - 2.0 * t)
                    lab[mask_left] = (1.0 - f[:, None]) * stop_oklab[m - 1] + f[
                        :, None
                    ] * stop_oklab[0]
                mask_right = u <= w_r
                if np.any(mask_right):
                    t = np.clip((u[mask_right] + w_l) / width, 0.0, 1.0)
                    f = t * t * (3.0 - 2.0 * t)
                    lab[mask_right] = (1.0 - f[:, None]) * stop_oklab[m - 1] + f[
                        :, None
                    ] * stop_oklab[0]

    lin_rgb = oklab_to_linear_rgb(lab)
    return lin_rgb.reshape(*orig_shape, 3).astype(np.float32)


def evaluate_gradient_srgb(
    arc_lengths_mm: np.ndarray,
    color_cfg: GradientColorConfig,
    *,
    jitter_phase: np.ndarray | None = None,
    jitter_fraction: float = 0.08,
) -> np.ndarray:
    """Evaluate perceptual Oklab-blended sRGB [0, 1] (..., 3) along yarn arc length (mm)."""
    lin = evaluate_gradient_linear_rgb(
        arc_lengths_mm,
        color_cfg,
        jitter_phase=jitter_phase,
        jitter_fraction=jitter_fraction,
    )
    return linear_to_srgb(lin).astype(np.float32)


def _deterministic_seed(yarn: YarnConfig) -> int:
    digest = hashlib.sha256(yarn.model_dump_json().encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def _tileable_fiber_noise(
    u: np.ndarray,
    v: np.ndarray,
    *,
    twist_sign: float,
    rng: np.random.Generator,
    octaves: int = 5,
    base_u_freq: int = 12,
    base_v_freq: int = 4,
) -> np.ndarray:
    """Generate 100% seamless periodic 2D fiber-aligned noise in [-1, 1]."""
    two_pi = 2.0 * math.pi
    acc = np.zeros_like(u, dtype=np.float32)
    amp_sum = 0.0
    for oct_idx in range(octaves):
        amp = 0.55**oct_idx
        fu = base_u_freq * (oct_idx + 1)
        fv = base_v_freq * (oct_idx + 1)
        # Integer frequencies along u and v guarantee exact periodic wrapping across [0, 1]^2.
        for _ in range(3):
            ku = int(rng.integers(max(1, fu // 2), fu + 1))
            kv = int(rng.integers(max(1, fv // 2), fv + 1))
            phase = float(rng.uniform(0.0, two_pi))
            # Align streaks along the helical yarn fiber direction (u + twist_sign * v).
            angle = two_pi * (ku * u + twist_sign * kv * v) + phase
            acc += amp * np.sin(angle).astype(np.float32)
            amp_sum += amp
    return np.clip(acc / max(amp_sum * 0.45, 1e-6), -1.0, 1.0)


def _compute_ply_height_and_normal(
    u: np.ndarray,
    v: np.ndarray,
    yarn: YarnConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize seamless ply height field [0, 1] and tangent-space RGB normal map [0, 255]."""
    twist = yarn.surface.twist
    plies = max(1, twist.plies)
    twist_sign = 1.0 if twist.direction == "Z" else -1.0
    two_pi = 2.0 * math.pi

    # Continuous ply roundness & groove softness derived from `effective_compressibility`
    # (0.35 = standard baseline, higher = rounder bulky cords, lower = crisper spun cotton).
    eff_comp = yarn.thickness.effective_compressibility
    soft = max(-0.45, min(1.0, (eff_comp - 0.35) / 0.65))
    ply_phase = two_pi * plies * (u + twist_sign * v)
    ridge_exp = max(0.38, min(0.64, 0.55 - 0.14 * soft))
    ply_ridge = np.power(0.5 * (1.0 + np.cos(ply_phase)), ridge_exp).astype(np.float32)

    # Single-ply spun micro-fibers (typically counter-twisted relative to ply twist).
    fib_u = max(16, plies * 8)
    fib_v = max(4, plies * 2)
    fib_phase = two_pi * (fib_u * u - twist_sign * fib_v * v)
    fib_noise = _tileable_fiber_noise(
        u,
        v,
        twist_sign=-twist_sign,
        rng=rng,
        octaves=4,
        base_u_freq=max(10, plies * 4),
        base_v_freq=max(3, plies),
    )
    micro_fibers = (0.5 + 0.35 * np.sin(fib_phase) + 0.15 * fib_noise).astype(np.float32)

    # Combine macro ply profile with subtle micro-fiber texture.
    height = (0.82 * ply_ridge + 0.18 * micro_fibers).astype(np.float32)

    # Periodic central differences -> tangent-space normal map (OpenGL +Y up, +Z out).
    dh_du = 0.5 * (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1))
    dh_dv = 0.5 * (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0))

    res = height.shape[0]
    # Scale gradient by resolution & effective twist definition (continuously softened for lofty
    # yarns / sharpened slightly for crisp yarns without altering stored `twist.definition`).
    def_scale = max(0.68, min(1.15, 1.0 - 0.32 * soft))
    eff_def = max(0.0, min(1.15, twist.definition * def_scale))
    strength = (0.28 + 0.72 * eff_def) * (res / 64.0)
    nx = -dh_du * strength
    ny = -dh_dv * strength
    nz = np.ones_like(height, dtype=np.float32)

    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    normal_rgb = np.stack([0.5 * (nx + 1.0), 0.5 * (ny + 1.0), 0.5 * (nz + 1.0)], axis=-1)
    normal_u8 = np.clip(np.round(normal_rgb * 255.0), 0.0, 255.0).astype(np.uint8)
    return ply_ridge, normal_u8


def _compute_albedo_rgb(
    u: np.ndarray,
    v: np.ndarray,
    ply_ridge: np.ndarray,
    yarn: YarnConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize seamless RGB albedo map [0, 255] for solid, melange, or tweed yarns."""
    twist = yarn.surface.twist
    plies = max(1, twist.plies)
    twist_sign = 1.0 if twist.direction == "Z" else -1.0
    color_cfg = yarn.color

    fiber_streak = _tileable_fiber_noise(
        u,
        v,
        twist_sign=twist_sign,
        rng=rng,
        octaves=5,
        base_u_freq=max(14, plies * 5),
        base_v_freq=max(3, plies),
    )

    if isinstance(color_cfg, SolidColorConfig):
        base = _hex_to_rgb01(color_cfg.base_color)
        mod = 1.0 + color_cfg.variation * fiber_streak
        rgb = base[None, None, :] * mod[:, :, None]

    elif isinstance(color_cfg, MelangeColorConfig):
        palette = np.stack([_hex_to_rgb01(c) for c in color_cfg.colors], axis=0)  # (C, 3)
        weights = np.asarray(color_cfg.normalized_weights, dtype=np.float32)
        cum_w = np.cumsum(weights)
        gran = float(color_cfg.granularity)

        # Fine heather field: fiber-aligned streak noise mapped to [0, 1].
        fine_noise = _tileable_fiber_noise(
            u,
            v,
            twist_sign=-twist_sign,
            rng=rng,
            octaves=5,
            base_u_freq=max(20, plies * 7),
            base_v_freq=max(4, plies * 2),
        )
        fine_t = np.clip(0.5 + 0.55 * fine_noise, 0.0, 0.9999)

        # Coarse marled / held-together field: assigns distinct colors along helical ply bands.
        ply_coord = np.mod(u + twist_sign * v + 0.05 * fiber_streak, 1.0)

        # Blend fine heather -> coarse marled smoothly on the periodic circle (zero seam!).
        mix_t = np.mod((1.0 - gran) * fine_t + gran * ply_coord, 1.0)

        # Periodic circular membership across cumulative weights so color #0 and color #N-1
        # wrap smoothly across u=0 / u=1 with no hard seam.
        rgb = np.zeros((*u.shape, 3), dtype=np.float32)
        prev_edge = 0.0
        softness = 0.06 + 0.09 * (1.0 - gran)
        total_w = np.zeros(u.shape, dtype=np.float32)
        for c_idx in range(len(palette)):
            edge = float(cum_w[c_idx])
            center = 0.5 * (prev_edge + edge)
            half_w = max(0.5 * (edge - prev_edge), 1e-3)
            circ_delta = np.abs(((mix_t - center + 0.5) % 1.0) - 0.5)
            dist_from_box = np.maximum(0.0, circ_delta - half_w)
            w_map = np.exp(-0.5 * (dist_from_box / softness) ** 2).astype(np.float32)
            rgb += w_map[:, :, None] * palette[c_idx][None, None, :]
            total_w += w_map
            prev_edge = edge

        rgb /= np.maximum(total_w[:, :, None], 1e-6)
        rgb *= (1.0 + 0.06 * fiber_streak)[:, :, None]

    elif isinstance(color_cfg, GradientColorConfig):
        # Neutral white micro-fiber tonal grain texture; actual dyed RGB along arc length
        # is supplied via high-precision mesh vertex color (`COLOR_0`) in Blender/glTF and
        # per-pixel Oklab evaluation in single-strand preview so ply detail never stretches.
        var = float(color_cfg.variation)
        base_level = 1.0 / (1.0 + max(var, 0.0))
        mod = np.clip(base_level * (1.0 + var * fiber_streak), 0.0, 1.0)
        rgb = np.repeat(mod[:, :, None], 3, axis=-1).astype(np.float32)

    else:
        assert isinstance(color_cfg, TweedColorConfig)
        base = _hex_to_rgb01(color_cfg.base_color)
        mod = 1.0 + color_cfg.base_variation * fiber_streak
        rgb = base[None, None, :] * mod[:, :, None]

        # Scatter crisp periodic elliptical tweed neps aligned gently along the fiber twist.
        nep_palette = np.stack([_hex_to_rgb01(c) for c in color_cfg.nep_colors], axis=0)
        nep_probs = np.asarray(color_cfg.normalized_nep_weights, dtype=np.float64)
        nep_probs = nep_probs / nep_probs.sum()

        pitch_mm = max(yarn.surface.twist.pitch_mm, 1.0)
        circ_mm = max(math.pi * yarn.thickness.diameter_mm, 1.0)
        rad_u = float(np.clip(0.32 * color_cfg.nep_size_mm / circ_mm, 0.012, 0.11))
        rad_v = float(np.clip(0.50 * color_cfg.nep_size_mm / pitch_mm, 0.016, 0.14))

        num_neps = int(round(12 + 120 * color_cfg.nep_frequency))
        for _ in range(num_neps):
            cu = float(rng.uniform(0.0, 1.0))
            cv = float(rng.uniform(0.0, 1.0))
            c_idx = int(rng.choice(len(nep_palette), p=nep_probs))
            scale_j = float(rng.uniform(0.65, 1.25))

            # Shortest periodic toroidal delta in [-0.5, 0.5] -> 100% seamless wrapping!
            du = ((u - cu + 0.5) % 1.0) - 0.5
            dv = ((v - cv + 0.5) % 1.0) - 0.5
            du_rot = du - 0.25 * twist_sign * dv
            ellip_sq = (du_rot / (rad_u * scale_j)) ** 2 + (dv / (rad_v * scale_j)) ** 2
            mask = np.clip(1.0 - ellip_sq, 0.0, 1.0)
            mask = np.power(mask, 0.40).astype(np.float32)
            nep_rgb = nep_palette[c_idx][None, None, :]
            rgb = rgb * (1.0 - mask[:, :, None]) + nep_rgb * mask[:, :, None]

    # Ply-groove ambient occlusion so ply twist reads crisply in both Cycles and glTF.
    ao_strength = 0.14 + 0.16 * twist.definition
    ao = 1.0 - ao_strength * (1.0 - ply_ridge)
    rgb *= ao[:, :, None]

    return np.clip(np.round(rgb * 255.0), 0.0, 255.0).astype(np.uint8)


def encode_rgb_png_bytes(rgb_u8: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 RGB array to PNG bytes in memory using stdlib zlib."""
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3 or rgb_u8.dtype != np.uint8:
        raise ValueError(f"Expected (H, W, 3) uint8 array, got {rgb_u8.shape} {rgb_u8.dtype}.")

    height, width, _ = rgb_u8.shape
    raw_rows = np.concatenate(
        [np.zeros((height, 1), dtype=np.uint8), rgb_u8.reshape(height, width * 3)],
        axis=1,
    )
    compressed = zlib.compress(raw_rows.tobytes(), level=6)

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )


def write_rgb_png(path: str | Path, rgb_u8: np.ndarray) -> Path:
    """Write an (H, W, 3) uint8 RGB array to a PNG file using stdlib zlib."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(encode_rgb_png_bytes(rgb_u8))
    return out


def generate_yarn_textures(
    yarn: YarnConfig,
    output_dir: str | Path,
    *,
    resolution: int = 512,
    prefix: str | None = None,
) -> GeneratedYarnTextures:
    """Generate seamless albedo and tangent-space normal map PNGs for a `YarnConfig`."""
    if resolution < 32 or resolution > 4096:
        raise ValueError(f"Texture resolution must be in [32, 4096], got {resolution}.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = prefix or (yarn.id or "yarn")

    # Coordinate grid in [0, 1) with exact endpoint=False periodicity.
    coords = np.linspace(0.0, 1.0, resolution, endpoint=False, dtype=np.float32)
    u, v = np.meshgrid(coords, coords)  # u along axis 1 (X), v along axis 0 (Y)

    rng = np.random.default_rng(_deterministic_seed(yarn))
    ply_ridge, normal_u8 = _compute_ply_height_and_normal(u, v, yarn, rng)
    albedo_u8 = _compute_albedo_rgb(u, v, ply_ridge, yarn, rng)

    albedo_path = write_rgb_png(out_dir / f"{stem}_albedo.png", albedo_u8)
    normal_path = write_rgb_png(out_dir / f"{stem}_normal.png", normal_u8)
    return GeneratedYarnTextures(
        albedo_path=albedo_path,
        normal_path=normal_path,
        resolution=resolution,
    )
