"""Standalone Headless Blender 4.2 script for KEITO yarn rendering (.glb + .webp).

Invoked via:
    /usr/local/bin/blender --background --python render_patch.py -- --manifest manifest.json

IMPORTANT: Must remain completely independent of `.venv` packages — uses ONLY Python stdlib,
Blender's built-in `numpy`, `bpy`, and `mathutils`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Matrix, Vector


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _configure_cycles(scene: bpy.types.Scene, settings: dict[str, Any]) -> str:
    scene.render.engine = "CYCLES"
    requested = str(settings.get("device", "AUTO")).upper()
    prefs = bpy.context.preferences.addons["cycles"].preferences

    backend_order: list[str]
    if requested == "CPU":
        backend_order = []
    elif requested == "CUDA":
        backend_order = ["CUDA"]
    elif requested == "OPTIX":
        backend_order = ["OPTIX", "CUDA"]
    else:
        backend_order = ["OPTIX", "CUDA"]

    chosen_backend = "CPU"
    for backend in backend_order:
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            matching = [d for d in prefs.devices if d.type == backend]
            if matching:
                for dev in prefs.devices:
                    dev.use = dev.type == backend
                scene.cycles.device = "GPU"
                chosen_backend = backend
                break
        except Exception:
            continue

    if chosen_backend == "CPU":
        scene.cycles.device = "CPU"

    scene.cycles.samples = int(settings.get("samples", 64))
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    with contextlib.suppress(Exception):
        scene.cycles.denoiser = "OPENIMAGEDENOISE"

    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 10

    # Preserve accurate yarn colors using AgX (Blender 4.2 default) with neutral look.
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "None"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = 0.0

    scene.render.image_settings.file_format = "WEBP"
    scene.render.image_settings.quality = int(settings.get("webp_quality", 90))
    scene.render.image_settings.color_mode = "RGB"

    return chosen_backend


def _compute_bishop_frames(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute twist-free parallel-transport (Bishop) normal/binormal frames along a polyline."""
    n = points.shape[0]
    tangents = np.zeros_like(points)
    if n == 2:
        t = points[1] - points[0]
        t /= max(float(np.linalg.norm(t)), 1e-12)
        tangents[0] = t
        tangents[1] = t
    else:
        tangents[0] = points[1] - points[0]
        tangents[-1] = points[-1] - points[-2]
        tangents[1:-1] = points[2:] - points[:-2]
        norms = np.linalg.norm(tangents, axis=1, keepdims=True)
        tangents /= np.maximum(norms, 1e-12)

    normals = np.zeros_like(points)
    binormals = np.zeros_like(points)

    # Initial reference vector not parallel to tangents[0].
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(tangents[0], ref))) > 0.9:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    n0 = ref - np.dot(ref, tangents[0]) * tangents[0]
    n0 /= max(float(np.linalg.norm(n0)), 1e-12)
    normals[0] = n0
    binormals[0] = np.cross(tangents[0], n0)

    # Parallel transport frame along the curve to prevent 180-deg twist flips.
    for i in range(1, n):
        t_prev = tangents[i - 1]
        t_curr = tangents[i]
        axis = np.cross(t_prev, t_curr)
        sin_a = float(np.linalg.norm(axis))
        cos_a = float(np.clip(np.dot(t_prev, t_curr), -1.0, 1.0))

        if sin_a < 1e-8:
            n_curr = normals[i - 1].copy()
        else:
            axis /= sin_a
            angle = math.atan2(sin_a, cos_a)
            # Rodrigues rotation of normals[i - 1] around `axis` by `angle`.
            v = normals[i - 1]
            n_curr = (
                v * math.cos(angle)
                + np.cross(axis, v) * math.sin(angle)
                + axis * float(np.dot(axis, v)) * (1.0 - math.cos(angle))
            )

        # Re-orthogonalize against t_curr to prevent floating-point drift.
        n_curr = n_curr - np.dot(n_curr, t_curr) * t_curr
        norm_len = float(np.linalg.norm(n_curr))
        if norm_len < 1e-10:
            n_curr = normals[i - 1].copy()
        else:
            n_curr /= norm_len

        normals[i] = n_curr
        binormals[i] = np.cross(t_curr, n_curr)

    return normals, binormals


def _extract_contiguous_chains(
    keep_mask: np.ndarray,
    *,
    stride: int = 1,
) -> list[np.ndarray]:
    """Return index arrays for contiguous `True` runs in `keep_mask`, optionally strided."""
    chains: list[np.ndarray] = []
    n = int(keep_mask.shape[0])
    i = 0
    while i < n:
        if not keep_mask[i]:
            i += 1
            continue
        start = i
        while i < n and keep_mask[i]:
            i += 1
        end = i
        if end - start >= 2:
            if stride <= 1:
                idx = np.arange(start, end, dtype=np.int32)
            else:
                idx = np.arange(start, end, stride, dtype=np.int32)
                if idx[-1] != end - 1:
                    idx = np.append(idx, end - 1)
            chains.append(idx)
    return chains


def _compute_visible_arc_lengths_mm(
    points_mm: np.ndarray,
    is_dummy: np.ndarray,
) -> np.ndarray:
    """Cumulative 3D arc length (mm) accumulating ONLY visible (`is_dummy == False`) segments."""
    n = int(points_mm.shape[0])
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    seg_len = np.linalg.norm(points_mm[1:] - points_mm[:-1], axis=1)
    vis_mask = (~is_dummy[:-1]) & (~is_dummy[1:])
    vis_seg = np.where(vis_mask, seg_len, 0.0) if np.any(vis_mask) else seg_len
    out = np.empty(n, dtype=np.float64)
    out[0] = 0.0
    np.cumsum(vis_seg, out=out[1:])
    return out


def _hex_to_srgb_np(hex_color: str) -> np.ndarray:
    h = str(hex_color).lstrip("#")
    return np.array(
        [int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0],
        dtype=np.float64,
    )


def _srgb_to_linear_np(rgb: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def _linear_rgb_to_oklab_np(rgb: np.ndarray) -> np.ndarray:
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


def _oklab_to_linear_rgb_np(lab: np.ndarray) -> np.ndarray:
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


def _evaluate_gradient_linear_rgb(
    arc_lengths_mm: np.ndarray,
    color_cfg: dict[str, Any],
    *,
    jitter_phase: np.ndarray | None = None,
    jitter_fraction: float = 0.08,
) -> np.ndarray:
    """Standalone Oklab gradient color evaluator matching `keito.render.textures`."""
    raw_stops = list(color_cfg.get("stops") or [])
    if len(raw_stops) < 2:
        raw_stops = [
            {"color": "#c95b42", "length_m": 5.0},
            {"color": "#3d6b82", "length_m": 5.0},
        ]
    repeat_mode = str(color_cfg.get("repeat_mode", "cycle"))
    if repeat_mode == "ping_pong" and len(raw_stops) >= 3:
        eff_stops = [*raw_stops, *raw_stops[-2:0:-1]]
    else:
        eff_stops = raw_stops

    m = len(eff_stops)
    lengths_mm = np.asarray(
        [max(float(s.get("length_m", 1.0)), 0.01) * 1000.0 for s in eff_stops],
        dtype=np.float64,
    )
    total_mm = float(np.sum(lengths_mm))
    ends = np.cumsum(lengths_mm)

    stop_srgb = np.stack([_hex_to_srgb_np(s.get("color", "#cccccc")) for s in eff_stops], axis=0)
    stop_oklab = _linear_rgb_to_oklab_np(_srgb_to_linear_np(stop_srgb))

    s_in = np.asarray(arc_lengths_mm, dtype=np.float64)
    orig_shape = s_in.shape
    start_offset = float(color_cfg.get("start_offset", 0.0))
    tau = float(np.clip(float(color_cfg.get("transition", 0.45)), 0.0, 1.0))
    periodic = repeat_mode in ("cycle", "ping_pong")

    s_flat = s_in.reshape(-1) + start_offset * total_mm
    u = np.mod(s_flat, total_mm) if periodic else np.clip(s_flat, 0.0, total_mm)

    if jitter_phase is not None and tau > 1e-6 and jitter_fraction > 0.0:
        j_flat = np.asarray(jitter_phase, dtype=np.float64).reshape(-1)
        base_seg = np.clip(np.searchsorted(ends, u, side="right"), 0, m - 1)
        delta_s = (jitter_fraction * tau * lengths_mm[base_seg]) * j_flat
        u = np.mod(u + delta_s, total_mm) if periodic else np.clip(u + delta_s, 0.0, total_mm)

    seg_idx = np.clip(np.searchsorted(ends, u, side="right"), 0, m - 1)
    lab = stop_oklab[seg_idx].copy()

    if tau > 1e-6:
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

    lin_rgb = _oklab_to_linear_rgb_np(lab)
    return lin_rgb.reshape(*orig_shape, 3).astype(np.float32)


def _build_yarn_tube_object(
    name: str,
    points_m: np.ndarray,
    radii_m: np.ndarray,
    arc_lengths_mm: np.ndarray,
    keep_mask: np.ndarray,
    fuzz_mask: np.ndarray,
    *,
    twist_pitch_mm: float,
    radial_segments: int,
    stride: int = 1,
    cap_ends: bool = True,
    vis_arc_mm: np.ndarray | None = None,
    yarn_dict: dict[str, Any] | None = None,
) -> bpy.types.Object:
    """Build a smooth UV-mapped yarn tube mesh with exact arc-length V, slub radius & COLOR_0."""
    chains = _extract_contiguous_chains(keep_mask, stride=stride)
    ring_cols = radial_segments + 1  # duplicate seam vertex for exact periodic U in [0, 1]
    angles = np.linspace(0.0, 2.0 * math.pi, ring_cols, dtype=np.float64)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    u_coords = np.linspace(0.0, 1.0, ring_cols, dtype=np.float32)

    color_cfg = (yarn_dict or {}).get("color", {})
    is_gradient = color_cfg.get("pattern") == "gradient" and vis_arc_mm is not None
    twist_cfg = (yarn_dict or {}).get("surface", {}).get("twist", {})
    plies = max(1, int(twist_cfg.get("plies", 4)))
    twist_sign = 1.0 if twist_cfg.get("direction", "S") == "Z" else -1.0

    all_verts: list[np.ndarray] = []
    all_vert_colors: list[np.ndarray] = []
    all_faces: list[tuple[int, ...]] = []
    all_loop_uvs: list[tuple[float, float]] = []
    fuzz_vert_indices: list[int] = []
    vert_offset = 0

    pitch_safe = max(twist_pitch_mm, 0.5)

    for idx in chains:
        c_pts = points_m[idx]
        c_rad = radii_m[idx]
        c_arc = arc_lengths_mm[idx]
        c_fuzz = fuzz_mask[idx]
        m = c_pts.shape[0]

        normals, binormals = _compute_bishop_frames(c_pts)

        # Ring vertices: shape (m, ring_cols, 3)
        offset_dir = (
            normals[:, None, :] * cos_a[None, :, None]
            + binormals[:, None, :] * sin_a[None, :, None]
        )
        ring_verts = c_pts[:, None, :] + offset_dir * c_rad[:, None, None]
        flat_verts = ring_verts.reshape(-1, 3)
        all_verts.append(flat_verts)

        v_coords = (c_arc / pitch_safe).astype(np.float32)

        if is_gradient:
            assert vis_arc_mm is not None
            c_vis = vis_arc_mm[idx]
            ply_wave = np.sin(
                2.0 * math.pi * plies * (u_coords[None, :] + twist_sign * v_coords[:, None])
            )
            fib_wave = np.sin(
                2.0
                * math.pi
                * (plies * 3.0 * u_coords[None, :] - twist_sign * 2.3 * v_coords[:, None])
                + 1.37
            )
            jitter = 0.65 * ply_wave + 0.35 * fib_wave
            ring_rgb = _evaluate_gradient_linear_rgb(
                np.broadcast_to(c_vis[:, None], (m, ring_cols)),
                color_cfg,
                jitter_phase=jitter,
            )
            ring_rgba = np.concatenate(
                [ring_rgb, np.ones((m, ring_cols, 1), dtype=np.float32)], axis=-1
            )
            all_vert_colors.append(ring_rgba.reshape(-1, 4))

        for row_i in range(m):
            if c_fuzz[row_i]:
                base_v = vert_offset + row_i * ring_cols
                fuzz_vert_indices.extend(range(base_v, base_v + ring_cols))

        # Quad strip faces along the chain.
        for row_i in range(m - 1):
            r0 = vert_offset + row_i * ring_cols
            r1 = vert_offset + (row_i + 1) * ring_cols
            v0 = float(v_coords[row_i])
            v1 = float(v_coords[row_i + 1])
            for seg_j in range(radial_segments):
                a = r0 + seg_j
                b = r0 + seg_j + 1
                c = r1 + seg_j + 1
                d = r1 + seg_j
                u0 = float(u_coords[seg_j])
                u1 = float(u_coords[seg_j + 1])
                all_faces.append((a, b, c, d))
                all_loop_uvs.extend([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])

        ring_count = m * ring_cols
        if cap_ends:
            # Start cap center & end cap center
            cap_start_idx = vert_offset + ring_count
            cap_end_idx = cap_start_idx + 1
            all_verts.append(np.stack([c_pts[0], c_pts[-1]], axis=0))
            if is_gradient:
                assert vis_arc_mm is not None
                cap_rgb = _evaluate_gradient_linear_rgb(
                    np.array([vis_arc_mm[idx[0]], vis_arc_mm[idx[-1]]], dtype=np.float64),
                    color_cfg,
                )
                cap_rgba = np.concatenate([cap_rgb, np.ones((2, 1), dtype=np.float32)], axis=-1)
                all_vert_colors.append(cap_rgba)

            v_start = float(v_coords[0])
            v_end = float(v_coords[-1])
            r_start = vert_offset
            r_end = vert_offset + (m - 1) * ring_cols
            for seg_j in range(radial_segments):
                u0 = float(u_coords[seg_j])
                u1 = float(u_coords[seg_j + 1])
                um = 0.5 * (u0 + u1)
                # Start cap (outward normal opposite tangent)
                all_faces.append((cap_start_idx, r_start + seg_j + 1, r_start + seg_j))
                all_loop_uvs.extend([(um, v_start), (u1, v_start), (u0, v_start)])
                # End cap (outward normal along tangent)
                all_faces.append((cap_end_idx, r_end + seg_j, r_end + seg_j + 1))
                all_loop_uvs.extend([(um, v_end), (u0, v_end), (u1, v_end)])

            vert_offset += ring_count + 2
        else:
            vert_offset += ring_count

    verts_np = np.concatenate(all_verts, axis=0) if all_verts else np.zeros((0, 3))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts_np.tolist(), [], all_faces)
    mesh.update()

    if mesh.polygons:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))

    uv_layer = mesh.uv_layers.new(name="UVMap")
    uv_flat = np.asarray(all_loop_uvs, dtype=np.float32).reshape(-1)
    if uv_flat.size == len(mesh.loops) * 2:
        uv_layer.data.foreach_set("uv", uv_flat)

    if is_gradient and all_vert_colors:
        vcol_np = np.concatenate(all_vert_colors, axis=0).astype(np.float32)
        if vcol_np.shape[0] == len(mesh.vertices):
            col_attr = mesh.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="POINT")
            col_attr.data.foreach_set("color", vcol_np.ravel())

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)

    if fuzz_vert_indices:
        vg = obj.vertex_groups.new(name="fuzz_core")
        vg.add(fuzz_vert_indices, 1.0, "REPLACE")

    return obj


def _build_bobble_objects(
    bobble_markers: list[dict[str, Any]],
    yarn_radius_m: float,
    material: bpy.types.Material,
    *,
    points_m: np.ndarray | None = None,
    vis_arc_mm: np.ndarray | None = None,
    yarn_dict: dict[str, Any] | None = None,
) -> list[bpy.types.Object]:
    """Create compact textured bobble tuft placeholders at each `mb` marker."""
    created: list[bpy.types.Object] = []
    if not bobble_markers:
        return created

    color_cfg = (yarn_dict or {}).get("color", {})
    is_gradient = (
        color_cfg.get("pattern") == "gradient" and points_m is not None and vis_arc_mm is not None
    )

    offsets = (
        (-0.45, -0.25, 0.25),
        (0.45, -0.25, 0.25),
        (0.0, 0.40, 0.45),
    )
    for idx, marker in enumerate(bobble_markers):
        px, py, pz = (float(v) * 0.001 for v in marker["position_mm"])
        bobble_rgba: tuple[float, float, float, float] | None = None
        if is_gradient:
            assert points_m is not None and vis_arc_mm is not None
            pos_v = np.array([px, py, pz], dtype=np.float64)
            nearest = int(np.argmin(np.sum((points_m - pos_v) ** 2, axis=1)))
            rgb = _evaluate_gradient_linear_rgb(
                np.array([vis_arc_mm[nearest]], dtype=np.float64), color_cfg
            )[0]
            bobble_rgba = (float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)

        for sub_i, (ox, oy, oz) in enumerate(offsets):
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=12,
                ring_count=8,
                radius=0.85 * yarn_radius_m,
                location=(
                    px + ox * yarn_radius_m,
                    py + oy * yarn_radius_m,
                    pz + oz * yarn_radius_m,
                ),
            )
            obj = bpy.context.active_object
            obj.name = f"Bobble_{idx}_{sub_i}"
            if bobble_rgba is not None:
                n_v = len(obj.data.vertices)
                col_attr = obj.data.color_attributes.new(
                    name="Color", type="FLOAT_COLOR", domain="POINT"
                )
                col_arr = np.tile(np.array(bobble_rgba, dtype=np.float32), n_v)
                col_attr.data.foreach_set("color", col_arr)
            obj.data.materials.append(material)
            for poly in obj.data.polygons:
                poly.use_smooth = True
            created.append(obj)
    return created


def _hex_to_linear_rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]

    def _srgb_to_lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (_srgb_to_lin(vals[0]), _srgb_to_lin(vals[1]), _srgb_to_lin(vals[2]))


def _yarn_tint_linear(yarn_dict: dict[str, Any]) -> tuple[float, float, float]:
    color_cfg = yarn_dict.get("color", {})
    pattern = color_cfg.get("pattern", "solid")
    if pattern == "gradient":
        return (0.86, 0.86, 0.86)
    if pattern == "melange" and color_cfg.get("colors"):
        hex_c = color_cfg["colors"][0]
    else:
        hex_c = color_cfg.get("base_color", "#E6DFD3")
    r, g, b = _hex_to_linear_rgb(hex_c)
    # Mix gently toward warm white so sheen halo stays bright and natural.
    return (0.55 * r + 0.45, 0.55 * g + 0.45, 0.55 * b + 0.45)


def _build_yarn_material(
    yarn_dict: dict[str, Any],
    albedo_path: str,
    normal_path: str,
    *,
    for_glb: bool = False,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(
        name="KEITO_Yarn_Material_GLB" if for_glb else "KEITO_Yarn_Material"
    )
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (500, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (180, 0)

    tex_albedo = nt.nodes.new("ShaderNodeTexImage")
    tex_albedo.location = (-280, 180)
    img_albedo = bpy.data.images.load(albedo_path, check_existing=True)
    img_albedo.colorspace_settings.name = "sRGB"
    img_albedo.pack()
    if for_glb:
        # Cycles-calibrated albedo adaptation for single-bounce real-time IBL (<model-viewer>):
        # 1) Optical wool carding blend toward texture mean linear color (approximates Cycles
        #    fuzz + SSS + 4-bounce fiber mixing so dark melange plies stay soft greige/taupe).
        # 2) Shouldered dark/midtone wool GI lift (raises brown/taupe without blowing out cream).
        w_img, h_img = img_albedo.size[0], img_albedo.size[1]
        glb_img = bpy.data.images.new(
            name="KEITO_Albedo_GLB",
            width=w_img,
            height=h_img,
            alpha=True,
            float_buffer=False,
        )
        glb_img.colorspace_settings.name = "sRGB"
        px = np.empty(w_img * h_img * 4, dtype=np.float32)
        img_albedo.pixels.foreach_get(px)
        px4 = px.reshape(-1, 4)
        rgb_srgb = np.clip(px4[:, :3], 0.0, 1.0)
        lin = np.where(
            rgb_srgb <= 0.04045,
            rgb_srgb / 12.92,
            np.power((rgb_srgb + 0.055) / 1.055, 2.4),
        ).astype(np.float32)

        fuzz_d = float(yarn_dict.get("surface", {}).get("fuzz", {}).get("density", 0.0))
        high_fuzz = float(np.clip((fuzz_d - 0.25) / 0.75, 0.0, 1.0))
        is_melange = yarn_dict.get("color", {}).get("pattern") == "melange"
        card_blend = (0.20 + 0.05 * high_fuzz) if is_melange else (0.06 + 0.06 * high_fuzz)
        mean_lin = np.mean(lin, axis=0, keepdims=True)
        lin_card = (1.0 - card_blend) * lin + card_blend * mean_lin

        luma_lin = (0.2126 * lin_card[:, 0] + 0.7152 * lin_card[:, 1] + 0.0722 * lin_card[:, 2])[
            :, None
        ]
        soft_lin = 0.80 * lin_card + 0.20 * luma_lin
        lift = np.maximum(np.power(np.maximum(soft_lin, 1e-5), 0.54) - lin_card, 0.0)
        mid_w = np.clip(1.0 - np.maximum(luma_lin - 0.30, 0.0) / 0.65, 0.0, 1.0)
        boosted = lin_card + (0.72 + 0.12 * high_fuzz) * mid_w * lift
        lin_glb = np.clip(boosted / (1.0 + 0.30 * boosted), 0.0, 0.86)

        px4[:, :3] = np.clip(
            np.where(
                lin_glb <= 0.0031308,
                12.92 * lin_glb,
                1.055 * np.power(np.maximum(lin_glb, 1e-6), 1.0 / 2.4) - 0.055,
            ),
            0.0,
            1.0,
        )
        glb_img.pixels.foreach_set(px4.ravel())
        glb_img.pack()
        tex_albedo.image = glb_img
    else:
        tex_albedo.image = img_albedo

    tex_normal = nt.nodes.new("ShaderNodeTexImage")
    tex_normal.location = (-280, -140)
    img_normal = bpy.data.images.load(normal_path, check_existing=True)
    img_normal.colorspace_settings.name = "Non-Color"
    img_normal.pack()
    tex_normal.image = img_normal

    normal_map = nt.nodes.new("ShaderNodeNormalMap")
    normal_map.location = (-20, -140)
    normal_map.space = "TANGENT"

    surface = yarn_dict.get("surface", {})
    luster = surface.get("luster", {})
    twist = surface.get("twist", {})

    roughness = float(luster.get("roughness", 0.75))
    sheen = float(luster.get("sheen", 0.6))
    twist_def = float(twist.get("definition", 0.6))

    if for_glb:
        # Matte wool glTF 2.0 calibration for real-time viewers (<model-viewer> / WebGL):
        # disable Charlie sheen (prevents white satin rim glow), suppress dielectric specular,
        # keep high matte roughness (0.96..1.0), and apply gentle tangent normal relief.
        glb_roughness = max(0.96, min(1.0, 0.94 + 0.06 * roughness))
        normal_map.inputs["Strength"].default_value = 0.36 + 0.24 * min(1.0, max(0.0, twist_def))
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Roughness"].default_value = glb_roughness
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.04
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = 0.0
    else:
        normal_map.inputs["Strength"].default_value = 0.65 + 0.55 * twist_def
        bsdf.inputs["Roughness"].default_value = roughness
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = sheen
        if "Sheen Roughness" in bsdf.inputs:
            bsdf.inputs["Sheen Roughness"].default_value = min(1.0, 0.38 + 0.42 * roughness)
    is_gradient = yarn_dict.get("color", {}).get("pattern") == "gradient"
    if (not for_glb) and "Sheen Tint" in bsdf.inputs and not is_gradient:
        tr, tg, tb = _yarn_tint_linear(yarn_dict)
        bsdf.inputs["Sheen Tint"].default_value = (tr, tg, tb, 1.0)

    if is_gradient:
        vcol = nt.nodes.new("ShaderNodeVertexColor")
        vcol.layer_name = "Color"
        vcol.location = (-280, 380)

        mix_col = nt.nodes.new("ShaderNodeMix")
        mix_col.data_type = "RGBA"
        mix_col.blend_type = "MULTIPLY"
        mix_col.inputs[0].default_value = 1.0  # Factor
        mix_col.location = (-20, 220)
        # Multiply tiled fiber-grain/AO texture (A) with arc-length vertex color COLOR_0 (B).
        # Standard glTF 2.0 pattern: exports both `baseColorTexture` and `COLOR_0` cleanly.
        nt.links.new(tex_albedo.outputs["Color"], mix_col.inputs[6])
        nt.links.new(vcol.outputs["Color"], mix_col.inputs[7])
        nt.links.new(mix_col.outputs[2], bsdf.inputs["Base Color"])

        # Drive Sheen Tint from the local vertex color (Cycles only; GLB disables sheen).
        if (not for_glb) and "Sheen Tint" in bsdf.inputs:
            sheen_mix = nt.nodes.new("ShaderNodeMix")
            sheen_mix.data_type = "RGBA"
            sheen_mix.blend_type = "MIX"
            sheen_mix.inputs[0].default_value = 0.22
            sheen_mix.inputs[7].default_value = (0.45, 0.45, 0.45, 1.0)
            sheen_mix.location = (-20, 40)
            nt.links.new(vcol.outputs["Color"], sheen_mix.inputs[6])
            nt.links.new(sheen_mix.outputs[2], bsdf.inputs["Sheen Tint"])
    else:
        nt.links.new(tex_albedo.outputs["Color"], bsdf.inputs["Base Color"])

    nt.links.new(tex_normal.outputs["Color"], normal_map.inputs["Color"])
    nt.links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    return mat


def _build_fuzz_material(yarn_dict: dict[str, Any]) -> bpy.types.Material:
    """Create a dedicated translucent, tip-fading wool fiber material (Hair Info Intercept)."""
    fuzz = yarn_dict.get("surface", {}).get("fuzz", {})
    density = float(fuzz.get("density", 0.0))
    high_fuzz = float(np.clip((density - 0.25) / 0.75, 0.0, 1.0))
    is_gradient = yarn_dict.get("color", {}).get("pattern") == "gradient"

    mat = bpy.data.materials.new(name="KEITO_Stray_Fiber_Material")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (760, 0)

    hair_info = nt.nodes.new("ShaderNodeHairInfo")
    hair_info.location = (-460, 120)

    if is_gradient:
        # Read per-curve dyed color evaluated at each stray fiber's exact visible arc length.
        attr_col = nt.nodes.new("ShaderNodeAttribute")
        attr_col.attribute_name = "fiber_color"
        attr_col.location = (-460, 320)

        rand_shade = nt.nodes.new("ShaderNodeMapRange")
        rand_shade.location = (-260, 140)
        rand_shade.inputs["From Min"].default_value = 0.0
        rand_shade.inputs["From Max"].default_value = 1.0
        rand_shade.inputs["To Min"].default_value = 0.78
        rand_shade.inputs["To Max"].default_value = 1.00
        nt.links.new(hair_info.outputs["Random"], rand_shade.inputs["Value"])

        shade_col = nt.nodes.new("ShaderNodeCombineColor")
        shade_col.location = (-120, 140)
        nt.links.new(rand_shade.outputs["Result"], shade_col.inputs["Red"])
        nt.links.new(rand_shade.outputs["Result"], shade_col.inputs["Green"])
        nt.links.new(rand_shade.outputs["Result"], shade_col.inputs["Blue"])

        col_mul = nt.nodes.new("ShaderNodeMix")
        col_mul.data_type = "RGBA"
        col_mul.blend_type = "MULTIPLY"
        col_mul.inputs[0].default_value = 1.0
        col_mul.location = (-100, 300)
        nt.links.new(attr_col.outputs["Color"], col_mul.inputs[6])
        nt.links.new(shade_col.outputs["Color"], col_mul.inputs[7])
        fiber_color_socket = col_mul.outputs[2]
    else:
        # Slight per-fiber brightness variation around a soft lifted version of the yarn color.
        tr, tg, tb = _yarn_tint_linear(yarn_dict)
        lift_mix = 0.28 + 0.10 * high_fuzz
        base_col = (
            min(1.0, (1.0 - lift_mix) * tr + lift_mix),
            min(1.0, (1.0 - lift_mix) * tg + lift_mix),
            min(1.0, (1.0 - lift_mix) * tb + lift_mix),
            1.0,
        )
        dark_col = (base_col[0] * 0.76, base_col[1] * 0.76, base_col[2] * 0.76, 1.0)

        color_ramp = nt.nodes.new("ShaderNodeValToRGB")
        color_ramp.location = (-200, 240)
        color_ramp.color_ramp.elements[0].position = 0.0
        color_ramp.color_ramp.elements[0].color = dark_col
        color_ramp.color_ramp.elements[1].position = 1.0
        color_ramp.color_ramp.elements[1].color = base_col
        nt.links.new(hair_info.outputs["Random"], color_ramp.inputs["Fac"])
        fiber_color_socket = color_ramp.outputs["Color"]

    # Soft matte + translucent wool fiber body (avoids harsh opaque wire look).
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (80, 260)
    bsdf.inputs["Roughness"].default_value = 0.88
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.65 + 0.25 * high_fuzz
    if "Sheen Roughness" in bsdf.inputs:
        bsdf.inputs["Sheen Roughness"].default_value = 0.68
    nt.links.new(fiber_color_socket, bsdf.inputs["Base Color"])

    translucent = nt.nodes.new("ShaderNodeBsdfTranslucent")
    translucent.location = (80, -10)
    nt.links.new(fiber_color_socket, translucent.inputs["Color"])

    fiber_mix = nt.nodes.new("ShaderNodeMixShader")
    fiber_mix.location = (320, 140)
    fiber_mix.inputs["Fac"].default_value = 0.42 + 0.14 * high_fuzz
    nt.links.new(bsdf.outputs["BSDF"], fiber_mix.inputs[1])
    nt.links.new(translucent.outputs["BSDF"], fiber_mix.inputs[2])

    # Smooth opacity fade from semi-translucent root -> 0.0 transparent tip via Intercept.
    # High-fuzz brushed yarns use slightly higher root opacity so OIDN preserves the soft halo.
    fade_range = nt.nodes.new("ShaderNodeMapRange")
    fade_range.location = (-160, -160)
    fade_range.interpolation_type = "SMOOTHSTEP"
    fade_range.clamp = True
    fade_range.inputs["From Min"].default_value = 0.08
    fade_range.inputs["From Max"].default_value = 1.00
    fade_range.inputs["To Min"].default_value = 0.56 + 0.26 * high_fuzz
    fade_range.inputs["To Max"].default_value = 0.00
    nt.links.new(hair_info.outputs["Intercept"], fade_range.inputs["Value"])

    transparent = nt.nodes.new("ShaderNodeBsdfTransparent")
    transparent.location = (320, -100)

    alpha_mix = nt.nodes.new("ShaderNodeMixShader")
    alpha_mix.location = (540, 40)
    nt.links.new(fade_range.outputs["Result"], alpha_mix.inputs["Fac"])
    nt.links.new(transparent.outputs["BSDF"], alpha_mix.inputs[1])
    nt.links.new(fiber_mix.outputs["Shader"], alpha_mix.inputs[2])
    nt.links.new(alpha_mix.outputs["Shader"], out_node.inputs["Surface"])

    return mat


def _build_stray_fiber_curves(
    points_m: np.ndarray,
    radii_m: np.ndarray,
    is_pinned: np.ndarray,
    yarn_dict: dict[str, Any],
    core_area_m2: float,
    *,
    is_circular: bool = False,
    vis_arc_mm: np.ndarray | None = None,
    include_back_side: bool = False,
) -> tuple[bpy.types.Object | None, int]:
    """Generate fine, tangent-aligned wool stray fibers along exposed outer yarn surfaces.

    - Low density (0.1-0.25): ultra-clean straight yarn with subtle grazing wisps.
    - High density (0.6-1.0, long length_mm): lush brushed alpaca / mohair halo floating
      outward over exposed crests and silhouettes while keeping deep rib valleys lint-free.
    - Rendered as native Blender 4.2 `hair_curves` with dedicated translucent tip-fade shader.
    """
    fuzz = yarn_dict.get("surface", {}).get("fuzz", {})
    density = float(fuzz.get("density", 0.0))
    length_mm = float(fuzz.get("length_mm", 0.0))
    if density <= 0.001 or length_mm <= 0.01:
        return None, 0

    n = points_m.shape[0]
    if n < 5:
        return None, 0

    high_fuzz = float(np.clip((density - 0.25) / 0.75, 0.0, 1.0))

    twist = yarn_dict.get("surface", {}).get("twist", {})
    twist_pitch_m = max(float(twist.get("pitch_mm", 8.0)) * 0.001, 0.001)
    twist_sign = 1.0 if twist.get("direction", "S") == "Z" else -1.0

    normals, binormals = _compute_bishop_frames(points_m)
    tangents = np.zeros_like(points_m)
    tangents[0] = points_m[1] - points_m[0]
    tangents[-1] = points_m[-1] - points_m[-2]
    tangents[1:-1] = points_m[2:] - points_m[:-2]
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)

    curv = np.zeros_like(points_m)
    curv[1:-1] = tangents[2:] - tangents[:-2]

    active_mask = ~is_pinned if np.any(~is_pinned) else np.ones(n, dtype=bool)
    active_idx = np.flatnonzero(active_mask)
    if active_idx.size < 4:
        return None, 0

    # Restrict emission to exposed outer crests (rejecting recessed rib valleys & purl troughs).
    # When flat back-view rendering is active, emit on both front (+Z) and back (-Z) exposed crests.
    active_z = points_m[active_idx, 2]
    z_lo = float(np.percentile(active_z, 15))
    z_hi = float(np.percentile(active_z, 95))
    z_span = max(z_hi - z_lo, 1e-5)
    z_norm = (active_z - z_lo) / z_span
    if is_circular:
        exposed_idx = active_idx
    elif include_back_side:
        exposed_idx = active_idx[(z_norm >= 0.35) | (z_norm <= 0.65)]
    else:
        exposed_idx = active_idx[z_norm >= 0.35]
    if exposed_idx.size < 4:
        exposed_idx = active_idx

    y_mid_circ = float(0.5 * (np.min(points_m[active_idx, 1]) + np.max(points_m[active_idx, 1])))
    area_factor = float(np.clip(core_area_m2 / 0.0035, 0.5, 2.5))
    if include_back_side and not is_circular:
        area_factor *= 1.35
    target_count = int(round((280 + 2600 * density + 18000 * (high_fuzz**1.5)) * area_factor))

    rng = np.random.default_rng(
        int(abs(float(points_m[0, 0]) * 1e6)) + int(density * 1e5) + int(length_mm * 1e3) + 42
    )

    # Subsampled centerline for fast vectorized neighbor-penetration check.
    check_step = max(1, n // 1200)
    ref_pts = points_m[::check_step].astype(np.float32)  # (R, 3)
    ref_orig_idx = np.arange(0, n, check_step, dtype=np.int32)
    avg_rad = float(np.mean(radii_m))
    # For long brushed mohair, allow airy wisps floating above (+Z) while blocking penetration.
    neighbor_rad = (1.12 - 0.24 * high_fuzz) * avg_rad
    min_neighbor_dist_sq = float(neighbor_rad * neighbor_rad)

    lift_min = math.radians(5.0 + 5.0 * high_fuzz)
    lift_max = math.radians(17.0 + 17.0 * high_fuzz)
    z_escape_bias = 0.30 * high_fuzz

    pts_per_curve = 5
    s_vals = np.linspace(0.0, 1.0, pts_per_curve, dtype=np.float32)
    # Keep ultra-fine real wool/mohair fiber scale (9-11 um root -> 2-3 um tip).
    # High-fuzz yarns are rendered on a dedicated FuzzLayer and softly blurred in the Compositor
    # so dense fine fibers merge into an airy halo rather than thick individual hairs.
    r_root_m = (0.009 + 0.002 * high_fuzz) * 0.001
    r_tip_m = (0.002 + 0.001 * high_fuzz) * 0.001
    profile_radii = (r_root_m * np.power(1.0 - s_vals, 0.72) + r_tip_m * s_vals).astype(np.float32)

    accepted_chunks: list[np.ndarray] = []
    accepted_idx_chunks: list[np.ndarray] = []
    accepted_total = 0
    batch_size = max(2048, min(12000, target_count * 2))
    max_batches = 10

    for _ in range(max_batches):
        if accepted_total >= target_count:
            break

        cand_idx = rng.choice(exposed_idx, size=batch_size, replace=True)
        phi = rng.uniform(0.0, 2.0 * math.pi, size=batch_size)
        c_phi = np.cos(phi)[:, None]
        s_phi = np.sin(phi)[:, None]

        n_v = normals[cand_idx]
        b_v = binormals[cand_idx]
        t_v = tangents[cand_idx]
        r_v = c_phi * n_v + s_phi * b_v

        # Filter 1: exposed outer / silhouette faces + outer bend curvature.
        if is_circular:
            # Include both radial cylinder wall AND upper dome (+Y) normal for beanie crown top.
            dy_top = np.maximum(0.0, points_m[cand_idx, 1] - y_mid_circ)
            radial_out = np.stack(
                [points_m[cand_idx, 0], 0.65 * dy_top, points_m[cand_idx, 2]],
                axis=-1,
            )
            radial_out /= np.maximum(np.linalg.norm(radial_out, axis=1, keepdims=True), 1e-12)
            outward_dot = np.einsum("ij,ij->i", r_v, radial_out)
            keep = (outward_dot >= -0.05) & (np.einsum("ij,ij->i", r_v, curv[cand_idx]) <= 0.22)
        elif include_back_side:
            cz_norm = (points_m[cand_idx, 2] - z_lo) / z_span
            front_ok = (cz_norm >= 0.35) & (r_v[:, 2] >= -0.05)
            back_ok = (cz_norm <= 0.35) & (r_v[:, 2] <= 0.05)
            keep = (front_ok | back_ok) & (np.einsum("ij,ij->i", r_v, curv[cand_idx]) <= 0.22)
        else:
            keep = (r_v[:, 2] >= -0.05) & (np.einsum("ij,ij->i", r_v, curv[cand_idx]) <= 0.22)
        if not np.any(keep):
            continue

        cand_idx = cand_idx[keep]
        c_phi = c_phi[keep]
        s_phi = s_phi[keep]
        n_v = n_v[keep]
        b_v = b_v[keep]
        t_v = t_v[keep]
        r_v = r_v[keep]
        m = cand_idx.shape[0]

        c_v = -s_phi * n_v + c_phi * b_v
        rad_i = radii_m[cand_idx]
        helix = np.arctan2(2.0 * math.pi * rad_i, twist_pitch_m)[:, None]
        h_v = np.cos(helix) * t_v + twist_sign * np.sin(helix) * c_v
        h_v /= np.maximum(np.linalg.norm(h_v, axis=1, keepdims=True), 1e-12)

        dir_sign = rng.choice(np.array([-1.0, 1.0]), size=(m, 1))
        lift = rng.uniform(lift_min, lift_max, size=(m, 1))
        dir_v = np.cos(lift) * (dir_sign * h_v) + np.sin(lift) * r_v
        if z_escape_bias > 0.0:
            if is_circular:
                dir_v += z_escape_bias * r_v
            else:
                z_side = np.where(r_v[:, 2] >= 0.0, 1.0, -1.0)
                dir_v[:, 2] += z_escape_bias * z_side
        dir_v /= np.maximum(np.linalg.norm(dir_v, axis=1, keepdims=True), 1e-12)

        p0 = points_m[cand_idx] + (0.95 * rad_i[:, None]) * r_v
        fib_len = ((length_mm * 0.001) * rng.uniform(0.45, 1.05, size=(m, 1))).astype(np.float64)
        bend_r = rng.uniform(-0.05, 0.20 + 0.12 * high_fuzz, size=(m, 1))
        bend_c = rng.uniform(-0.18, 0.18, size=(m, 1))
        bend_v = bend_r * r_v + bend_c * c_v
        if z_escape_bias > 0.0 and not is_circular:
            z_side = np.where(r_v[:, 2] >= 0.0, 1.0, -1.0)
            bend_v[:, 2] += 0.10 * high_fuzz * z_side

        p_tip = p0 + fib_len * dir_v + fib_len * bend_v

        # Filter 2: forbid fibers from dipping downward into valleys below their emission root.
        if is_circular:
            no_dip = np.einsum("ij,ij->i", p_tip - p0, r_v) >= (-0.12 * avg_rad)
        elif include_back_side:
            z_side = np.where(r_v[:, 2] >= 0.0, 1.0, -1.0)
            no_dip = (p_tip[:, 2] - p0[:, 2]) * z_side >= (-0.12 * avg_rad)
        else:
            no_dip = p_tip[:, 2] >= (p0[:, 2] - 0.12 * avg_rad)
        if not np.any(no_dip):
            continue

        cand_idx = cand_idx[no_dip]
        p0 = p0[no_dip]
        dir_v = dir_v[no_dip]
        bend_v = bend_v[no_dip]
        fib_len = fib_len[no_dip]
        p_tip_f32 = p_tip[no_dip].astype(np.float32)

        # Filter 3: vectorized neighbor-penetration check in sub-blocks to keep memory tiny.
        m2 = p_tip_f32.shape[0]
        clear_mask = np.ones(m2, dtype=bool)
        sub_blk = 512
        for b0 in range(0, m2, sub_blk):
            b1 = min(m2, b0 + sub_blk)
            diff = p_tip_f32[b0:b1, None, :] - ref_pts[None, :, :]  # (B, R, 3)
            dist_sq = np.einsum("ijk,ijk->ij", diff, diff)
            far = np.abs(ref_orig_idx[None, :] - cand_idx[b0:b1, None]) > 8
            # Reject if tip penetrates a non-local yarn strand.
            too_close = far & (dist_sq < min_neighbor_dist_sq)
            clear_mask[b0:b1] = ~np.any(too_close, axis=1)

        if not np.any(clear_mask):
            continue

        p0_ok = p0[clear_mask].astype(np.float32)
        dir_ok = dir_v[clear_mask].astype(np.float32)
        bend_ok = bend_v[clear_mask].astype(np.float32)
        len_ok = fib_len[clear_mask].astype(np.float32)
        idx_ok = cand_idx[clear_mask]

        need = target_count - accepted_total
        if p0_ok.shape[0] > need:
            p0_ok = p0_ok[:need]
            dir_ok = dir_ok[:need]
            bend_ok = bend_ok[:need]
            len_ok = len_ok[:need]
            idx_ok = idx_ok[:need]

        # Build smooth 5-point gentle arc: (K, 5, 3)
        s1 = s_vals[None, :, None]
        s2 = (s_vals * s_vals)[None, :, None]
        curves_blk = (
            p0_ok[:, None, :]
            + (s1 * len_ok[:, None, :]) * dir_ok[:, None, :]
            + (s2 * len_ok[:, None, :]) * bend_ok[:, None, :]
        )
        accepted_chunks.append(curves_blk.reshape(-1, 3))
        accepted_idx_chunks.append(idx_ok)
        accepted_total += p0_ok.shape[0]

    if accepted_total == 0:
        return None, 0

    curves_data = bpy.data.hair_curves.new("KEITO_Stray_Fibers")
    curves_data.add_curves([pts_per_curve] * accepted_total)

    pos_all = np.concatenate(accepted_chunks, axis=0)
    curves_data.attributes["position"].data.foreach_set("vector", pos_all.ravel())

    rad_attr = curves_data.attributes.new(name="radius", type="FLOAT", domain="POINT")
    rad_all = np.tile(profile_radii, accepted_total)
    rad_attr.data.foreach_set("value", rad_all)

    color_cfg = yarn_dict.get("color", {})
    if color_cfg.get("pattern") == "gradient" and vis_arc_mm is not None:
        all_idx = np.concatenate(accepted_idx_chunks, axis=0)
        fib_rgb = _evaluate_gradient_linear_rgb(vis_arc_mm[all_idx], color_cfg)
        # Softly lift toward white for backlit translucent halo without washing out dye hues.
        lift = 0.28 + 0.08 * high_fuzz
        fib_lifted = np.clip((1.0 - lift) * fib_rgb + lift, 0.0, 1.0).astype(np.float32)
        fib_rgba = np.concatenate(
            [fib_lifted, np.ones((accepted_total, 1), dtype=np.float32)], axis=-1
        )
        col_attr = curves_data.attributes.new(
            name="fiber_color", type="FLOAT_COLOR", domain="CURVE"
        )
        col_attr.data.foreach_set("color", fib_rgba.ravel())

    fuzz_mat = _build_fuzz_material(yarn_dict)
    curves_data.materials.append(fuzz_mat)

    fuzz_obj = bpy.data.objects.new("KEITO_Stray_Fibers", curves_data)
    bpy.context.scene.collection.objects.link(fuzz_obj)
    return fuzz_obj, accepted_total


def _point_object_at(
    obj: bpy.types.Object,
    target: Vector,
    *,
    world_up: Vector | None = None,
) -> None:
    direction = target - obj.location
    if world_up is None:
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return
    forward = direction.normalized()
    right = forward.cross(world_up)
    if right.length < 1e-6:
        right = Vector((1.0, 0.0, 0.0))
    else:
        right.normalize()
    up = right.cross(forward).normalized()
    rot_mat = Matrix((right, up, -forward)).transposed()
    obj.rotation_euler = rot_mat.to_euler()


def _setup_studio_lighting_and_backdrop(
    scene: bpy.types.Scene,
    core_center: Vector,
    core_w: float,
    core_h: float,
    z_min_all: float,
    *,
    is_circular: bool = False,
) -> tuple[bpy.types.Object, list[bpy.types.Object]]:
    diag = max(math.hypot(core_w, core_h), 0.02)
    scale_sq = (diag / 0.08) ** 2

    # Dark warm-neutral world environment (subtle ambient fill).
    world = bpy.data.worlds.new("KEITO_World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.04, 0.042, 0.048, 1.0)
        bg.inputs["Strength"].default_value = 0.22 if is_circular else 0.14
    scene.world = world

    # Matte neutral charcoal studio backdrop plane behind the swatch (or floor/wall for 3D hat).
    backdrop_z = (z_min_all - 0.65 * diag) if is_circular else (z_min_all - 0.004)
    bpy.ops.mesh.primitive_plane_add(
        size=max(core_w, core_h) * 8.0,
        location=(core_center.x, core_center.y, backdrop_z),
    )
    backdrop = bpy.context.active_object
    backdrop.name = "KEITO_Backdrop"
    bmat = bpy.data.materials.new("KEITO_Backdrop_Mat")
    bmat.use_nodes = True
    bbsdf = bmat.node_tree.nodes.get("Principled BSDF")
    if bbsdf is not None:
        bbsdf.inputs["Base Color"].default_value = (0.055, 0.058, 0.065, 1.0)
        bbsdf.inputs["Roughness"].default_value = 0.94
        if "Sheen Weight" in bbsdf.inputs:
            bbsdf.inputs["Sheen Weight"].default_value = 0.0
    backdrop.data.materials.append(bmat)

    lights: list[bpy.types.Object] = []

    def _add_area_light(
        name: str,
        pos: tuple[float, float, float],
        energy: float,
        size: float,
        color: tuple[float, float, float],
    ) -> None:
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy * scale_sq
        ldata.size = size * diag
        ldata.color = color
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        lobj.location = Vector(pos)
        scene.collection.objects.link(lobj)
        _point_object_at(lobj, core_center)
        lights.append(lobj)

    # 1. Key light: upper-left ~42 deg oblique for crisp Aran cable & rib relief shadows.
    _add_area_light(
        "Key_Light",
        (core_center.x - 0.90 * diag, core_center.y + 0.78 * diag, core_center.z + 0.95 * diag),
        energy=0.28,
        size=0.38,
        color=(1.0, 0.96, 0.91),
    )
    # 2. Rim light: low grazing back-right angle to illuminate translucent fuzz halo.
    _add_area_light(
        "Rim_Light",
        (core_center.x + 1.05 * diag, core_center.y + 0.62 * diag, core_center.z + 0.22 * diag),
        energy=0.22,
        size=0.32,
        color=(0.94, 0.97, 1.0),
    )
    # 3. Fill light: broad soft light from lower-right to lift deep shadows gently.
    _add_area_light(
        "Fill_Light",
        (core_center.x + 0.75 * diag, core_center.y - 0.80 * diag, core_center.z + 0.95 * diag),
        energy=0.065,
        size=0.95,
        color=(0.94, 0.96, 1.0),
    )
    return backdrop, lights


def _move_objects_to_collection(
    scene: bpy.types.Scene,
    name: str,
    objects: list[bpy.types.Object],
) -> bpy.types.Collection:
    col = bpy.data.collections.new(name)
    scene.collection.children.link(col)
    for obj in objects:
        for existing in list(obj.users_collection):
            existing.objects.unlink(obj)
        col.objects.link(obj)
    return col


def _setup_halo_view_layers_and_compositor(
    scene: bpy.types.Scene,
    *,
    body_objs: list[bpy.types.Object],
    fuzz_obj: bpy.types.Object,
    backdrop_obj: bpy.types.Object,
    light_objs: list[bpy.types.Object],
    yarn_dict: dict[str, Any],
    render_width: int,
) -> None:
    """Split scene into BodyLayer + holdout FuzzLayer and composite a 2-stage Gaussian halo.

    - BodyLayer: crisp yarn tubes + studio backdrop + cast shadows + Object Index pass (ID=1).
    - FuzzLayer: ultra-fine stray fibers with BodyCollection holdout=True and transparent film
      (denoiser disabled so fine hairs survive cleanly into the 2D Gaussian blur).
    - Compositor: applies tight + wide Gaussian blur to FuzzLayer, attenuates blur slightly over
      the eroded yarn-tube interior so twist & shadow detail remain crisp, and Alpha-Overs the
      airy mohair halo around silhouettes and stitch gaps.
    """
    for obj in body_objs:
        obj.pass_index = 1
    backdrop_obj.pass_index = 0

    _move_objects_to_collection(scene, "BodyCollection", body_objs)
    _move_objects_to_collection(scene, "FuzzCollection", [fuzz_obj])
    _move_objects_to_collection(scene, "BackdropCollection", [backdrop_obj])
    _move_objects_to_collection(scene, "LightsCollection", light_objs)

    scene.render.film_transparent = True

    # View Layer 1: BodyLayer (excludes FuzzCollection; emits IndexOB pass for core mask).
    body_vl = scene.view_layers[0]
    body_vl.name = "BodyLayer"
    body_vl.use_pass_object_index = True
    body_vl.cycles.use_denoising = True
    body_lc = body_vl.layer_collection.children
    body_lc["BodyCollection"].exclude = False
    body_lc["BodyCollection"].holdout = False
    body_lc["BackdropCollection"].exclude = False
    body_lc["LightsCollection"].exclude = False
    body_lc["FuzzCollection"].exclude = True

    # View Layer 2: FuzzLayer (BodyCollection holdout=True; Backdrop excluded; faster samples).
    fuzz_vl = scene.view_layers.new(name="FuzzLayer")
    fuzz_vl.cycles.use_denoising = False
    fuzz_vl.samples = max(16, int(scene.cycles.samples) // 2)
    fuzz_lc = fuzz_vl.layer_collection.children
    fuzz_lc["BodyCollection"].exclude = False
    fuzz_lc["BodyCollection"].holdout = True
    fuzz_lc["BackdropCollection"].exclude = True
    fuzz_lc["LightsCollection"].exclude = False
    fuzz_lc["FuzzCollection"].exclude = False

    # Build Compositor node graph.
    fuzz_cfg = yarn_dict.get("surface", {}).get("fuzz", {})
    density = float(fuzz_cfg.get("density", 0.5))
    length_mm = float(fuzz_cfg.get("length_mm", 2.5))
    high_fuzz = float(np.clip((density - 0.25) / 0.75, 0.0, 1.0))
    res_scale = render_width / 1024.0

    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()

    rl_body = nt.nodes.new("CompositorNodeRLayers")
    rl_body.layer = "BodyLayer"
    rl_body.location = (-800, 260)

    rl_fuzz = nt.nodes.new("CompositorNodeRLayers")
    rl_fuzz.layer = "FuzzLayer"
    rl_fuzz.location = (-800, -180)

    # 1. Core-interior attenuation mask from BodyLayer IndexOB (1 on yarn body, 0 on gaps/bg).
    id_mask = nt.nodes.new("CompositorNodeIDMask")
    id_mask.index = 1
    id_mask.use_antialiasing = True
    id_mask.location = (-520, 420)
    nt.links.new(rl_body.outputs["IndexOB"], id_mask.inputs["ID value"])

    erode = nt.nodes.new("CompositorNodeDilateErode")
    erode.mode = "DISTANCE"
    erode.distance = -max(2, int(round(5.0 * res_scale)))
    erode.location = (-320, 420)
    nt.links.new(id_mask.outputs["Alpha"], erode.inputs["Mask"])

    core_soft = nt.nodes.new("CompositorNodeBlur")
    core_soft.filter_type = "GAUSS"
    core_blur_px = max(2, int(round(5.0 * res_scale)))
    core_soft.size_x = core_blur_px
    core_soft.size_y = core_blur_px
    core_soft.location = (-120, 420)
    nt.links.new(erode.outputs["Mask"], core_soft.inputs["Image"])

    core_damp = nt.nodes.new("CompositorNodeMath")
    core_damp.operation = "MULTIPLY"
    core_damp.inputs[1].default_value = 0.72
    core_damp.location = (80, 420)
    nt.links.new(core_soft.outputs["Image"], core_damp.inputs[0])

    atten_mask = nt.nodes.new("CompositorNodeMath")
    atten_mask.operation = "SUBTRACT"
    atten_mask.use_clamp = True
    atten_mask.inputs[0].default_value = 1.0
    atten_mask.location = (260, 420)
    nt.links.new(core_damp.outputs["Value"], atten_mask.inputs[1])

    # 2. Helper building a premultiplied blurred halo layer with core attenuation.
    def _build_halo_pass(
        blur_px: int,
        gain: float,
        max_alpha: float,
        y_pos: int,
    ) -> bpy.types.Node:
        blur_n = nt.nodes.new("CompositorNodeBlur")
        blur_n.filter_type = "GAUSS"
        blur_n.size_x = blur_px
        blur_n.size_y = blur_px
        blur_n.location = (-480, y_pos)
        nt.links.new(rl_fuzz.outputs["Image"], blur_n.inputs["Image"])

        unpremul = nt.nodes.new("CompositorNodePremulKey")
        unpremul.mapping = "PREMUL_TO_STRAIGHT"
        unpremul.location = (-260, y_pos + 60)
        nt.links.new(blur_n.outputs["Image"], unpremul.inputs["Image"])

        sep = nt.nodes.new("CompositorNodeSeparateColor")
        sep.location = (-260, y_pos - 90)
        nt.links.new(blur_n.outputs["Image"], sep.inputs["Image"])

        mul_gain = nt.nodes.new("CompositorNodeMath")
        mul_gain.operation = "MULTIPLY"
        mul_gain.inputs[1].default_value = gain
        mul_gain.location = (-60, y_pos - 90)
        nt.links.new(sep.outputs["Alpha"], mul_gain.inputs[0])

        mul_atten = nt.nodes.new("CompositorNodeMath")
        mul_atten.operation = "MULTIPLY"
        mul_atten.location = (120, y_pos - 90)
        nt.links.new(mul_gain.outputs["Value"], mul_atten.inputs[0])
        nt.links.new(atten_mask.outputs["Value"], mul_atten.inputs[1])

        clamp_a = nt.nodes.new("CompositorNodeMath")
        clamp_a.operation = "MINIMUM"
        clamp_a.use_clamp = True
        clamp_a.inputs[1].default_value = max_alpha
        clamp_a.location = (300, y_pos - 90)
        nt.links.new(mul_atten.outputs["Value"], clamp_a.inputs[0])

        set_a = nt.nodes.new("CompositorNodeSetAlpha")
        set_a.mode = "APPLY"
        set_a.location = (480, y_pos)
        nt.links.new(unpremul.outputs["Image"], set_a.inputs["Image"])
        nt.links.new(clamp_a.outputs["Value"], set_a.inputs["Alpha"])
        return set_a

    large_px = max(6, int(round((4.5 + 2.6 * length_mm) * res_scale)))
    small_px = max(3, int(round(4.0 * res_scale)))

    halo_large = _build_halo_pass(
        blur_px=large_px,
        gain=1.9 + 2.8 * high_fuzz,
        max_alpha=0.44,
        y_pos=-120,
    )
    halo_small = _build_halo_pass(
        blur_px=small_px,
        gain=0.85 + 1.15 * high_fuzz,
        max_alpha=0.45,
        y_pos=-420,
    )

    # 3. Alpha-Over wide airy halo then soft inner velvet veil onto crisp BodyLayer.
    over_wide = nt.nodes.new("CompositorNodeAlphaOver")
    over_wide.location = (740, 120)
    nt.links.new(rl_body.outputs["Image"], over_wide.inputs[1])
    nt.links.new(halo_large.outputs["Image"], over_wide.inputs[2])

    over_final = nt.nodes.new("CompositorNodeAlphaOver")
    over_final.location = (940, 60)
    nt.links.new(over_wide.outputs["Image"], over_final.inputs[1])
    nt.links.new(halo_small.outputs["Image"], over_final.inputs[2])

    comp_out = nt.nodes.new("CompositorNodeComposite")
    comp_out.location = (1160, 60)
    nt.links.new(over_final.outputs["Image"], comp_out.inputs["Image"])


def _orient_studio_rig_for_view(
    backdrop_obj: bpy.types.Object,
    light_objs: list[bpy.types.Object],
    core_center: Vector,
    diag: float,
    *,
    view_fwd: Vector,
    view_up: Vector,
    backdrop_dist: float,
) -> None:
    """Re-orient studio 3-point lighting and matte backdrop for any viewing hemisphere.

    Ensures back (-Z) and top (+Y) views receive identical 42-deg oblique relief lighting
    instead of dark backlit silhouettes, and moves the backdrop cleanly behind the subject.
    """
    fwd = view_fwd.normalized()
    up = (view_up - fwd * view_up.dot(fwd)).normalized()
    right = up.cross(fwd).normalized()

    # Backdrop plane lies perpendicular to `fwd`, positioned behind `core_center`.
    backdrop_obj.location = core_center - fwd * backdrop_dist
    backdrop_obj.rotation_euler = Matrix((right, up, fwd)).transposed().to_euler()

    # Reposition Key, Rim, and Fill lights in the camera's local (right, up, fwd) basis.
    light_offsets = {
        "Key_Light": (-0.90, +0.78, +0.95),
        "Rim_Light": (+1.05, +0.62, +0.22),
        "Fill_Light": (+0.75, -0.80, +0.95),
    }
    for lobj in light_objs:
        ox, oy, oz = light_offsets.get(lobj.name, (0.0, 0.5, 1.0))
        lobj.location = core_center + (right * ox + up * oy + fwd * oz) * diag
        _point_object_at(lobj, core_center)


def _render_views(
    scene: bpy.types.Scene,
    core_center: Vector,
    core_w: float,
    core_h: float,
    *,
    core_d: float = 0.0,
    z_min_all: float = -0.01,
    z_max_all: float = 0.01,
    y_min_all: float = -0.01,
    backdrop_obj: bpy.types.Object,
    light_objs: list[bpy.types.Object],
    is_circular: bool = False,
    has_finished_edges: bool = False,
    output_front: str | None,
    output_angled: str | None,
    output_back: str | None = None,
    output_top: str | None = None,
    render_width: int,
    margin_ratio: float,
    pitch_x_m: float | None = None,
    pitch_y_m: float | None = None,
) -> dict[str, float]:
    timings: dict[str, float] = {}
    diag = max(math.sqrt(core_w * core_w + core_h * core_h + core_d * core_d), 0.02)
    rig_diag = max(math.hypot(core_w, core_h), 0.02)

    if is_circular:
        # 3D cylinder / beanie framing: generous breathing margin so full silhouette & crown fit!
        margin_x = max(0.14 * core_w, 0.008)
        margin_y = max(0.14 * core_h, 0.008)
    elif has_finished_edges:
        # Finished flat piece (cast-on / bind-off): frame full silhouette cleanly.
        margin_x = max(0.09 * core_w, (1.0 * pitch_x_m) if pitch_x_m else 0.006)
        margin_y = max(0.09 * core_h, (1.0 * pitch_y_m) if pitch_y_m else 0.006)
    else:
        # Cap front ortho margin at ~0.75 stitch pitch so large swatches (40x30 ~ 64x64)
        # stay framed cleanly on the core patch without exposing outer pinned boundary rows/cols.
        margin_x = margin_ratio * core_w
        margin_y = margin_ratio * core_h
        if pitch_x_m is not None and pitch_x_m > 0.0:
            margin_x = min(margin_x, 0.75 * pitch_x_m)
        if pitch_y_m is not None and pitch_y_m > 0.0:
            margin_y = min(margin_y, 0.75 * pitch_y_m)

    view_w = core_w + 2.0 * margin_x
    view_h = core_h + 2.0 * margin_y
    aspect = view_h / max(view_w, 1e-6)
    res_x = int(render_width)
    res_y = max(128, int(round(res_x * min(max(aspect, 0.45), 1.45))) // 2 * 2)

    front_backdrop_dist = (
        abs(z_min_all) + 0.65 * rig_diag if is_circular else abs(z_min_all) + 0.004
    )
    back_backdrop_dist = abs(z_max_all) + 0.65 * rig_diag if is_circular else abs(z_max_all) + 0.004
    top_backdrop_dist = abs(y_min_all) + 0.65 * rig_diag

    def _compute_front_persp_dist() -> float:
        half_hfov = math.atan(18.0 / 65.0)
        half_vfov = math.atan((18.0 * (res_y / res_x)) / 65.0)
        dist_w = (0.5 * view_w) / math.tan(half_hfov) + 0.5 * core_d
        dist_h = (0.5 * view_h) / math.tan(half_vfov) + 0.5 * core_d
        return max(dist_w, dist_h) * 1.06

    if output_front:
        _orient_studio_rig_for_view(
            backdrop_obj,
            light_objs,
            core_center,
            rig_diag,
            view_fwd=Vector((0.0, 0.0, 1.0)),
            view_up=Vector((0.0, 1.0, 0.0)),
            backdrop_dist=front_backdrop_dist,
        )
        cam_data = bpy.data.cameras.new("Cam_Front_Ortho")
        if is_circular:
            cam_data.type = "PERSP"
            cam_data.lens = 65.0
            cam_data.sensor_width = 36.0
            cam_data.sensor_fit = "HORIZONTAL"
            cam_data.clip_start = 0.001
            cam_data.clip_end = 10.0
            front_dist = _compute_front_persp_dist()
            cam_loc = Vector((core_center.x, core_center.y, core_center.z + front_dist))
        else:
            cam_data.type = "ORTHO"
            cam_data.sensor_fit = "HORIZONTAL"
            cam_data.ortho_scale = view_w
            cam_data.clip_start = 0.001
            cam_data.clip_end = 10.0
            cam_loc = Vector((core_center.x, core_center.y, core_center.z + 1.5 * diag))

        cam_obj = bpy.data.objects.new("Cam_Front_Ortho", cam_data)
        cam_obj.location = cam_loc
        scene.collection.objects.link(cam_obj)
        _point_object_at(
            cam_obj,
            core_center,
            world_up=Vector((0.0, 1.0, 0.0)) if is_circular else None,
        )

        scene.camera = cam_obj
        scene.render.resolution_x = res_x
        scene.render.resolution_y = res_y
        scene.render.resolution_percentage = 100
        scene.render.filepath = str(Path(output_front).resolve())

        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        timings["front_seconds"] = round(time.perf_counter() - t0, 3)

    if output_angled:
        _orient_studio_rig_for_view(
            backdrop_obj,
            light_objs,
            core_center,
            rig_diag,
            view_fwd=Vector((0.0, 0.0, 1.0)),
            view_up=Vector((0.0, 1.0, 0.0)),
            backdrop_dist=front_backdrop_dist,
        )
        cam_data = bpy.data.cameras.new("Cam_Angled_Persp")
        cam_data.type = "PERSP"
        cam_data.lens = 55.0
        cam_data.sensor_width = 36.0
        cam_data.sensor_fit = "HORIZONTAL"
        cam_data.clip_start = 0.001
        cam_data.clip_end = 10.0

        if is_circular:
            # Elevated 3/4 top-down view (elevation ~32 deg, azimuth ~24 deg) with World +Y up,
            # showcasing BOTH the vertical rib/body stitches AND the gathered crown decrease lines!
            cam_dir = Vector((0.35, 0.54, 0.76)).normalized()
            half_hfov = math.atan(18.0 / 55.0)
            dist = (0.56 * diag) / math.tan(half_hfov)
            angled_res_y = max(128, int(round(res_x * min(max(aspect, 0.85), 1.15))) // 2 * 2)
        else:
            # Oblique 3/4 view (azimuth ~18 deg, elevation ~38 deg) showcasing 3D relief.
            cam_dir = Vector((0.30, -0.82, 0.96)).normalized()
            half_hfov = math.atan(18.0 / 55.0)
            dist = (0.58 * diag * (1.0 + 1.8 * margin_ratio)) / math.tan(half_hfov)
            angled_res_y = max(128, int(round(res_x * min(max(aspect, 0.65), 1.15))) // 2 * 2)

        cam_obj = bpy.data.objects.new("Cam_Angled_Persp", cam_data)
        cam_obj.location = core_center + cam_dir * dist
        scene.collection.objects.link(cam_obj)
        _point_object_at(
            cam_obj,
            core_center,
            world_up=Vector((0.0, 1.0, 0.0)) if is_circular else None,
        )

        scene.camera = cam_obj
        scene.render.resolution_x = res_x
        scene.render.resolution_y = angled_res_y
        scene.render.resolution_percentage = 100
        scene.render.filepath = str(Path(output_angled).resolve())

        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        timings["angled_seconds"] = round(time.perf_counter() - t0, 3)

    if output_back:
        _orient_studio_rig_for_view(
            backdrop_obj,
            light_objs,
            core_center,
            rig_diag,
            view_fwd=Vector((0.0, 0.0, -1.0)),
            view_up=Vector((0.0, 1.0, 0.0)),
            backdrop_dist=back_backdrop_dist,
        )
        cam_data = bpy.data.cameras.new("Cam_Back_View")
        if is_circular:
            cam_data.type = "PERSP"
            cam_data.lens = 65.0
            cam_data.sensor_width = 36.0
            cam_data.sensor_fit = "HORIZONTAL"
            cam_data.clip_start = 0.001
            cam_data.clip_end = 10.0
            back_dist = _compute_front_persp_dist()
            cam_loc = Vector((core_center.x, core_center.y, core_center.z - back_dist))
        else:
            cam_data.type = "ORTHO"
            cam_data.sensor_fit = "HORIZONTAL"
            cam_data.ortho_scale = view_w
            cam_data.clip_start = 0.001
            cam_data.clip_end = 10.0
            cam_loc = Vector((core_center.x, core_center.y, core_center.z - 1.5 * diag))

        cam_obj = bpy.data.objects.new("Cam_Back_View", cam_data)
        cam_obj.location = cam_loc
        scene.collection.objects.link(cam_obj)
        # World +Y up looking from -Z toward +Z mirrors horizontal left<->right identically to
        # flipping a real physical knitted swatch over in your hands.
        _point_object_at(cam_obj, core_center, world_up=Vector((0.0, 1.0, 0.0)))

        scene.camera = cam_obj
        scene.render.resolution_x = res_x
        scene.render.resolution_y = res_y
        scene.render.resolution_percentage = 100
        scene.render.filepath = str(Path(output_back).resolve())

        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        timings["back_seconds"] = round(time.perf_counter() - t0, 3)

    if output_top and is_circular:
        # Look straight down from +Y onto the hat crown / circular top ring, with -Z at top
        # of frame (so front +Z sits at bottom and right/left match front perspective).
        _orient_studio_rig_for_view(
            backdrop_obj,
            light_objs,
            core_center,
            rig_diag,
            view_fwd=Vector((0.0, 1.0, 0.0)),
            view_up=Vector((0.0, 0.0, -1.0)),
            backdrop_dist=top_backdrop_dist,
        )
        cam_data = bpy.data.cameras.new("Cam_Top_Crown")
        cam_data.type = "PERSP"
        cam_data.lens = 65.0
        cam_data.sensor_width = 36.0
        cam_data.sensor_fit = "HORIZONTAL"
        cam_data.clip_start = 0.001
        cam_data.clip_end = 10.0

        top_span = max(core_w, core_d, 0.02)
        top_view = top_span * 1.28
        half_fov = math.atan(18.0 / 65.0)
        top_dist = ((0.5 * top_view) / math.tan(half_fov) + 0.5 * core_h) * 1.06

        cam_obj = bpy.data.objects.new("Cam_Top_Crown", cam_data)
        cam_obj.location = Vector((core_center.x, core_center.y + top_dist, core_center.z))
        scene.collection.objects.link(cam_obj)
        _point_object_at(cam_obj, core_center, world_up=Vector((0.0, 0.0, -1.0)))

        scene.camera = cam_obj
        scene.render.resolution_x = res_x
        scene.render.resolution_y = res_x
        scene.render.resolution_percentage = 100
        scene.render.filepath = str(Path(output_top).resolve())

        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        timings["top_seconds"] = round(time.perf_counter() - t0, 3)

    return timings


def _export_glb(
    objects: list[bpy.types.Object],
    output_glb: str,
) -> float:
    out_path = Path(output_glb).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    if objects:
        bpy.context.view_layer.objects.active = objects[0]

    t0 = time.perf_counter()
    # KEITO coordinates are already right-handed +X width, +Y upright height, +Z front (RS),
    # which matches glTF 2.0 (+Y up, +Z front) directly; setting export_yup=False avoids
    # Blender's -90 deg X rotation that otherwise lays swatches flat on the floor.
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        use_selection=True,
        export_yup=False,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_draco_mesh_compression_enable=True,
        export_draco_mesh_compression_level=6,
        export_draco_position_quantization=12,
        export_draco_normal_quantization=10,
        export_draco_texcoord_quantization=12,
        export_animations=False,
    )
    return round(time.perf_counter() - t0, 3)


def run_from_manifest(manifest_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cache = json.loads(Path(manifest["cache_json"]).read_text(encoding="utf-8"))
    settings = manifest.get("render_settings", {})

    _clear_scene()
    scene = bpy.context.scene

    points_mm_raw = np.asarray(cache["points"], dtype=np.float64)
    points_m = points_mm_raw * 0.001
    radii_m = np.asarray(cache["radii_mm"], dtype=np.float64) * 0.001
    arc_lengths_mm = np.asarray(cache["arc_lengths_mm"], dtype=np.float64)
    is_dummy = np.asarray(cache["is_dummy"], dtype=bool)
    is_pinned = np.asarray(cache["is_pinned"], dtype=bool)
    vis_arc_mm = _compute_visible_arc_lengths_mm(points_mm_raw, is_dummy)
    estimated_yarn_length_m = (
        round(float(vis_arc_mm[-1]) / 1000.0, 3) if vis_arc_mm.size > 0 else 0.0
    )

    # Center coordinates on core patch XY so GLB origin sits cleanly at swatch center.
    core_mask = ~is_dummy
    core_pts = points_m[core_mask] if np.any(core_mask) else points_m
    cx = float(0.5 * (np.min(core_pts[:, 0]) + np.max(core_pts[:, 0])))
    cy = float(0.5 * (np.min(core_pts[:, 1]) + np.max(core_pts[:, 1])))
    cz = float(0.5 * (np.min(core_pts[:, 2]) + np.max(core_pts[:, 2])))

    shift = np.array([cx, cy, cz], dtype=np.float64)
    points_m = points_m - shift
    core_pts = core_pts - shift

    core_w = float(np.max(core_pts[:, 0]) - np.min(core_pts[:, 0]))
    core_h = float(np.max(core_pts[:, 1]) - np.min(core_pts[:, 1]))
    core_d = float(np.max(core_pts[:, 2]) - np.min(core_pts[:, 2]))
    is_circular = str(cache.get("knitting_mode", "flat")) == "circular"
    bottom_edge = str(cache.get("bottom_edge", "open"))
    top_edge = str(cache.get("top_edge", "open"))
    has_finished_edges = (not is_circular) and (bottom_edge != "open" or top_edge != "open")
    core_center = Vector((0.0, 0.0, 0.0))
    max_rad = float(np.max(radii_m))
    z_min_all = float(np.min(points_m[:, 2])) - max_rad
    z_max_all = float(np.max(points_m[:, 2])) + max_rad
    y_min_all = float(np.min(points_m[:, 1])) - max_rad

    yarn_dict = cache["yarn"]
    twist_pitch_mm = float(yarn_dict.get("surface", {}).get("twist", {}).get("pitch_mm", 8.0))
    yarn_radius_m = float(cache["yarn_radius_mm"]) * 0.001

    yarn_mat = _build_yarn_material(yarn_dict, manifest["albedo_png"], manifest["normal_png"])

    # Adjust bobble marker coordinates by the same centering shift.
    shifted_bobbles = []
    for m in cache.get("bobble_markers", []):
        bx, by, bz = m["position_mm"]
        shifted_bobbles.append(
            {
                **m,
                "position_mm": [bx - cx * 1000.0, by - cy * 1000.0, bz - cz * 1000.0],
            }
        )
    bobble_objs = _build_bobble_objects(
        shifted_bobbles,
        yarn_radius_m,
        yarn_mat,
        points_m=points_m,
        vis_arc_mm=vis_arc_mm,
        yarn_dict=yarn_dict,
    )

    result_report: dict[str, Any] = {
        "estimated_yarn_length_m": estimated_yarn_length_m,
    }

    # 1. Lightweight .glb export (trimmed to core + inner dummy support ring, no hair particles).
    output_glb = manifest.get("output_glb")
    if output_glb:
        glb_keep = ~is_pinned if np.any(~is_pinned) else np.ones(points_m.shape[0], dtype=bool)
        glb_stride = 2 if points_m.shape[0] > 5000 else 1
        glb_obj = _build_yarn_tube_object(
            "KEITO_Yarn_GLB",
            points_m,
            radii_m,
            arc_lengths_mm,
            glb_keep,
            np.zeros_like(glb_keep),
            twist_pitch_mm=twist_pitch_mm,
            radial_segments=int(settings.get("glb_radial_segments", 8)),
            stride=glb_stride,
            cap_ends=True,
            vis_arc_mm=vis_arc_mm,
            yarn_dict=yarn_dict,
        )
        glb_mat = _build_yarn_material(
            yarn_dict,
            manifest["albedo_png"],
            manifest["normal_png"],
            for_glb=True,
        )
        glb_obj.data.materials.append(glb_mat)
        for bobj in bobble_objs:
            if bobj.data.materials:
                bobj.data.materials[0] = glb_mat

        glb_sec = _export_glb([glb_obj, *bobble_objs], output_glb)
        result_report["glb_seconds"] = glb_sec
        result_report["glb_verts"] = len(glb_obj.data.vertices)
        result_report["glb_polys"] = len(glb_obj.data.polygons)
        result_report["glb_bytes"] = Path(output_glb).stat().st_size

        # Restore Cycles yarn material on bobbles and remove temporary GLB mesh/material.
        for bobj in bobble_objs:
            if bobj.data.materials:
                bobj.data.materials[0] = yarn_mat
        bpy.data.objects.remove(glb_obj, do_unlink=True)
        bpy.data.materials.remove(glb_mat, do_unlink=True)
        glb_img_tmp = bpy.data.images.get("KEITO_Albedo_GLB")
        if glb_img_tmp is not None:
            bpy.data.images.remove(glb_img_tmp, do_unlink=True)

    # 2. High-detail Cycles .webp renders (full continuous yarn + hair fuzz + studio lighting).
    output_front = manifest.get("output_front_webp")
    output_angled = manifest.get("output_angled_webp")
    output_back = manifest.get("output_back_webp")
    output_top = manifest.get("output_top_webp") if is_circular else None
    if any((output_front, output_angled, output_back, output_top)):
        chosen_backend = _configure_cycles(scene, settings)
        result_report["cycles_backend"] = chosen_backend

        full_keep = np.ones(points_m.shape[0], dtype=bool)
        fuzz_mask = ~is_pinned if np.any(~is_pinned) else full_keep
        cycles_obj = _build_yarn_tube_object(
            "KEITO_Yarn_Cycles",
            points_m,
            radii_m,
            arc_lengths_mm,
            full_keep,
            fuzz_mask,
            twist_pitch_mm=twist_pitch_mm,
            radial_segments=int(settings.get("cycles_radial_segments", 12)),
            stride=1,
            cap_ends=True,
            vis_arc_mm=vis_arc_mm,
            yarn_dict=yarn_dict,
        )
        cycles_obj.data.materials.append(yarn_mat)
        result_report["cycles_verts"] = len(cycles_obj.data.vertices)

        fuzz_enabled = bool(settings.get("enable_fuzz", True))
        fuzz_obj: bpy.types.Object | None = None
        if fuzz_enabled:
            fuzz_area = (
                (math.pi * max(core_w, core_d) * core_h) if is_circular else (core_w * core_h)
            )
            fuzz_obj, fuzz_count = _build_stray_fiber_curves(
                points_m,
                radii_m,
                is_pinned,
                yarn_dict,
                fuzz_area,
                is_circular=is_circular,
                vis_arc_mm=vis_arc_mm,
                include_back_side=bool(output_back),
            )
            result_report["fuzz_applied"] = fuzz_obj is not None
            result_report["fuzz_count"] = fuzz_count
        else:
            result_report["fuzz_applied"] = False
            result_report["fuzz_count"] = 0

        backdrop_obj, light_objs = _setup_studio_lighting_and_backdrop(
            scene, core_center, core_w, core_h, z_min_all, is_circular=is_circular
        )

        # Activate 2-ViewLayer + Compositor Gaussian Halo only for high-fuzz brushed yarns
        # (density > 0.25); sleek straight yarns keep fast single-layer rendering unchanged.
        fuzz_density = float(yarn_dict.get("surface", {}).get("fuzz", {}).get("density", 0.0))
        use_halo_compositor = fuzz_obj is not None and fuzz_density > 0.25
        result_report["halo_compositor_used"] = use_halo_compositor
        if use_halo_compositor:
            assert fuzz_obj is not None
            _setup_halo_view_layers_and_compositor(
                scene,
                body_objs=[cycles_obj, *bobble_objs],
                fuzz_obj=fuzz_obj,
                backdrop_obj=backdrop_obj,
                light_objs=light_objs,
                yarn_dict=yarn_dict,
                render_width=int(settings.get("width", 1024)),
            )

        pitch_x_m = float(cache.get("pitch_x", 0.0)) * 0.001 or None
        pitch_y_m = float(cache.get("pitch_y", 0.0)) * 0.001 or None
        timings = _render_views(
            scene,
            core_center,
            core_w,
            core_h,
            core_d=core_d,
            z_min_all=z_min_all,
            z_max_all=z_max_all,
            y_min_all=y_min_all,
            backdrop_obj=backdrop_obj,
            light_objs=light_objs,
            is_circular=is_circular,
            has_finished_edges=has_finished_edges,
            output_front=output_front,
            output_angled=output_angled,
            output_back=output_back,
            output_top=output_top,
            render_width=int(settings.get("width", 1024)),
            margin_ratio=float(settings.get("margin_ratio", 0.06)),
            pitch_x_m=pitch_x_m,
            pitch_y_m=pitch_y_m,
        )
        result_report.update(timings)

        if output_front and Path(output_front).exists():
            result_report["front_bytes"] = Path(output_front).stat().st_size
        if output_angled and Path(output_angled).exists():
            result_report["angled_bytes"] = Path(output_angled).stat().st_size
        if output_back and Path(output_back).exists():
            result_report["back_bytes"] = Path(output_back).stat().st_size
        if output_top and Path(output_top).exists():
            result_report["top_bytes"] = Path(output_top).stat().st_size

    report_path = manifest.get("report_json")
    if report_path:
        Path(report_path).write_text(json.dumps(result_report, indent=2), encoding="utf-8")
    print("KEITO_BLENDER_RESULT:" + json.dumps(result_report))


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    script_args = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser(description="KEITO Headless Blender 4.2 renderer")
    parser.add_argument("--manifest", type=Path, required=True, help="Input render manifest JSON")
    return parser.parse_args(script_args)


if __name__ == "__main__":
    args = _parse_args()
    run_from_manifest(args.manifest)
