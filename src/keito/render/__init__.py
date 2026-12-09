"""Rendering, texture synthesis, Blender runner, catalog, and interactive debugging."""

from keito.render.blender_runner import (
    BLENDER_SCRIPT_PATH,
    BatchComparisonResult,
    BatchYarnResult,
    BlenderRenderError,
    RenderConfig,
    RenderOutput,
    render_relaxed_cache,
    resolve_blender_executable,
    run_batch_comparison,
)
from keito.render.catalog import CatalogEntry, write_comparison_catalog
from keito.render.debug_plot import (
    build_relaxed_figure,
    build_topology_figure,
    export_relaxed_html,
    export_topology_html,
)
from keito.render.textures import (
    GeneratedYarnTextures,
    encode_rgb_png_bytes,
    generate_yarn_textures,
    write_rgb_png,
)

__all__ = [
    "BLENDER_SCRIPT_PATH",
    "BatchComparisonResult",
    "BatchYarnResult",
    "BlenderRenderError",
    "CatalogEntry",
    "GeneratedYarnTextures",
    "RenderConfig",
    "RenderOutput",
    "build_relaxed_figure",
    "build_topology_figure",
    "encode_rgb_png_bytes",
    "export_relaxed_html",
    "export_topology_html",
    "generate_yarn_textures",
    "render_relaxed_cache",
    "resolve_blender_executable",
    "run_batch_comparison",
    "write_comparison_catalog",
    "write_rgb_png",
]
