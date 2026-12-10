"""CLI entrypoint for KEITO."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from keito.logging_utils import ProgressCallback, make_stderr_logger
from keito.models.yarn import YarnConfig
from keito.parsers import PatchParseError, YarnConfigError, load_yarn_file, parse_patch_file
from keito.render import (
    BlenderRenderError,
    RenderConfig,
    export_relaxed_html,
    export_topology_html,
    render_relaxed_cache,
    run_batch_comparison,
)
from keito.services import RecipeImages, RecipePdfConfig, write_recipe_pdf
from keito.solver import RelaxedPatchCache, SolverConfig, build_relaxed_cache, relax_patch
from keito.topology import TopologyConfig, generate_topology, inspect_topology


def _resolve_progress_callback(args: argparse.Namespace) -> ProgressCallback | None:
    if bool(getattr(args, "debug", False)):
        return make_stderr_logger(include_debug=True)
    return None


def _cmd_validate(args: argparse.Namespace) -> int:
    exit_code = 0
    for patch_path in args.patch:
        try:
            patch = parse_patch_file(patch_path)
            print(
                f"OK  patch {patch_path}: {patch.num_rows} rows x {patch.num_cols} cols "
                f"(delimiter={patch.delimiter!r})"
            )
        except (PatchParseError, OSError) as exc:
            print(f"ERR patch {patch_path}:\n{exc}", file=sys.stderr)
            exit_code = 1

    for yarn_path in args.yarn:
        try:
            yarn = load_yarn_file(yarn_path)
            ng = yarn.normalized_gauge
            print(
                f"OK  yarn  {yarn_path}: '{yarn.name}' "
                f"(pattern={yarn.color.pattern}, d={yarn.thickness.diameter_mm:.2f}mm, "
                f"loop_ratio={ng.loop_length_ratio:.2f}, aspect={ng.aspect_ratio:.2f})"
            )
        except YarnConfigError as exc:
            print(f"ERR yarn  {yarn_path}:\n{exc}", file=sys.stderr)
            exit_code = 1

    if not args.patch and not args.yarn:
        print("Specify at least one --patch or --yarn file to validate.", file=sys.stderr)
        return 2
    return exit_code


def _cmd_debug_topology(args: argparse.Namespace) -> int:
    try:
        patch = parse_patch_file(args.patch)
        yarn = load_yarn_file(args.yarn)
    except (PatchParseError, YarnConfigError, OSError) as exc:
        print(f"ERR: {exc}", file=sys.stderr)
        return 1

    cfg = TopologyConfig(
        pad_left=args.pad,
        pad_right=args.pad,
        pad_bottom=args.pad,
        pad_top=args.pad,
        border_style=args.border_style,
    )
    on_progress = _resolve_progress_callback(args)
    topo = generate_topology(patch, yarn, cfg, on_progress=on_progress)
    diag = inspect_topology(topo)

    out_path = args.out or (
        Path("outputs") / "debug_topology" / f"{patch.name or 'patch'}__{yarn.id or 'yarn'}.html"
    )
    saved = export_topology_html(topo, out_path)
    min_dist_r = diag.min_non_adjacent_distance_mm / topo.yarn_radius_mm
    print(
        f"OK  topology -> {saved}\n"
        f"    patch={topo.orig_rows}x{topo.orig_cols} "
        f"(padded={topo.padded_rows}x{topo.padded_cols}, border={cfg.border_style})\n"
        f"    scale: pitch_x={topo.pitch_x:.2f}mm, pitch_y={topo.pitch_y:.2f}mm, "
        f"depth_z={topo.depth_z:.2f}mm (r={topo.yarn_radius_mm:.2f}mm)\n"
        f"    points={diag.num_points}, seg_len=[{diag.min_segment_length_mm:.2f}, "
        f"{diag.max_segment_length_mm:.2f}]mm, total={diag.total_length_mm:.1f}mm\n"
        f"    min_non_adjacent_dist={diag.min_non_adjacent_distance_mm:.3f}mm "
        f"({min_dist_r:.2f}r)"
    )
    return 0


def _cmd_relax(args: argparse.Namespace) -> int:
    try:
        patch = parse_patch_file(args.patch)
        yarn = load_yarn_file(args.yarn)
    except (PatchParseError, YarnConfigError, OSError) as exc:
        print(f"ERR: {exc}", file=sys.stderr)
        return 1

    topo_cfg = TopologyConfig(
        pad_left=args.pad,
        pad_right=args.pad,
        pad_bottom=args.pad,
        pad_top=args.pad,
        border_style=args.border_style,
    )
    sol_cfg = SolverConfig(
        device=args.device,
        iterations=args.iterations,
    )
    on_progress = _resolve_progress_callback(args)
    _, result = relax_patch(
        patch,
        yarn,
        topology_config=topo_cfg,
        solver_config=sol_cfg,
        on_progress=on_progress,
    )
    cache = build_relaxed_cache(patch, yarn, result, topology_config=topo_cfg)

    stem = f"{patch.name or 'patch'}__{yarn.id or 'yarn'}"
    json_path = args.out_json or (Path("outputs") / "cache" / f"{stem}.json")
    saved_json = cache.to_json_file(json_path)

    saved_html: Path | None = None
    if not args.no_html:
        html_path = args.out_html or (Path("outputs") / "debug_relaxed" / f"{stem}.html")
        saved_html = export_relaxed_html(cache, html_path)

    m = cache.metrics
    print(
        f"OK  relaxed -> {saved_json}" + (f" | html -> {saved_html}" if saved_html else "") + "\n"
        f"    device={m.device}, iters={m.iterations}, time={m.elapsed_seconds:.2f}s, "
        f"points={m.num_points}, yarn_length={cache.estimated_yarn_length_m:.2f}m\n"
        f"    min_dist: {m.initial_min_dist_mm:.3f}mm ({m.initial_min_dist_r:.2f}r) -> "
        f"{m.final_min_dist_mm:.3f}mm ({m.final_min_dist_r:.2f}r)\n"
        f"    core width: {m.core_width_initial_mm:.2f}mm -> {m.core_width_relaxed_mm:.2f}mm "
        f"(draw-in {m.core_draw_in_ratio * 100:+.2f}%)\n"
        f"    core Z-thick: {m.core_z_thickness_initial_mm:.2f}mm -> "
        f"{m.core_z_thickness_relaxed_mm:.2f}mm "
        f"(std {m.core_z_std_initial_mm:.2f} -> {m.core_z_std_relaxed_mm:.2f}mm)"
    )
    return 0


def _fmt_size(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "-"
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f}MB"
    return f"{num_bytes / 1024:.1f}KB"


def _cmd_render(args: argparse.Namespace) -> int:
    on_progress = _resolve_progress_callback(args)
    try:
        if args.cache is not None:
            cache = RelaxedPatchCache.from_json_file(args.cache)
            if args.yarn is not None:
                yarn = load_yarn_file(args.yarn)
                if yarn.physics_cache_key() == cache.yarn_physics_cache_key:
                    cache = cache.reskin_with_yarn(yarn)
                else:
                    raise ValueError(
                        "Provided --yarn has incompatible physics_cache_key for --cache; "
                        "pass --patch instead to re-run physics relaxation."
                    )
            else:
                yarn = YarnConfig.model_validate(cache.yarn)
            relax_sec = 0.0
        else:
            if args.patch is None or args.yarn is None:
                print("Specify either --cache OR both --patch and --yarn.", file=sys.stderr)
                return 2
            patch = parse_patch_file(args.patch)
            yarn = load_yarn_file(args.yarn)
            topo_cfg = TopologyConfig(
                pad_left=args.pad,
                pad_right=args.pad,
                pad_bottom=args.pad,
                pad_top=args.pad,
                border_style=args.border_style,
            )
            sol_cfg = SolverConfig(device=args.device, iterations=args.iterations)
            _, result = relax_patch(
                patch,
                yarn,
                topology_config=topo_cfg,
                solver_config=sol_cfg,
                on_progress=on_progress,
            )
            cache = build_relaxed_cache(patch, yarn, result, topology_config=topo_cfg)
            relax_sec = result.metrics.elapsed_seconds

        out_dir = args.out_dir or (Path("outputs") / "renders")
        stem = f"{cache.patch_name or 'patch'}__{yarn.id or 'yarn'}"
        if args.cache is None:
            cache.to_json_file(out_dir / "cache" / f"{stem}.json")

        ren_cfg = RenderConfig(
            blender_executable=args.blender,
            width=args.width,
            samples=args.samples,
            enable_fuzz=not args.no_fuzz,
            export_glb=not args.no_glb,
            render_front=not args.no_front,
            render_angled=not args.no_angled,
            render_back=not args.no_back,
            render_top=not args.no_top,
            device=args.blender_device,
        )
        out = render_relaxed_cache(
            cache, yarn, out_dir, stem=stem, config=ren_cfg, on_progress=on_progress
        )
    except (PatchParseError, YarnConfigError, BlenderRenderError, ValueError, OSError) as exc:
        print(f"ERR: {exc}", file=sys.stderr)
        return 1

    yarn_len_m = (
        out.estimated_yarn_length_m
        if out.estimated_yarn_length_m is not None
        else cache.estimated_yarn_length_m
    )
    top_line = (
        f"    top   : {out.top_webp} ({_fmt_size(out.top_bytes)})\n"
        if out.top_webp is not None
        else ""
    )
    print(
        f"OK  render [{stem}] (relax={relax_sec:.2f}s, blender={out.total_seconds:.2f}s, "
        f"backend={out.cycles_backend or 'GLB'}, fuzz={out.fuzz_applied}, "
        f"yarn_length={yarn_len_m:.2f}m)\n"
        f"    front : {out.front_webp} ({_fmt_size(out.front_bytes)})\n"
        f"    angled: {out.angled_webp} ({_fmt_size(out.angled_bytes)})\n"
        f"    back  : {out.back_webp} ({_fmt_size(out.back_bytes)})\n"
        f"{top_line}"
        f"    glb   : {out.glb} ({_fmt_size(out.glb_bytes)})"
    )
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    try:
        patch = parse_patch_file(args.patch)
        yarn_paths: list[Path] = list(args.yarn)
        if args.yarn_dir is not None:
            yarn_paths.extend(
                sorted(
                    p
                    for p in args.yarn_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in (".yaml", ".yml", ".json")
                )
            )
        if not yarn_paths:
            print("Specify at least one --yarn file or --yarn-dir directory.", file=sys.stderr)
            return 2

        yarns = [load_yarn_file(p) for p in yarn_paths]
        out_dir = args.out_dir or (Path("outputs") / "batch" / (patch.name or "patch"))

        topo_cfg = TopologyConfig(
            pad_left=args.pad,
            pad_right=args.pad,
            pad_bottom=args.pad,
            pad_top=args.pad,
            border_style=args.border_style,
        )
        sol_cfg = SolverConfig(device=args.device, iterations=args.iterations)
        ren_cfg = RenderConfig(
            blender_executable=args.blender,
            width=args.width,
            samples=args.samples,
            enable_fuzz=not args.no_fuzz,
            export_glb=not args.no_glb,
            render_front=True,
            render_angled=not args.no_angled,
            render_back=not args.no_back,
            render_top=not args.no_top,
            device=args.blender_device,
        )
        on_progress = _resolve_progress_callback(args)
        batch_res = run_batch_comparison(
            patch,
            yarns,
            out_dir,
            topology_config=topo_cfg,
            solver_config=sol_cfg,
            render_config=ren_cfg,
            on_progress=on_progress,
        )
    except (PatchParseError, YarnConfigError, BlenderRenderError, ValueError, OSError) as exc:
        print(f"ERR: {exc}", file=sys.stderr)
        return 1

    print(
        f"OK  batch '{batch_res.patch_name}' -> {batch_res.catalog_html}\n"
        f"    yarns={len(batch_res.entries)} "
        f"(physics_runs={batch_res.physics_runs}, cache_hits={batch_res.cache_hits})"
    )
    for item in batch_res.entries:
        tag = "CACHE_HIT" if item.reused_physics_cache else f"SIM {item.relax_seconds:.2f}s"
        ro = item.render_output
        yarn_len = (
            f"{ro.estimated_yarn_length_m:.2f}m" if ro.estimated_yarn_length_m is not None else "-"
        )
        top_part = f" top={_fmt_size(ro.top_bytes):>7s}" if ro.top_bytes is not None else ""
        print(
            f"    - {item.yarn_id:24s} [{tag:10s}] "
            f"yarn={yarn_len:>7s} render={ro.total_seconds:5.2f}s ({ro.cycles_backend or 'GLB'}) "
            f"front={_fmt_size(ro.front_bytes):>7s} angled={_fmt_size(ro.angled_bytes):>7s} "
            f"back={_fmt_size(ro.back_bytes):>7s}{top_part} "
            f"glb={_fmt_size(ro.glb_bytes):>7s}"
        )
    return 0


def _cmd_pdf(args: argparse.Namespace) -> int:
    on_progress = _resolve_progress_callback(args)
    try:
        patch = parse_patch_file(args.patch)
        yarn = load_yarn_file(args.yarn)
    except (PatchParseError, YarnConfigError, OSError) as exc:
        print(f"ERR: {exc}", file=sys.stderr)
        return 1

    if args.quality == "final":
        width = args.width or 1024
        samples = args.samples or 64
        iterations = args.iterations or 500
    else:
        width = args.width or 768
        samples = args.samples or 32
        iterations = args.iterations or 350

    topo_cfg = TopologyConfig(
        pad_left=args.pad,
        pad_right=args.pad,
        pad_bottom=args.pad,
        pad_top=args.pad,
        border_style=args.border_style,
    )
    sol_cfg = SolverConfig(device=args.device, iterations=iterations)
    stem = f"{patch.name or args.patch.stem}__{yarn.id or args.yarn.stem}"
    out_pdf = args.out or (Path("outputs") / "pdf" / f"{stem}_recipe.pdf")
    render_work_dir = args.work_dir or (out_pdf.parent / "_keito_pdf_renders" / stem)

    try:
        _, result = relax_patch(
            patch,
            yarn,
            topology_config=topo_cfg,
            solver_config=sol_cfg,
            on_progress=on_progress,
        )
        cache = build_relaxed_cache(patch, yarn, result, topology_config=topo_cfg)
        ren_cfg = RenderConfig(
            blender_executable=args.blender,
            width=width,
            samples=samples,
            enable_fuzz=not args.no_fuzz,
            export_glb=False,
            render_front=True,
            render_angled=True,
            render_back=True,
            render_top=(patch.knitting_mode == "circular"),
            device=args.blender_device,
        )
        ren_out = render_relaxed_cache(
            cache,
            yarn,
            render_work_dir,
            stem=stem,
            config=ren_cfg,
            on_progress=on_progress,
        )
        images = RecipeImages(
            front=ren_out.front_webp,
            angled=ren_out.angled_webp,
            back=ren_out.back_webp,
            top=ren_out.top_webp,
        )
        pdf_cfg = RecipePdfConfig(
            blank_k=args.blank_k,
            page2_orientation=args.orientation,
        )
        saved_pdf = write_recipe_pdf(
            out_pdf,
            patch,
            yarn,
            images=images,
            estimated_yarn_length_m=cache.estimated_yarn_length_m,
            relaxed_width_mm=cache.metrics.core_width_relaxed_mm,
            config=pdf_cfg,
        )
    except (BlenderRenderError, FileNotFoundError, ValueError, OSError) as exc:
        print(f"ERR: {exc}", file=sys.stderr)
        return 1

    views = ["front", "angled", "back"] + (["top"] if ren_out.top_webp else [])
    print(
        f"OK  pdf -> {saved_pdf} ({_fmt_size(saved_pdf.stat().st_size)}, 2 pages)\n"
        f"    patch={patch.name or args.patch.stem} ({patch.num_cols}x{patch.num_rows}, "
        f"mode={patch.knitting_mode}), yarn='{yarn.name}'\n"
        f"    views={','.join(views)}, quality={args.quality} "
        f"({width}px/{samples}spp), yarn_length={cache.estimated_yarn_length_m:.2f}m\n"
        f"    relax={result.metrics.elapsed_seconds:.2f}s, "
        f"blender={ren_out.total_seconds:.2f}s ({ren_out.cycles_backend or 'CYCLES'})"
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from keito.services import (
        FastStrandPreviewService,
        PatchLibraryService,
        SwatchPreviewService,
        YarnLibraryService,
    )
    from keito.web import create_app

    display_host = "localhost" if args.host in ("0.0.0.0", "::") else args.host
    print(
        f"KEITO Studio starting -> http://{display_host}:{args.port} (bind {args.host}:{args.port})"
    )

    if args.reload:
        uvicorn.run(
            "keito.web.app:create_app",
            factory=True,
            host=args.host,
            port=args.port,
            reload=True,
            log_level="debug" if bool(getattr(args, "debug", False)) else "info",
        )
        return 0

    yarn_svc = YarnLibraryService(
        presets_dir=args.presets_dir,
        user_dir=args.user_yarns_dir,
    )
    patch_svc = PatchLibraryService(
        presets_dir=args.patches_dir,
        user_dir=args.user_patches_dir,
    )
    strand_svc = FastStrandPreviewService()
    swatch_svc = SwatchPreviewService(
        patch_service=patch_svc,
        work_dir=args.work_dir,
        blender_executable=args.blender,
    )
    app = create_app(
        yarn_service=yarn_svc,
        patch_service=patch_svc,
        strand_service=strand_svc,
        swatch_service=swatch_svc,
    )
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="debug" if bool(getattr(args, "debug", False)) else "info",
    )
    return 0


def _add_debug_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-v",
        "--debug",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit timestamped debug/progress logs to stderr",
    )


def _add_common_sim_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="PyTorch physics device (default: auto)",
    )
    parser.add_argument(
        "--iterations", type=int, default=500, help="Relaxation iterations (default: 500)"
    )
    parser.add_argument("--pad", type=int, default=2, help="Dummy border size (default: 2)")
    parser.add_argument(
        "--border-style",
        choices=("edge", "garter", "stockinette", "seed"),
        default="edge",
        help="Dummy border stitch pattern (default: edge)",
    )


def _add_common_render_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--blender",
        type=str,
        default="/usr/local/bin/blender",
        help="Path to Blender 4.2 executable",
    )
    parser.add_argument("--width", type=int, default=1024, help="Render width px (default: 1024)")
    parser.add_argument("--samples", type=int, default=64, help="Cycles samples (default: 64)")
    parser.add_argument(
        "--blender-device",
        choices=("AUTO", "OPTIX", "CUDA", "CPU"),
        default="AUTO",
        help="Blender Cycles backend (default: AUTO -> OPTIX/CUDA/CPU)",
    )
    parser.add_argument("--no-fuzz", action="store_true", help="Disable Cycles hair particle fuzz")
    parser.add_argument("--no-glb", action="store_true", help="Skip .glb export")
    parser.add_argument("--no-angled", action="store_true", help="Skip angled .webp render")
    parser.add_argument("--no-back", action="store_true", help="Skip back .webp render")
    parser.add_argument(
        "--no-top", action="store_true", help="Skip top (crown) .webp render for circular patches"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="keito",
        description="KEITO — 3D knit patch simulation & rendering engine",
    )
    parser.add_argument(
        "-v",
        "--debug",
        action="store_true",
        default=False,
        help="Emit timestamped debug/progress logs to stderr",
    )
    sub = parser.add_subparsers(dest="command")

    val_parser = sub.add_parser("validate", help="Validate patch and/or yarn configuration files")
    val_parser.add_argument("--patch", type=Path, action="append", default=[], help="Patch file")
    val_parser.add_argument("--yarn", type=Path, action="append", default=[], help="Yarn YAML file")
    _add_debug_flag(val_parser)
    val_parser.set_defaults(func=_cmd_validate)

    topo_parser = sub.add_parser(
        "debug-topology",
        help="Generate initial 3D yarn topology and export interactive Plotly HTML",
    )
    topo_parser.add_argument("--patch", type=Path, required=True, help="Input patch file")
    topo_parser.add_argument("--yarn", type=Path, required=True, help="Input yarn YAML file")
    topo_parser.add_argument("--out", type=Path, default=None, help="Output HTML path")
    topo_parser.add_argument("--pad", type=int, default=2, help="Dummy border size (default: 2)")
    topo_parser.add_argument(
        "--border-style",
        choices=("edge", "garter", "stockinette", "seed"),
        default="edge",
        help="Dummy border stitch pattern (default: edge)",
    )
    _add_debug_flag(topo_parser)
    topo_parser.set_defaults(func=_cmd_debug_topology)

    relax_parser = sub.add_parser(
        "relax",
        help="Run PyTorch yarn-level physical relaxation, write JSON cache & Plotly HTML",
    )
    relax_parser.add_argument("--patch", type=Path, required=True, help="Input patch file")
    relax_parser.add_argument("--yarn", type=Path, required=True, help="Input yarn YAML file")
    relax_parser.add_argument("--out-json", type=Path, default=None, help="Output cache JSON path")
    relax_parser.add_argument("--out-html", type=Path, default=None, help="Output debug HTML path")
    relax_parser.add_argument(
        "--no-html", action="store_true", help="Skip generating Plotly debug HTML"
    )
    _add_common_sim_args(relax_parser)
    _add_debug_flag(relax_parser)
    relax_parser.set_defaults(func=_cmd_relax)

    render_parser = sub.add_parser(
        "render",
        aliases=["preview"],
        help="Simulate (or load cache) and render Cycles .webp + lightweight .glb via Blender 4.2",
    )
    render_parser.add_argument("--patch", type=Path, default=None, help="Input patch file")
    render_parser.add_argument("--yarn", type=Path, default=None, help="Input yarn YAML file")
    render_parser.add_argument(
        "--cache", type=Path, default=None, help="Existing relaxed cache JSON (skips relaxation)"
    )
    render_parser.add_argument("--out-dir", type=Path, default=None, help="Output directory")
    render_parser.add_argument("--no-front", action="store_true", help="Skip front .webp render")
    _add_common_sim_args(render_parser)
    _add_common_render_args(render_parser)
    _add_debug_flag(render_parser)
    render_parser.set_defaults(func=_cmd_render)

    batch_parser = sub.add_parser(
        "batch",
        help="Simulate & render one patch across multiple yarns with cache reuse + catalog.html",
    )
    batch_parser.add_argument("--patch", type=Path, required=True, help="Input patch file")
    batch_parser.add_argument(
        "--yarn", type=Path, action="append", default=[], help="Yarn YAML file (repeatable)"
    )
    batch_parser.add_argument(
        "--yarn-dir", type=Path, default=None, help="Directory of yarn YAML/JSON files"
    )
    batch_parser.add_argument("--out-dir", type=Path, default=None, help="Output directory")
    _add_common_sim_args(batch_parser)
    _add_common_render_args(batch_parser)
    _add_debug_flag(batch_parser)
    batch_parser.set_defaults(func=_cmd_batch)

    pdf_parser = sub.add_parser(
        "pdf",
        help="Render multi-view 3D images and export a 2-page tablet-friendly Knitting Recipe PDF",
    )
    pdf_parser.add_argument("--patch", type=Path, required=True, help="Input patch file (.csv)")
    pdf_parser.add_argument("--yarn", type=Path, required=True, help="Input yarn YAML file")
    pdf_parser.add_argument(
        "-o",
        "--out",
        type=Path,
        default=None,
        help="Output PDF path (default: outputs/pdf/<patch>__<yarn>_recipe.pdf)",
    )
    pdf_parser.add_argument(
        "--quality",
        choices=("preview", "final"),
        default="preview",
        help="Render quality preset: preview (768px/32spp) or final (1024px/64spp)",
    )
    pdf_parser.add_argument("--width", type=int, default=None, help="Override render width px")
    pdf_parser.add_argument("--samples", type=int, default=None, help="Override Cycles samples")
    pdf_parser.add_argument(
        "--iterations", type=int, default=None, help="Override solver iterations"
    )
    pdf_parser.add_argument(
        "--blank-k",
        action="store_true",
        help="Leave knit (k) cells blank in the Page 2 JIS knitting chart",
    )
    pdf_parser.add_argument(
        "--orientation",
        choices=("auto", "portrait", "landscape"),
        default="auto",
        help="Page 2 chart orientation (default: auto)",
    )
    pdf_parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Directory for intermediate multi-view .webp renders",
    )
    pdf_parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="PyTorch physics device (default: auto)",
    )
    pdf_parser.add_argument("--pad", type=int, default=2, help="Dummy border size (default: 2)")
    pdf_parser.add_argument(
        "--border-style",
        choices=("edge", "garter", "stockinette", "seed"),
        default="edge",
        help="Dummy border stitch pattern (default: edge)",
    )
    pdf_parser.add_argument(
        "--blender",
        type=str,
        default="/usr/local/bin/blender",
        help="Path to Blender 4.2 executable",
    )
    pdf_parser.add_argument(
        "--blender-device",
        choices=("AUTO", "OPTIX", "CUDA", "CPU"),
        default="AUTO",
        help="Blender Cycles backend (default: AUTO -> OPTIX/CUDA/CPU)",
    )
    pdf_parser.add_argument("--no-fuzz", action="store_true", help="Disable Cycles fuzz fibers")
    _add_debug_flag(pdf_parser)
    pdf_parser.set_defaults(func=_cmd_pdf)

    serve_parser = sub.add_parser(
        "serve",
        help="Launch the KEITO Studio Web GUI (Yarn Library & 3D Swatch Preview)",
    )
    serve_parser.add_argument(
        "--host", type=str, default="0.0.0.0", help="Bind host (default: 0.0.0.0)"
    )
    serve_parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    serve_parser.add_argument(
        "--reload", action="store_true", help="Enable Uvicorn auto-reload for development"
    )
    serve_parser.add_argument("--presets-dir", type=Path, default=None, help="Preset yarns dir")
    serve_parser.add_argument("--user-yarns-dir", type=Path, default=None, help="User yarns dir")
    serve_parser.add_argument("--patches-dir", type=Path, default=None, help="Preset patches dir")
    serve_parser.add_argument(
        "--user-patches-dir", type=Path, default=None, help="User saved patches dir"
    )
    serve_parser.add_argument(
        "--work-dir", type=Path, default=None, help="Studio cache/preview dir"
    )
    serve_parser.add_argument(
        "--blender",
        type=str,
        default="/usr/local/bin/blender",
        help="Path to Blender 4.2 executable",
    )
    _add_debug_flag(serve_parser)
    serve_parser.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
