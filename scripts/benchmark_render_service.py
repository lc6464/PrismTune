"""测量预览渲染各阶段耗时与 RenderService 缓存命中耗时。

阶段耗时按 render_image 的固定顺序单独调用各算法得到，完整渲染耗时直接调用
render_preview_sync；两者都从同一份只读预览源开始，不经过缓存。
"""

from __future__ import annotations

import argparse
import asyncio
import os
import platform
import statistics
import sys
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import numba
import numpy as np
import PIL

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prismtune.image.algorithms import (
    adjust_exposure,
    adjust_gamma,
    bilateral_filter,
    unsharp_mask,
)
from prismtune.image.io import encode_image
from prismtune.image.metrics import compute_image_metrics
from prismtune.image.pipeline import render_image
from prismtune.parameter_mapping import to_render_params
from prismtune.render_service import (
    PREVIEW_ENCODING,
    RenderService,
    SourceImages,
    load_source,
    render_preview_sync,
)
from scripts.demo_image_io import add_parameter_arguments, image_parameters
from scripts.demo_preview import synthetic_image


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="JPEG, PNG or WebP file")
    source.add_argument(
        "--synthetic-size",
        default="2048x1536",
        help="Synthetic WIDTHxHEIGHT used when --input is absent",
    )
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--max-size", type=int, default=1024, help="Preview long edge")
    add_parameter_arguments(parser)
    parser.set_defaults(exposure=0.5, gamma=1.2, denoising=0.5, sharpening=0.3)
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs 必须至少为 1")
    return args


def _input_bytes(args: argparse.Namespace) -> tuple[bytes, str]:
    if args.input is not None:
        if not args.input.is_file():
            raise FileNotFoundError(f"输入文件不存在或不是普通文件: {args.input}")
        return args.input.read_bytes(), str(args.input)
    width, height = (int(part) for part in args.synthetic_size.lower().split("x"))
    data = encode_image(synthetic_image(width, height), format="PNG")
    return data, f"synthetic {width}x{height}"


def _time_ms(function: Callable[[], object]) -> float:
    started = perf_counter()
    function()
    return (perf_counter() - started) * 1000.0


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _stage_functions(source: SourceImages, params) -> dict[str, Callable[[], object]]:
    image = source.preview_source
    denoised = bilateral_filter(
        image,
        radius=params.denoise.radius,
        sigma_space=params.denoise.sigma_space,
        sigma_color=params.denoise.sigma_color,
    )
    exposed = adjust_exposure(denoised, params.exposure)
    toned = adjust_gamma(exposed, params.gamma)
    rendered = render_image(image, params)
    stages: dict[str, Callable[[], object]] = {}
    if params.denoise.enabled:
        stages["bilateral"] = lambda: bilateral_filter(
            image,
            radius=params.denoise.radius,
            sigma_space=params.denoise.sigma_space,
            sigma_color=params.denoise.sigma_color,
        )
    if params.exposure != 0.0:
        stages["exposure"] = lambda: adjust_exposure(denoised, params.exposure)
    if params.gamma != 1.0:
        stages["gamma"] = lambda: adjust_gamma(exposed, params.gamma)
    if params.sharpen.enabled:
        stages["unsharp"] = lambda: unsharp_mask(
            toned, sigma=params.sharpen.sigma, amount=params.sharpen.amount
        )
    stages["render_image"] = lambda: render_image(image, params)
    stages["metrics"] = lambda: compute_image_metrics(rendered)
    stages["webp_encode"] = lambda: encode_image(
        rendered,
        format=PREVIEW_ENCODING["format"],
        quality=PREVIEW_ENCODING["quality"],
        lossless=PREVIEW_ENCODING["lossless"],
    )
    stages["render_preview_sync"] = lambda: render_preview_sync(source, params)
    return stages


async def _cache_hit_ms(source: SourceImages, parameters, runs: int) -> list[float]:
    service = RenderService()
    try:
        await service.submit(source, parameters)
        timings = []
        for _ in range(runs):
            started = perf_counter()
            await service.submit(source, parameters)
            timings.append((perf_counter() - started) * 1000.0)
        return timings
    finally:
        await service.aclose()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    parameters = image_parameters(args)
    params = to_render_params(parameters)
    data, label = _input_bytes(args)

    load_ms = _time_ms(
        lambda: load_source(data, max_width=args.max_size, max_height=args.max_size)
    )
    source = load_source(data, max_width=args.max_size, max_height=args.max_size)
    height, width = source.preview_source.shape[:2]

    cold_ms = _time_ms(lambda: render_preview_sync(source, params))
    stages = _stage_functions(source, params)
    timings = {name: [] for name in stages}
    for _ in range(args.runs):
        for name, function in stages.items():
            timings[name].append(_time_ms(function))
    hit = asyncio.run(_cache_hit_ms(source, parameters, args.runs))

    print(f"Input: {label} ({source.original_width}x{source.original_height})")
    print(f"Preview: {width}x{height}  runs={args.runs}")
    print(f"Parameters: {parameters.model_dump()}")
    print(
        f"Environment: {platform.platform()}, Python {platform.python_version()}, "
        f"NumPy {np.__version__}, Pillow {PIL.__version__}, Numba {numba.__version__}, "
        f"CPUs {os.cpu_count()}"
    )
    print(f"load_source (once): {load_ms:.1f} ms")
    print(f"first render_preview_sync (cold, may include JIT): {cold_ms:.1f} ms")
    print(f"{'stage':<22}{'P50 ms':>10}{'P95 ms':>10}{'min':>10}{'max':>10}")
    for name, values in [*timings.items(), ("cache_hit", hit)]:
        p50, p95 = statistics.median(values), _percentile(values, 0.95)
        print(
            f"{name:<22}{p50:>10.2f}{p95:>10.2f}"
            f"{min(values):>10.2f}{max(values):>10.2f}"
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error
