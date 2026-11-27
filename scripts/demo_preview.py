"""生成 PrismTune 处理前后预览，并可运行受控的处理/缩放顺序实验。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prismtune.image.io import decode_image, encode_image
from prismtune.image.pipeline import render_image
from prismtune.image.preview import prepare_preview_source
from prismtune.image.render_params import DenoiseParams, RenderParams, SharpenParams
from prismtune.parameter_mapping import to_render_params
from scripts.demo_image_io import add_parameter_arguments, image_parameters


def synthetic_image(width: int = 960, height: int = 640) -> np.ndarray:
    """生成确定性的渐变、阶跃边缘与噪声测试图，不依赖个人照片。"""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    image = np.empty((height, width, 3), dtype=np.float32)
    image[..., 0] = x / np.float32(width - 1)
    image[..., 1] = y / np.float32(height - 1)
    image[..., 2] = np.float32(0.35)
    image[:, width // 2 :, 2] = np.float32(0.75)
    noise = np.random.default_rng(2026).normal(0.0, 0.03, image.shape)
    np.clip(image + noise.astype(np.float32), 0.0, 1.0, out=image)
    return image


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create reusable PrismTune before/after preview files."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument(
        "--synthetic",
        action="store_true",
        help="Use a deterministic 960x640 synthetic image instead of --input",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-width", type=int, default=1200)
    parser.add_argument("--max-height", type=int, default=1200)
    parser.add_argument("--quality", type=int, default=80)
    parser.add_argument(
        "--experiment",
        action="store_true",
        help="Compare render-then-resize with resize-then-render on a bounded sample.",
    )
    add_parameter_arguments(parser)
    # 默认 after 参数对应原实验配置：sigma_color=0.1、amount=0.5
    parser.set_defaults(denoising=0.5, sharpening=0.25)
    return parser.parse_args(argv)


def _rgb8(image: np.ndarray) -> np.ndarray:
    return np.rint(image * np.float32(255.0)).astype(np.uint8)


def _save_comparison(before: np.ndarray, after: np.ndarray, path: Path) -> None:
    height, width, _ = before.shape
    header_height = 32
    with Image.fromarray(_rgb8(before)) as before_image:
        with Image.fromarray(_rgb8(after)) as after_image:
            with Image.new("RGB", (width * 2, height + header_height), "white") as canvas:
                canvas.paste(before_image, (0, header_height))
                canvas.paste(after_image, (width, header_height))
                draw = ImageDraw.Draw(canvas)
                draw.text((8, 8), "Before", fill="black")
                draw.text((width + 8, 8), "After", fill="black")
                canvas.save(path, format="PNG", compress_level=6)


def _run_order_experiment(source: np.ndarray) -> None:
    sample = prepare_preview_source(source, max_width=320, max_height=320)
    target_width = max(1, sample.shape[1] // 2)
    target_height = max(1, sample.shape[0] // 2)
    cases = {
        "bilateral": RenderParams(
            denoise=DenoiseParams(enabled=True, radius=2),
        ),
        "unsharp": RenderParams(
            sharpen=SharpenParams(enabled=True, sigma=1.0, amount=0.5),
        ),
        "combined": RenderParams(
            denoise=DenoiseParams(enabled=True, radius=2),
            sharpen=SharpenParams(enabled=True, sigma=1.0, amount=0.5),
        ),
    }
    print(
        "Order experiment "
        f"sample={sample.shape[1]}x{sample.shape[0]} "
        f"target={target_width}x{target_height}"
    )
    for name, params in cases.items():
        render_then_resize = prepare_preview_source(
            render_image(sample, params),
            max_width=target_width,
            max_height=target_height,
        )
        resize_then_render = render_image(
            prepare_preview_source(
                sample,
                max_width=target_width,
                max_height=target_height,
            ),
            params,
        )
        mae = float(np.mean(np.abs(render_then_resize - resize_then_render)))
        print(f"  {name}: MAE={mae:.8f}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.input is not None and not args.input.is_file():
        raise FileNotFoundError(f"输入文件不存在或不是普通文件: {args.input}")
    example_params = to_render_params(image_parameters(args))

    output_dir = args.output_dir.resolve()
    outputs = {
        "before": output_dir / "before.webp",
        "after": output_dir / "after.webp",
        "comparison": output_dir / "comparison.png",
    }
    if args.input is not None and args.input.resolve() in outputs.values():
        raise ValueError("输出文件不能覆盖输入文件")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.input is None:
        source = synthetic_image()
    else:
        source = decode_image(args.input.resolve().read_bytes())
    started = perf_counter()
    preview_source = prepare_preview_source(
        source,
        max_width=args.max_width,
        max_height=args.max_height,
    )
    prepare_seconds = perf_counter() - started

    neutral = render_image(preview_source, RenderParams())
    started = perf_counter()
    enhanced = render_image(preview_source, example_params)
    first_render_seconds = perf_counter() - started
    started = perf_counter()
    repeated_enhanced = render_image(preview_source, example_params)
    repeated_render_seconds = perf_counter() - started
    if not np.array_equal(enhanced, repeated_enhanced):
        raise RuntimeError("相同预览源和参数未产生确定性结果")

    started = perf_counter()
    before_bytes = encode_image(neutral, format="WEBP", quality=args.quality)
    after_bytes = encode_image(enhanced, format="WEBP", quality=args.quality)
    encode_seconds = perf_counter() - started
    outputs["before"].write_bytes(before_bytes)
    outputs["after"].write_bytes(after_bytes)
    _save_comparison(neutral, enhanced, outputs["comparison"])

    print(f"Original: {source.shape[1]}x{source.shape[0]}")
    print(f"Preview: {preview_source.shape[1]}x{preview_source.shape[0]}")
    print(f"After parameters: {image_parameters(args).model_dump()}")
    print(f"Prepare preview source: {prepare_seconds:.6f}s")
    print(
        "Enhanced render (first, may include Numba JIT): "
        f"{first_render_seconds:.6f}s"
    )
    print(f"Enhanced render (repeated): {repeated_render_seconds:.6f}s")
    print(f"Two WebP encodes: {encode_seconds:.6f}s")
    print(f"before.webp: {len(before_bytes)} bytes")
    print(f"after.webp: {len(after_bytes)} bytes")
    print(f"Outputs: {output_dir}")
    if args.experiment:
        _run_order_experiment(source)


if __name__ == "__main__":
    # pydantic.ValidationError 是 ValueError 的子类，参数越界也会走这里
    try:
        main()
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error
