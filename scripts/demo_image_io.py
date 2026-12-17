"""使用 Image I/O 和 Render Pipeline 处理单张本地图像。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prismtune.image.io import decode_image, encode_image
from prismtune.image.pipeline import render_image
from prismtune.models.parameters import ImageParameters


def add_parameter_arguments(parser: argparse.ArgumentParser) -> None:
    """按图像参数模型的默认值和范围添加命令行参数"""
    properties = ImageParameters.model_json_schema()["properties"]
    for name in ("exposure", "gamma", "denoising", "sharpening"):
        field = properties[name]
        parser.add_argument(
            f"--{name}",
            type=float,
            default=field["default"],
            help=f"{field['description']} [{field['minimum']}, {field['maximum']}]",
        )


def image_parameters(args: argparse.Namespace) -> ImageParameters:
    return ImageParameters(
        exposure=args.exposure,
        gamma=args.gamma,
        denoising=args.denoising,
        sharpening=args.sharpening,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Decode, render and encode one image with PrismTune."
    )
    parser.add_argument("input", type=Path, help="Input JPEG, PNG or WebP file")
    parser.add_argument("output", type=Path, help="Output file path")
    parser.add_argument(
        "--format",
        required=True,
        choices=("PNG", "JPEG", "JPG", "WEBP"),
        help="Explicit output encoding format",
    )
    parser.add_argument("--quality", type=int, help="JPEG/WebP quality (1-100)")
    parser.add_argument(
        "--lossless-webp",
        action="store_true",
        help="Use lossless WebP; valid only with --format WEBP",
    )
    add_parameter_arguments(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.input.is_file():
        raise FileNotFoundError(f"输入文件不存在或不是普通文件: {args.input}")
    if args.input.resolve() == args.output.resolve():
        raise ValueError("输出路径不能覆盖输入文件")
    if args.lossless_webp and args.format != "WEBP":
        raise ValueError("--lossless-webp 只能与 --format WEBP 一起使用")

    params = image_parameters(args)

    source_bytes = args.input.read_bytes()
    source, _ = decode_image(source_bytes)
    result = render_image(source, params)
    output_bytes = encode_image(
        result,
        format=args.format,
        quality=args.quality,
        lossless=True if args.lossless_webp else None,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(output_bytes)

    height, width, _ = result.shape
    print(
        f"Processed {args.input} ({width}x{height}) -> "
        f"{args.output} ({args.format}, {len(output_bytes)} bytes)"
    )


if __name__ == "__main__":
    # pydantic.ValidationError 是 ValueError 的子类，参数越界也会走这里
    try:
        main()
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error
