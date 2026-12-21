"""使用图像编解码与统一渲染管线处理单张本地图像"""

from __future__ import annotations

import argparse
import errno
import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prismtune.image.io import (
    FORMAT_NAMES,
    MAX_INPUT_BYTES,
    ImageDecodeError,
    ImageEncoder,
    decode_image,
)
from prismtune.image.pipeline import render_image
from prismtune.models.parameters import ImageParameters


def add_parameter_arguments(parser: argparse.ArgumentParser) -> None:
    """按图像参数模型的默认值和范围添加命令行参数"""
    properties = ImageParameters.model_json_schema()["properties"]
    for name, field in properties.items():
        parser.add_argument(
            f"--{name}",
            type=float,
            default=field["default"],
            help=f"{field['description']} [{field['minimum']}, {field['maximum']}]",
        )


def image_parameters(args: argparse.Namespace) -> ImageParameters:
    """按统一参数模型组装并校验命令行渲染参数"""
    values = {name: getattr(args, name) for name in ImageParameters.model_fields}
    return ImageParameters.model_validate(values)


def _check_output_path(input_path: Path, output_path: Path, *, overwrite: bool) -> None:
    """拒绝覆盖输入文件（含符号链接与硬链接）以及未经确认的已有目标文件"""
    if input_path.resolve() == output_path.resolve():
        raise ValueError("输出路径不能覆盖输入文件")
    if output_path.exists() or output_path.is_symlink():
        if output_path.exists() and os.path.samefile(input_path, output_path):
            raise ValueError("输出路径与输入文件指向同一文件，禁止覆盖")
        if output_path.is_dir():
            raise ValueError(f"输出路径是目录而非文件：{output_path}")
        if not overwrite:
            raise FileExistsError(
                f"输出文件已存在：{output_path}（如需覆盖请添加 --overwrite）"
            )


def _write_bytes_atomically(
    input_path: Path, output_path: Path, data: bytes, *, overwrite: bool
) -> None:
    """原子写出目标文件；未指定 overwrite 时若目标在渲染期间出现则拒绝覆盖"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # 写入前再次核对目标未被替换为指向输入文件的链接
    _check_output_path(input_path, output_path, overwrite=overwrite)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(data)
            temp_file.flush()

        if overwrite:
            os.replace(temp_path, output_path)
            temp_path = None
            return

        # 无覆盖模式通过硬链接原子发布：目标已存在时由内核直接返回 FileExistsError
        try:
            os.link(temp_path, output_path)
        except OSError as error:
            if error.errno in {
                errno.EPERM,
                errno.EXDEV,
                errno.ENOTSUP,
                errno.EOPNOTSUPP,
            }:
                raise OSError(
                    "当前文件系统不支持原子无覆盖写入，请更换支持硬链接的目标目录或在确认后显式指定 --overwrite"
                ) from error
            raise
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析图像路径、调节参数与编码选项"""
    parser = argparse.ArgumentParser(
        description="按统一渲染管线解码、处理并导出单张图像"
    )
    parser.add_argument(
        "input", type=Path, help="输入图像路径（JPEG、PNG、WebP 或 HEIC/HEIF）"
    )
    parser.add_argument("output", type=Path, help="输出文件路径")
    parser.add_argument(
        "--format",
        required=True,
        type=str.upper,
        choices=FORMAT_NAMES,
        help="显式指定输出格式",
    )
    parser.add_argument("--quality", type=int, help="JPEG/WebP/HEIC 质量（1-100）")
    parser.add_argument(
        "--lossless",
        action="store_true",
        default=None,
        help="使用无损 WebP，仅在 --format WEBP 时有效",
    )
    parser.add_argument(
        "--bit-depth",
        type=int,
        help="每通道输出位深（默认 8，PNG 可选 16）",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="允许覆盖已存在的输出文件（仍禁止覆盖输入文件）",
    )
    add_parameter_arguments(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """根据命令行参数渲染本地图像并原子写入导出文件"""
    args = parse_args(argv)
    if not args.input.is_file():
        raise FileNotFoundError(f"输入文件不存在或不是普通文件：{args.input}")
    _check_output_path(args.input, args.output, overwrite=args.overwrite)

    # 在读取原图前校验调节参数与编码选项
    params = image_parameters(args)
    encoder = ImageEncoder(
        args.format,
        quality=args.quality,
        lossless=args.lossless,
        bit_depth=args.bit_depth,
    )

    # 按已打开文件的大小限制读取量，多读一个字节以识别读取期间的增长
    with args.input.open("rb") as file:
        size = os.fstat(file.fileno()).st_size
        if size > MAX_INPUT_BYTES:
            raise ImageDecodeError(
                f"图像数据大小 {size} 字节超过限制 {MAX_INPUT_BYTES} 字节"
            )
        data = file.read(size + 1)
        if len(data) != size:
            raise ImageDecodeError("读取期间输入文件大小发生变化，请重试")

    # 复用解码数组原地渲染，写入文件前释放全分辨率浮点数组
    image, _ = decode_image(data)
    del data
    image = render_image(image, params, validate_input=False, in_place=True)
    height, width, _ = image.shape
    output_bytes = encoder.encode(image, validate_input=False)
    del image
    _write_bytes_atomically(
        args.input, args.output, output_bytes, overwrite=args.overwrite
    )

    print(
        f"已处理 {args.input}（{width}x{height}），导出至 "
        f"{args.output}（{encoder.format}，{encoder.bit_depth} 位，{len(output_bytes)} 字节）"
    )


if __name__ == "__main__":
    # pydantic.ValidationError 是 ValueError 的子类，参数越界也会走这里
    try:
        main()
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise SystemExit(f"导出失败：{error}") from error
