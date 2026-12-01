"""在真实图片和受控变体上评估 sRGB 加权灰度的全局对比度指标"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

# 将项目根目录加入导入路径，支持直接运行实验脚本
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prismtune.image.core import srgb_to_luma, validate_image
from prismtune.image.metrics import compute_contrast_metrics


CONTROLLED_ALPHAS = (0.6, 1.0, 1.4)


@dataclass(frozen=True)
class ImageStatistics:
    """实验图片的尺寸、sRGB 加权灰度统计及对比度指标"""

    label: str
    filename: str
    width: int
    height: int
    mean_luma: float
    """sRGB 加权灰度的全图均值"""

    luma_std: float
    """sRGB 加权灰度的总体标准差"""

    p5: float
    """sRGB 加权灰度的第 5 百分位数"""

    p95: float
    """sRGB 加权灰度的第 95 百分位数"""

    luma_percentile_span: float
    """加权灰度第 95 与第 5 百分位数之差"""


def load_rgb_image(path: Path) -> np.ndarray:
    """读取图片并校正 EXIF 方向，返回范围 [0, 1] 的 RGB float32 数组

    读入的通道值按 sRGB 编码解释，用于本实验的指标计算。
    """
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError as error:
        raise RuntimeError(
            "运行对比度实验需要 Pillow，请先在当前 Python 环境中安装"
        ) from error

    # 读取图片，校正方向并将 RGB 通道归一化到 [0, 1]
    try:
        with Image.open(path) as source:
            oriented = ImageOps.exif_transpose(source)
            rgb = oriented.convert("RGB")
            image = np.asarray(rgb, dtype=np.float32) / np.float32(255.0)
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"无法读取图片 {path}: {error}") from error

    # 校验图像格式和数值范围
    validate_image(image)
    return image


def calculate_statistics(
    image: np.ndarray,
    *,
    label: str,
    filename: str,
) -> ImageStatistics:
    """汇总图片尺寸、sRGB 加权灰度分布和全局对比度指标"""
    # 计算 sRGB 加权灰度分布和全局对比度指标
    # 灰度统计使用 float64，对比度指标复用正式计算入口
    luma = srgb_to_luma(image)
    metrics = compute_contrast_metrics(luma, validate=False)
    luma = luma.astype(np.float64, copy=False)
    p5, p95 = np.percentile(luma, (5, 95))
    height, width, _ = image.shape
    return ImageStatistics(
        label=label,
        filename=filename,
        width=width,
        height=height,
        mean_luma=float(np.mean(luma)),
        luma_std=metrics.luma_std,
        p5=float(p5),
        p95=float(p95),
        luma_percentile_span=metrics.luma_percentile_span,
    )


def transform_contrast(image: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """以编码值 0.5 为中心变换 sRGB 图像对比度，返回结果和像素级裁剪比例"""
    # 以编码值 0.5 为中心缩放 sRGB 通道
    unbounded = 0.5 + alpha * (image.astype(np.float64) - 0.5)
    # 统计任一 RGB 通道越界的像素比例
    clipped_pixels = np.any((unbounded < 0.0) | (unbounded > 1.0), axis=2)
    clipping_ratio = float(np.mean(clipped_pixels))
    # 裁剪到 [0, 1] 并转换回 float32
    transformed = np.clip(unbounded, 0.0, 1.0).astype(np.float32)
    return transformed, clipping_ratio


def save_rgb_image(image: np.ndarray, path: Path) -> None:
    """将实验中的 sRGB 通道值量化并保存为 8-bit PNG"""
    from PIL import Image

    validate_image(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 将 RGB 数组量化为 8 位整数并保存 PNG
    # 舍入误差约在半个 8-bit 量化步长以内
    encoded = np.rint(image * np.float32(255.0)).astype(np.uint8)
    Image.fromarray(encoded).save(path)


def print_real_image_table(statistics: list[ImageStatistics]) -> None:
    print("Real images")
    print(
        f"{'Image':<8} {'Size':<11} {'Mean luma':>10} {'Std luma':>10} "
        f"{'P5':>10} {'P95':>10} {'P95-P5':>10}  Filename"
    )
    for item in statistics:
        print(
            f"{item.label:<8} {item.width}x{item.height:<6} "
            f"{item.mean_luma:10.6f} {item.luma_std:10.6f} "
            f"{item.p5:10.6f} {item.p95:10.6f} "
            f"{item.luma_percentile_span:10.6f}  {item.filename}"
        )


def print_controlled_table(
    rows: list[tuple[float, float, ImageStatistics]],
) -> None:
    print("\nControlled variants of Normal")
    print(
        f"{'Alpha':>7} {'Pixel Clip %':>13} {'Mean luma':>10} {'Std luma':>10} "
        f"{'P5':>10} {'P95':>10} {'P95-P5':>10}"
    )
    for alpha, clipping_ratio, item in rows:
        print(
            f"{alpha:7.2f} {100.0 * clipping_ratio:13.6f} "
            f"{item.mean_luma:10.6f} {item.luma_std:10.6f} "
            f"{item.p5:10.6f} {item.p95:10.6f} "
            f"{item.luma_percentile_span:10.6f}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate PrismTune sRGB luma-based global contrast metrics."
    )
    parser.add_argument("--low", required=True, type=Path)
    parser.add_argument("--normal", required=True, type=Path)
    parser.add_argument("--high", required=True, type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Optional directory for alpha=0.6 and alpha=1.4 controlled PNGs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    paths = (("Low", args.low), ("Normal", args.normal), ("High", args.high))
    for _, path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"输入图片不存在或不是普通文件: {path}")

    output_paths: dict[float, Path] = {}
    if args.output_dir is not None:
        if args.output_dir.exists() and not args.output_dir.is_dir():
            raise NotADirectoryError(f"输出路径不是目录: {args.output_dir}")

        output_paths = {
            0.6: args.output_dir / "normal_contrast_alpha_0_6.png",
            1.4: args.output_dir / "normal_contrast_alpha_1_4.png",
        }
        input_paths = {path.resolve() for _, path in paths}
        for output_path in output_paths.values():
            if output_path.resolve() in input_paths:
                raise ValueError(f"实验输出不能覆盖输入图片: {output_path}")

    loaded = {label: load_rgb_image(path) for label, path in paths}
    real_statistics = [
        calculate_statistics(
            loaded[label],
            label=label,
            filename=str(path),
        )
        for label, path in paths
    ]
    print_real_image_table(real_statistics)

    controlled_rows: list[tuple[float, float, ImageStatistics]] = []
    for alpha in CONTROLLED_ALPHAS:
        controlled, clipping_ratio = transform_contrast(loaded["Normal"], alpha)
        statistics = calculate_statistics(
            controlled,
            label=f"alpha={alpha:.1f}",
            filename=f"controlled from {args.normal}",
        )
        controlled_rows.append((alpha, clipping_ratio, statistics))

        if alpha in output_paths:
            save_rgb_image(controlled, output_paths[alpha])

    print_controlled_table(controlled_rows)
    print("\nPixel Clip % counts pixels where at least one RGB channel was clipped.")
    if args.output_dir is not None:
        print(f"Controlled alpha=0.6 and alpha=1.4 images saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
