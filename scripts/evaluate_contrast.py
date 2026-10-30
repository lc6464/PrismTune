"""在真实图片和受控图片上评估 PrismTune 全局对比度指标。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

# 允许直接在源码目录执行 ``python scripts/evaluate_contrast.py``，无需先安装包。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prismtune.image.core import rgb_to_luminance, validate_image
from prismtune.image.metrics import compute_contrast_metrics


CONTROLLED_ALPHAS = (0.6, 1.0, 1.4)


@dataclass(frozen=True)
class ImageStatistics:
    label: str
    filename: str
    width: int
    height: int
    mean_luminance: float
    luminance_std: float
    p5: float
    p95: float
    percentile_range: float


def load_rgb_image(path: Path) -> np.ndarray:
    """解码图片、校正 EXIF 方向，并返回 RGB float32 [0, 1] 数组。"""
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError as error:
        raise RuntimeError(
            "运行对比度实验需要 Pillow，请先在当前 Python 环境中安装"
        ) from error

    try:
        with Image.open(path) as source:
            oriented = ImageOps.exif_transpose(source)
            rgb = oriented.convert("RGB")
            image = np.asarray(rgb, dtype=np.float32) / np.float32(255.0)
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"无法读取图片 {path}: {error}") from error

    # 复用 Image Core 的唯一输入校验，避免实验脚本维护另一套规则。
    validate_image(image)
    return image


def calculate_statistics(
    image: np.ndarray,
    *,
    label: str,
    filename: str,
) -> ImageStatistics:
    """计算辅助亮度统计以及正式 Contrast Metrics。"""
    # Mean/P5/P95 需要公共亮度图，而 Std/P95-P5 必须来自正式 API。
    # compute_contrast_metrics() 会再次计算亮度；保留这次小幅重复可避免扩展
    # 正式模块接口或在实验脚本中重写 Contrast Metrics。
    luminance = rgb_to_luminance(image).astype(np.float64, copy=False)
    metrics = compute_contrast_metrics(image)
    p5, p95 = np.percentile(luminance, (5, 95))
    height, width, _ = image.shape
    return ImageStatistics(
        label=label,
        filename=filename,
        width=width,
        height=height,
        mean_luminance=float(np.mean(luminance)),
        luminance_std=metrics.luminance_std,
        p5=float(p5),
        p95=float(p95),
        percentile_range=metrics.percentile_range,
    )


def transform_contrast(image: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """以 0.5 为中心变换对比度，并返回结果和像素级裁剪比例。"""
    unbounded = 0.5 + alpha * (image.astype(np.float64) - 0.5)
    # 一个像素只要有任一 RGB 通道越界，就计为发生裁剪的像素。
    clipped_pixels = np.any((unbounded < 0.0) | (unbounded > 1.0), axis=2)
    clipping_ratio = float(np.mean(clipped_pixels))
    transformed = np.clip(unbounded, 0.0, 1.0).astype(np.float32)
    return transformed, clipping_ratio


def save_rgb_image(image: np.ndarray, path: Path) -> None:
    """把实验 RGB 数组量化为 8-bit PNG；正式统计仍基于保存前数组。"""
    from PIL import Image

    validate_image(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = np.rint(image * np.float32(255.0)).astype(np.uint8)
    # 8-bit PNG 与内存 float32 数组之间最多存在半个量化步长的差异。
    Image.fromarray(encoded).save(path)


def print_real_image_table(statistics: list[ImageStatistics]) -> None:
    print("Real images")
    print(
        f"{'Image':<8} {'Size':<11} {'Mean Y':>10} {'Std Y':>10} "
        f"{'P5':>10} {'P95':>10} {'P95-P5':>10}  Filename"
    )
    for item in statistics:
        print(
            f"{item.label:<8} {item.width}x{item.height:<6} "
            f"{item.mean_luminance:10.6f} {item.luminance_std:10.6f} "
            f"{item.p5:10.6f} {item.p95:10.6f} "
            f"{item.percentile_range:10.6f}  {item.filename}"
        )


def print_controlled_table(
    rows: list[tuple[float, float, ImageStatistics]],
) -> None:
    print("\nControlled variants of Normal")
    print(
        f"{'Alpha':>7} {'Pixel Clip %':>13} {'Mean Y':>10} {'Std Y':>10} "
        f"{'P5':>10} {'P95':>10} {'P95-P5':>10}"
    )
    for alpha, clipping_ratio, item in rows:
        print(
            f"{alpha:7.2f} {100.0 * clipping_ratio:13.6f} "
            f"{item.mean_luminance:10.6f} {item.luminance_std:10.6f} "
            f"{item.p5:10.6f} {item.p95:10.6f} "
            f"{item.percentile_range:10.6f}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate PrismTune luminance-based global contrast metrics."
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
