"""在同一张 sRGB 图片上评估受控模糊和高斯噪声对清晰度指标的影响"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prismtune.image.algorithms import gaussian_blur
from prismtune.image.core import srgb_to_luma, validate_image, validate_rgb_array
from prismtune.image.metrics import compute_sharpness_metrics

BLUR_SIGMAS = (0.5, 1.0, 2.0, 3.0)
NOISE_SIGMAS = (0.0, 0.01, 0.03, 0.05)
RANDOM_SEED = 2026


@dataclass(frozen=True)
class ExperimentRow:
    """受控模糊或噪声变体的参数与清晰度统计"""

    variant: str
    sigma: float
    """当前实验的高斯标准差：模糊以像素计，噪声以 sRGB 编码通道值计"""

    luma_gradient_magnitude_mean: float
    """sRGB 加权灰度的平均梯度幅值，Sobel X/Y 响应均除以 8"""

    luma_laplacian_variance: float
    """sRGB 加权灰度的四邻域 Laplacian 响应总体方差"""


def load_rgb_image(path: Path) -> np.ndarray:
    """读取图片并校正 EXIF 方向，返回范围 [0, 1] 的 RGB float32 数组

    读入的通道值按 sRGB 编码解释，用于清晰度实验。
    """
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError as error:
        raise RuntimeError("运行清晰度实验需要 Pillow") from error

    try:
        with Image.open(path) as source:
            oriented = ImageOps.exif_transpose(source)
            rgb = oriented.convert("RGB")
            image = np.asarray(rgb, dtype=np.float32) / np.float32(255.0)
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"无法读取图片 {path}: {error}") from error

    validate_image(image)
    return image


def add_gaussian_noise(
    image: np.ndarray,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """向 sRGB 编码通道独立叠加高斯噪声并裁剪到 [0, 1]"""
    validate_image(image)
    noise = rng.normal(0.0, sigma, size=image.shape).astype(np.float32)
    return np.clip(image + noise, 0.0, 1.0).astype(np.float32)


def calculate_row(image: np.ndarray, variant: str, sigma: float) -> ExperimentRow:
    """计算实验变体的 sRGB 加权灰度清晰度指标"""
    metrics = compute_sharpness_metrics(srgb_to_luma(image))
    return ExperimentRow(
        variant=variant,
        sigma=sigma,
        luma_gradient_magnitude_mean=metrics.luma_gradient_magnitude_mean,
        luma_laplacian_variance=metrics.luma_laplacian_variance,
    )


def run_experiments(
    image: np.ndarray,
) -> tuple[list[ExperimentRow], list[ExperimentRow], dict[str, np.ndarray]]:
    """运行同源模糊与噪声实验，返回清晰度统计及生成图片"""
    validate_image(image)
    generated: dict[str, np.ndarray] = {}

    # 比较原图与不同模糊程度的变体
    blur_rows = [calculate_row(image, "Original", 0.0)]
    for sigma in BLUR_SIGMAS:
        blurred = gaussian_blur(image, sigma)
        # 单算法实验在此生成最终图像：先校验有限性，再裁剪供统计和保存
        # TODO(完整管线接入)：render_image 在所有调节后统一执行本段，包括调节全关闭时
        # 本实验直接调用算法时保留；改为读取管线最终结果后，移除此处重复校验与裁剪
        validate_rgb_array(blurred)
        blurred = np.clip(blurred, 0.0, 1.0)
        key = f"blur_sigma_{str(sigma).replace('.', '_')}"
        generated[key] = blurred
        blur_rows.append(calculate_row(blurred, "Gaussian blur", sigma))

    # 比较叠加不同强度噪声后的清晰度统计
    rng = np.random.default_rng(RANDOM_SEED)
    noise_rows: list[ExperimentRow] = []
    for sigma in NOISE_SIGMAS:
        noisy = add_gaussian_noise(image, sigma, rng)
        key = f"noise_sigma_{str(sigma).replace('.', '_')}"
        generated[key] = noisy
        noise_rows.append(calculate_row(noisy, "Gaussian noise", sigma))

    return blur_rows, noise_rows, generated


def save_rgb_image(image: np.ndarray, path: Path) -> None:
    """将实验变体量化并保存为 8-bit PNG"""
    from PIL import Image

    validate_image(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = np.rint(image * np.float32(255.0)).astype(np.uint8)
    Image.fromarray(encoded).save(path)


def print_table(title: str, rows: list[ExperimentRow]) -> None:
    """输出实验参数和加权灰度清晰度指标"""
    print(title)
    print(
        f"{'Variant':<18} {'Sigma':>7} "
        f"{'Mean luma gradient':>25} {'Luma Laplacian variance':>25}"
    )
    for row in rows:
        print(
            f"{row.variant:<18} {row.sigma:7.2f} "
            f"{row.luma_gradient_magnitude_mean:25.10f} "
            f"{row.luma_laplacian_variance:25.10f}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate PrismTune sharpness metrics with controlled blur and noise."
    )
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Optional directory for generated blur/noise PNG variants.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.image.is_file():
        raise FileNotFoundError(f"输入图片不存在或不是普通文件: {args.image}")
    if args.output_dir is not None:
        if args.output_dir.exists() and not args.output_dir.is_dir():
            raise NotADirectoryError(f"输出路径不是目录: {args.output_dir}")
        output_names = [
            *(f"blur_sigma_{str(s).replace('.', '_')}.png" for s in BLUR_SIGMAS),
            *(f"noise_sigma_{str(s).replace('.', '_')}.png" for s in NOISE_SIGMAS),
        ]
        for name in output_names:
            if (args.output_dir / name).resolve() == args.image.resolve():
                raise ValueError(f"实验输出不能覆盖输入图片: {args.image}")

    image = load_rgb_image(args.image)
    height, width, _ = image.shape
    print(f"Source: {args.image} ({width}x{height})")
    print(f"Noise RNG seed: {RANDOM_SEED}\n")
    blur_rows, noise_rows, generated = run_experiments(image)
    print_table("Controlled Gaussian blur", blur_rows)
    print()
    print_table("Controlled Gaussian noise", noise_rows)

    if args.output_dir is not None:
        for key, variant in generated.items():
            save_rgb_image(variant, args.output_dir / f"{key}.png")
        print(f"\nGenerated images saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
