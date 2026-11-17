"""在同一张真实照片上执行受控模糊与 Gaussian 噪声实验。"""
# 实验验证脚本
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prismtune.image.algorithms import gaussian_blur
from prismtune.image.core import validate_image
from prismtune.image.metrics import compute_sharpness_metrics


BLUR_SIGMAS = (0.5, 1.0, 2.0, 3.0)
NOISE_SIGMAS = (0.0, 0.01, 0.03, 0.05)
RANDOM_SEED = 2026


@dataclass(frozen=True)
class ExperimentRow:
    variant: str
    sigma: float
    mean_gradient_magnitude: float
    laplacian_variance: float


def load_rgb_image(path: Path) -> np.ndarray:
    """解码图片、校正 EXIF 方向，并返回 RGB float32 [0, 1] 数组。"""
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
    """向每个 RGB 通道独立添加同尺度 Gaussian 噪声并裁剪。"""
    validate_image(image)
    noise = rng.normal(0.0, sigma, size=image.shape).astype(np.float32)
    return np.clip(image + noise, 0.0, 1.0).astype(np.float32)


def calculate_row(image: np.ndarray, variant: str, sigma: float) -> ExperimentRow:
    metrics = compute_sharpness_metrics(image)
    return ExperimentRow(
        variant=variant,
        sigma=sigma,
        mean_gradient_magnitude=metrics.mean_gradient_magnitude,
        laplacian_variance=metrics.laplacian_variance,
    )


def run_experiments(
    image: np.ndarray,
) -> tuple[list[ExperimentRow], list[ExperimentRow], dict[str, np.ndarray]]:
    """运行同源模糊与噪声实验，并返回统计行及生成图片。"""
    validate_image(image)
    generated: dict[str, np.ndarray] = {}

    blur_rows = [calculate_row(image, "Original", 0.0)]
    for sigma in BLUR_SIGMAS:
        blurred = gaussian_blur(image, sigma)
        key = f"blur_sigma_{str(sigma).replace('.', '_')}"
        generated[key] = blurred
        blur_rows.append(calculate_row(blurred, "Gaussian blur", sigma))

    rng = np.random.default_rng(RANDOM_SEED)
    noise_rows: list[ExperimentRow] = []
    for sigma in NOISE_SIGMAS:
        noisy = add_gaussian_noise(image, sigma, rng)
        key = f"noise_sigma_{str(sigma).replace('.', '_')}"
        generated[key] = noisy
        noise_rows.append(calculate_row(noisy, "Gaussian noise", sigma))

    return blur_rows, noise_rows, generated


def save_rgb_image(image: np.ndarray, path: Path) -> None:
    """将实验变体保存为 8-bit PNG；统计始终基于保存前数组。"""
    from PIL import Image

    validate_image(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = np.rint(image * np.float32(255.0)).astype(np.uint8)
    Image.fromarray(encoded).save(path)


def print_table(title: str, rows: list[ExperimentRow]) -> None:
    print(title)
    print(
        f"{'Variant':<18} {'Sigma':>7} "
        f"{'Mean Gradient Magnitude':>25} {'Variance of Laplacian':>25}"
    )
    for row in rows:
        print(
            f"{row.variant:<18} {row.sigma:7.2f} "
            f"{row.mean_gradient_magnitude:25.10f} "
            f"{row.laplacian_variance:25.10f}"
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
