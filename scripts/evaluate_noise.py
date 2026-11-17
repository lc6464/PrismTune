"""评估已知噪声、Bilateral 去噪和复杂纹理上的 Noise Metrics。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prismtune.image.algorithms import bilateral_filter
from prismtune.image.core import validate_image
from prismtune.image.metrics import compute_noise_metrics, compute_sharpness_metrics


RGB_NOISE_SIGMAS = (0.0, 0.01, 0.03, 0.05)
RANDOM_SEED = 2026
LUMINANCE_NOISE_FACTOR = math.sqrt(0.2126**2 + 0.7152**2 + 0.0722**2)
BILATERAL_INPUT_SIGMA = 0.03
BILATERAL_PARAMETERS = {"radius": 2, "sigma_space": 2.0, "sigma_color": 0.1}


@dataclass(frozen=True)
class KnownNoiseRow:
    sigma_rgb: float
    theoretical_sigma_y: float
    estimated_sigma_y: float | None
    absolute_error: float | None
    relative_error: float | None
    clipping_ratio: float
    flat_region_ratio: float
    is_reliable: bool


@dataclass(frozen=True)
class FilterComparisonRow:
    variant: str
    estimated_sigma_y: float | None
    flat_region_ratio: float
    is_reliable: bool
    mean_gradient_magnitude: float
    laplacian_variance: float


@dataclass(frozen=True)
class TextureRow:
    variant: str
    estimated_sigma_y: float | None
    flat_region_ratio: float
    is_reliable: bool


def load_rgb_image(path: Path) -> np.ndarray:
    """解码图片、校正 EXIF 方向，并返回 RGB float32 [0, 1] 数组。"""
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError as error:
        raise RuntimeError("运行噪声实验需要 Pillow") from error

    try:
        with Image.open(path) as source:
            oriented = ImageOps.exif_transpose(source)
            rgb = oriented.convert("RGB")
            image = np.asarray(rgb, dtype=np.float32) / np.float32(255.0)
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"无法读取图片 {path}: {error}") from error

    validate_image(image)
    return image


def add_scaled_noise(
    image: np.ndarray,
    base_noise: np.ndarray,
    sigma_rgb: float,
) -> tuple[np.ndarray, float]:
    """缩放同一标准正态噪声场，并返回图片与发生 RGB 裁剪的像素比例。"""
    validate_image(image)
    if isinstance(sigma_rgb, bool) or not isinstance(sigma_rgb, (int, float)):
        raise TypeError("sigma_rgb 必须是有限非负数")
    if not math.isfinite(sigma_rgb) or sigma_rgb < 0.0:
        raise ValueError("sigma_rgb 必须大于或等于 0 且为有限值")
    if base_noise.shape != image.shape or base_noise.dtype != np.float32:
        raise ValueError("base_noise 必须与 image 同 shape 且 dtype 为 float32")
    unbounded = image + np.float32(sigma_rgb) * base_noise
    clipped_pixels = np.any((unbounded < 0.0) | (unbounded > 1.0), axis=2)
    noisy = np.clip(unbounded, 0.0, 1.0).astype(np.float32)
    return noisy, float(np.mean(clipped_pixels))


def _known_noise_row(
    image: np.ndarray,
    sigma_rgb: float,
    clipping_ratio: float,
) -> KnownNoiseRow:
    theoretical = LUMINANCE_NOISE_FACTOR * sigma_rgb
    metrics = compute_noise_metrics(image)
    estimate = metrics.estimated_noise_sigma
    absolute_error = None if estimate is None else abs(estimate - theoretical)
    relative_error = (
        None
        if estimate is None or theoretical == 0.0
        else absolute_error / theoretical
    )
    return KnownNoiseRow(
        sigma_rgb=sigma_rgb,
        theoretical_sigma_y=theoretical,
        estimated_sigma_y=estimate,
        absolute_error=absolute_error,
        relative_error=relative_error,
        clipping_ratio=clipping_ratio,
        flat_region_ratio=metrics.flat_region_ratio,
        is_reliable=metrics.is_reliable,
    )


def _filter_row(variant: str, image: np.ndarray) -> FilterComparisonRow:
    noise = compute_noise_metrics(image)
    sharpness = compute_sharpness_metrics(image)
    return FilterComparisonRow(
        variant=variant,
        estimated_sigma_y=noise.estimated_noise_sigma,
        flat_region_ratio=noise.flat_region_ratio,
        is_reliable=noise.is_reliable,
        mean_gradient_magnitude=sharpness.mean_gradient_magnitude,
        laplacian_variance=sharpness.laplacian_variance,
    )


def create_texture_images(size: int = 256) -> dict[str, np.ndarray]:
    """创建棋盘格、细条纹、平坦/纹理混合和大面积平滑渐变。"""
    indices = np.indices((size, size))
    checkerboard = (0.1 + 0.8 * (indices.sum(axis=0) % 2)).astype(np.float32)
    stripes = (0.1 + 0.8 * (indices[1] % 2)).astype(np.float32)
    mixed = checkerboard.copy()
    mixed[:, : size // 2] = 0.5
    gradient = np.tile(
        np.linspace(0.1, 0.9, size, dtype=np.float32), (size, 1)
    )

    return {
        name: np.repeat(values[..., np.newaxis], 3, axis=2).astype(np.float32)
        for name, values in (
            ("Checkerboard", checkerboard),
            ("Fine stripes", stripes),
            ("Flat + texture", mixed),
            ("Smooth gradient", gradient),
        )
    }


def run_experiments(
    image: np.ndarray,
) -> tuple[
    list[KnownNoiseRow],
    list[FilterComparisonRow],
    list[TextureRow],
    dict[str, np.ndarray],
]:
    """运行三组实验并返回表格数据和可选保存的图片。"""
    validate_image(image)
    rng = np.random.default_rng(RANDOM_SEED)
    base_noise = rng.normal(0.0, 1.0, size=image.shape).astype(np.float32)

    known_rows: list[KnownNoiseRow] = []
    generated: dict[str, np.ndarray] = {}
    noisy_for_bilateral: np.ndarray | None = None
    for sigma in RGB_NOISE_SIGMAS:
        noisy, clipping_ratio = add_scaled_noise(image, base_noise, sigma)
        known_rows.append(_known_noise_row(noisy, sigma, clipping_ratio))
        key = f"noise_sigma_{str(sigma).replace('.', '_')}"
        generated[key] = noisy
        if sigma == BILATERAL_INPUT_SIGMA:
            noisy_for_bilateral = noisy

    if noisy_for_bilateral is None:
        raise RuntimeError("Bilateral 实验所需的噪声变体未生成")
    denoised = bilateral_filter(noisy_for_bilateral, **BILATERAL_PARAMETERS)
    generated["bilateral_denoised"] = denoised
    filter_rows = [
        _filter_row("Original", image),
        _filter_row(f"Noisy RGB sigma={BILATERAL_INPUT_SIGMA:.2f}", noisy_for_bilateral),
        _filter_row("Bilateral denoised", denoised),
    ]

    texture_rows: list[TextureRow] = []
    for name, texture in create_texture_images().items():
        metrics = compute_noise_metrics(texture)
        texture_rows.append(
            TextureRow(
                variant=name,
                estimated_sigma_y=metrics.estimated_noise_sigma,
                flat_region_ratio=metrics.flat_region_ratio,
                is_reliable=metrics.is_reliable,
            )
        )

    return known_rows, filter_rows, texture_rows, generated


def save_rgb_image(image: np.ndarray, path: Path) -> None:
    from PIL import Image

    validate_image(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = np.rint(image * np.float32(255.0)).astype(np.uint8)
    Image.fromarray(encoded).save(path)


def _number(value: float | None) -> str:
    return "None" if value is None else f"{value:.10f}"


def print_known_noise_table(rows: list[KnownNoiseRow]) -> None:
    print("Experiment A: known Gaussian noise")
    print(
        f"{'RGB sigma':>9} {'Theory Y':>12} {'Estimated Y':>14} "
        f"{'Abs error':>12} {'Rel error %':>13} {'Clip %':>10} "
        f"{'Flat %':>10} {'Reliable':>9}"
    )
    for row in rows:
        relative = "N/A" if row.relative_error is None else f"{100*row.relative_error:.6f}"
        print(
            f"{row.sigma_rgb:9.2f} {row.theoretical_sigma_y:12.10f} "
            f"{_number(row.estimated_sigma_y):>14} {_number(row.absolute_error):>12} "
            f"{relative:>13} {100*row.clipping_ratio:10.6f} "
            f"{100*row.flat_region_ratio:10.6f} {str(row.is_reliable):>9}"
        )


def print_filter_table(rows: list[FilterComparisonRow]) -> None:
    print("\nExperiment B: Bilateral denoising")
    print(
        f"{'Variant':<24} {'Estimated Y':>14} {'Flat %':>10} {'Reliable':>9} "
        f"{'Mean gradient':>15} {'Laplacian var':>15}"
    )
    for row in rows:
        print(
            f"{row.variant:<24} {_number(row.estimated_sigma_y):>14} "
            f"{100*row.flat_region_ratio:10.6f} {str(row.is_reliable):>9} "
            f"{row.mean_gradient_magnitude:15.10f} {row.laplacian_variance:15.10f}"
        )


def print_texture_table(rows: list[TextureRow]) -> None:
    print("\nExperiment C: synthetic structures")
    print(f"{'Variant':<20} {'Estimated Y':>14} {'Flat %':>10} {'Reliable':>9}")
    for row in rows:
        print(
            f"{row.variant:<20} {_number(row.estimated_sigma_y):>14} "
            f"{100*row.flat_region_ratio:10.6f} {str(row.is_reliable):>9}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PrismTune Noise Metrics.")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.image.is_file():
        raise FileNotFoundError(f"输入图片不存在或不是普通文件: {args.image}")
    if args.output_dir is not None and args.output_dir.exists() and not args.output_dir.is_dir():
        raise NotADirectoryError(f"输出路径不是目录: {args.output_dir}")
    if args.output_dir is not None:
        output_names = [
            *(f"noise_sigma_{str(s).replace('.', '_')}.png" for s in RGB_NOISE_SIGMAS),
            "bilateral_denoised.png",
        ]
        for name in output_names:
            if (args.output_dir / name).resolve() == args.image.resolve():
                raise ValueError(f"实验输出不能覆盖输入图片: {args.image}")

    image = load_rgb_image(args.image)
    height, width, _ = image.shape
    print(f"Source: {args.image} ({width}x{height})")
    print(f"Noise RNG seed: {RANDOM_SEED}")
    print(f"Luminance factor: {LUMINANCE_NOISE_FACTOR:.10f}")
    print(f"Bilateral parameters: {BILATERAL_PARAMETERS}\n")
    known, filtered, textures, generated = run_experiments(image)
    print_known_noise_table(known)
    print_filter_table(filtered)
    print_texture_table(textures)

    if args.output_dir is not None:
        for key, variant in generated.items():
            output_path = args.output_dir / f"{key}.png"
            save_rgb_image(variant, output_path)
        print(f"\nGenerated images saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
