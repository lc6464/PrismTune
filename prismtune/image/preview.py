"""从原图生成供交互渲染复用的预览源图"""

from contextlib import closing

import numpy as np
from PIL import Image

from .core import validate_image, validate_rgb_array
from .io import decode_integer_pixels

# 将 8 位通道值映射到 [0, 1]，使用与完整解码相同的 float32 除法
_UINT8_TO_FLOAT32_LUT = tuple(
    float(np.float32(value) / np.float32(255.0)) for value in range(256)
)


def _validate_limit(name: str, value: int) -> None:
    """校验预览宽度或高度上限"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} 必须是正整数")
    if value <= 0:
        raise ValueError(f"{name} 必须大于 0")


def _preview_size(
    width: int, height: int, max_width: int, max_height: int
) -> tuple[int, int]:
    """按原图宽高比计算限制范围内的预览尺寸"""
    # 小图保持原尺寸，极窄图像的短边至少保留一个像素
    scale = min(max_width / width, max_height / height, 1.0)
    return max(1, round(width * scale)), max(1, round(height * scale))


def prepare_preview_source(
    source: np.ndarray,
    *,
    max_width: int = 1280,
    max_height: int = 1280,
    validate_input: bool = True,
) -> np.ndarray:
    """按指定尺寸限制生成独立的预览源图

    输入和输出均为范围 [0, 1] 的 float32 sRGB 图像。
    原图超过任一尺寸上限时按比例缩小，否则直接返回原图副本。
    validate_input 默认校验输入图像，关闭时由调用方保证源图符合上述约定。
    """
    # 先检查尺寸上限，再遍历原图校验像素值
    _validate_limit("max_width", max_width)
    _validate_limit("max_height", max_height)
    if validate_input:
        validate_image(source)

    height, width, _ = source.shape
    target_width, target_height = _preview_size(width, height, max_width, max_height)
    if (target_width, target_height) == (width, height):
        return source.copy()

    # 逐通道以 float32 重采样，避免缩放前量化到 8 位
    resized = np.empty((target_height, target_width, 3), dtype=np.float32)
    for channel_index in range(3):
        resized[..., channel_index] = _resize_float32_channel(
            source[..., channel_index], (target_width, target_height)
        )

    # 先检查重采样结果的有限性，避免裁剪掩盖无穷值
    # 将 LANCZOS 在高对比度边缘产生的过冲裁剪到标准范围
    validate_rgb_array(resized)
    np.clip(resized, 0.0, 1.0, out=resized)
    return resized


def _resize_uint8_channel(
    channel: np.ndarray, target_size: tuple[int, int]
) -> np.ndarray:
    """用 Pillow 查表将单通道 uint8 直接转为 F 模式并执行 LANCZOS 缩放"""
    # RGB 数组中的单个通道通常跨步存储，先整理为 Pillow 可直接读取的连续数组
    with closing(
        Image.fromarray(np.ascontiguousarray(channel), mode="L")
    ) as byte_image:
        # 通过查表从 L 模式直接转为 F 模式，省去一份原尺寸的 NumPy float32 通道数组
        with closing(byte_image.point(_UINT8_TO_FLOAT32_LUT, mode="F")) as float_image:
            with closing(
                float_image.resize(target_size, Image.Resampling.LANCZOS)
            ) as scaled:
                return np.asarray(scaled)


def _resize_float32_channel(
    channel: np.ndarray, target_size: tuple[int, int]
) -> np.ndarray:
    """将单通道 float32 交给 Pillow 执行 LANCZOS 缩放"""
    with closing(Image.fromarray(channel)) as float_image:
        with closing(
            float_image.resize(target_size, Image.Resampling.LANCZOS)
        ) as scaled:
            return np.asarray(scaled)


def prepare_preview_from_bytes(
    data: bytes,
    *,
    max_width: int = 1280,
    max_height: int = 1280,
) -> tuple[np.ndarray, tuple[int, int], int, str]:
    """直接从图像文件字节逐通道生成预览源图，返回预览数组、原图宽高、位深与格式

    支持 JPEG、PNG、WebP 和 HEIC/HEIF，包括 16 位 PNG 和 10/12 位 HEIF。
    返回方向校正后的原图尺寸，预览像素与依次调用 decode_image 和 prepare_preview_source 的结果一致。
    缩图时逐通道归一化和重采样，省去全分辨率三通道 float32 数组。
    """
    # 先校验标量尺寸上限，再解码图像字节
    _validate_limit("max_width", max_width)
    _validate_limit("max_height", max_height)

    # 根据方向校正后的尺寸决定是否缩图，小图直接转换为标准图像
    decoded = decode_integer_pixels(data)
    pixels = decoded.pixels
    height, width = pixels.shape[:2]
    target_width, target_height = _preview_size(width, height, max_width, max_height)
    if (target_width, target_height) == (width, height):
        return (
            decoded.to_float32_srgb(),
            (width, height),
            decoded.bit_depth,
            decoded.source_format,
        )

    target_size = (target_width, target_height)
    resized = np.empty((target_height, target_width, 3), dtype=np.float32)

    # 无透明通道的 8 位图像可直接查表，灰度图只需缩放一次
    if decoded.alpha is None and pixels.dtype == np.uint8 and decoded.color_max == 255:
        if pixels.ndim == 2:
            gray = _resize_uint8_channel(pixels, target_size)
            resized[...] = gray[..., None]
        else:
            for channel_index in range(3):
                resized[..., channel_index] = _resize_uint8_channel(
                    pixels[..., channel_index], target_size
                )
    else:
        # 高位深或带透明通道的图像按各自的有效上限归一化
        # 有透明通道时预先计算各颜色通道共用的不透明度和白底贡献
        opacity = (
            np.divide(decoded.alpha, np.float32(decoded.alpha_max), dtype=np.float32)
            if decoded.alpha is not None
            else None
        )
        background_weight = (
            np.subtract(np.float32(1.0), opacity) if opacity is not None else None
        )

        def _resize_channel(channel: np.ndarray) -> np.ndarray:
            """按有效上限归一化单通道，合成白底后缩放"""
            normalized = np.divide(
                channel, np.float32(decoded.color_max), dtype=np.float32
            )
            # 在原始尺寸下合成白底，避免透明像素的颜色渗入缩放后的边缘
            if opacity is not None and background_weight is not None:
                np.multiply(normalized, opacity, out=normalized)
                np.add(normalized, background_weight, out=normalized)
            return _resize_float32_channel(normalized, target_size)

        if pixels.ndim == 2:
            gray = _resize_channel(pixels)
            resized[...] = gray[..., None]
        else:
            for channel_index in range(3):
                resized[..., channel_index] = _resize_channel(
                    pixels[..., channel_index]
                )

    # 先检查重采样结果的有限性，再将 LANCZOS 边缘过冲裁剪到标准范围
    validate_rgb_array(resized)
    np.clip(resized, 0.0, 1.0, out=resized)
    return resized, (width, height), decoded.bit_depth, decoded.source_format
