"""从原图生成供交互渲染复用的预览源图"""

from contextlib import closing

import numpy as np
from PIL import Image

from .core import validate_image, validate_rgb_array
from .io import _integer_to_float32_rgb, _prepare_srgb_integer_pixels

# 8 位无透明通道逐通道查表：直接由 Pillow L 模式转 F 模式，省去整张单通道 float32 副本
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
        with closing(Image.fromarray(source[..., channel_index])) as channel:
            scaled = channel.resize(
                (target_width, target_height), Image.Resampling.LANCZOS
            )
            with closing(scaled):
                resized[..., channel_index] = np.asarray(scaled)

    # 先检查重采样结果的有限性，避免裁剪掩盖无穷值
    # 将 LANCZOS 在高对比度边缘产生的过冲裁剪到标准范围
    validate_rgb_array(resized)
    np.clip(resized, 0.0, 1.0, out=resized)
    return resized


def _resize_uint8_channel(
    channel: np.ndarray, target_size: tuple[int, int]
) -> np.ndarray:
    """用 Pillow 查表将单通道 uint8 直接转为 F 模式并执行 LANCZOS 缩放"""
    contiguous = np.ascontiguousarray(channel)
    with closing(Image.fromarray(contiguous, mode="L")) as l_image:
        del contiguous
        with closing(l_image.point(_UINT8_TO_FLOAT32_LUT, mode="F")) as f_image:
            with closing(f_image.resize(target_size, Image.Resampling.LANCZOS)) as scaled:
                return np.asarray(scaled)


def _resize_float32_channel(
    channel_f32: np.ndarray, target_size: tuple[int, int]
) -> np.ndarray:
    """将单通道 float32 交给 Pillow 执行 LANCZOS 缩放"""
    with closing(Image.fromarray(channel_f32)) as f_image:
        with closing(f_image.resize(target_size, Image.Resampling.LANCZOS)) as scaled:
            return np.asarray(scaled)


def prepare_preview_from_bytes(
    data: bytes,
    *,
    max_width: int = 1280,
    max_height: int = 1280,
) -> tuple[np.ndarray, tuple[int, int], int]:
    """直接从图像文件字节逐通道生成预览源图，返回预览数组、原图宽高与原始位深

    与 decode_image 后再调用 prepare_preview_source 保持相同数值语义，
    支持 JPEG、PNG、WebP 与 HEIC/HEIF（含 10/12/16 位高位深输入），
    在缩图路径中避免常驻全分辨率三通道 float32 数组。
    """
    # 先校验标量尺寸上限，再解码图像字节
    _validate_limit("max_width", max_width)
    _validate_limit("max_height", max_height)

    pixels, alpha, color_max, alpha_max, bit_depth = _prepare_srgb_integer_pixels(data)
    height, width = pixels.shape[:2]
    target_width, target_height = _preview_size(width, height, max_width, max_height)
    if (target_width, target_height) == (width, height):
        return (
            _integer_to_float32_rgb(pixels, alpha, color_max, alpha_max),
            (width, height),
            bit_depth,
        )

    target_size = (target_width, target_height)
    resized = np.empty((target_height, target_width, 3), dtype=np.float32)

    # 无透明通道的 8 位图像使用 Pillow 查表直转 F 模式，省去额外的单通道 NumPy float32 数组
    if alpha is None and pixels.dtype == np.uint8 and color_max == 255:
        if pixels.ndim == 2:
            plane = _resize_uint8_channel(pixels, target_size)
            resized[...] = plane[..., None]
        else:
            for channel_index in range(3):
                resized[..., channel_index] = _resize_uint8_channel(
                    pixels[..., channel_index], target_size
                )
    else:
        # 含透明通道或高位深图像逐通道归一化并合成白底，同样避免全分辨率三通道浮点数组
        opacity = (
            np.divide(alpha, np.float32(alpha_max), dtype=np.float32)
            if alpha is not None
            else None
        )
        white_contrib = (
            np.subtract(np.float32(1.0), opacity) if opacity is not None else None
        )

        def _scale_plane(plane: np.ndarray) -> np.ndarray:
            channel_f32 = np.divide(plane, np.float32(color_max), dtype=np.float32)
            if opacity is not None and white_contrib is not None:
                np.multiply(channel_f32, opacity, out=channel_f32)
                np.add(channel_f32, white_contrib, out=channel_f32)
            return _resize_float32_channel(channel_f32, target_size)

        if pixels.ndim == 2:
            scaled = _scale_plane(pixels)
            resized[...] = scaled[..., None]
        else:
            for channel_index in range(3):
                resized[..., channel_index] = _scale_plane(pixels[..., channel_index])

    # 先检查重采样结果的有限性，再将 LANCZOS 边缘过冲裁剪到标准范围
    validate_rgb_array(resized)
    np.clip(resized, 0.0, 1.0, out=resized)
    return resized, (width, height), bit_depth
