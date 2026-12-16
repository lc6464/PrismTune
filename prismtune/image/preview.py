"""从原图生成供交互渲染复用的预览源图"""

from contextlib import closing

import numpy as np
from PIL import Image

from .core import validate_image, validate_rgb_array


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
