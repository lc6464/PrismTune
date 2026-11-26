"""可复用的未增强预览基础图生成。"""

import numpy as np
from PIL import Image

from .core import validate_image


def _validate_limit(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} 必须是正整数")
    if value <= 0:
        raise ValueError(f"{name} 必须大于 0")
    return value


def _preview_size(
    width: int,
    height: int,
    max_width: int,
    max_height: int,
) -> tuple[int, int]:
    scale = min(max_width / width, max_height / height, 1.0)
    target_width = max(1, min(max_width, int(round(width * scale))))
    target_height = max(1, min(max_height, int(round(height * scale))))
    return target_width, target_height


def prepare_preview_source(
    source: np.ndarray,
    *,
    max_width: int = 1280,
    max_height: int = 1280,
) -> np.ndarray:
    """返回可复用、未增强且不超过目标尺寸的 RGB float32 预览源。

    缩小时对三个 float32 颜色通道分别使用 Pillow LANCZOS 重采样，避免
    RGB8 中间量化。已满足限制的输入直接复制，返回值始终独立于输入。
    """
    validate_image(source)
    width_limit = _validate_limit("max_width", max_width)
    height_limit = _validate_limit("max_height", max_height)

    height, width, _ = source.shape
    target_width, target_height = _preview_size(
        width,
        height,
        width_limit,
        height_limit,
    )
    if (target_width, target_height) == (width, height):
        return source.copy()

    resized = np.empty((target_height, target_width, 3), dtype=np.float32)
    # 每个通道用 F（32 位浮点）模式单独重采样，既保留精度，也不会经过 RGB8 量化
    for channel_index in range(3):
        channel_pixels = source[..., channel_index]
        with Image.fromarray(channel_pixels, mode="F") as channel:
            with channel.resize(
                (target_width, target_height),
                resample=Image.Resampling.LANCZOS,
            ) as scaled:
                resized[..., channel_index] = np.asarray(
                    scaled,
                    dtype=np.float32,
                )

    # LANCZOS 的负波瓣可能在强边缘附近产生轻微过冲；仅在最终输出裁剪一次。
    np.clip(resized, np.float32(0.0), np.float32(1.0), out=resized)
    validate_image(resized)
    return resized
