"""通过高斯低频分离提取细节的全局 Unsharp Mask 锐化"""

import math

import numpy as np
from numba import jit, prange

from ..core import (
    copy_image,
    is_same_buffer,
    prepare_output_buffer,
    validate_buffer_overlap,
    validate_image_buffer,
)
from .gaussian import gaussian_blur, validate_gaussian_parameters


def validate_unsharp_parameters(sigma: float, amount: float) -> None:
    """校验 USM 的高斯尺度和细节增强倍率"""
    # 校验高斯平滑尺度和细节增强倍率
    validate_gaussian_parameters(sigma)
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        raise TypeError("amount 必须是有限非负数")
    if not math.isfinite(amount) or amount < 0:
        raise ValueError("amount 必须大于或等于 0 且为有限值")


def unsharp_mask(
    image: np.ndarray,
    sigma: float = 1.0,
    amount: float = 0.5,
    *,
    output_buffer: np.ndarray | None = None,
    scratch_buffer: np.ndarray | None = None,
    validate: bool = True,
) -> np.ndarray:
    """通过高斯低频分离提取并叠加高频细节

    image 为有限的 (H, W, 3) float32 数组，允许数值超出 [0, 1]。
    sigma 为高斯平滑的像素尺度，amount 为细节增强倍率，0 为中性值。
    output_buffer 缺省时创建新数组，指定时须为同形状可写 float32 数组，
    可与 image 完全重合进行原位处理，或使用内存独立的数组；返回实际输出数组。
    scratch_buffer 可提供同形状可写 float32 临时数组，须与输入和输出内存独立。
    缺省时，异地输出复用输出数组保存低频图，原位输出额外申请一份临时数组。
    validate=True 时校验参数、图像和缓冲区；False 时由调用方保证这些前置条件。
    完整管线在处理结束后检查有限性并裁剪，再计算指标和编码。
    """
    # 校验参数、RGB 中间数组及两类可选存储
    if validate:
        validate_unsharp_parameters(sigma, amount)
    output_buffer = prepare_output_buffer(image, output_buffer, validate)

    # 临时缓冲区保存低频图，必须与原图和输出分别独立
    if validate and scratch_buffer is not None:
        validate_image_buffer("scratch_buffer", scratch_buffer, image.shape)
        validate_buffer_overlap("image", image, "scratch_buffer", scratch_buffer)
        validate_buffer_overlap(
            "output_buffer", output_buffer, "scratch_buffer", scratch_buffer
        )

    if amount == 0:
        return copy_image(image, output_buffer)

    # 原位锐化须保留增强前图像，异地输出则可直接将低频图写入输出缓冲区
    blurred = scratch_buffer
    if blurred is None:
        blurred = (
            np.empty_like(image)
            if is_same_buffer(image, output_buffer)
            else output_buffer
        )
    gaussian_blur(image, sigma, output_buffer=blurred, validate=False)

    return _apply_unsharp(image, blurred, np.float32(amount), output_buffer)


@jit(nogil=True, cache=True, parallel=True)
def _apply_unsharp(
    image: np.ndarray,
    blurred: np.ndarray,
    amount: np.float32,
    output_buffer: np.ndarray,
) -> np.ndarray:
    """按行并行提取并叠加高频细节，输出可复用原图或低频图的存储"""
    for y in prange(image.shape[0]):
        for x in range(image.shape[1]):
            for channel in range(3):
                value = image[y, x, channel]
                detail = value - blurred[y, x, channel]
                output_buffer[y, x, channel] = value + amount * detail
    return output_buffer
