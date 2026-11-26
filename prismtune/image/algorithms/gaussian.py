"""自行生成高斯核并通过可分离卷积平滑 RGB 中间数组

高斯平滑提取图像的低频信息，为 USM 的高频细节提取提供基础。
二维高斯核可分解为水平核与垂直核的乘积，因此依次执行两次一维卷积，
即可得到二维平滑结果，并将每个像素的核计算量从平方级降为线性级。
镜像填充处理图像边界，卷积只沿空间轴进行，RGB 通道分别计算。
"""

import math

import numpy as np

from ..core.validation import validate_rgb_array


def gaussian_kernel_1d(sigma: float, radius: int | None = None) -> np.ndarray:
    """生成归一化的一维高斯卷积核

    sigma 是以像素为单位的标准差，决定权重分布的宽度。
    radius 控制截断范围及核长度，默认取 ceil(3 * sigma)，核长度为 2 * radius + 1。
    在对称采样位置计算 exp(-x^2 / (2 * sigma^2))，再将权重和归一化为 1。
    """
    # 校验高斯尺度及截断半径，缺省半径取三个标准差向上取整
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
        raise TypeError("sigma 必须是数字")
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma 必须大于 0 且为有限值")
    if radius is None:
        radius = math.ceil(3 * sigma)
    elif isinstance(radius, bool) or not isinstance(radius, int):
        raise TypeError("radius 必须是非负整数或 None")
    if radius < 0:
        raise ValueError("radius 不能小于 0")

    # 生成从 -radius 到 radius 的对称采样位置，零点对应核中心
    positions = np.arange(-radius, radius + 1, dtype=np.float64)

    # 计算各采样位置的高斯权重，先按 sigma 缩放以避免 sigma 平方下溢
    # 极小尺度下，远离中心的距离可溢出为无穷，其权重按 exp(-inf)=0 处理
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(-0.5 * np.square(positions / sigma))

    # 归一化权重，输出统一为 float32
    weights /= weights.sum()
    return weights.astype(np.float32)


def _mirror_indices(length: int, radius: int) -> np.ndarray:
    """返回镜像扩展后各位置对应的原始下标，不重复边缘像素

    位置范围为 [-radius, length + radius)。例如长度 4 时序列为
    d c b | a b c d | c b a，周期为 2 * (length - 1)。
    """
    positions = np.arange(-radius, length + radius)
    if length == 1:
        return np.zeros_like(positions)
    period = 2 * (length - 1)
    folded = np.mod(positions, period)
    return np.where(folded < length, folded, period - folded)


def _convolve_axis(image: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """沿指定空间轴做一维卷积，核中心对齐当前像素

    先按镜像下标复制出扩展数组，再对每个核权重累加一次平移后的切片。
    返回独立的 float32 数组。
    """
    radius = (kernel.shape[0] - 1) // 2
    length = image.shape[axis]
    padded = np.take(image, _mirror_indices(length, radius), axis=axis)

    output = np.zeros(image.shape, dtype=np.float32)
    for tap, weight in enumerate(kernel):
        window = [slice(None)] * image.ndim
        window[axis] = slice(tap, tap + length)
        output += weight * padded[tuple(window)]
    return output


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """通过水平和垂直一维卷积平滑 RGB 中间数组

    输入为有限的 (H, W, 3) float32 数组，允许数值超出 [0, 1]。
    返回同尺寸的独立 float32 平滑结果，保留中间数值范围。
    最终图像的范围裁剪由调用方在完整处理链结束后执行。
    """
    validate_rgb_array(image)

    kernel = gaussian_kernel_1d(sigma)

    # 先沿宽度平滑，再沿高度平滑，两次一维卷积等价于二维高斯卷积
    horizontal = _convolve_axis(image, kernel, axis=1)
    return _convolve_axis(horizontal, kernel, axis=0)
