"""RGB 图像处理缓冲区的分配、复用与存储校验"""

import numpy as np

from .validation import validate_rgb_array


def validate_image_buffer(
    name: str, buffer: np.ndarray, shape: tuple[int, ...]
) -> None:
    """校验指定形状的可写 float32 图像缓冲区"""
    # 检查存储的类型、形状和可写性，旧像素值可由后续计算覆盖
    if not isinstance(buffer, np.ndarray):
        raise TypeError(f"{name} 必须是 numpy.ndarray")
    if buffer.shape != shape:
        raise ValueError(f"{name} 的形状必须为 {shape}")
    if buffer.dtype != np.float32:
        raise ValueError(f"{name} 的 dtype 必须为 numpy.float32")
    if not buffer.flags.writeable:
        raise ValueError(f"{name} 必须可写")


def is_same_buffer(buffer_a: np.ndarray, buffer_b: np.ndarray) -> bool:
    """判断两个数组是否指向布局完全相同的同一数据区域"""
    return buffer_a is buffer_b or (
        buffer_a.ctypes.data == buffer_b.ctypes.data
        and buffer_a.shape == buffer_b.shape
        and buffer_a.dtype == buffer_b.dtype
        and buffer_a.strides == buffer_b.strides
    )


def validate_buffer_overlap(
    name_a: str,
    buffer_a: np.ndarray,
    name_b: str,
    buffer_b: np.ndarray,
    allow_exact_overlap: bool = False,
) -> None:
    """校验两个数组的存储独立性，并按选项允许完全重合

    buffer_a、buffer_b 为已确认类型的数组，name_a、name_b 用于错误信息。
    完全重合指数据起点、形状、类型和步长相同，包括表示同一布局的不同视图。
    """
    # 允许完全重合时，同一对象或同布局视图直接通过
    if allow_exact_overlap and is_same_buffer(buffer_a, buffer_b):
        return

    # 独立数组可分别读写，相交时按本次调用的原位约束判断
    if not np.shares_memory(buffer_a, buffer_b):
        return

    requirement = "内存独立或完全重合" if allow_exact_overlap else "内存独立"
    raise ValueError(f"{name_a} 与 {name_b} 必须{requirement}")


def prepare_output_buffer(
    image: np.ndarray, output_buffer: np.ndarray | None = None, validate: bool = True
) -> np.ndarray:
    """准备 RGB 调节算法的输出缓冲区

    缺省时分配与输入同形状、同类型的独立数组，指定时返回调用方提供的数组。
    默认校验输入的格式和有限性，要求输出可写且与输入完全重合或内存独立。
    管线已校验输入并管理工作缓冲区时可传入 validate=False。
    """
    if validate:
        validate_rgb_array(image)
        if output_buffer is not None:
            validate_image_buffer("output_buffer", output_buffer, image.shape)
            validate_buffer_overlap(
                "image", image, "output_buffer", output_buffer, allow_exact_overlap=True
            )
    return np.empty_like(image) if output_buffer is None else output_buffer


def copy_image(image: np.ndarray, output_buffer: np.ndarray) -> np.ndarray:
    """将图像复制到已准备的输出缓冲区，存储完全重合时直接返回该缓冲区"""
    if not is_same_buffer(image, output_buffer):
        np.copyto(output_buffer, image)
    return output_buffer
