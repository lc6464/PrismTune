"""JPEG、PNG 与 WebP 静态图像的解码、色彩转换与编码"""

import warnings
from contextlib import ExitStack, closing
from io import BytesIO

import numpy as np
from PIL import Image, ImageCms, ImageOps

from .core import validate_image

SUPPORTED_FORMATS = frozenset({"JPEG", "PNG", "WEBP"})
# 原始文件大小上限为 50 MiB
MAX_INPUT_BYTES = 50 * 1024 * 1024
# 图像编解码允许的最大像素总数
MAX_IMAGE_PIXELS = 48_000_000
# 各格式统一采用 libwebp 的单边上限，便于按原始分辨率导出
MAX_IMAGE_DIMENSION = 16_383


class ImageDecodeError(ValueError):
    """图像文件无法解码或不符合导入要求"""


def _check_png_bit_depth(data: bytes) -> None:
    """从 PNG 文件头校验原始位深"""
    # 首个数据块应为 IHDR，包含 13 字节的图像头数据
    if (
        len(data) < 33
        or int.from_bytes(data[8:12], "big") != 13
        or data[12:16] != b"IHDR"
    ):
        raise ImageDecodeError("PNG 缺少完整有效的 IHDR 数据块")

    # Pillow 可能将 16 位彩色 PNG 映射到 RGB 或 RGBA 模式
    # IHDR 的宽高字段各占 4 字节，紧随其后的是原始位深
    bit_depth = data[24]
    if bit_depth not in {1, 2, 4, 8}:
        raise ImageDecodeError(f"PNG 位深为 {bit_depth} 位，仅支持 1、2、4 或 8 位")


def _check_image_dimensions(width: int, height: int) -> None:
    """校验图像宽高与总像素数"""
    if width <= 0 or height <= 0:
        raise ValueError("图像宽度和高度必须大于 0")
    if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
        raise ValueError(
            f"图像尺寸为 {width}x{height}，超过单边限制 {MAX_IMAGE_DIMENSION} 像素"
        )
    pixel_count = width * height
    if pixel_count > MAX_IMAGE_PIXELS:
        raise ValueError(f"图像像素数 {pixel_count} 超过限制 {MAX_IMAGE_PIXELS}")


def _check_decode_metadata(image: Image.Image, data: bytes) -> None:
    """在加载像素前校验图像格式、尺寸与颜色模式"""
    frame_count = getattr(image, "n_frames", 1)
    if frame_count != 1:
        raise ImageDecodeError(f"图像包含 {frame_count} 帧，仅支持单帧图像")

    actual_format = (image.format or "").upper()
    if actual_format not in SUPPORTED_FORMATS:
        display_format = actual_format or "未知"
        raise ImageDecodeError(f"不支持的图像格式：{display_format}")

    # 尺寸检查与编码路径共用，解码失败时统一转换为解码异常
    try:
        _check_image_dimensions(*image.size)
    except ValueError as error:
        raise ImageDecodeError(str(error)) from error

    if actual_format == "PNG":
        _check_png_bit_depth(data)
    if image.mode not in {"1", "RGB", "L", "RGBA", "LA", "P"}:
        raise ImageDecodeError(f"不支持的颜色模式：{image.mode}")


def _convert_to_working_srgb(
    image: Image.Image,
    icc_profile: bytes,
) -> Image.Image:
    """按嵌入的 ICC Profile 将颜色转换到 sRGB，保留原有透明度"""
    try:
        source_profile = ImageCms.ImageCmsProfile(BytesIO(icc_profile))
    except (ImageCms.PyCMSError, OSError, ValueError) as error:
        raise ImageDecodeError("无效的 ICC Profile") from error

    source_space = source_profile.profile.xcolor_space
    if isinstance(source_space, bytes):
        source_space = source_space.decode("ascii", errors="replace")
    source_space = source_space.strip().upper()
    if source_space not in {"RGB", "GRAY"}:
        raise ImageDecodeError(f"不支持的 ICC 源颜色空间：{source_space or '未知'}")

    # 灰度配置文件需要原始灰度值，调色板图像则先展开为 RGB
    grayscale = image.mode in {"1", "L", "LA"}
    if grayscale != (source_space == "GRAY"):
        raise ImageDecodeError(
            f"ICC Profile 颜色空间 {source_space} 与图像模式 {image.mode} 不匹配"
        )

    # 仅在需要展开调色板、透明色或转换通道布局时创建临时图像
    mode = "L" if grayscale else "RGB"
    has_alpha = image.has_transparency_data
    with ExitStack() as stack:
        target = mode + "A" if has_alpha else mode
        normalized = image
        if image.mode != target:
            normalized = stack.enter_context(closing(image.convert(target)))

        # 单独保留透明度，颜色转换只处理灰度或 RGB 通道
        color = normalized
        if has_alpha:
            color = stack.enter_context(closing(normalized.convert(mode)))

        try:
            converted = ImageCms.profileToProfile(
                color,
                source_profile,
                ImageCms.createProfile("sRGB"),
                outputMode="RGB",
            )
        except ImageCms.PyCMSError as error:
            raise ImageDecodeError(
                "无法按嵌入的 ICC Profile 将图像转换为 sRGB"
            ) from error

        if has_alpha:
            with closing(normalized.getchannel("A")) as alpha:
                converted.putalpha(alpha)
        return converted


def _decode_pixels(image: Image.Image) -> np.ndarray:
    """将图像转换为 sRGB 并提取 RGB8 像素数组

    未嵌入 ICC Profile 时按 sRGB 解释颜色，透明区域合成到白色背景。
    """
    icc_profile = image.info.get("icc_profile")
    with ExitStack() as stack:
        # 复用通道布局已符合要求的源图，临时图像由当前作用域释放
        normalized = image
        if icc_profile is not None:
            if not isinstance(icc_profile, bytes):
                raise ImageDecodeError("图像 ICC Profile 数据类型无效")
            normalized = _convert_to_working_srgb(image, icc_profile)
            stack.callback(normalized.close)
        else:
            mode = "RGBA" if image.has_transparency_data else "RGB"
            if image.mode != mode:
                normalized = stack.enter_context(closing(image.convert(mode)))

        # 直接使用 Alpha 通道作为蒙版，在 RGB 背景上合成
        if normalized.mode == "RGBA":
            background = Image.new("RGB", normalized.size, "white")
            stack.callback(background.close)
            background.paste(normalized, mask=normalized)
            normalized = background

        return np.asarray(normalized, dtype=np.uint8)


def decode_image(data: bytes) -> np.ndarray:
    """将单帧 JPEG、PNG 或 WebP 文件解码为标准 sRGB 图像

    按 EXIF 方向校正图像后转换颜色，返回范围 [0, 1] 的 (H, W, 3) float32 数组。
    文件损坏或不符合导入要求时抛出 ImageDecodeError。
    """
    if not isinstance(data, bytes):
        raise TypeError("data 必须是 bytes")
    if not data:
        raise ImageDecodeError("图像数据不能为空")
    if len(data) > MAX_INPUT_BYTES:
        raise ImageDecodeError(
            f"图像数据大小 {len(data)} 字节超过限制 {MAX_INPUT_BYTES} 字节"
        )

    try:
        # 将 Pillow 的超大图像警告作为解码错误处理
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with BytesIO(data) as buffer, closing(Image.open(buffer)) as encoded:
                # 先检查文件头，避免为超限图像分配像素缓冲区
                _check_decode_metadata(encoded, data)
                # 原地校正 EXIF 方向，免去方向正常时的整图复制
                ImageOps.exif_transpose(encoded, in_place=True)
                rgb8 = _decode_pixels(encoded)
    except ImageDecodeError:
        raise
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as error:
        raise ImageDecodeError("图像像素数超过解码安全上限") from error
    except (OSError, SyntaxError, ValueError) as error:
        raise ImageDecodeError("无法解码图像数据") from error

    # 释放解码和颜色转换的临时图像后再分配浮点数组
    # RGB8 通道值均在 [0, 255] 内，归一化后即可得到标准范围的有限值
    return np.divide(rgb8, np.float32(255.0), dtype=np.float32)


def _validate_quality(quality: object) -> int:
    if isinstance(quality, bool) or not isinstance(quality, int):
        raise TypeError("quality 必须是 1 到 100 的整数")
    if quality < 1 or quality > 100:
        raise ValueError("quality 必须位于 [1, 100]")
    return quality


def _encoding_options(
    format: str,
    quality: int | None,
    lossless: bool | None,
) -> dict[str, object]:
    """校验输出格式和编码参数，生成 Pillow 保存选项"""
    # 统一格式名称，文件扩展名 JPG 对应 Pillow 的 JPEG 编码器
    if not isinstance(format, str):
        raise TypeError("format 必须是字符串")
    output_format = format.upper()
    if output_format == "JPG":
        output_format = "JPEG"
    if output_format not in SUPPORTED_FORMATS:
        raise ValueError(f"不支持的输出格式：{format}")

    if lossless is not None and not isinstance(lossless, bool):
        raise TypeError("lossless 必须是 bool 或 None")

    if output_format == "PNG":
        if quality is not None:
            raise ValueError("PNG 不接受 quality 参数")
        if lossless is not None:
            raise ValueError("PNG 固定使用无损压缩，不接受 lossless 参数")
        return {"format": output_format, "compress_level": 6}

    if output_format == "JPEG":
        if lossless is not None:
            raise ValueError("JPEG 不接受 lossless 参数")
        jpeg_quality = 92 if quality is None else _validate_quality(quality)
        return {
            "format": output_format,
            "quality": jpeg_quality,
            "subsampling": 0,
            "optimize": True,
        }

    # WebP 有损编码的 quality 控制图像质量，无损编码的 quality 控制压缩工作量
    webp_quality = 80 if quality is None else _validate_quality(quality)
    options: dict[str, object] = {"format": output_format, "quality": webp_quality}
    if lossless is not None:
        options["lossless"] = lossless
    return options


def encode_image(
    image: np.ndarray,
    format: str = "PNG",
    *,
    quality: int | None = None,
    lossless: bool | None = None,
    validate_input: bool = True,
) -> bytes:
    """将标准 sRGB 图像编码为 JPEG、PNG 或 WebP 文件内容

    输入为范围 [0, 1] 的 (H, W, 3) float32 数组，编码前逐通道舍入到 8 位整数。
    PNG 与无损 WebP 保留量化后的 RGB8 像素值。
    validate_input 默认校验输入图像，关闭时由调用方保证图像符合上述约定。
    编码参数和图像尺寸始终按输出要求检查。
    """
    options = _encoding_options(format, quality, lossless)

    # 在遍历像素和分配量化缓冲区前检查图像尺寸
    if isinstance(image, np.ndarray) and image.ndim >= 2:
        height, width = image.shape[:2]
        _check_image_dimensions(width, height)
    if validate_input:
        validate_image(image)

    # 将通道值映射到 [0, 255]，复用缩放结果进行原地舍入
    scaled = np.multiply(image, np.float32(255.0), dtype=np.float32)
    np.rint(scaled, out=scaled)
    quantized = scaled.astype(np.uint8)
    # 48 MP 时 float32 中间量约 549 MiB，编码前先释放
    del scaled

    # 编码器故障与输入文件的解码错误分别交由调用方处理
    try:
        with closing(Image.fromarray(quantized)) as encoded_image, BytesIO() as buffer:
            encoded_image.save(buffer, **options)
            return buffer.getvalue()
    except OSError as error:
        raise RuntimeError(f"当前 Pillow 环境无法编码 {format}: {error}") from error
