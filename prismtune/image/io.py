"""JPEG、PNG 与 WebP 的受限静态图像解码和编码。"""

from io import BytesIO
import warnings

import numpy as np
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError

from .core import validate_image


SUPPORTED_FORMATS = frozenset({"JPEG", "PNG", "WEBP"})
MAX_INPUT_BYTES = 50 * 1024 * 1024
# PROJECT_PLAN 第 28 节：全图 48 MP 与单轴 16,384 像素须同时满足
MAX_DECODE_PIXELS = 48_000_000
MAX_IMAGE_DIMENSION = 16_384
# libwebp 的单轴上限比项目上限小 1，WebP 编码需单独拒绝
WEBP_MAX_DIMENSION = 16_383
# WebP 编码工作量；预览缓存键引用同一常量，保证键与实际编码一致
WEBP_METHOD = 4


def _check_png_bit_depth(data: bytes) -> None:
    """允许可安全转为 RGB8 的 PNG，拒绝 16-bit 等高位深输入。"""
    png_signature = b"\x89PNG\r\n\x1a\n"
    if not data.startswith(png_signature):
        return

    if (
        len(data) < 33
        or int.from_bytes(data[8:12], "big") != 13
        or data[12:16] != b"IHDR"
    ):
        raise ValueError("PNG 缺少完整有效的 IHDR 数据块")

    bit_depth = data[24]
    if bit_depth not in {1, 2, 4, 8}:
        raise ValueError(
            "Image I/O V1 只支持 8-bit PNG 工作流可安全接收的 "
            f"1/2/4/8-bit 输入，当前位深为 {bit_depth}"
        )


def _check_image_dimensions(width: int, height: int) -> None:
    """在像素解码或量化前执行低成本尺寸限制。"""
    if width <= 0 or height <= 0:
        raise ValueError("图像宽度和高度必须大于 0")
    if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
        raise ValueError(
            f"图像尺寸 {width}x{height} 超过单边限制 {MAX_IMAGE_DIMENSION}"
        )
    pixel_count = width * height
    if pixel_count > MAX_DECODE_PIXELS:
        raise ValueError(
            f"图像像素数 {pixel_count} 超过限制 {MAX_DECODE_PIXELS}"
        )


def _check_decode_metadata(image: Image.Image, data: bytes) -> None:
    frame_count = getattr(image, "n_frames", 1)
    if frame_count != 1:
        raise ValueError(f"Image I/O V1 不支持多帧图像，共检测到 {frame_count} 帧")

    actual_format = (image.format or "").upper()
    if actual_format not in SUPPORTED_FORMATS:
        display_format = actual_format or "未知"
        raise ValueError(f"不支持的图像格式: {display_format}")

    _check_image_dimensions(*image.size)

    _check_png_bit_depth(data)
    if image.mode not in {"1", "RGB", "L", "RGBA", "LA", "P"}:
        raise ValueError(f"Image I/O V1 不支持颜色模式 {image.mode}")


def _has_alpha(image: Image.Image) -> bool:
    # PNG 的 tRNS 颜色键对 P、L、RGB 模式都可能出现，不能只检查调色板
    return image.mode in {"RGBA", "LA"} or "transparency" in image.info


def _convert_to_working_srgb(
    image: Image.Image,
    icc_profile: bytes,
) -> Image.Image:
    """按 Profile 的源颜色空间转换原始像素，并保留 Alpha。"""
    try:
        source_profile = ImageCms.ImageCmsProfile(BytesIO(icc_profile))
    except (ImageCms.PyCMSError, OSError, ValueError) as error:
        raise ValueError(f"无效的 ICC Profile: {error}") from error

    source_space = source_profile.profile.xcolor_space
    if isinstance(source_space, bytes):
        source_space = source_space.decode("ascii", errors="replace")
    source_space = source_space.strip().upper()
    if source_space not in {"RGB", "GRAY"}:
        raise ValueError(f"不支持的 ICC 源颜色空间: {source_space or '未知'}")

    has_alpha = _has_alpha(image)
    if source_space == "RGB":
        if image.mode not in {"RGB", "RGBA", "P"}:
            raise ValueError(
                f"ICC Profile 颜色空间 RGB 与图像模式 {image.mode} 不匹配"
            )
        normalized = image.convert("RGBA" if has_alpha else "RGB")
    else:
        if image.mode not in {"1", "L", "LA"}:
            raise ValueError(
                f"ICC Profile 颜色空间 GRAY 与图像模式 {image.mode} 不匹配"
            )
        normalized = image.convert("LA" if has_alpha else "L")

    alpha = normalized.getchannel("A") if has_alpha else None
    try:
        if source_space == "GRAY":
            color = normalized.getchannel("L")
        elif has_alpha:
            color = normalized.convert("RGB")
        else:
            color = normalized
        try:
            converted = ImageCms.profileToProfile(
                color,
                source_profile,
                ImageCms.createProfile("sRGB"),
                outputMode="RGB",
            )
        finally:
            if color is not normalized:
                color.close()
        if alpha is not None:
            converted.putalpha(alpha)
        return converted
    except (ImageCms.PyCMSError, OSError, ValueError) as error:
        raise ValueError(f"无法将嵌入的 ICC Profile 转换为 sRGB: {error}") from error
    finally:
        if alpha is not None:
            alpha.close()
        normalized.close()


def _normalize_color(image: Image.Image) -> Image.Image:
    """统一为 RGB；带透明度的输入在白色背景上进行 Alpha 合成。

    无需转换的 RGB 输入直接返回原对象，由调用方判断是否需要关闭返回值。
    """
    has_alpha = _has_alpha(image)
    icc_profile = image.info.get("icc_profile")
    if icc_profile is not None and not isinstance(icc_profile, bytes):
        raise ValueError("图像 ICC Profile 数据类型无效")
    if icc_profile is not None:
        normalized = _convert_to_working_srgb(image, icc_profile)
    elif image.mode == "RGB" and not has_alpha:
        return image
    else:
        normalized = image.convert("RGBA" if has_alpha else "RGB")

    try:
        if normalized.mode == "RGB":
            result = normalized
            normalized = None
            return result
        if normalized.mode == "RGBA":
            with Image.new(
                "RGBA",
                normalized.size,
                (255, 255, 255, 255),
            ) as background:
                with Image.alpha_composite(background, normalized) as composited:
                    return composited.convert("RGB")
        raise ValueError(f"内部颜色规范化产生了意外模式 {normalized.mode}")
    finally:
        if normalized is not None:
            normalized.close()


def decode_image(data: bytes) -> np.ndarray:
    """把单帧 JPEG、PNG 或 WebP 字节解码为独立 RGB float32 数组。

    无 ICC Profile 的输入按项目 V1 约定视为 sRGB；带有效 Profile 的输入
    通过 Pillow ImageCms 转换到 sRGB。EXIF Orientation 在返回数组前应用。
    """
    if not isinstance(data, bytes):
        raise TypeError("data 必须是 bytes")
    if not data:
        raise ValueError("图像数据不能为空")
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError(
            f"图像数据大小 {len(data)} 字节超过限制 {MAX_INPUT_BYTES} 字节"
        )

    try:
        # Pillow 默认只发警告，这里转为异常，才能在超大图像上直接拒绝
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with BytesIO(data) as buffer, Image.open(buffer) as encoded:
                # 先检查格式、尺寸和模式，确认安全后才真正解码像素
                _check_decode_metadata(encoded, data)
                encoded.load()
                # 方向校正在颜色转换之前，保证返回数组的行列与人眼看到的一致；
                # 原地变换并移除 Orientation，避免无方向输入也复制一份整图
                ImageOps.exif_transpose(encoded, in_place=True)
                rgb = _normalize_color(encoded)
                try:
                    pixels = np.asarray(rgb, dtype=np.uint8).astype(np.float32)
                finally:
                    if rgb is not encoded:
                        rgb.close()
    except Image.DecompressionBombWarning as error:
        raise ValueError(f"图像触发 Pillow 解压缩炸弹警告: {error}") from error
    except Image.DecompressionBombError as error:
        raise ValueError(f"图像触发 Pillow 解压缩炸弹限制: {error}") from error
    except (UnidentifiedImageError, OSError, SyntaxError) as error:
        raise ValueError(f"无法解码图像数据: {error}") from error

    # 8-bit 整数映射到 [0, 1]，与 validate_image 的输出契约一致
    pixels /= np.float32(255.0)
    validate_image(pixels)
    return pixels


def _normalize_output_format(format: str) -> str:
    if not isinstance(format, str):
        raise TypeError("format 必须是字符串")
    normalized = format.upper()
    if normalized == "JPG":
        normalized = "JPEG"
    if normalized not in SUPPORTED_FORMATS:
        raise ValueError(f"不支持的输出格式: {format}")
    return normalized


def _validate_quality(quality: object) -> int:
    if isinstance(quality, bool) or not isinstance(quality, int):
        raise TypeError("quality 必须是 1 到 100 的整数")
    if quality < 1 or quality > 100:
        raise ValueError("quality 必须位于 [1, 100]")
    return quality


def _encoding_options(
    output_format: str,
    quality: int | None,
    lossless: bool | None,
) -> dict[str, object]:
    if lossless is not None and not isinstance(lossless, bool):
        raise TypeError("lossless 必须是 bool 或 None")

    if output_format == "PNG":
        if quality is not None:
            raise ValueError("PNG 不接受 quality 参数")
        if lossless is not None:
            raise ValueError("PNG 不接受 lossless 参数；PNG 固定使用无损压缩")
        return {"compress_level": 6}

    if output_format == "JPEG":
        if lossless is not None:
            raise ValueError("JPEG 不接受 lossless 参数")
        jpeg_quality = 92 if quality is None else _validate_quality(quality)
        return {
            "quality": jpeg_quality,
            "subsampling": 0,
            "optimize": True,
        }

    # Pillow/libwebp 中，有损 quality 控制视觉质量；无损模式下它控制
    # 压缩工作量，而不会改变解码后恢复的 RGB8 像素。
    webp_quality = 80 if quality is None else _validate_quality(quality)
    return {
        "quality": webp_quality,
        "lossless": False if lossless is None else lossless,
        "method": WEBP_METHOD,
    }


def encode_image(
    image: np.ndarray,
    format: str = "PNG",
    *,
    quality: int | None = None,
    lossless: bool | None = None,
) -> bytes:
    """把 RGB float32 图像确定性量化并编码为 JPEG、PNG 或 WebP。

    使用 ``np.rint(image * 255)`` 将像素舍入到最近的 8-bit 整数；PNG 和
    lossless WebP 的无损性是针对量化后的 RGB8 数据，而非原始 float32。
    """
    output_format = _normalize_output_format(format)
    options = _encoding_options(output_format, quality, lossless)

    # shape 合法时先做常数时间尺寸检查，避免对超限 view 扫描全部像素，
    # 更避免随后分配 float32 与 uint8 量化缓冲区。其余契约仍由 Core 校验。
    if isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] == 3:
        height, width = image.shape[:2]
        _check_image_dimensions(width, height)
        if output_format == "WEBP" and max(width, height) > WEBP_MAX_DIMENSION:
            raise ValueError(
                f"WebP 单边最多 {WEBP_MAX_DIMENSION} 像素，当前为 {width}x{height}；"
                "请改用 PNG 或 JPEG"
            )
    validate_image(image)

    # 在 float32 中就地取整，避免再分配一份 float64 缓冲区
    scaled = np.multiply(image, np.float32(255.0), dtype=np.float32)
    np.rint(scaled, out=scaled)
    quantized = scaled.astype(np.uint8)
    # 48 MP 时 float32 中间量约 549 MiB，编码前先释放
    del scaled
    encoded_image = Image.fromarray(quantized)

    try:
        with BytesIO() as buffer:
            encoded_image.save(buffer, format=output_format, **options)
            return buffer.getvalue()
    except OSError as error:
        raise RuntimeError(
            f"当前 Pillow 环境无法编码 {output_format}: {error}"
        ) from error
    finally:
        encoded_image.close()
