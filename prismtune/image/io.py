"""静态图像的解码、色彩转换与编码"""

import warnings
from contextlib import closing
from dataclasses import KW_ONLY, dataclass, field
from io import BytesIO
from typing import NamedTuple

import imagecodecs
import numpy as np
import pillow_heif
from PIL import Image, ImageCms

from .core import validate_image

# 预览与导出均从主图生成，跳过缩略图、深度图和其他辅助图像
pillow_heif.register_heif_opener(thumbnails=False, depth_images=False, aux_images=False)

_PIXEL_DECODERS = {
    "JPEG": imagecodecs.jpeg_decode,
    "PNG": imagecodecs.png_decode,
    "WEBP": imagecodecs.webp_decode,
}
_QUANTIZE_STRIP_ROWS = 32


def _probe_heif_encoder() -> bool:
    """用极小样本实测当前环境是否真正支持 HEVC 静态图编码"""
    if "HEIF" not in Image.SAVE:
        return False
    probe = np.zeros((16, 16, 3), dtype=np.uint8)
    try:
        with closing(Image.fromarray(probe)) as image, BytesIO() as buffer:
            image.save(buffer, format="HEIF", quality=85)
            return len(buffer.getvalue()) > 0
    except (OSError, ValueError, RuntimeError, KeyError):
        return False


# 仅在实际探测通过 HEVC 编码后才开放 HEIF 输出格式
OUTPUT_FORMATS = frozenset(_PIXEL_DECODERS)
if _probe_heif_encoder():
    OUTPUT_FORMATS |= {"HEIF"}
# 原始文件大小上限为 50 MiB
MAX_INPUT_BYTES = 50 * 1024 * 1024
# 图像编解码允许的最大像素总数
MAX_IMAGE_PIXELS = 48_000_000
# 各格式统一采用 libwebp 的单边上限，便于按原始分辨率导出
MAX_IMAGE_DIMENSION = 16_383


class ImageDecodeError(ValueError):
    """图像文件无法解码或不符合导入要求"""


class EncoderUnavailableError(RuntimeError):
    """当前运行环境缺少请求输出格式所需的编码器"""


class ImageEncodingSizeError(ValueError):
    """当前编码器无法处理请求的原始图像尺寸"""


@dataclass(frozen=True, slots=True)
class _ExportEncodingSpec:
    """供图像 I/O、项目导出与 CLI 内部复用的已校验编码规格"""

    output_format: str
    _: KW_ONLY
    quality: int | None = None
    lossless: bool | None = None
    png_bit_depth: int | None = None
    media_type: str = field(init=False)
    extension: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.output_format, str):
            raise TypeError("format 必须是字符串")
        output_format = self.output_format.upper()
        if output_format == "JPG":
            output_format = "JPEG"
        elif output_format == "HEIC":
            output_format = "HEIF"

        if output_format == "HEIF" and "HEIF" not in OUTPUT_FORMATS:
            raise EncoderUnavailableError("当前运行环境缺少 HEVC 编码器，暂不支持导出 HEIC")
        if output_format not in OUTPUT_FORMATS:
            raise ValueError("不支持的输出格式，请选择 JPEG、PNG、WebP 或 HEIC")

        if self.lossless is not None and not isinstance(self.lossless, bool):
            raise TypeError("lossless 必须是 bool 或 None")
        if self.png_bit_depth is not None:
            _validate_png_bit_depth(self.png_bit_depth)
            if output_format != "PNG":
                raise ValueError("仅 PNG 格式支持 png_bit_depth 参数")

        if output_format == "PNG":
            if self.quality is not None:
                raise ValueError("PNG 不接受 quality 参数")
            if self.lossless is not None:
                raise ValueError("PNG 固定使用无损压缩，不接受 lossless 参数")
            media_type, extension = "image/png", "png"
        else:
            if self.lossless is not None and output_format != "WEBP":
                name = "HEIC" if output_format == "HEIF" else output_format
                raise ValueError(f"{name} 不接受 lossless 参数")
            media_type, extension, default_quality = {
                "JPEG": ("image/jpeg", "jpg", 92),
                "HEIF": ("image/heic", "heic", 85),
                "WEBP": ("image/webp", "webp", 80),
            }[output_format]
            quality = default_quality if self.quality is None else _validate_quality(self.quality)
            object.__setattr__(self, "quality", quality)

        object.__setattr__(self, "output_format", output_format)
        object.__setattr__(self, "media_type", media_type)
        object.__setattr__(self, "extension", extension)

    @property
    def bit_depth(self) -> int:
        """实际写入的每通道位深"""
        return self.png_bit_depth if self.png_bit_depth is not None else 8

    def _encode(self, image: np.ndarray, *, validate_input: bool = True) -> bytes:
        """按已解析的编码规格输出图像，可信渲染结果可省去像素校验"""
        if not isinstance(validate_input, bool):
            raise TypeError("validate_input 必须是 bool")
        if isinstance(image, np.ndarray) and image.ndim >= 2:
            height, width = image.shape[:2]
            _check_image_dimensions(width, height)
        if validate_input:
            validate_image(image)

        # 只在调用编码器时构造库选项，项目快照和工作线程之间仅传递不可变标量。
        quantized = _quantize_rgb_strips(image, self.bit_depth)
        if self.output_format == "PNG" and self.bit_depth == 16:
            try:
                return bytes(imagecodecs.png_encode(quantized, level=6))
            except (imagecodecs.PngError, OSError, ValueError, RuntimeError) as error:
                raise RuntimeError("当前运行环境无法编码 16 位 PNG") from error

        options: dict[str, object] = {}
        if self.output_format == "PNG":
            options["compress_level"] = 6
        if self.output_format == "JPEG":
            # 高熵图像的优化编码可能耗尽库的输出缓冲，保留全色度采样并使用标准编码表。
            options["subsampling"] = 0
        if self.quality is not None:
            options["quality"] = self.quality
        if self.lossless is not None:
            options["lossless"] = self.lossless

        try:
            with closing(Image.fromarray(quantized)) as output, BytesIO() as buffer:
                try:
                    output.save(buffer, format=self.output_format, **options)
                except RuntimeError as error:
                    # 极窄或极长的图像可能无法初始化整帧编码器。改用原尺寸网格，
                    # 奇数边长也必须允许分块，因此使用无色度抽样的 4:4:4。
                    if self.output_format != "HEIF" or "x265 encoder could not be opened" not in str(error):
                        raise
                    buffer.seek(0)
                    buffer.truncate()
                    try:
                        output.save(buffer, format="HEIF", tile_size=256, chroma="444", **options)
                    except RuntimeError as retry_error:
                        if "x265 encoder could not be opened" not in str(retry_error):
                            raise
                        raise ImageEncodingSizeError(
                            f"当前 HEIC 编码器无法编码 {output.width} × {output.height} 像素的图像，"
                            "请手动选择其他导出格式"
                        ) from retry_error
                return buffer.getvalue()
        except ImageEncodingSizeError:
            raise
        except (OSError, ValueError, RuntimeError) as error:
            raise RuntimeError(f"当前 Pillow 环境无法编码 {self.output_format}") from error


def _png_bit_depth(data: bytes) -> int:
    """从 PNG 的 IHDR 数据块读取原始位深"""
    # 首个数据块应为 IHDR，包含 13 字节的图像头数据
    if (
        len(data) < 33
        or int.from_bytes(data[8:12], "big") != 13
        or data[12:16] != b"IHDR"
    ):
        raise ImageDecodeError("PNG 缺少完整有效的 IHDR 数据块")

    # Pillow 可能将 16 位彩色 PNG 映射到 RGB 或 RGBA 模式
    # IHDR 的宽高字段各占 4 字节，紧随其后的是原始位深
    return data[24]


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


def _check_input_size(width: int, height: int) -> None:
    """校验解码尺寸并将超限原因传给导入端"""
    try:
        _check_image_dimensions(width, height)
    except ValueError as error:
        raise ImageDecodeError(str(error)) from error


def _orient_pixels(pixels: np.ndarray, orientation: int) -> np.ndarray:
    """按 EXIF 方向返回像素数组的视图"""
    # 方向 5 至 8 先交换宽高，再沿目标图像的坐标轴翻转
    if orientation in (5, 6, 7, 8):
        pixels = pixels.swapaxes(0, 1)
    if orientation in (2, 3, 6, 7):
        pixels = pixels[:, ::-1]
    if orientation in (3, 4, 7, 8):
        pixels = pixels[::-1]
    return pixels


def _heif_orientation(photo: pillow_heif.HeifFile) -> int:
    """读取主图仍需应用的 EXIF 方向"""
    metadata = photo.info.get("exif")
    if not metadata:
        return 1

    # pillow-heif 1.9 仅通过主图的内部对象提供容器变换列表
    # 变换信息不可用时保留 libheif 的解码方向，避免重复旋转或镜像
    primary = photo[photo.primary_index]
    transforms = getattr(getattr(primary, "_c_image", None), "transformations", None)
    if transforms is None or any(item[0] in {"irot", "imir"} for item in transforms):
        return 1

    exif = Image.Exif()
    exif.load(metadata)
    return exif.get(274, 1)


def _unpremultiply_alpha(pixels: np.ndarray, bit_depth: int) -> np.ndarray:
    """在 ICC 转换前将 HEIF 预乘颜色还原为原位深的独立颜色通道"""
    maximum = (1 << bit_depth) - 1
    alpha = pixels[..., -1]
    result = np.empty_like(pixels)
    result[..., -1] = alpha

    # 逐通道复用缩放系数和临时数组，完全透明的像素保持零值
    scale = np.zeros(alpha.shape, dtype=np.float32)
    np.divide(np.float32(maximum), alpha, out=scale, where=alpha != 0)
    channel = np.empty_like(scale)
    for index in range(pixels.shape[2] - 1):
        np.multiply(pixels[..., index], scale, out=channel)
        # 有损压缩可能使预乘颜色略高于透明度
        np.minimum(channel, maximum, out=channel)
        result[..., index] = np.rint(channel, out=channel)
    return result


def _decode_source_pixels(data: bytes) -> tuple[np.ndarray, int, bytes | None]:
    """读取方向校正后的整数像素、原始位深和嵌入的 ICC Profile"""
    # libheif 在解码时应用主图的容器变换，保留 10/12 位样本的原始数值
    if pillow_heif.is_supported(data):
        mime = pillow_heif.get_file_mimetype(data)
        if mime in {"image/heic-sequence", "image/heif-sequence"}:
            raise ImageDecodeError("仅支持 HEIC/HEIF 静态照片，请选择单张图片")
        if mime in {"image/heic", "image/heif"}:
            photo = pillow_heif.open_heif(
                data, convert_hdr_to_8bit=False, hdr_to_16bit=False
            )
            _check_input_size(*photo.size)
            pixels = np.asarray(photo)
            # libheif 解码后的实际尺寸可能与文件头不同
            _check_input_size(pixels.shape[1], pixels.shape[0])
            bit_depth = photo.info["bit_depth"]
            if photo.premultiplied_alpha:
                pixels = _unpremultiply_alpha(pixels, bit_depth)
            pixels = _orient_pixels(pixels, _heif_orientation(photo))
            return pixels, bit_depth, photo.info.get("icc_profile")

    # Pillow 负责文件识别和元数据，像素由对应解码器直接写入 NumPy 数组
    with BytesIO(data) as buffer, closing(Image.open(buffer)) as image:
        fmt = image.format or "未知"
        if fmt not in _PIXEL_DECODERS:
            raise ImageDecodeError(f"不支持的图像格式：{fmt}")
        _check_input_size(*image.size)

        frame_count = getattr(image, "n_frames", 1)
        if frame_count != 1:
            raise ImageDecodeError(f"图像包含 {frame_count} 帧，仅支持单帧图像")
        if image.mode not in {"1", "RGB", "L", "RGBA", "LA", "P", "I;16"}:
            raise ImageDecodeError(f"不支持的颜色模式：{image.mode}")

        bit_depth = _png_bit_depth(data) if fmt == "PNG" else 8
        # PNG 未在文件头提供 EXIF 时，getexif 会触发整图解码
        orientation = 1
        if fmt != "PNG" or "exif" in image.info or b"eXIf" in data:
            orientation = image.getexif().get(274, 1)
        profile = image.info.get("icc_profile")

    pixels = _PIXEL_DECODERS[fmt](data)
    return _orient_pixels(pixels, orientation), bit_depth, profile


def _convert_to_working_srgb(
    color: np.ndarray, icc_profile: bytes, maximum: int
) -> np.ndarray:
    """按嵌入的 ICC Profile 将灰度或彩色整数样本转换为 sRGB"""
    try:
        source_profile = ImageCms.ImageCmsProfile(BytesIO(icc_profile))
    except (ImageCms.PyCMSError, OSError, ValueError, TypeError) as error:
        raise ImageDecodeError("无效的 ICC Profile") from error

    source_space = source_profile.profile.xcolor_space.strip().upper()
    if source_space not in {"RGB", "GRAY"}:
        raise ImageDecodeError(f"不支持的 ICC 源颜色空间：{source_space or '未知'}")
    mode = "GRAY" if color.ndim == 2 else "RGB"
    if source_space != mode:
        raise ImageDecodeError(
            f"ICC Profile 颜色空间 {source_space} 与图像模式 {mode} 不匹配"
        )

    # ICC 转换器按整数类型的完整范围解释通道值
    if maximum != np.iinfo(color.dtype).max:
        levels = np.linspace(0, 65535, maximum + 1)
        color = np.rint(levels).astype(np.uint16)[color]
    try:
        return imagecodecs.cms_transform(
            color,
            icc_profile,
            imagecodecs.cms_profile("srgb"),
            colorspace=mode,
            outcolorspace="RGB",
            outdtype=color.dtype,
        )
    except (imagecodecs.CmsError, ValueError) as error:
        raise ImageDecodeError("无法按嵌入的 ICC Profile 将图像转换为 sRGB") from error


class DecodedPixels(NamedTuple):
    """方向校正和色彩转换后的整数像素及归一化所需的取值上限"""

    pixels: np.ndarray
    """二维灰度数组或三通道 sRGB 编码数组"""
    alpha: np.ndarray | None
    """与颜色通道分离的透明度数组"""
    color_max: int
    """色彩转换后的颜色通道上限"""
    alpha_max: int
    """解码后的透明通道上限"""
    bit_depth: int
    """原图每通道位深"""

    def to_float32_srgb(self) -> np.ndarray:
        """将整数像素归一化为 float32 sRGB 图像，透明区域合成到白底"""
        pixels = self.pixels
        # 灰度图通过广播共享三个通道的输入，归一化时再分配输出数组
        if pixels.ndim == 2:
            pixels = np.broadcast_to(pixels[..., None], (*pixels.shape, 3))

        # 按颜色通道的实际取值范围归一化，输出连续的 sRGB 数组
        rgb = np.divide(pixels, np.float32(self.color_max), dtype=np.float32, order="C")
        if self.alpha is not None:
            # 复用透明度缓冲区计算白底贡献，完全不透明的像素保留原值
            opacity = np.divide(
                self.alpha, np.float32(self.alpha_max), dtype=np.float32
            )
            rgb *= opacity[..., None]
            np.subtract(1, opacity, out=opacity)
            rgb += opacity[..., None]
        return rgb


def decode_integer_pixels(data: bytes) -> DecodedPixels:
    """解码静态图像，返回方向校正和色彩转换后的整数像素及原始位深

    颜色与透明度分开保存，供预览逐通道缩放或按原始尺寸转换为浮点图像。
    文件损坏或不符合导入要求时抛出 ImageDecodeError。
    """
    # 在读取文件头和分配像素数组前检查输入数据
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
            pixels, bit_depth, profile = _decode_source_pixels(data)

            # 低位深 PNG 和调色板由解码器展开到 8 位，HEIF 的有效位数可能小于 16
            sample_max = 255 if pixels.dtype == np.uint8 else (1 << bit_depth) - 1

            # 分离灰度或 RGB 图像的透明通道，将单通道灰度统一为二维数组
            alpha = None
            if pixels.ndim == 3 and pixels.shape[2] in (2, 4):
                alpha = pixels[..., -1]
                pixels = pixels[..., :-1]
            if pixels.ndim == 3 and pixels.shape[2] == 1:
                pixels = pixels[..., 0]

            # ICC 转换只处理颜色通道，透明度仍按解码时的上限归一化
            color_max = sample_max
            if profile is not None:
                pixels = _convert_to_working_srgb(pixels, profile, sample_max)
                color_max = np.iinfo(pixels.dtype).max

            return DecodedPixels(
                pixels=pixels,
                alpha=alpha,
                color_max=color_max,
                alpha_max=sample_max,
                bit_depth=bit_depth,
            )
    except ImageDecodeError:
        raise
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as error:
        raise ImageDecodeError("图像像素数超过解码安全上限") from error
    except (OSError, SyntaxError, ValueError, EOFError, RuntimeError) as error:
        raise ImageDecodeError("无法解码图像数据") from error


def decode_image(data: bytes) -> tuple[np.ndarray, int]:
    """解码静态图像，返回 sRGB 像素数组和原始位深

    支持 JPEG、PNG、WebP 和 HEIC/HEIF，多图 HEIF 文件只读取主图。
    方向校正后的像素按有效位深归一化为范围 [0, 1] 的 (H, W, 3) float32 数组。
    文件损坏或不符合导入要求时抛出 ImageDecodeError。
    """
    decoded = decode_integer_pixels(data)
    return decoded.to_float32_srgb(), decoded.bit_depth


def _validate_quality(quality: object) -> int:
    if isinstance(quality, bool) or not isinstance(quality, int):
        raise TypeError("quality 必须是 1 到 100 的整数")
    if quality < 1 or quality > 100:
        raise ValueError("quality 必须位于 [1, 100]")
    return quality


def _validate_png_bit_depth(png_bit_depth: object) -> int:
    if isinstance(png_bit_depth, bool) or not isinstance(png_bit_depth, int):
        raise TypeError("png_bit_depth 必须是整数 8、16 或 None")
    if png_bit_depth not in (8, 16):
        raise ValueError("png_bit_depth 仅支持 8 或 16")
    return png_bit_depth


def _quantize_rgb_strips(image: np.ndarray, bit_depth: int) -> np.ndarray:
    """按行带将 [0, 1] float32 RGB 图像就近舍入量化为 uint8 或 uint16"""
    height, width, _ = image.shape
    target_dtype = np.uint16 if bit_depth == 16 else np.uint8
    # 两种位深的单精度乘积都可能提前舍入到半整数。只在行带内用双精度
    # 保存精确乘积，最后一次性舍入到目标整数。
    scale = 65535 if bit_depth == 16 else 255
    quantized = np.empty((height, width, 3), dtype=target_dtype)

    strip_height = min(height, _QUANTIZE_STRIP_ROWS)
    strip_buffer = np.empty((strip_height, width, 3), dtype=np.float64)
    for start in range(0, height, strip_height):
        end = min(start + strip_height, height)
        current = strip_buffer[: end - start]
        np.multiply(image[start:end], scale, dtype=np.float64, out=current)
        np.rint(current, out=current)
        quantized[start:end] = current
    return quantized


def encode_image(
    image: np.ndarray,
    format: str = "PNG",
    *,
    quality: int | None = None,
    lossless: bool | None = None,
    png_bit_depth: int | None = None,
    validate_input: bool = True,
) -> bytes:
    """将标准 sRGB 图像编码为 JPEG、PNG（8/16 位）、WebP 或 HEIC 文件内容

    输入为范围 [0, 1] 的 (H, W, 3) float32 数组，按目标位深就近舍入量化。
    PNG 省略 png_bit_depth 时默认输出 8 位，显式指定 16 时直接量化为 16 位 RGB PNG；
    JPEG、WebP 与 HEIC 固定输出 8 位且不接受 png_bit_depth。
    validate_input 默认校验输入图像，关闭时由调用方保证图像符合上述约定。
    编码参数和图像尺寸始终在像素扫描与内存分配前完成检查。
    """
    spec = _ExportEncodingSpec(
        format, quality=quality, lossless=lossless, png_bit_depth=png_bit_depth
    )
    return spec._encode(image, validate_input=validate_input)
