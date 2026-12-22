"""静态图像的解码、色彩转换与编码"""

import warnings
from collections.abc import Callable
from contextlib import closing
from io import BytesIO
from typing import NamedTuple

import imagecodecs
import numpy as np
import pillow_heif
from PIL import Image, ImageCms

from .core import validate_image

# 预览与导出均从主图生成，跳过缩略图、深度图和其他辅助图像
pillow_heif.register_heif_opener(thumbnails=False, depth_images=False, aux_images=False)


class ImageFormat(NamedTuple):
    """静态图像的文件信息和编解码选项"""

    display_name: str
    media_type: str
    extension: str
    default_quality: int | None
    """编码质量默认值，固定无损的 PNG 省略质量参数"""
    pixel_decoder: Callable[[bytes], np.ndarray] | None
    """直接解码文件字节的函数，HEIF 由专用路径处理容器变换和高位深像素"""
    bit_depths: tuple[int, ...] = (8,)
    """可输出的每通道位深，首项为默认值"""
    accepts_lossless_option: bool = False
    """是否允许通过 lossless 参数切换有损与无损编码"""


IMAGE_FORMATS = {
    "JPEG": ImageFormat("JPEG", "image/jpeg", "jpg", 92, imagecodecs.jpeg_decode),
    "PNG": ImageFormat(
        "PNG", "image/png", "png", None, imagecodecs.png_decode, bit_depths=(8, 16)
    ),
    "WEBP": ImageFormat(
        "WebP",
        "image/webp",
        "webp",
        80,
        imagecodecs.webp_decode,
        accepts_lossless_option=True,
    ),
    "HEIF": ImageFormat("HEIC", "image/heic", "heic", 85, None),
}
# 编码库的格式名和文件扩展名都可作为输入，例如 JPEG 和 JPG
FORMAT_NAMES = {
    alias: name
    for name, info in IMAGE_FORMATS.items()
    for alias in (name, info.extension.upper())
}
# 部分 libheif 构建只支持解码，pillow-heif 仅在支持 HEVC 编码时注册保存入口
OUTPUT_FORMATS = frozenset(IMAGE_FORMATS)
if "HEIF" not in Image.SAVE:
    OUTPUT_FORMATS -= {"HEIF"}

# 按行复用双精度缓冲区，最大宽度下 32 行占用约 12 MiB
_QUANTIZE_STRIP_ROWS = 32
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


class EncoderInitializationError(RuntimeError):
    """HEIC 整帧与分块编码的初始化均失败"""


def _read_png_bit_depth(data: bytes) -> int:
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
            f"图像尺寸为 {width}x{height}，超过单边限制 {MAX_IMAGE_DIMENSION:,} 像素"
        )
    pixel_count = width * height
    if pixel_count > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"图像尺寸为 {width}x{height}，总像素数 {pixel_count:,} 超过上限 {MAX_IMAGE_PIXELS:,}"
        )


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


def _decode_source_pixels(data: bytes) -> tuple[np.ndarray, int, bytes | None, str]:
    """读取方向校正后的整数像素、原始位深、嵌入的 ICC Profile 和文件格式"""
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
            return pixels, bit_depth, photo.info.get("icc_profile"), "HEIF"

    # Pillow 负责文件识别和元数据，像素由对应解码器直接写入 NumPy 数组
    with BytesIO(data) as buffer, closing(Image.open(buffer)) as image:
        fmt = image.format or "未知"
        info = IMAGE_FORMATS.get(fmt)
        if info is None or info.pixel_decoder is None:
            raise ImageDecodeError(f"不支持的图像格式：{fmt}")
        _check_input_size(*image.size)

        frame_count = getattr(image, "n_frames", 1)
        if frame_count != 1:
            raise ImageDecodeError(f"图像包含 {frame_count} 帧，仅支持单帧图像")
        if image.mode not in {"1", "RGB", "L", "RGBA", "LA", "P", "I;16"}:
            raise ImageDecodeError(f"不支持的颜色模式：{image.mode}")

        bit_depth = _read_png_bit_depth(data) if fmt == "PNG" else 8
        # PNG 未在文件头提供 EXIF 时，getexif 会触发整图解码
        orientation = 1
        if fmt != "PNG" or "exif" in image.info or b"eXIf" in data:
            orientation = image.getexif().get(274, 1)
        profile = image.info.get("icc_profile")

    pixels = info.pixel_decoder(data)
    return _orient_pixels(pixels, orientation), bit_depth, profile, fmt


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
    source_format: str
    """解码时识别的文件格式，HEIC 统一记为 HEIF"""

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
            pixels, bit_depth, profile, source_format = _decode_source_pixels(data)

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
                source_format=source_format,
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


def _quantize_rgb_strips(image: np.ndarray, bit_depth: int) -> np.ndarray:
    """将 [0, 1] 的 float32 sRGB 图像按行就近舍入量化为 uint8 或 uint16 数组"""
    height, width, _ = image.shape
    dtype = np.uint16 if bit_depth == 16 else np.uint8
    scale = np.iinfo(dtype).max
    quantized = np.empty(image.shape, dtype=dtype)

    # 48 MP 的三通道 float64 临时数组约占 1.07 GiB，按行复用缓冲区控制峰值内存
    # 最后一组只处理剩余行数，返回时释放行缓冲区
    strip_height = min(height, _QUANTIZE_STRIP_ROWS)
    buffer = np.empty((strip_height, width, 3), dtype=np.float64)
    for start in range(0, height, strip_height):
        end = min(start + strip_height, height)
        strip = buffer[: end - start]

        # 将 [0, 1] 映射到目标整数范围后一次舍入
        # 两种位深都用双精度保存乘积，避免单精度提前舍入到半整数
        np.multiply(image[start:end], scale, dtype=np.float64, out=strip)
        np.rint(strip, out=strip)
        quantized[start:end] = strip
    return quantized


class ImageEncoder:
    """按指定格式和选项编码 sRGB 图像的编码器

    创建时校验编码选项并确定输出格式、位深和默认质量，便于在解码原图前检查导出请求。
    同一编码器可重复使用，每次编码独立分配像素缓冲区。
    """

    def __init__(
        self,
        format: str,
        *,
        quality: int | None = None,
        lossless: bool | None = None,
        bit_depth: int | None = None,
    ) -> None:
        # 统一文件扩展名与编码库的格式标识
        if not isinstance(format, str):
            raise TypeError("format 必须是字符串")
        name = FORMAT_NAMES.get(format.upper())
        if name is None:
            raise ValueError("不支持的输出格式")
        info = IMAGE_FORMATS[name]

        # 按所选格式确定输出位深，保留显式指定的值参与校验
        if bit_depth is None:
            bit_depth = info.bit_depths[0]
        elif isinstance(bit_depth, bool) or not isinstance(bit_depth, int):
            raise TypeError("bit_depth 必须是整数")
        elif bit_depth not in info.bit_depths:
            depths = " 或 ".join(map(str, info.bit_depths))
            raise ValueError(f"{name} 仅支持 {depths} 位输出")

        # 显式传入 False 也表示选择了有损编码，仅适用于可切换压缩模式的格式
        if lossless is not None:
            if not isinstance(lossless, bool):
                raise TypeError("lossless 必须是 bool 或 None")
            if not info.accepts_lossless_option:
                raise ValueError(f"{name} 不接受 lossless 参数")

        # PNG 固定使用无损压缩，其他格式按各自的质量默认值编码
        # WebP 有损模式下 quality 控制图像质量，无损模式下控制压缩工作量
        if quality is not None:
            if info.default_quality is None:
                raise ValueError(f"{name} 不接受 quality 参数")
            if isinstance(quality, bool) or not isinstance(quality, int):
                raise TypeError("quality 必须是 1 到 100 的整数")
            if not 1 <= quality <= 100:
                raise ValueError("quality 必须位于 [1, 100]")
        if name not in OUTPUT_FORMATS:
            raise EncoderUnavailableError(
                "当前运行环境缺少 HEVC 编码器，暂不支持导出 HEIC"
            )

        self._format = name
        self._info = info
        self._bit_depth = bit_depth
        self._quality = info.default_quality if quality is None else quality
        self._lossless = bool(lossless)

    @property
    def format(self) -> str:
        """编码库使用的格式标识"""
        return self._format

    @property
    def bit_depth(self) -> int:
        """输出图像每通道的位深"""
        return self._bit_depth

    @property
    def encoding_key(self) -> tuple[str, int, int | None, bool]:
        """用于复用编码结果的格式、位深、质量与无损选项"""
        return self._format, self._bit_depth, self._quality, self._lossless

    @property
    def media_type(self) -> str:
        """导出附件的媒体类型"""
        return self._info.media_type

    @property
    def extension(self) -> str:
        """导出文件的扩展名"""
        return self._info.extension

    def encode(self, image: np.ndarray, *, validate_input: bool = True) -> bytes:
        """将范围为 [0, 1] 的 (H, W, 3) float32 sRGB 图像编码为文件字节

        默认校验输入像素，已通过管线校验的结果可指定 validate_input=False 跳过整图扫描。
        图像尺寸始终在像素扫描与量化缓冲区分配前检查。
        量化时将各通道直接舍入到目标位深，16 位输出保留原始浮点结果中的细节。
        """
        if not isinstance(validate_input, bool):
            raise TypeError("validate_input 必须是 bool")
        if isinstance(image, np.ndarray) and image.ndim >= 2:
            height, width = image.shape[:2]
            _check_image_dimensions(width, height)
        if validate_input:
            validate_image(image)

        # 两种位深的 PNG 都直接从整数数组编码，省去 Pillow 的整图副本
        pixels = _quantize_rgb_strips(image, self._bit_depth)
        if self._format == "PNG":
            try:
                return imagecodecs.png_encode(pixels, level=6)
            except (imagecodecs.PngError, OSError, ValueError, RuntimeError) as error:
                raise RuntimeError(f"无法编码 {self._bit_depth} 位 PNG") from error

        # Pillow 将 RGB 数组复制到内部图像，编码期间可释放量化数组
        with closing(Image.fromarray(pixels)) as output, BytesIO() as buffer:
            del pixels
            try:
                if self._format == "HEIF":
                    self._save_heic(output, buffer)
                else:
                    # 保存选项仅在本次编码期间使用，避免多次调用共享可变状态
                    options = {"quality": self._quality}
                    if self._format == "JPEG":
                        # 保留完整色度分辨率，使用标准编码表以免高熵图像耗尽优化编码缓冲区
                        options["subsampling"] = 0
                    if self._info.accepts_lossless_option:
                        options["lossless"] = self._lossless
                    output.save(buffer, format=self._format, **options)
            except EncoderInitializationError:
                raise
            except (OSError, ValueError, RuntimeError) as error:
                raise RuntimeError(
                    f"当前 Pillow 环境无法编码 {self._format}"
                ) from error
            return buffer.getvalue()

    def _save_heic(self, image: Image.Image, buffer: BytesIO) -> None:
        """优先整帧编码 HEIC，x265 初始化失败时按原始尺寸分块重试"""
        # pillow-heif 1.9 仅通过 RuntimeError 文本报告初始化失败
        # 只匹配 x265 的打开失败提示，其他异常沿用常规编码错误处理
        x265_open_error = "x265 encoder could not be opened"
        try:
            image.save(buffer, format="HEIF", quality=self._quality)
            return
        except RuntimeError as error:
            if x265_open_error not in str(error):
                raise

        # 极窄或极长的图像可能无法初始化整帧编码器
        # 清除首次写入的数据，改用 4:4:4 色度采样以支持奇数边长的分块
        buffer.seek(0)
        buffer.truncate()
        try:
            image.save(
                buffer,
                format="HEIF",
                quality=self._quality,
                tile_size=256,
                chroma="444",
            )
        except RuntimeError as error:
            if x265_open_error not in str(error):
                raise
            raise EncoderInitializationError(
                f"HEIC 编码器初始化失败（图像尺寸 {image.width}x{image.height}），请尝试其他导出格式"
            ) from error


def encode_image(
    image: np.ndarray,
    format: str = "PNG",
    *,
    quality: int | None = None,
    lossless: bool | None = None,
    bit_depth: int | None = None,
    validate_input: bool = True,
) -> bytes:
    """将标准 sRGB 图像编码为 PNG、JPEG、WebP 或 HEIC 文件字节

    输入为范围 [0, 1] 的 (H, W, 3) float32 数组，按目标位深逐通道就近舍入。
    PNG 默认输出 8 位，可指定 bit_depth=16 保留高位深精度。
    其他格式输出 8 位，质量范围为 1 到 100，WebP 支持无损模式。
    已通过管线校验的图像可指定 validate_input=False 跳过像素校验。
    编码选项和尺寸始终在像素扫描与缓冲区分配前校验。
    """
    encoder = ImageEncoder(
        format, quality=quality, lossless=lossless, bit_depth=bit_depth
    )
    return encoder.encode(image, validate_input=validate_input)
