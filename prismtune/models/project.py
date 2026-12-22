"""活动项目的图像信息与状态快照"""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from ..image.io import IMAGE_FORMATS
from ..image.metrics import ImageMetrics
from .snapshot import ParameterSnapshot

type SuggestionStatus = Literal["idle", "computing", "failed"]


def _validate_source_format(value: str) -> str:
    """核对解码器识别的原图格式"""
    # 打开已有项目只依赖解码能力，环境可能缺少对应的编码器
    if value not in IMAGE_FORMATS:
        raise ValueError("不支持的原图格式")
    return value


SourceFormat = Annotated[str, AfterValidator(_validate_source_format)]


class SourceImageInfo(BaseModel):
    """原始文件的摘要、位深和方向校正后的图像尺寸"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    # 文件摘要包含元数据，修改 EXIF 也会改变摘要
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    bit_depth: int = Field(gt=0)


class PreviewSnapshot(BaseModel):
    """预览资源标识和 WebP 编码前统计的图像指标"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    # 中性参数复用原图地址，其他参数使用 SHA-256 摘要
    preview_key: str = Field(pattern=r"^(original|[0-9a-f]{64})$")
    metrics: ImageMetrics


class ProjectSnapshot(BaseModel):
    """活动项目的只读状态快照"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    project_id: UUID
    source_format: SourceFormat
    source_image: SourceImageInfo
    # 原图与调节后的图像使用相同的预览分辨率计算指标
    original_metrics: ImageMetrics
    parameters: ParameterSnapshot
    suggestion_status: SuggestionStatus
    # 当前参数对应的预览尚未就绪时为 None
    preview: PreviewSnapshot | None
    # 当前版本渲染失败时允许客户端重新请求生成预览
    preview_failed: bool = False
