"""项目持久化文件的数据模型与格式校验"""

from datetime import datetime, timezone
from functools import cache
from typing import Annotated, Self
from uuid import UUID

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from ..image.metrics import ImageMetrics
from .parameters import ImageParameters
from .project import ProjectSnapshot, SourceFormat, SourceImageInfo
from .snapshot import ParameterSnapshot

# 共享模型的必填字段或语义变化时，须核对固定文件样本并决定是否升级格式
PROJECT_FILE_SCHEMA_VERSION = 1

_AWARE_DATETIME = TypeAdapter(AwareDatetime)


def _parse_file_datetime(value: object, info: ValidationInfo) -> object:
    """解析项目文件中的时间字段

    JSON 使用以 T 或 t 分隔日期和时间的 ISO 8601 文本，时区由 Z 或明确的偏移量指定。
    小数秒超过六位时截断至微秒。Python 调用方直接传入带时区的 datetime。
    """
    if info.mode == "json":
        # 日期解析器也会将纯数字字符串解释为 Unix 时间戳，先检查日期和时间的分隔符
        if not isinstance(value, str) or ("T" not in value and "t" not in value):
            raise ValueError("项目时间须为带时区的 ISO 8601 日期时间文本")
        # 前置校验返回的值会按严格 Python 类型检查，先将 JSON 文本解析为 datetime
        return _AWARE_DATETIME.validate_python(value)
    return value


def _to_utc(value: datetime) -> datetime:
    """将带时区的时间换算为同一时刻的 UTC 时间"""
    # 直接序列化可能丢失时区偏移中的秒数，先换算到 UTC 再以 Z 结尾写出
    try:
        return value.astimezone(timezone.utc)
    except OverflowError as error:
        raise ValueError("时间转换为 UTC 后超出支持范围") from error


_UtcDatetime = Annotated[
    AwareDatetime, BeforeValidator(_parse_file_datetime), AfterValidator(_to_utc)
]


class _FileModel(BaseModel):
    """项目文件及其专用字段的严格校验配置"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        # 文件模型在写入前重验已有实例，日常编辑仍可共享不可变的运行时快照
        revalidate_instances="always",
    )


class SuggestionMetadata(_FileModel):
    """生成建议时记录的原图摘要、算法版本和生成时间"""

    source_sha256: str
    algorithm_version: str
    generated_at: _UtcDatetime

    @field_validator("algorithm_version")
    @classmethod
    def _validate_version(cls, value: str) -> str:
        """校验建议算法的版本标识"""
        if not value.strip() or not value.isprintable():
            raise ValueError("建议算法版本须为非空可打印文本")
        return value


def _require_parameters(value: ImageParameters, *path: str | int) -> None:
    """检查文件中显式保存的调节值，定位缺少的参数"""
    # 算法可用中性值补全局部调节，读取文件时必须区分缺失字段和显式中性值
    missing = ImageParameters.model_fields.keys() - value.model_fields_set
    if not missing:
        return
    raise ValidationError.from_exception_data(
        "ImageParameters",
        [{"type": "missing", "loc": (*path, name), "input": value} for name in missing],
    )


class ParameterBounds(_FileModel):
    """项目保存时的参数上下限"""

    minimum: ImageParameters
    maximum: ImageParameters

    @field_validator("minimum", "maximum")
    @classmethod
    def _validate_parameters(
        cls, value: ImageParameters, info: ValidationInfo
    ) -> ImageParameters:
        """核对上下限中各项参数的完整取值"""
        if info.mode == "python":
            value = ImageParameters.model_validate(value.model_dump(exclude_unset=True))
        _require_parameters(value)
        return value

    @classmethod
    @cache
    def current(cls) -> Self:
        """保存和读取时复用正式参数模型给出的范围"""
        fields = ImageParameters.definitions()
        return cls.model_validate(
            {
                "minimum": {name: field["min"] for name, field in fields.items()},
                "maximum": {name: field["max"] for name, field in fields.items()},
            }
        )


class ProjectFile(_FileModel):
    """记录原图信息、编辑状态与建议生成信息的 project.json 文件模型

    每个字段都须显式保存。尚无建议时，parameters.suggested_parameters 和 suggestion_metadata 均为 null。
    中性值和上下限用于核对文件与当前编辑器的参数定义是否一致。
    原图指标记录保存时的分析结果，打开项目时由 ImageProject 重新计算。

    解析文件时校验字段及其关联约束。写入磁盘和恢复编辑器时还须核对历史标识唯一性及当前参数与游标的一致性。
    恢复时可将 parameters 直接传给 ImageProject 的 parameter_snapshot 参数。
    """

    schema_version: int
    # 磁盘项目标识跨会话保持稳定，ImageProject.project_id 则在每次打开时重新分配
    project_id: UUID
    source_path: str
    source_format: SourceFormat
    source_image: SourceImageInfo
    original_metrics: ImageMetrics
    neutral_parameters: ImageParameters
    parameter_bounds: ParameterBounds
    parameters: ParameterSnapshot
    # 生成时间随建议保留，updated_at 随项目保存更新，两者均表示绝对时刻
    suggestion_metadata: SuggestionMetadata | None
    updated_at: _UtcDatetime

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: int) -> int:
        """核对项目文件格式版本"""
        # 使用 int 字段配合显式值校验，避免 Literal[1] 在严格模式下接受 True 或 1.0
        if value != PROJECT_FILE_SCHEMA_VERSION:
            raise ValueError(
                f"不支持的项目文件格式版本：{value}（当前支持版本：{PROJECT_FILE_SCHEMA_VERSION}）"
            )
        return value

    @field_validator("source_path")
    @classmethod
    def _validate_source_path(cls, value: str) -> str:
        """校验原始图像相对路径，限制为项目目录内的规范相对文件路径"""
        if not value or value.strip() != value:
            raise ValueError("原始图像路径不能为空或包含首尾空白")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError("原始图像路径包含无法编码为 UTF-8 的字符") from error
        if "\\" in value or any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
            raise ValueError("原始图像路径包含非法分隔符或控制字符")
        if value.startswith("/") or value.endswith("/"):
            raise ValueError("原始图像路径必须是项目内的相对文件路径")

        parts = value.split("/")
        if ":" in parts[0]:
            raise ValueError("原始图像路径不能包含盘符")
        if any(part in ("", ".", "..") for part in parts):
            raise ValueError("原始图像路径不能包含空路径段或上级目录引用")
        return value

    @field_validator("source_image", "original_metrics", "neutral_parameters")
    @classmethod
    def _validate_snapshot_fields(
        cls, value: BaseModel, info: ValidationInfo
    ) -> BaseModel:
        """复核 Python 输入中可能由 model_copy 构造的嵌套实例"""
        # JSON 已逐层校验，Python 传入的实例及其子类可能跳过字段约束
        if info.mode == "json":
            return value
        # 按文件声明的类型复核子类实例，保留显式传入的额外字段以供校验
        model = cls.model_fields[info.field_name].annotation
        fields = value.model_dump(exclude_unset=True, serialize_as_any=True)
        return model.model_validate(fields)

    @field_validator("parameters")
    @classmethod
    def _validate_parameters(
        cls, value: ParameterSnapshot, info: ValidationInfo
    ) -> ParameterSnapshot:
        """核对当前参数、基线和全部历史记录的完整性"""
        if info.mode == "python":
            # from_project_snapshot 通过 context 标记活动项目的保存入口
            # 仅在此处展开手动参数的中性默认值，旧文件缺失的字段须显式迁移
            saving = isinstance(info.context, ProjectSnapshot)
            fields = value.model_dump(
                exclude_unset=not saving,
                serialize_as_any=True,
                exclude={"suggested_parameters"},
            )
            # 建议必须完整提供，避免从手动参数的默认值补出算法建议
            suggestions = value.suggested_parameters
            if isinstance(suggestions, BaseModel):
                suggestions = suggestions.model_dump(exclude_unset=True)
            fields["suggested_parameters"] = suggestions
            value = ParameterSnapshot.model_validate(fields)

        # 游标之后的记录仍可重做，基线也可能是容量淘汰后保留的非中性参数
        history = value.history
        _require_parameters(value.current_parameters, "current_parameters")
        _require_parameters(
            history.baseline.parameters, "history", "baseline", "parameters"
        )
        for index, entry in enumerate(history.entries):
            _require_parameters(
                entry.parameters, "history", "entries", index, "parameters"
            )
        return value

    @field_validator("neutral_parameters")
    @classmethod
    def _validate_neutral(cls, value: ImageParameters) -> ImageParameters:
        """核对文件声明的中性值"""
        _require_parameters(value)
        if value != ImageParameters():
            raise ValueError("项目文件的中性值与当前参数定义不一致")
        return value

    @field_validator("parameter_bounds")
    @classmethod
    def _validate_bounds(cls, value: ParameterBounds) -> ParameterBounds:
        """核对文件声明的参数范围"""
        if value != ParameterBounds.current():
            raise ValueError("项目文件的参数范围与当前参数定义不一致")
        return value

    @model_validator(mode="after")
    def _validate_suggestion_source(self) -> Self:
        """核对建议、生成记录与原图之间的关系"""
        metadata = self.suggestion_metadata
        if (self.parameters.suggested_parameters is None) != (metadata is None):
            raise ValueError("建议参数与建议生成信息必须同时提供或同时为空")
        if metadata is not None and metadata.source_sha256 != self.source_image.sha256:
            raise ValueError("建议所依据的原图摘要与当前项目不一致")
        return self

    @classmethod
    def from_project_snapshot(
        cls,
        snapshot: ProjectSnapshot,
        *,
        project_id: UUID,
        source_path: str,
        suggestion_metadata: SuggestionMetadata | None = None,
        updated_at: datetime | None = None,
    ) -> Self:
        """从活动项目快照构造项目文件模型

        调用方传入磁盘项目的稳定 project_id。原图格式取自解码结果，HEIC 统一记为 HEIF。
        已有建议时须传入对应的 suggestion_metadata，后续编辑沿用原记录，直至重新生成建议。
        updated_at 省略时使用当前 UTC 时间，传入带时区的时间时统一换算为 UTC。
        """
        if not isinstance(snapshot, ProjectSnapshot):
            raise TypeError("snapshot 必须是 ProjectSnapshot 实例")

        timestamp = updated_at if updated_at is not None else datetime.now(timezone.utc)
        return cls.model_validate(
            {
                "schema_version": PROJECT_FILE_SCHEMA_VERSION,
                "project_id": project_id,
                "source_path": source_path,
                "source_format": snapshot.source_format,
                "source_image": snapshot.source_image,
                "original_metrics": snapshot.original_metrics,
                "neutral_parameters": ImageParameters().model_dump(),
                "parameter_bounds": ParameterBounds.current(),
                "parameters": snapshot.parameters,
                "suggestion_metadata": suggestion_metadata,
                "updated_at": timestamp,
            },
            context=snapshot,
        )
