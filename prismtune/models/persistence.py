"""项目持久化文件的数据模型与格式校验"""

from datetime import datetime, timezone
from functools import cache
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationInfo,
    field_validator,
    model_validator,
)

from ..image.metrics import ImageMetrics
from .parameters import (
    Contrast,
    Exposure,
    Gamma,
    ImageParameters,
    Strength,
    SuggestedParameters,
)
from .project import ProjectSnapshot, SourceImageInfo
from .snapshot import ParameterSnapshot

# 共享模型的必填字段或语义变化时，须核对固定文件样本并决定是否升级格式
PROJECT_FILE_SCHEMA_VERSION = 1

_SourceFormat = Literal["JPEG", "PNG", "WEBP", "HEIF"]


_AWARE_DATETIME = TypeAdapter(AwareDatetime)


def _parse_file_datetime(value: object, info: ValidationInfo) -> object:
    """仅在 JSON 入口解析日期文本，避免数字字符串被解释为 Unix 时间戳"""
    if info.mode == "json":
        if not isinstance(value, str) or ("T" not in value and "t" not in value):
            raise ValueError("项目时间须为带时区的 ISO 8601 日期时间文本")
        # 前置校验后字符串会按严格 Python 输入处理，须先解析成带时区的 datetime。
        return _AWARE_DATETIME.validate_python(value)
    return value


def _to_utc(value: datetime) -> datetime:
    """先换算到 UTC，避免序列化丢失时区偏移中的秒数"""
    try:
        return value.astimezone(timezone.utc)
    except OverflowError as error:
        raise ValueError("时间转换为 UTC 后超出支持范围") from error


_UtcDatetime = Annotated[
    AwareDatetime, BeforeValidator(_parse_file_datetime), AfterValidator(_to_utc)
]


class _FileModel(BaseModel):
    """仅文件模型逐层重验实例，运行时快照仍可共享已有对象"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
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
        if not value.strip() or not value.isprintable():
            raise ValueError("建议算法版本须为非空可打印文本")
        return value


def _explicit_input(value: object) -> object:
    """共享模型只导出显式字段，文件实例交给原生重验"""
    if isinstance(value, BaseModel) and not isinstance(value, _FileModel):
        return value.model_dump(exclude_unset=True, serialize_as_any=True)
    return value


class _FileParameters(_FileModel):
    """文件中的完整调节值，取值范围沿用编辑器定义"""

    exposure: Exposure
    gamma: Gamma
    contrast: Contrast
    denoising: Strength
    sharpening: Strength


_StoredParameters = Annotated[_FileParameters, BeforeValidator(_explicit_input)]


class _FileHistoryEntry(_FileModel):
    """历史项缺少标识时不得重新生成"""

    id: UUID
    parameters: _StoredParameters


_StoredEntry = Annotated[_FileHistoryEntry, BeforeValidator(_explicit_input)]


class _FileHistory(_FileModel):
    """文件中包含重做分支的完整历史"""

    baseline: _StoredEntry
    entries: tuple[_StoredEntry, ...]
    cursor: int = Field(ge=0)
    limit: int = Field(ge=1)

    @field_validator("entries", mode="before")
    @classmethod
    def _json_entries(cls, value: object, info: ValidationInfo) -> object:
        # 快照前置转换会将 JSON 数组展开为列表，严格模式下仅接受来自 JSON 的列表。
        if info.mode == "json" and isinstance(value, list):
            return tuple(value)
        return value

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if not self.cursor <= len(self.entries) <= self.limit:
            raise ValueError("历史游标超出记录范围或记录数量超过容量")
        return self


class _FileParameterSnapshot(_FileModel):
    """项目文件必须明确记录版本、建议状态和历史"""

    revision: int = Field(ge=0)
    current_parameters: _StoredParameters
    suggested_parameters: Annotated[
        SuggestedParameters | None, BeforeValidator(_explicit_input)
    ]
    history: Annotated[_FileHistory, BeforeValidator(_explicit_input)]


class _ParameterBounds(_FileModel):
    """项目文件中的调节范围，上下限各自包含全部参数"""

    minimum: _StoredParameters
    maximum: _StoredParameters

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
    """持久化项目文件 project.json 的数据模型

    project_id 为磁盘项目的稳定标识，与 ImageProject.project_id 的单次打开运行时标识相互独立。
    每个字段都必须显式写出。尚无建议时，建议参数与生成信息均为 null。
    中性值和范围用于核对文件的编辑语义，不能覆盖运行时的参数定义。
    原图指标记录保存时的分析结果，打开项目时由 ImageProject 重新计算。
    旧格式的转换须显式完成，当前格式不为缺失的指标或编辑状态补值。
    updated_at 与 suggestion_metadata.generated_at 均表示绝对时刻。
    JSON 只接受以 T 或 t 分隔日期和时间、带 Z 或明确偏移量的 ISO 8601 文本，
    拒绝数字及数字字符串时间戳。小数秒超过六位时截断至微秒。
    Python 输入须为带时区的 datetime。统一转换为 UTC，写出时以 Z 结尾。
    反序列化仅校验文件格式与字段契约。恢复时将 to_parameter_snapshot() 的结果交给
    ParameterEditor.from_snapshot，由其校验历史标识唯一性与当前参数一致性。
    """

    schema_version: int
    project_id: UUID
    source_path: str
    source_format: _SourceFormat
    source_image: Annotated[SourceImageInfo, BeforeValidator(_explicit_input)]
    original_metrics: ImageMetrics
    neutral_parameters: _StoredParameters
    parameter_bounds: _ParameterBounds
    parameters: Annotated[_FileParameterSnapshot, BeforeValidator(_explicit_input)]
    suggestion_metadata: SuggestionMetadata | None
    updated_at: _UtcDatetime

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: int) -> int:
        """拒绝不受支持的项目文件格式版本"""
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

    @field_validator("original_metrics")
    @classmethod
    def _validate_metrics(
        cls, value: ImageMetrics, info: ValidationInfo
    ) -> ImageMetrics:
        # Python 字典中也可能混有未校验的子指标实例。
        if info.mode == "json":
            return value
        return ImageMetrics.model_validate(_explicit_input(value))

    @field_validator("neutral_parameters")
    @classmethod
    def _validate_neutral(cls, value: _FileParameters) -> _FileParameters:
        """核对文件声明的中性值"""
        if value.model_dump() != ImageParameters().model_dump():
            raise ValueError("项目文件的中性值与当前参数定义不一致")
        return value

    @field_validator("parameter_bounds")
    @classmethod
    def _validate_bounds(cls, value: _ParameterBounds) -> _ParameterBounds:
        """核对文件声明的参数范围"""
        if value != _ParameterBounds.current():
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
        source_format: _SourceFormat,
        suggestion_metadata: SuggestionMetadata | None = None,
        updated_at: datetime | None = None,
    ) -> Self:
        """从活动项目快照构造持久化文件模型，并重新校验全部嵌套字段

        project_id 须由调用方传入磁盘项目的稳定标识，不直接沿用 snapshot.project_id。
        source_format 使用导入时识别的格式，HEIC 统一记为 HEIF，不从路径推断。
        已有建议时须传入生成时记录的 suggestion_metadata，后续编辑沿用原记录。
        updated_at 省略时使用当前 UTC 时间，传入的有时区时间统一转换为 UTC。
        """
        if not isinstance(snapshot, ProjectSnapshot):
            raise TypeError("snapshot 必须是 ProjectSnapshot 实例")
        timestamp = datetime.now(timezone.utc) if updated_at is None else updated_at

        # 仅从活动项目保存时展开运行时默认值。直接读取文件不允许补齐缺失字段。
        parameters = snapshot.parameters
        if isinstance(parameters, ParameterSnapshot):
            # 建议没有默认值，保留原始输入以免误传手动参数时补出降噪等建议。
            fields = parameters.model_dump(
                exclude={"suggested_parameters"}, serialize_as_any=True
            )
            fields["suggested_parameters"] = parameters.suggested_parameters
        else:
            fields = parameters

        return cls.model_validate(
            {
                "schema_version": PROJECT_FILE_SCHEMA_VERSION,
                "project_id": project_id,
                "source_path": source_path,
                "source_format": source_format,
                "source_image": snapshot.source_image,
                "original_metrics": snapshot.original_metrics,
                "neutral_parameters": ImageParameters().model_dump(),
                "parameter_bounds": _ParameterBounds.current(),
                "parameters": fields,
                "suggestion_metadata": suggestion_metadata,
                "updated_at": timestamp,
            }
        )

    def to_parameter_snapshot(self) -> ParameterSnapshot:
        """转换为编辑器可恢复的运行时参数快照"""
        # 先拒绝未经校验的副本中缺失的字段，避免运行时默认值重建历史身份。
        parameters = _FileParameterSnapshot.model_validate(self.parameters)
        return ParameterSnapshot.model_validate(parameters.model_dump())
