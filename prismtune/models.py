"""图像参数、修改请求与只读状态快照"""

from pydantic import BaseModel, ConfigDict, Field


class ImageParameters(BaseModel):
    """已接入的参数定义，默认值为中性值"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        validate_default=True,
    )

    exposure: float = Field(default=0.0, ge=-3.0, le=3.0, description="曝光补偿")


class ParameterUpdate(BaseModel):
    """参数更新补丁，需提供调用方读取状态时的版本，具体参数由完整模型校验"""

    model_config = ConfigDict(strict=True, extra="forbid")

    expected_revision: int = Field(ge=0)
    parameters: dict[str, float] = Field(min_length=1)


class ParameterSnapshot(BaseModel):
    """参数状态快照，包含版本、当前参数与建议参数"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    revision: int = Field(default=0, ge=0)
    current_parameters: ImageParameters = Field(default_factory=ImageParameters)
    suggested_parameters: ImageParameters | None = None
