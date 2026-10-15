"""图像处理参数的定义与校验"""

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
