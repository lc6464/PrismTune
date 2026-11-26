"""图像处理参数的定义与校验"""

from pydantic import BaseModel, ConfigDict, Field

from ..parameter_limits import (
    DENOISING_MAX,
    DENOISING_MIN,
    EXPOSURE_MAX,
    EXPOSURE_MIN,
    GAMMA_MAX,
    GAMMA_MIN,
    SHARPENING_MAX,
    SHARPENING_MIN,
)


class ImageParameters(BaseModel):
    """图像调节参数，默认值为中性值"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        validate_default=True,
    )

    exposure: float = Field(
        default=0.0,
        ge=EXPOSURE_MIN,
        le=EXPOSURE_MAX,
        description="曝光补偿（EV），增大时提亮",
    )
    gamma: float = Field(
        default=1.0,
        ge=GAMMA_MIN,
        le=GAMMA_MAX,
        description="编码域 Gamma 调节，指数为 1/gamma，增大时提亮",
    )
    denoising: float = Field(
        default=0.0,
        ge=DENOISING_MIN,
        le=DENOISING_MAX,
        description="降噪强度，0 为关闭",
    )
    sharpening: float = Field(
        default=0.0,
        ge=SHARPENING_MIN,
        le=SHARPENING_MAX,
        description="锐化强度，0 为关闭",
    )
