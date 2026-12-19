"""图像处理参数的定义与校验"""

from pydantic import BaseModel, ConfigDict, Field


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
        default=0.0, ge=-3.0, le=3.0, description="曝光补偿（EV），增大时提亮"
    )
    gamma: float = Field(
        default=1.0,
        ge=0.25,
        le=4.0,
        description="编码域 Gamma 调节，指数为 1/gamma，增大时提亮",
    )
    contrast: float = Field(
        default=0.0, ge=-1.0, le=1.0, description="对比度调节，0 为中性，正值增强对比度"
    )
    denoising: float = Field(
        default=0.0, ge=0.0, le=1.0, description="降噪强度，0 为关闭"
    )
    sharpening: float = Field(
        default=0.0, ge=0.0, le=1.0, description="锐化强度，0 为关闭"
    )

    @classmethod
    def definitions(cls) -> dict[str, dict[str, float]]:
        """获取各项参数的取值范围、中性值和手动调节步长"""
        # 手动步长仅用于控件，算法建议可独立选择搜索精度
        return {
            name: {
                "min": field["minimum"],
                "max": field["maximum"],
                "default": field["default"],
                "step": 0.05 if name == "exposure" else 0.01,
            }
            for name, field in cls.model_json_schema()["properties"].items()
        }
