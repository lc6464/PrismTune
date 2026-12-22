"""图像处理参数的定义与校验"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

type ParameterSource = Literal["manual", "suggestion", "reset"]

# 手动调节和建议快照共用取值边界
Exposure = Annotated[float, Field(ge=-3.0, le=3.0)]
Gamma = Annotated[float, Field(ge=0.25, le=4.0)]
Contrast = Annotated[float, Field(ge=-1.0, le=1.0)]
ChannelGain = Annotated[float, Field(ge=0.5, le=2.0)]
Saturation = Annotated[float, Field(ge=0.0, le=2.0)]
Strength = Annotated[float, Field(ge=0.0, le=1.0)]


class ImageParameters(BaseModel):
    """图像调节参数，默认值为中性值"""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        validate_default=True,
    )

    exposure: Exposure = Field(default=0.0, description="曝光补偿，增大时提亮")
    gamma: Gamma = Field(
        default=1.0,
        description="编码域 Gamma 调节，指数为 1/gamma，增大时提亮",
    )
    contrast: Contrast = Field(
        default=0.0, description="对比度调节，0 为中性，正值增强对比度"
    )
    red_gain: ChannelGain = Field(default=1.0, description="线性红通道增益")
    green_gain: ChannelGain = Field(default=1.0, description="线性绿通道增益")
    blue_gain: ChannelGain = Field(default=1.0, description="线性蓝通道增益")
    saturation: Saturation = Field(default=1.0, description="饱和度倍率，0 为灰度")
    denoising: Strength = Field(default=0.0, description="降噪强度，0 为关闭")
    sharpening: Strength = Field(default=0.0, description="锐化强度，0 为关闭")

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


class SuggestedParameters(BaseModel):
    """基于原图生成并通过组合安全校验的各项调节建议"""

    model_config = ImageParameters.model_config

    exposure: Exposure
    gamma: Gamma
    contrast: Contrast
    # 噪声无法可靠估计时保留当前降噪强度，零值则表示建议关闭降噪
    denoising: Strength | None
    sharpening: Strength
