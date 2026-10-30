"""图像核心数据约定与校验。统一数据，便于项目的处理。 """

from .luminance import rgb_to_luminance
from .validation import validate_image

__all__ = ["rgb_to_luminance", "validate_image"]
