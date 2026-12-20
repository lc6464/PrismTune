"""项目参数与历史的只读状态快照"""

from pydantic import BaseModel, ConfigDict, Field

from ..history import ParameterHistory
from .parameters import ImageParameters, SuggestedParameters


class ParameterSnapshot(BaseModel):
    """参数状态快照，包含版本、当前参数、建议参数与历史"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    revision: int = Field(default=0, ge=0)
    current_parameters: ImageParameters = Field(default_factory=ImageParameters)
    suggested_parameters: SuggestedParameters | None = None
    history: ParameterHistory = Field(default_factory=ParameterHistory)
