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

    def validate_history_consistency(self) -> None:
        """校验历史标识唯一性及当前参数与历史位置的一致性

        保存和恢复前调用，调用方须先校验快照的嵌套字段。
        """
        # 历史跳转使用稳定标识，基线和重做分支也必须参与检查。
        history = self.history
        ids = {history.baseline.id}
        for entry in history.entries:
            if entry.id in ids:
                raise ValueError("历史记录标识重复")
            ids.add(entry.id)
        if self.current_parameters != history.current.parameters:
            raise ValueError("当前参数与历史游标对应的参数不一致")
