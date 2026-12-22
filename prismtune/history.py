"""有限参数历史及其追加、撤销、重做与恢复"""

from typing import Literal, Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .models.parameters import ImageParameters, ParameterSource

# 新建项目默认使用最大历史容量，基线单独保留
MAX_HISTORY_ENTRIES = 100

type HistorySource = ParameterSource | Literal["agent"]


class HistoryEntry(BaseModel):
    """具有稳定标识的参数快照"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    # 历史跳转按标识定位，即使多条记录的参数完全相同，恢复时也须保留各自的标识
    id: UUID
    parameters: ImageParameters
    # 初始基线与未记录操作来源的旧项目保留空值
    source: HistorySource | None = None


class ParameterHistory(BaseModel):
    """不可变的有限参数历史，包含可恢复基线、操作记录与当前位置

    cursor 表示已应用的记录数，0 对应基线，entries[cursor:] 为可重做的记录。
    limit 只计算操作记录，超出容量时将最后一条被淘汰的记录保留为新基线。
    历史操作返回目标状态的快照，无变化时返回自身。
    """

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    baseline: HistoryEntry
    entries: tuple[HistoryEntry, ...]
    cursor: int = Field(ge=0)
    # 历史容量也限制预览缓存的条目数，恢复空历史时同样需要约束上限
    limit: int = Field(ge=1, le=MAX_HISTORY_ENTRIES)

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        """校验历史容量与游标范围"""
        if len(self.entries) > self.limit:
            raise ValueError("操作记录数量超过历史容量")
        if self.cursor > len(self.entries):
            raise ValueError("历史游标超出操作记录范围")
        return self

    @property
    def current(self) -> HistoryEntry:
        """当前位置对应的历史记录"""
        return self.entries[self.cursor - 1] if self.cursor else self.baseline

    @property
    def can_undo(self) -> bool:
        """是否存在可撤销的操作"""
        return self.cursor > 0

    @property
    def can_redo(self) -> bool:
        """是否存在可重做的操作"""
        return self.cursor < len(self.entries)

    def with_entry(
        self, parameters: ImageParameters, source: HistorySource = "manual"
    ) -> Self:
        """包含本次参数修改的历史快照，截断重做分支并保留容量内的操作"""
        if parameters == self.current.parameters:
            return self
        entry = HistoryEntry(id=uuid4(), parameters=parameters, source=source)
        entries = self.entries[: self.cursor] + (entry,)
        overflow = max(0, len(entries) - self.limit)
        baseline = entries[overflow - 1] if overflow else self.baseline
        entries = entries[overflow:]
        return type(self)(
            baseline=baseline, entries=entries, cursor=len(entries), limit=self.limit
        )

    def undo(self) -> Self:
        """恢复上一项历史位置，返回历史快照"""
        return self._at_cursor(self.cursor - 1) if self.can_undo else self

    def redo(self) -> Self:
        """恢复下一项历史位置，返回历史快照"""
        return self._at_cursor(self.cursor + 1) if self.can_redo else self

    def restore(self, target_id: UUID) -> Self:
        """按稳定标识恢复历史位置，返回历史快照"""
        if target_id == self.baseline.id:
            return self._at_cursor(0)
        for index, entry in enumerate(self.entries, 1):
            if entry.id == target_id:
                return self._at_cursor(index)
        raise ValueError("历史目标不存在或已被淘汰")

    def _at_cursor(self, cursor: int) -> Self:
        """指定游标位置的历史快照"""
        if cursor == self.cursor:
            return self
        return type(self)(
            baseline=self.baseline,
            entries=self.entries,
            cursor=cursor,
            limit=self.limit,
        )
