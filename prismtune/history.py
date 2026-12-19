"""有限参数历史及其追加、撤销、重做与恢复"""

from typing import Self
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .models.parameters import ImageParameters


class HistoryEntry(BaseModel):
    """具有稳定标识的参数快照"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    id: UUID = Field(default_factory=uuid4)
    parameters: ImageParameters = Field(default_factory=ImageParameters)


class ParameterHistory(BaseModel):
    """不可变的有限参数历史，包含可恢复基线、操作记录与当前位置

    历史操作返回目标状态的快照，无变化时返回自身。
    """

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    baseline: HistoryEntry = Field(default_factory=HistoryEntry)
    entries: tuple[HistoryEntry, ...] = ()
    cursor: int = Field(default=0, ge=0)
    limit: int = Field(default=100, ge=1)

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

    def with_entry(self, parameters: ImageParameters) -> Self:
        """包含本次参数修改的历史快照，截断重做分支并保留容量内的操作"""
        if parameters == self.current.parameters:
            return self
        entries = self.entries[: self.cursor] + (HistoryEntry(parameters=parameters),)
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
