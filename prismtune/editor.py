"""项目参数状态与同步提交逻辑"""

from typing import Self

from .history import ParameterHistory
from .models.parameters import ImageParameters, SuggestedParameters
from .models.requests import HistoryRestore, ParameterUpdate, RevisionRequest
from .models.snapshot import ParameterSnapshot


class RevisionConflictError(ValueError):
    """项目版本冲突异常，包含提交时的预期版本与当前版本"""

    def __init__(self, expected_revision: int, current_revision: int) -> None:
        self.expected_revision = expected_revision
        self.current_revision = current_revision
        super().__init__(
            f"项目版本已变化：预期 {expected_revision}，当前 {current_revision}"
        )


class ParameterEditor:
    """统一提交图像参数变更并维护操作历史与版本的编辑器"""

    def __init__(self, history_limit: int = 100) -> None:
        self._snapshot = ParameterSnapshot(
            history=ParameterHistory(limit=history_limit)
        )

    @classmethod
    def from_snapshot(cls, snapshot: ParameterSnapshot) -> Self:
        """从参数快照恢复编辑器，保留版本、历史位置与重做分支"""
        # 重新校验嵌套字段，覆盖 model_copy 更新时跳过校验的参数
        snapshot = ParameterSnapshot.model_validate(snapshot.model_dump())
        history = snapshot.history

        # 历史跳转使用稳定标识，载入时一并检查基线和重做分支
        ids = {history.baseline.id}
        for entry in history.entries:
            if entry.id in ids:
                raise ValueError("历史记录标识重复")
            ids.add(entry.id)
        if snapshot.current_parameters != history.current.parameters:
            raise ValueError("当前参数与历史游标对应的参数不一致")

        editor = cls()
        editor._snapshot = snapshot
        return editor

    @property
    def snapshot(self) -> ParameterSnapshot:
        """当前参数状态的只读快照"""
        return self._snapshot

    def set_suggestions(self, suggestions: SuggestedParameters) -> ParameterSnapshot:
        """将原图建议合入最新快照，保留编辑版本和历史位置"""
        self._snapshot = self._snapshot.model_copy(
            update={"suggested_parameters": suggestions}
        )
        return self._snapshot

    def commit(self, update: ParameterUpdate) -> ParameterSnapshot:
        """提交参数更新并返回当前参数快照

        校验请求、版本与完整候选参数，参数发生变化时同步更新历史和版本。
        """
        # 调用方负责授权，此处只校验数据有效性
        # 提交须在同一事件循环内同步完成，不能跨线程修改编辑器状态
        # frozen 仅冻结字段赋值，补丁字典仍可修改，提交时必须重新校验
        update = ParameterUpdate.model_validate(update.model_dump())
        previous = self.get_snapshot_at_revision(update.expected_revision)

        # model_copy(update=...) 不校验更新值，不能用于参数提交
        candidate = ImageParameters.model_validate(
            previous.current_parameters.model_dump() | update.parameters
        )
        history = previous.history.with_entry(candidate)
        return self._commit_history(history)

    def undo(self, request: RevisionRequest) -> ParameterSnapshot:
        """撤销一项参数操作，返回当前状态快照"""
        previous = self.get_snapshot_at_revision(request.expected_revision)
        return self._commit_history(previous.history.undo())

    def redo(self, request: RevisionRequest) -> ParameterSnapshot:
        """重做一项参数操作，返回当前状态快照"""
        previous = self.get_snapshot_at_revision(request.expected_revision)
        return self._commit_history(previous.history.redo())

    def restore(self, request: HistoryRestore) -> ParameterSnapshot:
        """直接恢复指定历史项的参数与位置"""
        previous = self.get_snapshot_at_revision(request.expected_revision)
        return self._commit_history(previous.history.restore(request.target_id))

    def get_snapshot_at_revision(self, expected_revision: int) -> ParameterSnapshot:
        """获取当前快照，版本与预期不符时抛出版本冲突异常"""
        previous = self._snapshot
        if expected_revision != previous.revision:
            raise RevisionConflictError(expected_revision, previous.revision)
        return previous

    def _commit_history(self, history: ParameterHistory) -> ParameterSnapshot:
        """一次性提交历史、当前参数与递增版本"""
        previous = self._snapshot
        if history is previous.history:
            return previous
        self._snapshot = ParameterSnapshot(
            revision=previous.revision + 1,
            current_parameters=history.current.parameters,
            suggested_parameters=previous.suggested_parameters,
            history=history,
        )
        return self._snapshot
