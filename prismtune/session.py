"""项目参数状态与同步提交逻辑"""

from .history import ParameterHistory
from .models.parameters import ImageParameters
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


class ProjectSession:
    """项目会话，负责参数状态、历史与版本的统一提交"""

    def __init__(self, history_limit: int = 100) -> None:
        self._snapshot = ParameterSnapshot(
            history=ParameterHistory(limit=history_limit)
        )

    @property
    def snapshot(self) -> ParameterSnapshot:
        """当前参数状态的只读快照"""
        return self._snapshot

    def commit(self, update: ParameterUpdate) -> ParameterSnapshot:
        """参数更新提交方法，返回提交后的状态快照

        校验请求、版本与完整候选参数，成功则更新状态和版本；如校验失败、版本冲突或参数无变化，则保留原状态。
        """
        # 调用方负责授权，此处只校验数据有效性
        # 提交须在同一事件循环内同步完成，不能跨线程修改会话
        # frozen 仅冻结字段赋值，补丁字典仍可修改，提交时必须重新校验
        update = ParameterUpdate.model_validate(update.model_dump())
        previous = self._get_snapshot_for_update(update.expected_revision)

        # model_copy(update=...) 不校验更新值，不能用于参数提交
        candidate = ImageParameters.model_validate(
            previous.current_parameters.model_dump() | update.parameters
        )
        history = previous.history.with_entry(candidate)
        return self._submit_history(history)

    def undo(self, request: RevisionRequest) -> ParameterSnapshot:
        """撤销一项参数操作，返回当前状态快照"""
        previous = self._get_snapshot_for_update(request.expected_revision)
        return self._submit_history(previous.history.undo())

    def redo(self, request: RevisionRequest) -> ParameterSnapshot:
        """重做一项参数操作，返回当前状态快照"""
        previous = self._get_snapshot_for_update(request.expected_revision)
        return self._submit_history(previous.history.redo())

    def restore(self, request: HistoryRestore) -> ParameterSnapshot:
        """直接恢复指定历史项的参数与位置"""
        previous = self._get_snapshot_for_update(request.expected_revision)
        return self._submit_history(previous.history.restore(request.target_id))

    def _get_snapshot_for_update(self, expected_revision: int) -> ParameterSnapshot:
        """获取用于状态修改的当前快照，版本冲突时抛出异常"""
        previous = self._snapshot
        if expected_revision != previous.revision:
            raise RevisionConflictError(expected_revision, previous.revision)
        return previous

    def _submit_history(self, history: ParameterHistory) -> ParameterSnapshot:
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
