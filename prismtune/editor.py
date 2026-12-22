"""项目参数状态与同步提交逻辑"""

from uuid import uuid4

from .history import MAX_HISTORY_ENTRIES, HistoryEntry, ParameterHistory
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

    def __init__(
        self,
        history_limit: int = MAX_HISTORY_ENTRIES,
        *,
        snapshot: ParameterSnapshot | None = None,
    ) -> None:
        """创建参数编辑器或从快照恢复编辑状态

        history_limit 只用于新建项目。恢复时沿用快照中的版本、建议、历史容量、游标与重做分支。
        恢复前核对基线和各条记录的标识唯一性，以及当前参数与游标对应的记录是否一致。
        """
        if snapshot is not None:
            # model_copy 可绕过字段校验，恢复外部快照时重新检查嵌套值
            snapshot = ParameterSnapshot.model_validate(snapshot.model_dump())
            snapshot.validate_history_consistency()
            self._snapshot = snapshot
            return

        # 只有新建项目和追加记录时才分配历史标识
        baseline = HistoryEntry(id=uuid4(), parameters=ImageParameters())
        self._snapshot = ParameterSnapshot(
            revision=0,
            current_parameters=baseline.parameters,
            suggested_parameters=None,
            history=ParameterHistory(
                baseline=baseline, entries=(), cursor=0, limit=history_limit
            ),
        )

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

    def commit(
        self, update: ParameterUpdate, *, by_agent: bool = False
    ) -> ParameterSnapshot:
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
        history = previous.history.with_entry(
            candidate, "agent" if by_agent else update.source
        )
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
