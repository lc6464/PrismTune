"""项目参数状态与同步提交逻辑"""

from .models import ImageParameters, ParameterSnapshot, ParameterUpdate


class RevisionConflictError(ValueError):
    """项目版本冲突异常，包含提交时的预期版本与当前版本"""

    def __init__(self, expected_revision: int, current_revision: int) -> None:
        self.expected_revision = expected_revision
        self.current_revision = current_revision
        super().__init__(
            f"项目版本已变化：预期 {expected_revision}，当前 {current_revision}"
        )


class ProjectSession:
    """项目会话，负责参数状态的读取与提交"""

    def __init__(self) -> None:
        self._snapshot = ParameterSnapshot()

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
        # 补丁及其参数字典仍可修改，提交时必须重新校验
        update = ParameterUpdate.model_validate(update.model_dump())
        previous = self._snapshot
        if update.expected_revision != previous.revision:
            raise RevisionConflictError(update.expected_revision, previous.revision)

        # model_copy(update=...) 不校验更新值，不能用于参数提交
        candidate = ImageParameters.model_validate(
            previous.current_parameters.model_dump() | update.parameters
        )
        if candidate == previous.current_parameters:
            return previous

        self._snapshot = ParameterSnapshot(
            revision=previous.revision + 1,
            current_parameters=candidate,
            suggested_parameters=previous.suggested_parameters,
        )
        return self._snapshot
