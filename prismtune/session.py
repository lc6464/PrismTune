"""项目参数状态与同步提交逻辑"""

from dataclasses import dataclass

from .history import ParameterHistory
from .image.metrics import ImageMetrics
from .models.parameters import ImageParameters
from .models.requests import HistoryRestore, ParameterUpdate, RevisionRequest
from .models.snapshot import ParameterSnapshot
from .render_service import PreviewResult, SourceImages


@dataclass(frozen=True)
class PreviewState:
    """当前预览的派生状态，不进入参数历史，由会话整体替换

    保存完整结果而非只保存键：LRU 淘汰后仍能提供当前预览的 WebP 字节。
    """

    preview_version: int = 0
    rendered_revision: int | None = None
    result: PreviewResult | None = None
    # 预览失败只对记录时的 revision 有效；之后的提交即使未完成渲染，也不再报告该错误
    failed_revision: int | None = None
    error: str | None = None

    @property
    def render_key(self) -> str | None:
        return None if self.result is None else self.result.render_key

    @property
    def current_metrics(self) -> ImageMetrics | None:
        return None if self.result is None else self.result.metrics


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
        self._source: SourceImages | None = None
        self._project_id: str | None = None
        self._source_path: str | None = None
        self._preview = PreviewState()
        self._latest_upload = 0
        self._accepted_upload = 0

    @property
    def snapshot(self) -> ParameterSnapshot:
        """当前参数状态的只读快照"""
        return self._snapshot

    @property
    def source_images(self) -> SourceImages | None:
        """当前已接受图片的运行时资源，尚无图片时为 None"""
        return self._source

    @property
    def project_id(self) -> str | None:
        """当前活动项目标识；每次接受新图片生成新的项目，尚无图片时为 None"""
        return self._project_id

    @property
    def source_path(self) -> str | None:
        """当前原图相对于数据根目录的路径（POSIX 分隔符），不含服务器绝对路径"""
        return self._source_path

    @property
    def preview_state(self) -> PreviewState:
        """当前预览状态；rendered_revision 小于 revision 时表示预览已过期"""
        return self._preview

    def begin_upload(self) -> int:
        """登记一次上传并返回凭证，只有最新凭证能被接受；不改变 revision"""
        self._latest_upload += 1
        return self._latest_upload

    def accept_source(
        self,
        ticket: int,
        source: SourceImages,
        *,
        project_id: str | None = None,
        source_path: str | None = None,
    ) -> ParameterSnapshot | None:
        """以最新上传凭证接受新图片，凭证过期或已使用时返回 None 且不改变状态

        接受图片是一次项目提交：参数恢复中性值，历史与建议清空，旧预览失效，
        revision 递增一次。preview_version 保持单调，避免新旧图片共用同一版本号。

        project_id 与 source_path 在正式上传路径（ProjectRuntime）中总是一并提供；
        为 None 只用于不涉及原图落盘的单元测试，表示没有对应的项目目录与原图文件。
        """
        if isinstance(ticket, bool) or not isinstance(ticket, int):
            raise TypeError("ticket 必须是整数")
        if not isinstance(source, SourceImages):
            raise TypeError("source 必须是 SourceImages")
        if ticket != self._latest_upload or ticket == self._accepted_upload:
            return None

        previous = self._snapshot
        self._accepted_upload = ticket
        self._source = source
        self._project_id = project_id
        self._source_path = source_path
        self._preview = PreviewState(preview_version=self._preview.preview_version)
        self._snapshot = ParameterSnapshot(
            revision=previous.revision + 1,
            history=ParameterHistory(limit=previous.history.limit),
        )
        return self._snapshot

    def install_preview(self, expected_revision: int, result: PreviewResult) -> bool:
        """revision 仍为当前值时安装预览，成功返回 True；不改变 revision 与历史"""
        if not isinstance(result, PreviewResult):
            raise TypeError("result 必须是 PreviewResult")
        current = self._preview
        if expected_revision != self._snapshot.revision or self._source is None:
            return False
        if (
            current.rendered_revision == expected_revision
            and current.render_key == result.render_key
        ):
            return False
        self._preview = PreviewState(
            preview_version=current.preview_version + 1,
            rendered_revision=expected_revision,
            result=result,
        )
        return True

    def mark_preview_failed(self, revision: int, message: str) -> bool:
        """记录当前 revision 的预览失败，成功返回 True；不改变 revision、历史与版本号

        旧 revision 的失败已与当前参数无关，直接忽略。已显示的预览结果保留，
        客户端按 failed_revision 判断当前请求是否失败。
        """
        if not isinstance(message, str) or not message:
            raise ValueError("message 必须是非空字符串")
        if revision != self._snapshot.revision or self._source is None:
            return False
        current = self._preview
        self._preview = PreviewState(
            preview_version=current.preview_version,
            rendered_revision=current.rendered_revision,
            result=current.result,
            failed_revision=revision,
            error=message,
        )
        return True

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
