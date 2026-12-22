"""项目操作的请求模型"""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from .parameters import ParameterSource


class RevisionRequest(BaseModel):
    """带有预期项目版本的状态修改请求"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    expected_revision: int = Field(ge=0)


class ParameterUpdate(RevisionRequest):
    """参数更新补丁，需提供调用方读取状态时的版本，具体参数由完整模型校验"""

    parameters: dict[str, float] = Field(min_length=1)
    # 单项与批量操作共用来源，Agent 调参由服务端单独标记
    source: ParameterSource = "manual"


class HistoryRestore(RevisionRequest):
    """恢复指定历史状态的请求"""

    # WebSocket 消息解码后，历史项标识以 UUID 字符串传入
    target_id: UUID = Field(strict=False)


class ExportRequest(RevisionRequest):
    """按指定参数版本导出原始分辨率图像的请求"""

    format: str
    quality: int | None = None
    lossless: bool | None = None
    bit_depth: int | None = None
