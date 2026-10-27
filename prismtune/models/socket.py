"""WebSocket 控制面的请求、响应与事件模型"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue


class SocketRequest(BaseModel):
    """控制面请求信封，定义请求标识、方法名与参数载荷"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    type: Literal["request"]
    id: str = Field(min_length=1)
    method: str = Field(min_length=1)
    # 具体参数约束由相应方法处理
    payload: dict[str, JsonValue] | None = None


class SocketResponse(BaseModel):
    """控制面成功响应，通过 request_id 关联原请求"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    type: Literal["response"] = "response"
    request_id: str = Field(min_length=1)
    success: Literal[True] = True
    payload: dict[str, JsonValue] | None = None


class SocketFailure(BaseModel):
    """已识别请求的业务失败响应"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    type: Literal["response"] = "response"
    request_id: str = Field(min_length=1)
    success: Literal[False] = False
    code: str
    message: str
    payload: dict[str, JsonValue] | None = None


class SocketError(BaseModel):
    """请求解析或分派阶段的协议错误"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    type: Literal["error"] = "error"
    request_id: str | None
    code: str
    message: str
    payload: dict[str, JsonValue] | None = None


class SocketEvent(BaseModel):
    """服务端主动推送的事件，包含事件名与数据载荷"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    type: Literal["event"] = "event"
    event: str = Field(min_length=1)
    payload: dict[str, JsonValue] | None = None
