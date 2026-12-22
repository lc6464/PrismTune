"""Agent 的模型配置与会话请求"""

import json
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    SecretStr,
    StringConstraints,
    field_validator,
)

AGENT_HISTORY_LIMIT = 20
# 给控制面单帧 16 MiB 的默认空间留出请求信封、配置和本轮提示词
AGENT_HISTORY_BYTES = 12 * 1024 * 1024
MAX_TOOL_CALLS_PER_BATCH = 8


class AgentProvider(BaseModel):
    """浏览器为本轮提供的模型接口和凭据"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    endpoint: HttpUrl
    model: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
    ]
    api_key: SecretStr = Field(min_length=1, max_length=2048)

    @field_validator("endpoint")
    @classmethod
    def validate_endpoint(cls, endpoint: HttpUrl) -> HttpUrl:
        """校验 Chat Completions 基地址的组成"""
        if any(
            value is not None
            for value in (
                endpoint.username,
                endpoint.password,
                endpoint.fragment,
                endpoint.query,
            )
        ):
            raise ValueError("接口地址只允许包含主机、端口和路径")
        return endpoint

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, value: SecretStr) -> SecretStr:
        """校验用于 HTTP 授权头的密钥"""
        key = value.get_secret_value().strip()
        if not key or not all("!" <= character <= "~" for character in key):
            raise ValueError("API Key 格式无效")
        return SecretStr(key)


class AgentText(BaseModel):
    """模型上下文中的文字"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    type: Literal["text"]
    text: str = Field(min_length=1)


class AgentImageUrl(BaseModel):
    """历史消息中的内联 WebP 地址"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    url: str = Field(pattern=r"^data:image/webp;base64,")


class AgentImage(BaseModel):
    """模型上下文中的视觉预览"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    type: Literal["image_url"]
    image_url: AgentImageUrl


type AgentContent = str | list[
    Annotated[AgentText | AgentImage, Field(discriminator="type")]
]


class AgentFunction(BaseModel):
    """历史工具调用的函数名称与原始参数"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    arguments: str


class AgentToolCall(BaseModel):
    """模型发出的历史工具调用"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    type: Literal["function"]
    id: str = Field(min_length=1)
    function: AgentFunction


class AgentUserMessage(BaseModel):
    """本轮用户的问题和初始预览"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    role: Literal["user"]
    content: AgentContent


class AgentAssistantMessage(BaseModel):
    """历史助手消息与需要向模型回填的扩展字段"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    role: Literal["assistant"]
    content: str | None = None
    # Thinking 模型带工具续聊时需要原样回填此前的推理内容
    reasoning_content: str | None = None
    tool_calls: list[AgentToolCall] | None = Field(
        default=None, min_length=1, max_length=MAX_TOOL_CALLS_PER_BATCH
    )


class AgentToolMessage(BaseModel):
    """需要与助手工具调用配对的历史结果"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    role: Literal["tool"]
    tool_call_id: str
    content: AgentContent


type AgentMessage = Annotated[
    AgentUserMessage | AgentAssistantMessage | AgentToolMessage,
    Field(discriminator="role"),
]


class AgentStart(BaseModel):
    """在指定活动项目上提出修图要求"""

    model_config = ConfigDict(strict=True, frozen=True)

    project_id: UUID = Field(strict=False)
    prompt: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]
    provider: AgentProvider
    # 当前请求占用一个回合名额，历史只包含已完成且可回放的回合
    history: list[list[AgentMessage]] = Field(
        default_factory=list, max_length=AGENT_HISTORY_LIMIT - 1
    )

    @field_validator("history", mode="before")
    @classmethod
    def validate_history_size(cls, history: object) -> object:
        """限制完整回放历史在控制面可接收的范围内"""
        encoded = json.dumps(history, ensure_ascii=False, separators=(",", ":"))
        if len(encoded.encode("utf-8", errors="replace")) > AGENT_HISTORY_BYTES:
            raise ValueError("对话上下文过大，请删除末轮后重试")
        return history

    @field_validator("history")
    @classmethod
    def validate_history_order(
        cls, history: list[list[AgentMessage]]
    ) -> list[list[AgentMessage]]:
        """校验完整回合的消息顺序和工具结果配对

        每轮从用户消息开始，一批工具的结果齐备后才接受下一条助手消息。
        最终的非空回答结束本轮，调用 ID 的配对范围为所在批次。
        """
        for turn in history:
            role = "user"
            pending: set[str] = set()
            for message in turn:
                if message.role != role:
                    raise ValueError("历史对话的消息顺序无效")
                if isinstance(message, AgentUserMessage):
                    role = "assistant"
                elif isinstance(message, AgentAssistantMessage):
                    if message.tool_calls:
                        pending = {call.id for call in message.tool_calls}
                        if len(pending) != len(message.tool_calls):
                            raise ValueError("历史工具调用标识重复")
                        role = "tool"
                    elif (message.content or "").strip():
                        role = "finished"
                    else:
                        raise ValueError("历史对话缺少最终回答")
                else:
                    if message.tool_call_id not in pending:
                        raise ValueError("历史工具结果无法配对")
                    pending.remove(message.tool_call_id)
                    role = "tool" if pending else "assistant"
            if role != "finished":
                raise ValueError("历史对话缺少最终回答")
        return history
