"""视觉模型对话与限轮工具调用"""

import json
from collections.abc import Awaitable, Callable

from openai import (
    APIResponseValidationError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    DefaultAsyncHttpxClient,
    OpenAIError,
)
from openai.types.chat import ChatCompletion

from .models.agent import MAX_TOOL_CALLS_PER_BATCH, AgentProvider
from .models.parameters import ImageParameters

# 工具预算用完后保留一次模型调用用于总结
MAX_TOOL_BATCHES = 12
# 整轮截止时间，包含模型请求、工具执行和预览等待，单位为秒
TURN_TIMEOUT = 240
# 保留服务商 48 MiB 请求上限中的空间给工具定义和外层字段
MAX_MODEL_CONTEXT_BYTES = 40 * 1024 * 1024

SYSTEM_PROMPT = f"""你是 PrismTune 的全局修图助手，用简洁的纯文本回复用户。使用用户使用的语言回答，无法推断时默认使用简体中文。
用户使用的前端不支持渲染 Markdown 或 HTML，请尽可能使用纯文本，必要时可以采用纯文本序号、制表符、换行和空格等格式化方式组织内容，避免使用特殊符号或标记。
结合当前预览、确定性指标、参数范围和用户目标判断如何修图，必要时可以读取图片和指标。
仅在用户要求调节时写入参数，参数补丁使用绝对值，只填写需要修改的项。
每轮开始时已附带当前预览、参数、原图建议和确定性指标，优先利用这些信息。
调参后，只需数值时调用 get_metrics，需要验证视觉效果时调用 get_preview 并选择 current。选择 original 可对照原图及其指标，返回的参数仍是当前参数。
get_preview 也会给出当前状态和确定性指标，此时不必再调用 get_metrics。
每批只有首个 set_parameters 会执行，一批工具调用的第二次参数设置和后续参数设置均会被拒绝。
如果设置有误，可以再发起一次新的包含修正的 set_parameters 工具调用，不要在同一批中重复设置。
如果尚未查看新预览，不要声称已经验证视觉效果，遇到局部修图要求时说明全局调节的取舍。
建议为 null 表示缺少可靠建议，不能当作零。工具失败时说明原因或修正请求。
每个用户回合最多执行 {MAX_TOOL_BATCHES} 批工具调用，每批最多 {MAX_TOOL_CALLS_PER_BATCH} 次。
可以在同批把读取工具排在调参之后，若要根据读取结果补调，请在下一批执行。
工具预算用尽后，请总结已完成的改动和验证情况，必要时询问用户是否继续调节。
"""


class AgentError(Exception):
    """可展示给用户的对话故障"""


class AgentService:
    """使用本轮模型配置执行视觉工具循环"""

    def __init__(self, client: AsyncOpenAI, model: str) -> None:
        self.client = client
        self.model = model
        # 从编辑器共用的参数模型生成工具字段，范围和说明随参数定义更新
        schema = ImageParameters.model_json_schema()
        fields = {
            name: {
                key: field[key] for key in ("type", "description", "minimum", "maximum")
            }
            for name, field in schema["properties"].items()
        }
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_preview",
                    "description": "获取对应预览、确定性指标和当前状态。调参后用 current 检查结果",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "source": {
                                "type": "string",
                                "enum": ["current", "original"],
                            }
                        },
                        "required": ["source"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_metrics",
                    "description": "获取当前调节结果的版本、参数、原图建议与标量指标",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "set_parameters",
                    "description": "一次提交一组绝对参数值",
                    "parameters": {
                        "type": "object",
                        "properties": fields,
                        "additionalProperties": False,
                        "minProperties": 1,
                    },
                },
            },
        ]

    @classmethod
    def from_provider(cls, provider: AgentProvider) -> "AgentService":
        """按前端提供的接口配置创建模型客户端"""
        # 统一处理完整接口地址和基地址，SDK 负责追加 Chat Completions 路径
        base_url = str(provider.endpoint).rstrip("/").removesuffix("/chat/completions")
        # 每次模型调用只请求一次，凭据和预览只发送到配置的地址
        return cls(
            AsyncOpenAI(
                api_key=provider.api_key.get_secret_value(),
                base_url=base_url,
                timeout=90.0,
                max_retries=0,
                http_client=DefaultAsyncHttpxClient(follow_redirects=False),
            ),
            provider.model,
        )

    async def close(self) -> None:
        """关闭模型客户端的连接池"""
        await self.client.close()

    async def run(
        self,
        prompt: str,
        image: list[dict],
        history: list[list[dict]],
        execute: Callable[[str, dict], Awaitable[dict | list[dict]]],
        report: Callable[..., Awaitable[None]],
    ) -> str:
        """运行一个用户回合并按顺序发送归档消息

        原样回放浏览器提交的完整回合，再逐条追加当前用户消息、助手消息与工具结果。
        进度事件供界面即时显示，归档事件供浏览器保存和续聊。
        """
        definitions = json.dumps(ImageParameters.definitions(), ensure_ascii=False)
        messages = [
            {"role": "system", "content": f"{SYSTEM_PROMPT}\n参数定义：{definitions}"}
        ]
        messages.extend(message for turn in history for message in turn)
        context_bytes = len(json.dumps(messages, ensure_ascii=True).encode())

        async def append(message: dict) -> None:
            """在请求大小预算内追加并归档一条协议消息"""
            nonlocal context_bytes
            # 按新增消息累计请求大小，保留已经送给模型的预览和工具结果
            context_bytes += len(json.dumps(message, ensure_ascii=True).encode()) + 2
            if context_bytes > MAX_MODEL_CONTEXT_BYTES:
                raise AgentError("模型上下文已达大小上限，请删除末轮或减少预览读取")
            messages.append(message)
            await report("record", entry=message)

        await append(
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}, *image],
            }
        )

        for batch in range(MAX_TOOL_BATCHES + 1):
            await report("thinking", batch=batch + 1)
            # 达到工具调用预算后保留一次只生成回答的机会
            final = batch == MAX_TOOL_BATCHES
            try:
                completion = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=self.tools,
                    tool_choice="none" if final else "auto",
                    max_tokens=4096,
                    extra_body={"thinking": {"type": "enabled"}},
                )
            except APIStatusError as error:
                # 按状态提供可操作的提示，上游响应正文留在接口边界内
                match error.status_code:
                    case 300 | 301 | 302 | 303 | 307 | 308:
                        message = "模型接口返回重定向，请填写最终接口地址"
                    case 401 | 403:
                        message = "模型服务拒绝访问，请检查 API Key、账户余额和模型权限"
                    case 429:
                        message = "模型服务已限流，请稍后重试或检查可用额度"
                    case _:
                        message = f"模型服务请求失败（HTTP {error.status_code}）"
                raise AgentError(message) from error
            except APITimeoutError as error:
                raise AgentError("模型请求超时，请稍后重试") from error
            except (APIResponseValidationError, json.JSONDecodeError) as error:
                raise AgentError("模型接口未返回有效的回答数据") from error
            except OpenAIError as error:
                raise AgentError("无法完成模型请求，请检查网络或稍后重试") from error

            if not isinstance(completion, ChatCompletion) or not completion.choices:
                raise AgentError("模型响应缺少有效的助手消息")
            choice = completion.choices[0]
            if choice.finish_reason in {"length", "content_filter"}:
                raise AgentError("模型回答被截断或过滤，请调整问题后重试")
            if choice.finish_reason not in {"stop", "tool_calls"}:
                raise AgentError("模型回答未完整生成，请重试")
            # 构造供 DeepSeek 续聊的助手消息，从 SDK 扩展字段取出推理内容
            message = {"role": "assistant", "content": choice.message.content}
            reasoning = (choice.message.model_extra or {}).get("reasoning_content")
            if isinstance(reasoning, str):
                message["reasoning_content"] = reasoning
            calls = choice.message.tool_calls or []
            if not calls:
                answer = (choice.message.content or "").strip()
                if not answer:
                    raise AgentError("模型未返回有效回答")
                await append(message)
                return answer

            # 执行前检查整批调用，确保每个结果都能按 ID 配对
            if final or len(calls) > MAX_TOOL_CALLS_PER_BATCH:
                raise AgentError("模型返回的工具调用超出本轮限制")
            ids = {call.id for call in calls}
            if (
                len(ids) != len(calls)
                or "" in ids
                or any(call.type != "function" for call in calls)
            ):
                raise AgentError("模型返回无效的工具调用")

            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in calls
            ]
            await append(message)
            wrote = False
            for call in calls:
                name = call.function.name
                await report("tool_started", tool=name)
                # 同批第二次写入尚未基于首次提交结果，即使首次失败也需要下一批重试
                if name == "set_parameters" and wrote:
                    result = {
                        "error": "同一批工具调用只有首个调参调用可以执行，请在下一批继续"
                    }
                else:
                    wrote |= name == "set_parameters"
                    try:
                        arguments = json.loads(call.function.arguments)
                        if not isinstance(arguments, dict):
                            raise ValueError
                    except ValueError:
                        result = {"error": "工具参数应为有效的 JSON 对象"}
                    else:
                        result = await execute(name, arguments)
                await append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": (
                            json.dumps(result, ensure_ascii=False)
                            if isinstance(result, dict)
                            else result
                        ),
                    }
                )
                # 从完整结果摘出界面所需的改动和错误，预览和指标随协议消息归档
                summary = (
                    {
                        key: result[key]
                        for key in ("error", "revision", "changes")
                        if key in result
                    }
                    if isinstance(result, dict)
                    else {}
                )
                await report("tool_finished", tool=name, **summary)
        raise AgentError("本轮未能完成总结")
