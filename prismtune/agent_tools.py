"""视觉 Agent 可调用的项目工具"""

import json
from base64 import b64encode
from collections.abc import Awaitable, Callable

from .agent import AgentError
from .editor import RevisionConflictError
from .models.project import ProjectSnapshot
from .project import PreviewResult

type ReadFrame = Callable[[str], Awaitable[tuple[ProjectSnapshot, PreviewResult]]]
type SetParameters = Callable[[dict], dict]


class AgentTools:
    """为活动对话提供读图、读指标和参数提交工具

    调用方提供受项目身份和编辑权约束的读取与提交入口。
    """

    def __init__(self, read_frame: ReadFrame, set_parameters: SetParameters) -> None:
        self._read_frame = read_frame
        self._set_parameters = set_parameters

    async def execute(self, name: str, fields: dict) -> dict | list[dict]:
        """分派模型工具调用并封装可供模型处理的结果"""
        try:
            if name == "get_preview":
                if fields.keys() != {"source"} or fields["source"] not in (
                    "original",
                    "current",
                ):
                    return {"error": "请指定 current 或 original 预览"}
                return await self.read_image(fields["source"])
            if name == "get_metrics":
                if fields:
                    return {"error": "get_metrics 无需参数"}
                # 复用当前渲染的统计结果，预览的 Base64 编码留给读图工具
                state, preview = await self._read_frame("current")
                return self._summarize("current", state, preview)
            if name == "set_parameters":
                return self._set_parameters(fields)
            return {"error": f"工具 {name} 不存在"}
        except (
            AgentError,
            LookupError,
            PermissionError,
            RevisionConflictError,
        ) as error:
            return {"error": str(error)}
        except ValueError:
            return {"error": "参数无效，请检查名称、类型和取值范围"}

    async def read_image(self, source: str) -> list[dict]:
        """获取模型可读取的 WebP 与同帧指标消息"""
        state, preview = await self._read_frame(source)
        data = self._summarize(source, state, preview)
        encoded = b64encode(preview.data).decode("ascii")
        return [
            {"type": "text", "text": json.dumps(data, ensure_ascii=False)},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/webp;base64,{encoded}"},
            },
        ]

    @staticmethod
    def _summarize(source: str, state: ProjectSnapshot, preview: PreviewResult) -> dict:
        """提取模型决策用的标量指标和参数状态"""
        # 统计取自实际读取的帧，参数和版本取自同一次状态读取
        # 直方图桶继续由界面展示，模型收到集中趋势、端点占比等摘要
        metrics = preview.snapshot.metrics.model_dump(
            mode="json",
            exclude={
                "brightness": {"luma_histogram"},
                "color": {"rgb_histogram"},
            },
        )
        parameters = state.parameters
        return {
            "source": source,
            "revision": parameters.revision,
            "metrics": metrics,
            **parameters.model_dump(
                mode="json", include={"current_parameters", "suggested_parameters"}
            ),
        }
