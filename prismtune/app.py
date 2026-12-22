import asyncio
import logging
from collections.abc import AsyncIterator
from io import BytesIO
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.types import Scope

from .connection import can_write_project
from .image.io import MAX_INPUT_BYTES, ImageDecodeError
from .project import ImageProject
from .socket import SocketServer

_logger = logging.getLogger(__name__)
_EXPORT_CHUNK_BYTES = 64 * 1024

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class FrontendFiles(StaticFiles):
    """提供工作区页面及每次使用前需确认版本的静态资源"""

    async def get_response(self, path: str, scope: Scope) -> Response:
        """保留静态文件的条件请求和 304 响应"""
        response = await super().get_response(path, scope)
        # 页面、样式和 ES 模块沿用固定地址，更新后需避免混用不同版本
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app() -> FastAPI:
    """创建 PrismTune Web 应用"""
    app = FastAPI(title="PrismTune")

    # 每个应用实例独立持有连接集合与活动项目
    socket_server = SocketServer()
    app.state.socket_server = socket_server

    def _release_import_slot(task: asyncio.Task[object]) -> None:
        """回收已失去请求等待者的任务，避免异常无人接收"""
        socket_server.importing = False
        if not task.cancelled():
            error = task.exception()
            if error is not None:
                _logger.warning("请求取消后图像处理失败（%s）", type(error).__name__)

    # 路由按 ASGI 协议类型匹配，根 WebSocket 与 HTTP 首页共用路径
    app.add_api_websocket_route("/", socket_server.handle_connection)

    @app.get("/index.html", include_in_schema=False)
    async def redirect_index() -> RedirectResponse:
        """将首页文件地址统一到根路径"""
        return RedirectResponse(url="./", status_code=308)

    @app.get("/api/hello", tags=["system"])
    async def hello():
        """服务可达性检查接口"""
        return {"success": True}

    @app.post("/api/images", tags=["project"], status_code=204)
    async def import_image(request: Request) -> Response:
        """从请求体导入单张图像并向已连接的客户端推送新项目快照"""
        if not can_write_project(request):
            raise HTTPException(403, "当前仅支持本机导入图像")
        if request.headers.get("content-type") != "application/octet-stream":
            raise HTTPException(415, "请以 application/octet-stream 上传原始文件")

        # 从接收文件到发布首帧与全分辨率导出互斥，避免多个高内存任务并行
        if socket_server.importing or socket_server.exports.busy:
            raise HTTPException(409, "正在处理其他图像导入或导出任务")
        socket_server.importing = True
        worker_task: asyncio.Task[ImageProject] | None = None
        try:
            # 按实际接收的字节数限制文件大小，兼容未提供 Content-Length 的请求
            with BytesIO() as buffer:
                async for chunk in request.stream():
                    if buffer.tell() + len(chunk) > MAX_INPUT_BYTES:
                        raise HTTPException(413, "图像文件超过大小限制")
                    buffer.write(chunk)
                data = buffer.getvalue()

            # 在工作线程中完成解码和首帧渲染
            # 请求取消后仍需等待线程结束再释放名额
            worker_task = asyncio.create_task(asyncio.to_thread(ImageProject, data))
            try:
                project = await asyncio.shield(worker_task)
            except ImageDecodeError as error:
                raise HTTPException(422, str(error)) from error

            await socket_server.activate_project(project)
            return Response(status_code=204)
        finally:
            if worker_task is not None and not worker_task.done():
                worker_task.add_done_callback(_release_import_slot)
            else:
                socket_server.importing = False

    @app.get("/api/projects/{project_id}/preview/{preview_key}", tags=["project"])
    async def get_preview(project_id: UUID, preview_key: str) -> Response:
        """读取活动项目的原图或当前编辑结果的 WebP 预览"""
        project = socket_server.active_project
        data = project.get_preview_bytes(project_id, preview_key) if project else None
        if data is None:
            raise HTTPException(404, "当前预览不存在")
        return Response(
            data, media_type="image/webp", headers={"Cache-Control": "no-store"}
        )

    @app.get("/api/projects/{project_id}/exports/{export_id}", tags=["project"])
    async def download_export(
        project_id: UUID, export_id: UUID, request: Request
    ) -> Response:
        """发送已完成的导出附件，下载期间可切换项目"""
        if not can_write_project(request):
            raise HTTPException(403, "当前仅支持本机下载导出图像")
        result = socket_server.exports.get_result(project_id, export_id)
        if result is None:
            raise HTTPException(404, "导出结果不存在或已过期，请重新导出")

        # 多个版本可能共用相同图像数据，客户端按各自确认的版本命名
        filename = f"prismtune-{project_id.hex[:8]}.{result.encoder.extension}"
        headers = {
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Content-Length": str(len(result.data)),
            "Cache-Control": "no-store",
        }
        if len(result.data) <= _EXPORT_CHUNK_BYTES:
            return Response(
                result.data, media_type=result.encoder.media_type, headers=headers
            )

        # 分次交给 ASGI 服务器，让慢连接在下一次发送时等待写缓冲区排空
        async def chunks() -> AsyncIterator[bytes]:
            for start in range(0, len(result.data), _EXPORT_CHUNK_BYTES):
                yield result.data[start : start + _EXPORT_CHUNK_BYTES]

        return StreamingResponse(
            chunks(), media_type=result.encoder.media_type, headers=headers
        )

    # 业务路由优先匹配，根静态挂载作为最后的路径匹配入口
    app.mount("/", FrontendFiles(directory=FRONTEND_DIR, html=True), name="frontend")

    return app


app = create_app()
