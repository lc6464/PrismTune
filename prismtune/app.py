import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.requests import ClientDisconnect
from starlette.staticfiles import NotModifiedResponse
from starlette.types import Scope

from .connection import can_write_project
from .project_storage import ProjectStorage
from .socket import SocketServer

_EXPORT_CHUNK_BYTES = 64 * 1024

# 上传开始后限制整个请求体的接收时间，避免停滞的连接长期占用导入与导出名额
_UPLOAD_RECEIVE_TIMEOUT = 120

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class FrontendFiles(StaticFiles):
    """提供工作区页面及每次使用前需确认版本的静态资源"""

    async def get_response(self, path: str, scope: Scope) -> Response:
        """保留静态文件的条件请求和 304 响应"""
        response = await super().get_response(path, scope)
        # 页面、样式和 ES 模块沿用固定地址，更新后需避免混用不同版本
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(*, project_root: Path = Path("data/projects")) -> FastAPI:
    """创建共享同一活动项目和项目库的 HTTP 与 WebSocket 应用"""
    storage = ProjectStorage(project_root)
    socket_server = SocketServer(storage=storage)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        """启动时建立项目库索引，退出时停止 Agent 并刷新已提交的修改"""
        try:
            await asyncio.to_thread(socket_server.storage.list_projects)
        except OSError:
            # 目录暂时不可读时允许应用启动，下次访问项目库时重试
            logging.getLogger(__name__).exception("初始化项目库失败")
        try:
            yield
        finally:
            await socket_server.close()

    app = FastAPI(title="PrismTune", lifespan=lifespan)
    frontend = FrontendFiles(directory=FRONTEND_DIR, html=True)
    app.state.socket_server = socket_server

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

    @app.post("/api/imports/{import_id}", tags=["project"], status_code=202)
    async def upload_image(import_id: UUID, request: Request) -> Response:
        """按一次性申请接收原始文件，完整接收后交给后台查重并等待命名"""
        if not can_write_project(request):
            raise HTTPException(403, "当前仅支持本机导入图像")

        # 首次匹配即消费申请，后续请求无法复用同一标识
        pending = socket_server.imports.begin_upload(import_id)
        if pending is None:
            raise HTTPException(409, "上传申请已失效，请重新导入")
        try:
            if request.headers.get("content-type") != "application/octet-stream":
                raise HTTPException(415, "请以 application/octet-stream 上传原始文件")
            length = request.headers.get("content-length")
            if length is not None and length != str(pending.size):
                raise HTTPException(422, "上传文件大小与申请不符")

            # 申请大小已受文件上限约束，分块上传仍按实际字节数检查
            with BytesIO() as buffer:
                async with asyncio.timeout(_UPLOAD_RECEIVE_TIMEOUT):
                    async for chunk in request.stream():
                        if buffer.tell() + len(chunk) > pending.size:
                            raise HTTPException(413, "上传数据超过申请大小")
                        buffer.write(chunk)
                if buffer.tell() != pending.size:
                    raise HTTPException(422, "上传文件不完整")
                data = buffer.getvalue()

            if not socket_server.imports.is_active(pending):
                raise HTTPException(409, "上传申请已失效")
            pending.task = asyncio.create_task(
                socket_server.process_import(pending, data)
            )
            return Response(status_code=202)
        except TimeoutError as error:
            raise HTTPException(408, "上传超时，请重新导入") from error
        except ClientDisconnect as error:
            raise HTTPException(400, "上传连接已断开") from error
        finally:
            # HTTP 中断或校验失败时立即释放，受理后由后台任务负责释放
            if pending.task is None:
                socket_server.imports.release(pending)

    @app.get("/api/projects/{project_id}/preview/{preview_key}", tags=["project"])
    async def get_preview(
        project_id: UUID, preview_key: str, request: Request
    ) -> Response:
        """读取活动项目的原图或当前结果，按 WebP 内容摘要验证浏览器缓存"""
        project = socket_server.active_project
        preview = project.get_preview(project_id, preview_key) if project else None
        if preview is None:
            # 撤销或重做后同一地址可能再次可用
            raise HTTPException(
                404, "当前预览不存在", headers={"Cache-Control": "no-store"}
            )

        response = Response(
            preview.data,
            media_type="image/webp",
            headers={"Cache-Control": "private, max-age=3600", "ETag": preview.etag},
        )
        # 复用 Starlette 对弱标签、候选列表和通配符的条件请求判断
        if frontend.is_not_modified(response.headers, request.headers):
            return NotModifiedResponse(response.headers)
        return response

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
    app.mount("/", frontend, name="frontend")

    return app


app = create_app()
