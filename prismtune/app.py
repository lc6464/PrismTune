import asyncio
from io import BytesIO
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.types import Scope

from .connection import can_write_project
from .image.io import MAX_INPUT_BYTES, ImageDecodeError
from .models.parameters import ImageParameters
from .project import ImageProject
from .socket import SocketServer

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
    import_lock = asyncio.Lock()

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

    parameter_definitions = ImageParameters.definitions()

    @app.get("/api/parameters", tags=["project"])
    async def get_parameters() -> dict[str, dict[str, float]]:
        """获取全局图像调节参数的控件定义"""
        return parameter_definitions

    @app.post("/api/images", tags=["project"], status_code=204)
    async def import_image(request: Request) -> Response:
        """从请求体导入单张图像并向已连接的客户端推送新项目快照"""
        if not can_write_project(request):
            raise HTTPException(403, "当前仅支持本机导入图像")
        if request.headers.get("content-type") != "application/octet-stream":
            raise HTTPException(415, "请以 application/octet-stream 上传原始文件")

        # 从接收文件到发布首帧只允许一次导入，避免多个全分辨率解码任务同时占用内存
        if import_lock.locked():
            raise HTTPException(409, "正在导入其他图像")
        async with import_lock:
            # 按实际接收的字节数限制文件大小，兼容未提供 Content-Length 的请求
            with BytesIO() as buffer:
                async for chunk in request.stream():
                    if buffer.tell() + len(chunk) > MAX_INPUT_BYTES:
                        raise HTTPException(413, "图像文件超过大小限制")
                    buffer.write(chunk)
                data = buffer.getvalue()

            # 在工作线程中完成解码和首帧渲染，成功后才在事件循环中替换当前项目
            try:
                project = await asyncio.to_thread(ImageProject, data)
            except ImageDecodeError as error:
                raise HTTPException(422, str(error)) from error

            await socket_server.activate_project(project)
            return Response(status_code=204)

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

    # 业务路由优先匹配，根静态挂载作为最后的路径匹配入口
    app.mount("/", FrontendFiles(directory=FRONTEND_DIR, html=True), name="frontend")

    return app


app = create_app()
