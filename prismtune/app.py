from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from .image_api import router as image_router
from .project_runtime import ProjectRuntime
from .render_service import RenderService
from .socket import SocketServer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DATA_DIR = PROJECT_ROOT / "data"


def create_app(
    *,
    data_dir: Path | None = None,
    render_service: RenderService | None = None,
) -> FastAPI:
    """创建 PrismTune Web 应用

    Args:
        data_dir: 项目数据根目录，默认为仓库下的 data/；测试可传入临时目录。
        render_service: 可注入的渲染服务，测试用它替换加载与渲染函数。
    """
    # 每个应用实例独立持有活动项目运行时，HTTP 与 WebSocket 共用同一份会话
    runtime = ProjectRuntime(
        data_dir=DATA_DIR if data_dir is None else data_dir,
        render_service=render_service,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            # 先等上传与预览安装任务，再关闭渲染服务，避免关闭后的 submit 失败
            await runtime.aclose()

    app = FastAPI(title="PrismTune", lifespan=lifespan)
    app.state.runtime = runtime
    socket_server = SocketServer(runtime)
    app.state.socket_server = socket_server

    # 路由按 ASGI 协议类型匹配，根 WebSocket 与 HTTP 首页共用路径
    app.add_api_websocket_route("/", socket_server.handle)

    @app.get("/index.html", include_in_schema=False)
    async def redirect_index() -> RedirectResponse:
        """将首页文件地址统一到根路径"""
        return RedirectResponse(url="./", status_code=308)

    @app.get("/api/hello", tags=["system"])
    async def hello():
        """服务可达性检查接口"""
        return {"success": True}

    app.include_router(image_router)

    # 业务路由优先匹配，根静态挂载作为最后的路径匹配入口
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

    return app


app = create_app()
