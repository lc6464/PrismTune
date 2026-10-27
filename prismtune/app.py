from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from .socket import SocketServer

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def create_app() -> FastAPI:
    """创建 PrismTune Web 应用"""
    app = FastAPI(title="PrismTune")

    # 每个应用实例独立持有连接集合与活动项目
    socket_server = SocketServer()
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

    # 业务路由优先匹配，根静态挂载作为最后的路径匹配入口
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

    return app


app = create_app()
