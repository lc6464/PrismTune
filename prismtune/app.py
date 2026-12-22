import asyncio
import logging
from collections.abc import AsyncIterator
from io import BytesIO
from pathlib import Path
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.types import Scope

from .connection import can_write_project
from .editor import RevisionConflictError
from .image import io as image_io
from .image.io import (
    MAX_INPUT_BYTES,
    EncoderInitializationError,
    EncoderUnavailableError,
    ImageDecodeError,
    ImageEncoder,
)
from .models.parameters import ImageParameters
from .project import ExportResult, ImageProject
from .socket import SocketServer

_logger = logging.getLogger(__name__)
_EXPORT_CHUNK_BYTES = 64 * 1024

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class _ExportRequest(BaseModel):
    """原始分辨率导出请求体"""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    revision: int = Field(ge=0)
    format: str
    quality: int | None = None
    lossless: bool | None = None
    bit_depth: int | None = None

    def create_encoder(self) -> ImageEncoder:
        """校验导出选项并创建本次请求使用的编码器"""
        return ImageEncoder(
            self.format,
            quality=self.quality,
            lossless=self.lossless,
            bit_depth=self.bit_depth,
        )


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

    @app.exception_handler(RequestValidationError)
    async def validation_error(
        request: Request, error: RequestValidationError
    ) -> Response:
        """保留默认校验响应，原始输入无法序列化时仅返回错误描述和字段位置"""
        try:
            return await request_validation_exception_handler(request, error)
        except ValueError:
            # 例如 1e400 在解析后成为无穷大，直接回显会导致 422 响应本身编码失败
            detail = [
                {"type": item["type"], "loc": item["loc"], "msg": item["msg"]}
                for item in error.errors()
            ]
            return JSONResponse({"detail": detail}, status_code=422)

    # 每个应用实例独立持有连接集合与活动项目
    socket_server = SocketServer()
    app.state.socket_server = socket_server
    # 单进程内导入与全分辨率导出共享高内存名额，防止同时分配多幅大图
    heavy_task_active = False

    def _release_heavy_slot(task: asyncio.Task[object]) -> None:
        """回收已失去请求等待者的任务，避免异常无人接收"""
        nonlocal heavy_task_active
        heavy_task_active = False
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

    @app.get("/api/export/capabilities", tags=["project"])
    async def export_capabilities():
        """按可用格式返回下载信息和编码选项"""
        return {
            "formats": {
                name: {
                    "display_name": info.display_name,
                    "media_type": info.media_type,
                    "extension": info.extension,
                    "bit_depths": info.bit_depths,
                    "default_quality": info.default_quality,
                    "accepts_lossless_option": info.accepts_lossless_option,
                }
                for name, info in image_io.IMAGE_FORMATS.items()
                if name in image_io.OUTPUT_FORMATS
            }
        }

    parameter_definitions = ImageParameters.definitions()

    @app.get("/api/parameters", tags=["project"])
    async def get_parameters() -> dict[str, dict[str, float]]:
        """获取全局图像调节参数的控件定义"""
        return parameter_definitions

    @app.post("/api/images", tags=["project"], status_code=204)
    async def import_image(request: Request) -> Response:
        """从请求体导入单张图像并向已连接的客户端推送新项目快照"""
        nonlocal heavy_task_active
        if not can_write_project(request):
            raise HTTPException(403, "当前仅支持本机导入图像")
        if request.headers.get("content-type") != "application/octet-stream":
            raise HTTPException(415, "请以 application/octet-stream 上传原始文件")

        # 从接收文件到发布首帧与全分辨率导出互斥，避免多个高内存任务并行
        if heavy_task_active:
            raise HTTPException(409, "正在处理其他图像导入或导出任务")
        heavy_task_active = True
        worker_task: asyncio.Task[ImageProject] | None = None
        try:
            # 按实际接收的字节数限制文件大小，兼容未提供 Content-Length 的请求
            with BytesIO() as buffer:
                async for chunk in request.stream():
                    if buffer.tell() + len(chunk) > MAX_INPUT_BYTES:
                        raise HTTPException(413, "图像文件超过大小限制")
                    buffer.write(chunk)
                data = buffer.getvalue()

            # 在工作线程中完成解码和首帧渲染；若请求取消时线程仍在运行，延迟到线程结束后释放名额
            worker_task = asyncio.create_task(asyncio.to_thread(ImageProject, data))
            try:
                project = await asyncio.shield(worker_task)
            except ImageDecodeError as error:
                raise HTTPException(422, str(error)) from error

            await socket_server.activate_project(project)
            return Response(status_code=204)
        finally:
            if worker_task is not None and not worker_task.done():
                worker_task.add_done_callback(_release_heavy_slot)
            else:
                heavy_task_active = False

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

    async def _prepare_export(
        project_id: UUID, body: _ExportRequest, request: Request
    ) -> AsyncIterator[ExportResult]:
        """在导出计算和附件发送期间持有同一高内存名额"""
        nonlocal heavy_task_active
        # 权限策略尚未最终约定，默认沿用与图像导入一致的本机访问限制
        if not can_write_project(request):
            raise HTTPException(403, "当前仅支持本机导出图像")

        project = socket_server.active_project
        if project is None or project.project_id != project_id:
            raise HTTPException(404, "当前项目不存在或已切换")

        # 优先提示过期版本，项目入口在冻结快照时还会核对版本
        current_revision = project.editor.snapshot.revision
        if current_revision != body.revision:
            raise HTTPException(
                409,
                f"项目版本已变化：预期 {body.revision}，当前 {current_revision}",
            )

        if heavy_task_active:
            raise HTTPException(409, "正在处理其他图像导入或导出任务")

        # 在启动工作线程前校验选项，区分请求错误与渲染期间的内部故障
        try:
            encoder = body.create_encoder()
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except EncoderUnavailableError as error:
            raise HTTPException(503, str(error)) from error

        heavy_task_active = True
        worker_task: asyncio.Task[ExportResult | None] | None = None
        try:
            # 取消或断连时保留后台线程占位，直至工作线程释放大图缓冲后再允许新请求
            worker_task = asyncio.create_task(
                project.export_image(project_id, body.revision, encoder)
            )
            try:
                result = await asyncio.shield(worker_task)
            except RevisionConflictError as error:
                raise HTTPException(409, str(error)) from error
            except EncoderInitializationError as error:
                raise HTTPException(422, str(error)) from error
            except ImageDecodeError as error:
                raise HTTPException(500, "原图重新解码失败，无法完成导出") from error
            except Exception as error:
                raise HTTPException(500, "图像导出失败，请稍后重试") from error

            if result is None:
                raise HTTPException(404, "当前项目不存在或已切换")
            yield result
        finally:
            if worker_task is not None and not worker_task.done():
                worker_task.add_done_callback(_release_heavy_slot)
            else:
                heavy_task_active = False

    @app.post("/api/projects/{project_id}/export", tags=["project"])
    async def export_project_image(
        result: ExportResult = Depends(_prepare_export, scope="request"),
    ) -> Response:
        """发送原始分辨率附件，响应结束或发送失败后由请求依赖释放名额"""
        headers = {
            "Content-Disposition": f'attachment; filename="{result.filename}"',
            "Content-Length": str(len(result.data)),
            "Cache-Control": "no-store",
        }
        if len(result.data) <= _EXPORT_CHUNK_BYTES:
            return Response(result.data, media_type=result.media_type, headers=headers)

        # 分次交给 ASGI 服务器，让慢连接在下一次发送时等待写缓冲区排空。
        async def chunks() -> AsyncIterator[bytes]:
            for start in range(0, len(result.data), _EXPORT_CHUNK_BYTES):
                yield result.data[start : start + _EXPORT_CHUNK_BYTES]

        return StreamingResponse(
            chunks(), media_type=result.media_type, headers=headers
        )

    # 业务路由优先匹配，根静态挂载作为最后的路径匹配入口
    app.mount("/", FrontendFiles(directory=FRONTEND_DIR, html=True), name="frontend")

    return app


app = create_app()
