"""图片上传、项目状态与预览获取的 HTTP 接口

处理函数只负责请求校验、调用 ProjectRuntime 与组织响应，不执行图像算法。
上传使用原始请求体（不使用 multipart），边读取边检查大小上限。
"""

import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from PIL import Image
from starlette.requests import ClientDisconnect

from .image import io as image_io
from .project_runtime import (
    ProjectRuntime,
    RuntimeClosedError,
    UploadStorageError,
    UploadSupersededError,
)
from .render_service import InvalidImageError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["images"])

ACCEPTED_CONTENT_TYPES = ("application/octet-stream",)
PREVIEW_PATH = "api/projects/current/preview"
NO_STORE = {"Cache-Control": "no-store"}
# token 唯一对应一份预览字节，命中时可以长期缓存
IMMUTABLE = {"Cache-Control": "private, max-age=31536000, immutable"}


# 底层库异常的原文可能含内部对象地址等细节，对客户端只返回固定提示
UNDECODABLE_IMAGE_MESSAGE = "无法识别或解码该图片，请上传有效的 JPEG、PNG 或 WebP 文件"
IMAGE_TOO_LARGE_MESSAGE = "图像像素数超过限制"


class _UploadTooLarge(Exception):
    pass


def _invalid_image_message(error: Exception) -> str:
    """把解码错误转换为可展示的提示

    依赖 decode_image 当前的包装约定：底层库（Pillow / ImageCms）的异常都以
    ``raise ValueError(...) from error`` 包装，项目自身的格式、模式、位深与尺寸
    校验直接抛出、不带 __cause__。因此带 __cause__ 的错误一律换成固定提示，
    其余保留项目的中文说明。修改 decode_image 的异常包装时须同步检查这里。
    """
    cause = error.__cause__
    if cause is None:
        return str(error)
    bomb = (Image.DecompressionBombError, Image.DecompressionBombWarning)
    if isinstance(cause, bomb):
        return IMAGE_TOO_LARGE_MESSAGE
    return UNDECODABLE_IMAGE_MESSAGE


def _runtime(request: Request) -> ProjectRuntime:
    return request.app.state.runtime


def _failure(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        {"success": False, "code": code, "message": message},
        status_code=status,
        headers=NO_STORE,
    )


def project_state(runtime: ProjectRuntime) -> dict | None:
    """对外的项目状态；尚未接受图片时为 None，不包含服务器文件路径"""
    if not runtime.has_image:
        return None
    session = runtime.session
    source = session.source_images
    revision = session.snapshot.revision
    preview = session.preview_state
    if preview.failed_revision == revision:
        status = "failed"
    elif preview.rendered_revision == revision:
        status = "ready"
    else:
        status = "pending"
    token = runtime.preview_token()
    return {
        "project_id": session.project_id,
        "revision": revision,
        "image": {
            "width": source.original_width,
            "height": source.original_height,
            "format": source.original_format,
        },
        "preview": {
            "status": status,
            "token": token,
            "url": None if token is None else f"{PREVIEW_PATH}?v={token}",
            "error": preview.error if status == "failed" else None,
        },
    }


async def _read_body(request: Request, limit: int) -> bytes:
    """逐块读取请求体，累计超过 limit 时立即停止接收"""
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise _UploadTooLarge
        chunks.append(chunk)
    return b"".join(chunks)


@router.post("/images", status_code=201)
async def upload_image(request: Request) -> JSONResponse:
    """接收原始图片字节，接受为新的活动项目并等待初始预览处理结束"""
    limit = image_io.MAX_INPUT_BYTES
    media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    # Content-Type 只做粗筛，实际格式以解码结果为准
    if not (media_type.startswith("image/") or media_type in ACCEPTED_CONTENT_TYPES):
        return _failure(415, "UNSUPPORTED_MEDIA_TYPE", "请求体必须是图片数据")

    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        return _failure(413, "UPLOAD_TOO_LARGE", f"图片不能超过 {limit} 字节")
    try:
        data = await _read_body(request, limit)
    except _UploadTooLarge:
        return _failure(413, "UPLOAD_TOO_LARGE", f"图片不能超过 {limit} 字节")
    except ClientDisconnect:
        # 客户端在请求体传完前断开属于正常中断：不完整的数据不进入上传流程，
        # 也不作为服务端异常抛给 ASGI 服务器；这份响应客户端通常已收不到
        return _failure(400, "CLIENT_DISCONNECTED", "上传在请求体传输完成前中断")
    if not data:
        return _failure(400, "EMPTY_UPLOAD", "图片数据不能为空")

    runtime = _runtime(request)
    try:
        outcome = await runtime.upload(data)
    except UploadSupersededError as error:
        return _failure(409, "UPLOAD_SUPERSEDED", str(error))
    except UploadStorageError as error:
        # 底层 OSError 只写入服务端日志（含异常链），客户端只收到固定提示
        logger.exception("原图保存失败")
        return _failure(500, "STORAGE_FAILED", str(error))
    except InvalidImageError as error:
        # 缺少异常链时无法区分来源，退回固定提示，不再访问 None 的属性
        cause = error.__cause__
        message = (
            _invalid_image_message(cause)
            if isinstance(cause, Exception)
            else UNDECODABLE_IMAGE_MESSAGE
        )
        return _failure(400, "INVALID_IMAGE", message)
    except RuntimeClosedError:
        return _failure(503, "SHUTTING_DOWN", "服务正在关闭")

    # 等待初始预览期间可能已有更新的上传被接受。比较与构建响应之间没有 await，
    # 因此返回的状态一定属于本次上传，不会混入其他请求的项目数据
    if runtime.session.project_id != outcome.project_id:
        return _failure(
            409, "UPLOAD_SUPERSEDED", "图片已被接受，但随后被更新的上传取代"
        )
    return JSONResponse(
        {"success": True, "project": project_state(runtime)},
        status_code=201,
        headers=NO_STORE,
    )


@router.get("/projects/current")
async def get_current_project(request: Request) -> JSONResponse:
    """返回当前项目状态；尚无图片时 project 为 null"""
    return JSONResponse(
        {"success": True, "project": project_state(_runtime(request))},
        headers=NO_STORE,
    )


@router.get("/projects/current/preview")
async def get_current_preview(request: Request, v: str | None = None) -> Response:
    """仅当 v 等于当前预览 token 时返回 WebP，不重新渲染"""
    result = _runtime(request).current_preview(v)
    if result is None:
        return _failure(404, "PREVIEW_NOT_AVAILABLE", "预览不存在或版本已过期")
    return Response(content=result.webp, media_type="image/webp", headers=IMMUTABLE)
