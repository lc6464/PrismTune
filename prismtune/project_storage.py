"""在本地文件系统上创建、更新和读取项目

根目录由应用控制。同一项目的写入由调用方串行安排，不支持多进程同时写入
或外部进程在操作中替换目录。文件发布依赖同一文件系统的原子重命名。
文件写入后同步数据，POSIX 上还同步项目相关目录。根目录及其祖先的持久化
由应用负责，不保证所有平台和存储设备断电后都能保留最后一次更新。
"""

import os
import stat
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock
from typing import BinaryIO
from uuid import UUID

from .image.io import MAX_INPUT_BYTES
from .models.persistence import ProjectFile

_SOURCE_PATHS = {
    "JPEG": "source/original.jpg",
    "PNG": "source/original.png",
    "WEBP": "source/original.webp",
    "HEIF": "source/original.heif",
}
_MAX_PROJECT_JSON_BYTES = 1024 * 1024
_MAX_HISTORY_LIMIT = 1000
# 只串行化进程内首次发布的检查和重命名，不在锁内执行文件写入。
_CREATE_LOCK = Lock()


class ProjectDurabilityError(OSError):
    """项目已经发布，但无法确认目录更新已持久化"""


def source_path_for_format(source_format: str) -> str:
    """按导入时识别的格式生成新项目的原图相对路径"""
    if not isinstance(source_format, str):
        raise TypeError("原图格式必须是字符串")
    try:
        return _SOURCE_PATHS[source_format]
    except KeyError as error:
        raise ValueError("不支持的原图格式") from error


def _project_directory(root: Path, project_id: UUID) -> Path:
    if not isinstance(root, Path):
        raise TypeError("项目根目录必须是 Path 对象")
    if not isinstance(project_id, UUID):
        raise TypeError("磁盘项目标识必须是 UUID")
    return root / str(project_id)


def _check_history_limit(project: ProjectFile) -> None:
    # 即使文件很小，恢复后声明的容量也会影响后续历史和预览资源的使用。
    if project.parameters.history.limit > _MAX_HISTORY_LIMIT:
        raise ValueError(f"项目历史容量不能超过 {_MAX_HISTORY_LIMIT} 条")


def _serialize(project: ProjectFile) -> tuple[ProjectFile, bytes]:
    """在创建临时文件前拒绝损坏的模型副本和无法再次读取的过大文件"""
    if not isinstance(project, ProjectFile):
        raise TypeError("项目文件必须是 ProjectFile 实例")
    checked = ProjectFile.model_validate(project)
    _check_history_limit(checked)
    # 文件字段合法仍可能无法恢复，发布前按编辑器的历史约束检查。
    checked.to_parameter_snapshot().validate_history_consistency()
    data = checked.model_dump_json().encode("utf-8")
    if len(data) > _MAX_PROJECT_JSON_BYTES:
        raise ValueError("项目 JSON 文件超过大小限制")
    return checked, data


def _check_directory(path: Path) -> None:
    if not stat.S_ISDIR(path.lstat().st_mode) or path.is_junction():
        raise ValueError("项目资源目录必须是真实目录")


def _check_file(path: Path, limit: int) -> None:
    # 拒绝链接和特殊文件，避免读取项目以外的内容或等待管道输入。
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("项目资源必须是独立的普通文件")
    if not 0 < info.st_size <= limit:
        raise ValueError("项目资源文件为空或超过大小限制")


def _read_limited(path: Path, limit: int) -> bytes:
    _check_file(path, limit)
    with path.open("rb") as file:
        data = file.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError("项目资源文件为空或超过大小限制")
    return data


def _read_project(directory: Path) -> tuple[ProjectFile, Path]:
    """核对磁盘身份并定位已有项目的原图，保留历史项目的文件名"""
    _check_directory(directory)
    raw = _read_limited(directory / "project.json", _MAX_PROJECT_JSON_BYTES)
    project = ProjectFile.model_validate_json(raw)
    _check_history_limit(project)
    if str(project.project_id) != directory.name:
        raise ValueError("项目文件标识与所在目录不一致")

    # 文件模型已排除空段、上级目录和反斜杠。原图只能位于独立的资源目录内。
    parts = project.source_path.split("/")
    if (
        len(parts) < 2
        or parts[0] != "source"
        or ":" in project.source_path
        or (os.name == "nt" and any(part.endswith((" ", ".")) for part in parts))
    ):
        raise ValueError("原图必须位于项目的 source 目录内")
    path = directory
    for part in parts[:-1]:
        path /= part
        _check_directory(path)
    return project, path / parts[-1]


def _write_synced(file: BinaryIO, data: bytes) -> None:
    file.write(data)
    file.flush()
    os.fsync(file.fileno())


def _sync_directory(directory: Path) -> None:
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _confirm_publication(directory: Path) -> None:
    # 重命名已经完成，此时不能承诺旧版本仍然存在，也不能删除新版本。
    try:
        _sync_directory(directory)
    except OSError as error:
        raise ProjectDurabilityError("项目已发布，但目录同步失败") from error


def create_project(root: Path, project_file: ProjectFile, source_bytes: bytes) -> None:
    """将完整原图与初始 JSON 一起发布到新项目目录，拒绝覆盖已有项目

    调用方提供已通过导入校验的原始字节和识别格式，存储时只核对摘要。
    创建与更新均限制 JSON 为 1 MiB，历史容量最多 1000 条。
    """
    if not isinstance(source_bytes, bytes):
        raise TypeError("原图必须是 bytes 对象")
    if not 0 < len(source_bytes) <= MAX_INPUT_BYTES:
        raise ValueError("原图为空或超过大小限制")
    project, data = _serialize(project_file)
    directory = _project_directory(root, project.project_id)
    if project.source_path != source_path_for_format(project.source_format):
        raise ValueError("新项目的原图路径与格式不匹配")
    # 已存在的目标无需扫描原图或写入临时目录，发布前仍须在锁内复查。
    if directory.exists(follow_symlinks=False):
        raise FileExistsError(f"项目已存在：{project.project_id}")
    if sha256(source_bytes).hexdigest() != project.source_image.sha256:
        raise ValueError("原图摘要与项目文件不一致")

    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".creating-") as name:
        staging = Path(name)
        source = staging / project.source_path
        source.parent.mkdir()
        with source.open("xb") as file:
            _write_synced(file, source_bytes)
        with (staging / "project.json").open("xb") as file:
            _write_synced(file, data)
        _sync_directory(source.parent)
        _sync_directory(staging)

        # 连空目录和失效链接也不得被重命名覆盖。
        with _CREATE_LOCK:
            if directory.exists(follow_symlinks=False):
                raise FileExistsError(f"项目已存在：{project.project_id}")
            staging.rename(directory)
    _confirm_publication(root)


def save_project(root: Path, project_file: ProjectFile) -> None:
    """原子更新已有项目的 JSON，保留原图及绑定关系，不重复读取原图内容"""
    project, data = _serialize(project_file)
    directory = _project_directory(root, project.project_id)
    previous, source = _read_project(directory)
    if (
        previous.source_path != project.source_path
        or previous.source_format != project.source_format
        or previous.source_image != project.source_image
    ):
        raise ValueError("保存项目时不能更改原图及其路径或格式")
    _check_file(source, MAX_INPUT_BYTES)

    # 替换时文件必须已经关闭，写入和发布失败都只清理本次临时文件。
    temporary = NamedTemporaryFile(dir=directory, prefix=".project-", delete=False)
    path = Path(temporary.name)
    try:
        with temporary:
            _write_synced(temporary, data)
        os.replace(path, directory / "project.json")
    except BaseException as error:
        try:
            path.unlink(missing_ok=True)
        except OSError as cleanup_error:
            error.add_note(f"清理临时文件 {path} 失败：{cleanup_error}")
        raise
    _confirm_publication(directory)


def load_project(root: Path, project_id: UUID) -> tuple[ProjectFile, bytes]:
    """读取指定磁盘项目并核对原图摘要，解码与编辑状态恢复由调用方负责"""
    directory = _project_directory(root, project_id)
    project, source = _read_project(directory)
    data = _read_limited(source, MAX_INPUT_BYTES)
    if sha256(data).hexdigest() != project.source_image.sha256:
        raise ValueError("原图摘要与项目文件不一致")
    return project, data
