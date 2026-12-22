"""在本地文件系统上创建、更新和读取项目

根目录由应用控制，同一项目的写入由调用方在单进程内串行安排。
文件操作期间目录须保持稳定，发布依赖同一文件系统的原子重命名。
文件写入后同步数据，POSIX 上还同步项目相关目录。根目录及其祖先的持久化由应用负责。
断电后能否保留最后一次更新仍取决于平台和存储设备。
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

# 限制单个项目的 JSON 读写大小，原图沿用导入上限
_MAX_PROJECT_JSON_BYTES = 1024 * 1024
# 只串行化进程内首次发布的检查和重命名，文件写入在锁外完成
_CREATE_LOCK = Lock()


class ProjectDurabilityError(OSError):
    """项目已经发布，但无法确认目录更新已持久化"""


def _project_directory(root: Path, project_id: UUID) -> Path:
    """按磁盘项目标识定位项目目录"""
    if not isinstance(root, Path):
        raise TypeError("项目根目录必须是 Path 对象")
    if not isinstance(project_id, UUID):
        raise TypeError("磁盘项目标识必须是 UUID")
    return root / str(project_id)


def _serialize(project: ProjectFile) -> tuple[ProjectFile, bytes]:
    """在创建临时文件前复核项目快照并生成可重新读取的 JSON"""
    if not isinstance(project, ProjectFile):
        raise TypeError("项目文件必须是 ProjectFile 实例")
    checked = ProjectFile.model_validate(project)
    # 文件字段合法仍可能在恢复时失败，发布前按编辑器的规则核对历史标识和游标对应的参数
    checked.parameters.validate_history_consistency()
    data = checked.model_dump_json().encode("utf-8")
    if len(data) > _MAX_PROJECT_JSON_BYTES:
        raise ValueError("项目 JSON 文件超过大小限制")
    return checked, data


def _check_directory(path: Path) -> None:
    """检查项目目录，排除符号链接和 Windows 目录联接"""
    if not stat.S_ISDIR(path.lstat().st_mode) or path.is_junction():
        raise ValueError("项目资源目录必须是真实目录")


def _check_file(path: Path, limit: int) -> None:
    """核对项目文件类型、链接数与大小"""
    # 拒绝链接和特殊文件，避免读取项目以外的内容或等待管道输入
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("项目资源必须是独立的普通文件")
    if not 0 < info.st_size <= limit:
        raise ValueError("项目资源文件为空或超过大小限制")


def _read_limited(path: Path, limit: int) -> bytes:
    """限量读取项目文件，检查文件在获取大小后是否增长至超限"""
    _check_file(path, limit)
    with path.open("rb") as file:
        data = file.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError("项目资源文件为空或超过大小限制")
    return data


def _read_project(directory: Path) -> tuple[ProjectFile, Path]:
    """核对磁盘项目身份并按格式定位原图"""
    _check_directory(directory)
    raw = _read_limited(directory / "project.json", _MAX_PROJECT_JSON_BYTES)
    project = ProjectFile.model_validate_json(raw)
    if str(project.project_id) != directory.name:
        raise ValueError("项目文件标识与所在目录不一致")

    return project, directory / project.source_filename


def _write_synced(file: BinaryIO, data: bytes) -> None:
    """写入文件并在发布前同步数据"""
    file.write(data)
    file.flush()
    os.fsync(file.fileno())


def _sync_directory(directory: Path) -> None:
    """在 POSIX 系统上同步目录项"""
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _confirm_publication(directory: Path) -> None:
    """同步发布结果并单独报告重命名后的持久化故障"""
    # 此时新版本已经可见，调用方需要保留已发布的文件
    try:
        _sync_directory(directory)
    except OSError as error:
        raise ProjectDurabilityError("项目已发布，但目录同步失败") from error


def create_project(root: Path, project_file: ProjectFile, source_bytes: bytes) -> None:
    """将完整原图与初始 JSON 一起发布到新项目目录，拒绝覆盖已有项目

    调用方提供已通过导入校验的原始字节和识别格式，存储时只核对摘要。
    创建与更新均限制 JSON 为 1 MiB，历史容量由 ParameterHistory 统一校验。
    """
    if not isinstance(source_bytes, bytes):
        raise TypeError("原图必须是 bytes 对象")
    if not 0 < len(source_bytes) <= MAX_INPUT_BYTES:
        raise ValueError("原图为空或超过大小限制")
    project, data = _serialize(project_file)
    directory = _project_directory(root, project.project_id)
    # 已存在的目标无需扫描原图或写入临时目录，发布前仍须在锁内复查
    if directory.exists(follow_symlinks=False):
        raise FileExistsError(f"项目已存在：{project.project_id}")
    if sha256(source_bytes).hexdigest() != project.source_image.sha256:
        raise ValueError("原图摘要与项目文件不一致")

    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".creating-") as name:
        staging = Path(name)
        source = staging / project.source_filename
        with source.open("xb") as file:
            _write_synced(file, source_bytes)
        with (staging / "project.json").open("xb") as file:
            _write_synced(file, data)
        _sync_directory(staging)

        # 保留已有的空目录和失效链接
        with _CREATE_LOCK:
            if directory.exists(follow_symlinks=False):
                raise FileExistsError(f"项目已存在：{project.project_id}")
            staging.rename(directory)
    _confirm_publication(root)


def save_project(root: Path, project_file: ProjectFile) -> None:
    """原子更新已有项目的 JSON，保留创建时间与原图绑定"""
    project, data = _serialize(project_file)
    directory = _project_directory(root, project.project_id)
    previous, source = _read_project(directory)
    if previous.created_at != project.created_at:
        raise ValueError("保存项目时不能更改创建时间")
    if (
        previous.source_format != project.source_format
        or previous.source_image != project.source_image
    ):
        raise ValueError("保存项目时不能更改原图或格式")
    # 日常保存仅检查原图文件，打开项目时再读取内容并核对摘要
    _check_file(source, MAX_INPUT_BYTES)

    # 替换前关闭文件，写入和发布失败时只清理本次临时文件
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
