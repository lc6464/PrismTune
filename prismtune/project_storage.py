"""在本地文件系统上创建、更新和读取项目

根目录由应用控制，同一项目的写入由调用方在单进程内串行安排。
文件操作期间目录须保持稳定，发布依赖同一文件系统的原子重命名。
文件写入后同步数据，POSIX 上还同步项目相关目录。根目录及其祖先的持久化由应用负责。
断电后能否保留最后一次更新仍取决于平台和存储设备。
"""

import os
import stat
from datetime import UTC, datetime
from functools import cached_property
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock
from typing import BinaryIO
from uuid import UUID

from .image.io import MAX_INPUT_BYTES
from .models.persistence import ProjectFile, ProjectLibrary, ProjectSummary

# 限制单个项目的 JSON 读写大小，原图沿用导入上限
_MAX_PROJECT_JSON_BYTES = 1024 * 1024
# 项目库按磁盘目录计数，损坏项目仍占用容量
MAX_PROJECTS = 50


class ProjectDurabilityError(OSError):
    """项目已经发布，但无法确认目录更新已持久化"""


class ProjectNameChangedError(ValueError):
    """待删除项目的实际名称与用户确认的名称不一致"""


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
    project.parameters.validate_history_consistency()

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


def _replace_json(directory: Path, data: bytes) -> None:
    """同步临时文件并原子替换项目 JSON"""
    # 替换前关闭文件，写入和发布失败时只清理本次临时文件
    path = None
    try:
        with NamedTemporaryFile(
            dir=directory, prefix=".project-", delete=False
        ) as temporary:
            path = Path(temporary.name)
            _write_synced(temporary, data)
        os.replace(path, directory / "project.json")
    except BaseException as error:
        if path is None:
            raise
        try:
            path.unlink(missing_ok=True)
        except OSError as cleanup_error:
            error.add_note(f"清理临时文件 {path} 失败：{cleanup_error}")
        raise


class ProjectStorage:
    """单个应用实例共用的本地项目库

    同步方法在工作线程调用。项目创建、改名、保存与删除在发布时互斥。
    创建时在锁外写入原图，发布前再次检查名称与容量。
    应用独占管理根目录，外部增删项目后需重启服务以重新建立索引。
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = Lock()

    def _directory(self, project_id: UUID) -> Path:
        """按磁盘标识定位项目目录"""
        if not isinstance(project_id, UUID):
            raise TypeError("磁盘项目标识必须是 UUID")
        return self.root / str(project_id)

    @cached_property
    def _index(self) -> dict[UUID, ProjectSummary | None]:
        """首次访问时载入磁盘项目摘要，无法读取的项目保留标识并占用名额"""
        # 访问索引时持有同一把锁，只有完整扫描成功后才缓存结果
        index = {}
        # 临时目录和其他文件不参与项目计数，列表只读 JSON 和文件属性
        directories = self.root.iterdir() if self.root.exists() else ()
        for directory in directories:
            try:
                project_id = UUID(directory.name)
            except ValueError:
                continue
            if str(project_id) != directory.name:
                continue
            try:
                project, source = _read_project(directory)
                _check_file(source, MAX_INPUT_BYTES)
                index[project_id] = project.summary
            except (OSError, ValueError):
                index[project_id] = None
        return index

    def list_projects(self) -> ProjectLibrary:
        """按修改时间列出内存中的项目摘要和不可用项目标识"""
        with self._lock:
            projects = [item for item in self._index.values() if item is not None]
            unavailable = tuple(
                key for key, item in self._index.items() if item is None
            )
        projects.sort(key=lambda item: item.updated_at, reverse=True)
        return ProjectLibrary(
            projects=tuple(projects), unavailable=unavailable, limit=MAX_PROJECTS
        )

    def _check_availability(self, project: ProjectFile, *, creating: bool) -> None:
        """在发布前按索引核对可用名额和名称唯一性"""
        if creating and len(self._index) >= MAX_PROJECTS:
            raise ValueError("项目数量已达上限，请删除已有项目或从列表打开")
        name = project.name.casefold()
        for item in self._index.values():
            if item is None or item.project_id == project.project_id:
                continue
            if item.name.casefold() == name:
                raise FileExistsError("项目名称已存在")

    def create_project(
        self, project_file: ProjectFile, source_bytes: bytes
    ) -> ProjectSummary:
        """将原图和初始 JSON 一起发布到新项目目录，返回可绑定的项目摘要

        调用方提供已通过导入校验的原始字节和识别格式，存储时核对摘要。
        创建与更新均限制 JSON 为 1 MiB，历史容量由 ParameterHistory 统一校验。
        """
        if not isinstance(source_bytes, bytes):
            raise TypeError("原图必须是 bytes 对象")
        if not 0 < len(source_bytes) <= MAX_INPUT_BYTES:
            raise ValueError("原图为空或超过大小限制")
        project, data = _serialize(project_file)
        directory = self._directory(project.project_id)
        # 提前拒绝冲突，避免无效的原图校验和写入，发布前在锁内复查
        if directory.exists(follow_symlinks=False):
            raise FileExistsError("项目标识已存在")
        with self._lock:
            self._check_availability(project, creating=True)
        if sha256(source_bytes).hexdigest() != project.source_image.sha256:
            raise ValueError("原图摘要与项目文件不一致")

        summary = project.summary
        self.root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.root, prefix=".creating-") as name:
            staging = Path(name)
            with (staging / project.source_filename).open("xb") as file:
                _write_synced(file, source_bytes)
            with (staging / "project.json").open("xb") as file:
                _write_synced(file, data)
            _sync_directory(staging)

            with self._lock:
                if directory.exists(follow_symlinks=False):
                    raise FileExistsError("项目标识已存在")
                self._check_availability(project, creating=True)
                staging.rename(directory)
                # 重命名成功后新项目已经可见，目录同步失败也要保留索引
                self._index[project.project_id] = summary
                _confirm_publication(self.root)
        return summary

    def _publish_update(
        self, directory: Path, project: ProjectFile, data: bytes
    ) -> ProjectSummary:
        """原子替换项目文件并在确认目录持久化前同步摘要"""
        summary = project.summary
        _replace_json(directory, data)
        self._index[project.project_id] = summary
        _confirm_publication(directory)
        return summary

    def save_project(self, project_file: ProjectFile) -> None:
        """原子更新编辑状态，保留磁盘上的项目名称、创建时间与原图绑定"""
        project, data = _serialize(project_file)
        directory = self._directory(project.project_id)
        with self._lock:
            # 索引只保存摘要，写入前读取目标 JSON 以发现文件损坏和身份变化
            previous, source = _read_project(directory)
            if previous.summary != self._index.get(project.project_id):
                raise ValueError("磁盘项目已变化，请重启服务后重新打开")
            if previous.created_at != project.created_at:
                raise ValueError("保存项目时不能更改创建时间")
            if (
                previous.source_format != project.source_format
                or previous.source_image != project.source_image
            ):
                raise ValueError("保存项目时不能更改原图或格式")
            # 日常保存仅检查文件属性，打开项目时再核对原图摘要
            _check_file(source, MAX_INPUT_BYTES)
            # 防抖期间可能发生重命名，迟到的编辑快照仍须写入最新名称
            if previous.name != project.name:
                changes = {
                    "name": previous.name,
                    "updated_at": max(previous.updated_at, project.updated_at),
                }
                project, data = _serialize(project.model_copy(update=changes))
            self._publish_update(directory, project, data)

    def rename_project(self, project_id: UUID, name: str) -> ProjectSummary:
        """更新项目名称与修改时间，保留最近一次保存的编辑状态"""
        directory = self._directory(project_id)
        with self._lock:
            previous, _ = _read_project(directory)
            updated = previous.model_copy(
                update={"name": name, "updated_at": datetime.now(UTC)}
            )
            project, data = _serialize(updated)
            self._check_availability(project, creating=False)
            return self._publish_update(directory, project, data)

    def delete_project(self, project_id: UUID, *, expected_name: str) -> None:
        """按确认时的名称删除项目，名称变化或存在额外文件时保留整个目录"""
        if not isinstance(expected_name, str):
            raise TypeError("确认删除的项目名称必须是文本")
        directory = self._directory(project_id)
        with self._lock:
            # 核对名称与移出目录共用写锁，避免两者之间发生重命名
            project, source = _read_project(directory)
            if project.name != expected_name:
                raise ProjectNameChangedError(
                    "项目已改名，请核对最新名称后重新确认删除"
                )
            _check_file(source, MAX_INPUT_BYTES)
            if set(directory.iterdir()) != {source, directory / "project.json"}:
                raise ValueError("项目目录包含其他文件，请先检查目录内容")

            # 先整体移出项目列表，清理期间不会暴露缺少原图的项目
            index = self._index
            with TemporaryDirectory(dir=self.root, prefix=".deleting-") as name:
                directory.rename(Path(name) / directory.name)
                index.pop(project_id, None)
            _confirm_publication(self.root)

    def load_project(self, project_id: UUID) -> tuple[ProjectFile, bytes]:
        """读取指定磁盘项目并核对原图摘要，解码与编辑状态恢复由调用方负责"""
        project, source = _read_project(self._directory(project_id))
        data = _read_limited(source, MAX_INPUT_BYTES)
        if sha256(data).hexdigest() != project.source_image.sha256:
            raise ValueError("原图摘要与项目文件不一致")
        return project, data
