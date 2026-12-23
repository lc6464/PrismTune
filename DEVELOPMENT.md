# PrismTune 协作开发说明

项目目标与分工见 [项目计划](PROJECT_PLAN.md)，开发环境见 [README](README.md)，已接入的 HTTP 和 WebSocket 接口见 [API 文档](API.md)。项目管理功能合入后移除交接章节，项目收尾时再移除本文。

## 分支交接与旧历史恢复

历史重写前，`origin/feat/project-management` 的末次提交为 `eac37de15fea46c7d72d8505e0fda07d49b0c695`。

如需检查或恢复旧代码，在保有该提交的仓库中执行以下命令，另建本地分支供对照。

```sh
git branch recover/project-management-eac37de eac37de15fea46c7d72d8505e0fda07d49b0c695
```

本次 PR 合并后，双方从更新后的 `main` 新建开发分支。旧分支如有未合入的工作，先保留本地副本，再逐项迁移需要的修改，避免将整段旧历史合回。

## 共同约定

- A 维护参数模型、颜色管线、活动项目、编辑入口、通信基础、访问控制和 Agent。B 接入项目管理、自动保存和对应界面。改动共享入口前先对齐调用方式，小批次联调后再继续。
- 使用单个 Uvicorn worker。事件循环内同步检查项目身份和版本、提交状态。耗时图像处理与文件操作通过 asyncio.to_thread 调度。
- 复用现有 Pydantic 模型和普通类，不引入 `dataclass`。参数范围、步长、格式能力和容量限制由服务端提供。前端直接使用同版本服务端的定义，重点处理断线、请求失败和业务拒绝。
- 前端沿用原生 ESM、语义化 HTML 和相对 URL。复用 SocketConnection、ProjectClient 及现有导入流程，独立面板维护自己的交互，main.js 负责接线。尚未接通的操作保持禁用。
- WebSocket 承载命令和状态，HTTP 传输文件。沿用现有响应、业务失败与协议错误约定。接口随实现更新 API.md。
- 类和函数的文档首行概括用途。区块注释先说明作用，保留关键数值、时序与资源约束。注释和文档首行末尾不加句号，多行文档的详细说明按完整句子换行。图像尺寸写作 `宽x高`，如 `6000x4000`，数组形状沿用 `(H, W, 3)`。
- unittest 只覆盖关键行为和回归风险。前端用真实浏览器走通操作，检查控制台和窄屏布局。提交前检查差异，排除本地照片、项目库、令牌和临时报告。

## 项目管理交接

**当前边界**　已完成完整项目管理链路：上传后命名与首次创建、同源原图识别与恢复/覆盖（含二次确认）/另存新建、切换前刷新、约 750 ms 防抖自动保存、手动保存（`project.save` 与 `Ctrl+S`）、保存状态与失败提示、`project.list`、项目列表打开恢复、重命名、安全删除以及面向有写权限连接的 `project.library_updated` 多端同步。项目包打包导出留待完整编辑链路稳定后推进。导入流程以 [API 文档](API.md) 为准，目录结构以 [ProjectStorage](prismtune/project_storage.py) 为准。项目计划中的旧上传路径和目录示例待更新。

| 共享入口 | B 负责 | A 负责 |
| --- | --- | --- |
| [socket.py](prismtune/socket.py) | 导入后的选择、项目管理命令、切换前刷新 | 编辑提交、写权限、Agent 命令 |
| [app.py](prismtune/app.py) | 上传交接、组装自动保存、关闭刷新 | 应用公共入口与访问控制 |
| [main.js](frontend/scripts/main.js) | 连接项目管理面板和保存状态 | 连接调色、Agent 和写权限状态 |

修改同一方法前先同步。当前按本机地址限制写入，多个本机标签页仍可同时连接。项目管理复用现有权限检查和状态广播。跨越异步等待后，提交结果前再次核对目标项目，避免旧操作影响新项目。

### 已有入口

默认应用在用户确认名称后创建磁盘项目。项目库位于启动目录下的 `data/projects`，应用内复用 `server.storage`。每个项目目录用磁盘 UUID 命名，仅包含 `project.json` 和 `original.{ext}`。原图文件名取 `ProjectFile.source_filename`。项目名用于显示，去掉首尾空白后为 1～128 个可打印字符，按 casefold 判重。

- 参照 `SocketServer.handle_project_list` 与 API.md 的 `project.list`。客户端通过 `connection.request("project.list")` 读取 projects、unavailable、limit 和 active_project_id。两组长度相加得到已用数量。列表 ID 用于磁盘操作，编辑、预览和导出使用 `project.get_state` 中的运行时 ID。
- `library = await asyncio.to_thread(server.storage.list_projects)` 后用 `library.matching_source(digest)` 得到同源项目。摘要取自服务器收到的原图字节。列表只检查 JSON 和文件属性，打开、覆盖时还须读取和验证原图。
- `rename_project(disk_id, name)` 返回新摘要。重命名活动项时在事件循环内更新同一项目的 `disk_project`。迟到的保存保留磁盘上的名称。
- 调用 `delete_project(disk_id, expected_name=name)` 前拦截活动项目。名称取自删除确认框。存储层在同一写锁内核对磁盘名称并移出目录，名称不一致或存在额外文件时保留整个目录。
- `ProjectDurabilityError` 表示文件已经发布但目录同步失败。重新查询磁盘状态再决定如何提示用户，避免重复创建。其他发布前失败保留旧状态。

### 调用示例

以下两条路径择一执行。调用方先取得导入名额并完成切换前刷新，失败时保留原活动项目，在 `finally` 中释放名额。由 `activate_project` 统一切换、调度缺失的建议并广播状态。

```python
# 用户确认名称后创建，成功发布后才绑定磁盘身份
project = await asyncio.to_thread(ImageProject, data)
initial = project.create_file(name)
project.disk_project = await asyncio.to_thread(
    server.storage.create_project, initial, project.source_bytes
)
await server.activate_project(project)
```

```python
# 打开已有项目时复用建议及生成信息，仍按原图重新分析和生成首帧
saved, data = await asyncio.to_thread(server.storage.load_project, disk_id)
project = await asyncio.to_thread(ImageProject.from_file, saved, data)
await server.activate_project(project)
```

`create_app()` 创建唯一的 `ProjectStorage` 并传给 `SocketServer(storage=storage)`。服务端用同一实例构造 `ProjectAutosave`。编辑与建议发布在事件循环中同步调用 `autosave.schedule_project(project)`，切换前和正常关闭分别通过 `autosave.flush_project(project)` 与 `autosave.close_project(project)` 完成补登记和刷新，实际写入由保存对象在工作线程调用 `storage.save_project()`。未绑定的内存项目仍可编辑和预览。

同步回调安排合并广播，实际发送时再读取最新保存状态。每次失败独立通知有写权限的连接，发送前固定本次打开的运行时身份和磁盘身份。仅有写权限的连接可通过完整状态读取 `disk_project_id` 和 `save`，其他连接的这两个字段为 `null`。顶栏按磁盘标识匹配 `project.list` 返回的名称。重新登记只清除补登记需求，未解决错误保留至新的完整快照成功写入。首次创建的根目录同步警告通过导入结果单独说明。

启动时 lifespan 在工作线程建立内存摘要索引。列表、同源匹配、重名与容量检查复用索引。创建、保存、改名与删除统一使用同一个存储实例，磁盘发布后同步索引。保存前只读取目标 JSON，核对文件完整性与项目绑定。外部修改项目库后重启服务。

覆盖时从已核验的原图创建全新 ImageProject，赋予目标的 `saved.summary`，用 `capture_file()` 取得新状态，调用 `save_project` 后再激活。按原图重新计算建议时统一使用 `ImageProject.set_suggestions`。手动调色扩展后仍保存完整快照，建议字段可能少于手动参数。

### 导入与切换

- `import.prepare` 查询容量后，重新核对连接、权限、导入及导出名额。它与 `project.open` 均在占用名额前检查 `_rename_lock` 和 `_deleting_projects`，检查和占用之间不让出事件循环。上传开始、文件接收、等待命名分别限时 15、120、120 秒。
- HTTP 接收原图后，服务端由 `ImportManager.prepare_source()` 计算一次 SHA-256 并查重，浏览器去掉文件名的最后一个扩展名预填名称。发送 `awaiting_name`（携带 `matching_count`、`matches` 与 `active_project_id`）前建立等待。存在同源项目时可选择 `import.restore`（复用当前导入名额恢复已有项目，目标为当前活动项目时保留内存状态不重载）、`import.overwrite`（经二次确认后排空旧写入、保留磁盘 UUID/名称/创建时间/原图并重建中性状态）或 `import.confirm`（另存新建独立项目）。重名保留上传及用户输入，发布时发现重名则解除切换保护、刷新同源列表并重新等待。关闭期间不进入新的交互等待。
- `project.rename` 通过 `_rename_lock` 串行执行。`project.delete` 在让出事件循环前登记 `_deleting_projects`，阻止同一目标的改名和重复删除。导入或打开占用名额期间拒绝改名和删除。
- 创建、覆盖、改名、删除完成后向有写权限的连接推送 `project.library_updated`。项目列表打开期间，收到该事件或运行时项目标识变化时刷新列表。查询过程中收到多次变化时丢弃过期响应并补查一次。刷新时暂停删除确认，目标改名、消失或成为活动项目时取消确认。
- 客户端通过 `ProjectClient.waitForEdits()` 等待本标签页已排队的编辑。先前编辑失败、断线或项目身份变化时不自动确认。HTTP 202 可能晚于命名事件，保留已进入的状态。
- 确认受理时锁定退出中的运行时项目，暂停其编辑、历史及后台建议发布。必要时补登记后刷新全部在途和待写快照。切换失败后恢复原项目，重新调度暂停期间已完成的建议。新项目激活后可立即发布自己的建议，即使广播尚未结束。

### 视觉对话与编辑权

- 发起端先锁定本页编辑控件，等待 `ProjectClient.waitForEdits()` 完成后再登记对话并发送 `agent.start`。等待中的编辑失败时，本轮不占用对话名额。
- 服务端用 `agent_busy` 同步参数和历史编辑权。工具调节通过 `SocketServer.apply_edit()` 校验当前回合、运行时项目和编辑版本，记录来源 `agent`。已提交的调节在停止对话后仍可撤销和保存。
- 切换受理后拒绝退出项目的后续调节，激活目标项目时停止旧回合。同一原图的不同项目在当前浏览器共享对话，各自保留独立的参数和操作历史。

### 保存时序

- 编辑和建议更新都会触发保存。建议可能在同一 revision 下更新，按登记先后保留最新快照。预览生成、缩放和查看原图无需保存。
- 约 750 ms 防抖，同一项目串行写入。写入中有更新时再写最后一份。浏览器断开后继续保存。切换干净项目不重写文件。
- 手动保存（`project.save` / 顶栏按钮 / `Ctrl+S`）确认项目已绑定磁盘后，通过 `autosave.schedule_project(project)` 重新捕获快照，再用 `autosave.start_flush()` 同步固定目标快照并立即写入，同时不阻塞同一 WebSocket 连接上的后续编辑。前端 `ProjectClient.saveProject()` 先等待已排队编辑完成，且单纯磁盘保存失败不连带丢弃后续独立编辑；请求超时或断线按结果未知提示，重连后以完整保存状态为准。
- 正常关闭时 `lifespan` 在 `finally` 中等待 `SocketServer.close()`。停止新提交和活动对话、取消命名等待、等待已受理的创建或打开任务，再由 `autosave.close_project(project)` 补登记并完成最终刷新。即使补登记失败，也要最终刷新已登记的修改。失败日志包含磁盘项目标识和异常。

### 后续接入顺序

项目管理与视觉对话已接入同一编辑流程。后续与成员 A 联调单用户写权限和跨设备操作，使用答辩照片与实际视觉模型验收调色效果。项目包导入导出（`.prismtune`）留待答辩验收后按需扩展。

### 联调验收

1. 首批先用真实照片确认命名并编辑，撤销一步，等待建议完成后正常关闭服务。重启后从列表免上传打开并重做。核对磁盘 UUID 保持不变、运行时 ID 已更新、历史游标和建议生成时间正确、原图字节未变。
2. 在防抖期间切换项目，模拟写入失败并重试。验证失败后仍可继续编辑原项目，重试保存的是最新快照。覆盖当前项目后等待旧任务结束，确认旧历史不会重新出现。
3. 调色接入后，修改颜色再应用全部建议。仅应用有值的建议，保留手动颜色参数和有效的零值。保存重开后核对预览、历史 ID、重做分支和原图，再继续调节并导出原始分辨率照片。检查双标签页同步、浏览器控制台和窄屏布局。
4. 一个标签页保持项目列表打开，另一页打开或恢复项目，核对当前项目标记和删除按钮。让第一页停在删除确认框，第二页给目标改名并将原名用于另一项目。确认旧弹窗失效、两个项目均保留，重新选择后才能删除。刷新期间关闭列表也应同步顶栏名称。
5. 连续修改白平衡和饱和度后立即发起对话，延迟第一笔编辑响应。确认两笔编辑均在 `agent.start` 前提交，首帧保留饱和度零值。核对另一标签页在回合中不能撤销。重启后打开项目，检查 Agent 调节来源、参数和撤销重做结果。
