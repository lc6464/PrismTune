# PrismTune API

本文记录已实现的 HTTP 与 WebSocket 接口，修改接口时同步更新。

下列路径均相对于应用根目录，如当反代到 `/PrismTune/` 时，对外路径带有 `/PrismTune` 前缀。

## HTTP

| 方法 | 路径                          | 行为                                                 |
| ---- | ----------------------------- | ---------------------------------------------------- |
| GET  | `/`                           | 返回工作区页面                                       |
| GET  | `/index.html`                 | 308 重定向至应用根目录                               |
| GET  | `/styles/...`、`/scripts/...` | 返回前端静态文件，不存在时为 404                     |
| GET  | `/api/hello`                  | 返回 `200` 和 `{"success":true}`，用于基础可达性检查 |

### `POST /api/imports/{import_id}`

使用 `import.prepare` 返回的一次性标识，以 `Content-Type: application/octet-stream` 直接发送单张图片的文件字节。文件上限为 50 MiB，图像上限为 48,000,000 像素，单边最多 16,383 像素。

支持 JPEG、PNG、WebP 和 HEIC/HEIF 静态照片。多图 HEIF 文件只读取主图，图像序列通过 `import.updated` 报告解码失败。16 位 PNG 和 10/12 位 HEIF 保留高位深样本，原始位深随项目快照返回。交互预览使用 8 位 WebP。

当前仅接受应用所见客户端地址为 `127.0.0.1` 或 `::1` 的上传。反向代理需正确传递客户端地址。

完整接收后返回 `202`，后台计算原图摘要并通过 WebSocket 请求命名。确认前不解码、不创建项目、不写入项目库。提供 `Content-Length` 时须与申请大小一致。首次匹配申请的本机请求开始接收时即消耗标识，上传失败后可重新申请。

| 状态码 | 条件                                             |
| ------ | ------------------------------------------------ |
| 400    | 上传期间 HTTP 连接中断                           |
| 403    | 客户端地址不符合本机限制                         |
| 408    | 开始接收后 120 秒内未收齐请求体                  |
| 409    | 申请不存在、已使用或已过期                       |
| 413    | 实际上传超过申请大小                             |
| 415    | 请求的 Content-Type 不符合要求                   |
| 422    | 标识格式无效、声明长度与申请不符或文件接收不完整 |

### `GET /api/projects/{project_id}/preview/{preview_key}`

使用项目快照中的 `project_id` 和以下任一 `preview_key` 获取预览。

| `preview_key`              | 图像                           | 对应指标           |
| -------------------------- | ------------------------------ | ------------------ |
| `original`                 | 原图预览，整个项目打开期间可用 | `original_metrics` |
| `preview.preview_key` 的值 | 当前编辑结果预览               | `preview.metrics`  |

中性参数下 `preview.preview_key` 为 `original`，其余为调节参数的 SHA-256 摘要。客户端按项目 ID 和预览键共同定位资源。

成功返回 `200` 和 `image/webp`，附带 `Cache-Control: private, max-age=3600` 和由 WebP 字节计算的强 `ETag`。浏览器可在一小时内直接复用预览，包括切换项目前缓存的内容。服务端收到 `If-None-Match` 时先检查资源是否可用，标签匹配则返回 `304`。

项目已切换、结果预览尚未就绪或参数摘要已过期时，服务端返回 `404` 和 `Cache-Control: no-store`。项目标识格式无效时返回 `422`。

### `GET /api/projects/{project_id}/exports/{export_id}`

通过 WebSocket 取得 `completed` 状态后下载附件。仅允许本机访问。成功返回 `200`、对应格式的图像数据、`Content-Disposition: attachment`、`Content-Length` 与 `Cache-Control: no-store`。浏览器按确认导出时的版本命名为 `prismtune-<项目 ID 前 8 位>-r<版本>.<扩展名>`。

| 状态码 | 条件                             |
| ------ | -------------------------------- |
| 403    | 客户端地址不符合本机限制         |
| 404    | 项目已切换、结果尚未生成或已过期 |
| 422    | 项目或导出标识格式无效           |

下载期间可导入新图。切换项目后已开始的下载继续传输，旧项目的下载地址失效。

## WebSocket

端点为 `/`，与 HTTP 首页按协议区分，例如 `ws://localhost:6127/`，HTTPS 部署使用 WSS，消息使用 JSON 文本帧。

### 连接初始化事件 `session.initialized`

建立 WebSocket 连接后，服务端首先发送此事件。`payload` 包含以下字段，参数定义与导出格式仅在初始化时发送。

| 字段                    | 内容                                                         |
| ----------------------- | ------------------------------------------------------------ |
| `project`               | 与 `project.get_state` 相同的项目快照，未打开项目时为 `null` |
| `save`                  | 与 `project.get_state` 相同的保存状态                          |
| `parameter_definitions` | 以参数名为键的调节定义                                       |
| `export_formats`        | 以格式标识为键的可用编码选项                                 |
| `agent_available`       | 当前连接是否可发起视觉对话                                   |
| `agent_history_limit`   | 浏览器中同一原图最多可保存的对话轮数                         |
| `agent_history_bytes`   | 完整会话回放在控制面中的最大字节数                           |
| `agent_busy`            | Agent 是否占用项目的参数编辑权                               |
| `disk_project_id`       | 磁盘项目标识，未绑定或无写权限时为 `null`                    |

#### `parameter_definitions`

`min` 和 `max` 为含端点的取值范围，`default` 为重置时的中性值，`step` 为手动调节步长。

```json
{
  "exposure": { "min": -3, "max": 3, "default": 0, "step": 0.05 },
  "gamma": { "min": 0.25, "max": 4, "default": 1, "step": 0.01 },
  "contrast": { "min": -1, "max": 1, "default": 0, "step": 0.01 },
  "red_gain": { "min": 0.5, "max": 2, "default": 1, "step": 0.01 },
  "green_gain": { "min": 0.5, "max": 2, "default": 1, "step": 0.01 },
  "blue_gain": { "min": 0.5, "max": 2, "default": 1, "step": 0.01 },
  "saturation": { "min": 0, "max": 2, "default": 1, "step": 0.01 },
  "denoising": { "min": 0, "max": 1, "default": 0, "step": 0.01 },
  "sharpening": { "min": 0, "max": 1, "default": 0, "step": 0.01 }
}
```

#### `export_formats`

以下仅展示 PNG 和 WebP 条目。

```json
{
  "PNG": {
    "display_name": "PNG",
    "media_type": "image/png",
    "extension": "png",
    "bit_depths": [8, 16],
    "default_quality": null,
    "accepts_lossless_option": false
  },
  "WEBP": {
    "display_name": "WebP",
    "media_type": "image/webp",
    "extension": "webp",
    "bit_depths": [8],
    "default_quality": 80,
    "accepts_lossless_option": true
  }
}
```

`display_name` 为界面展示名称，`media_type` 和 `extension` 分别为附件媒体类型和扩展名。`bit_depths` 首项为默认位深。`default_quality` 为 `null` 时省略质量选项。`accepts_lossless_option` 表示是否允许切换有损与无损编码。支持 HEVC 编码时返回 `HEIF` 条目，附件扩展名为 `heic`。

### 请求

```json
{
  "type": "request",
  "id": "0123456789abcdef",
  "method": "project.get_state",
  "payload": null
}
```

- `type` 必须为 `request`
- `id` 为非空字符串，由客户端提供，用于关联响应
- `method` 为非空字符串
- `payload` 为对象或 `null`，可省略

### 方法

#### `project.list`

- 参数：无
- 成功时返回本机项目库，按修改时间降序排列。列表中的标识均为磁盘 UUID。

| 字段                | 内容                                                                                                 |
| ------------------- | ---------------------------------------------------------------------------------------------------- |
| `projects`          | 项目摘要数组，包含 `project_id`、`name`、`created_at`、`updated_at`、`source_format`、`source_image` |
| `unavailable`       | 无法读取的项目 UUID 数组，仍计入容量                                                                 |
| `limit`             | 项目数量上限                                                                                         |
| `active_project_id` | 活动项目对应的磁盘 UUID，尚未绑定时为 `null`                                                         |

#### `project.open`

- 参数：`{"disk_project_id": "<磁盘 UUID>"}`
- 仅允许有写权限的连接调用，与图像导入、其他打开操作、项目重命名、删除及全分辨率导出互斥。重命名或删除进行中返回 `PROJECT_BUSY`。项目库已满时仍可打开已有项目。
- 若目标已是当前活动项目，直接返回 `{"status":"already_open","project_id":"<当前运行时 UUID>"}`，保留原参数、历史与预览，不重新加载。
- 否则立即同步锁定旧项目并启动后台加载，返回 `{"open_id":"<操作 UUID>","status":"accepted"}`。客户端请求前须先等待本标签页已排队的编辑提交完成。最终结果通过 `project.open_updated` 通知申请方，切换成功后向所有连接广播 `project.state`。

#### `project.rename`

- 参数：`{"disk_project_id": "<磁盘 UUID>", "name": "校园晚霞终稿"}`
- 仅允许有写权限的连接调用，与图像导入、项目打开及目标项目删除互斥，并发改名在服务端串行执行。名称规则与 `import.confirm` 一致，按 `casefold()` 与其他项目判重。
- 活动项目重命名仅更新磁盘摘要和显示名称，不改变运行时 `project_id`、`revision`、历史记录、重做分支、原图建议和预览缓存；防抖期间尚未落盘的编辑快照写入时仍保留最新名称。
- 成功返回 `{"project": <ProjectSummary>}`，并向有写权限的连接发送 `project.library_updated`。若项目文件已原子替换但目录同步未确认，核实磁盘实际名称一致后返回上述结果并附带 `warning`（`code` 为 `RENAME_DURABILITY_UNCONFIRMED`）；无法核实时返回 `RENAME_FAILED`。

#### `project.delete`

- 请求须包含 `{"disk_project_id": "<磁盘 UUID>", "expected_name": "校园晚霞终稿"}`。两个字段均取自用户确认删除时看到的同一项目。缺少字段或名称无效时返回 `INVALID_PARAMS`。
- 服务端去除 `expected_name` 首尾空白后，与目标项目的磁盘名称逐字比较，区分大小写。名称不符时返回 `PROJECT_CHANGED` 并保留项目。客户端须刷新列表并由用户重新确认，不自动改用新名称重试。
- 仅允许有写权限的连接调用，与图像导入、项目打开、项目重命名及目标项目在途自动保存互斥。禁止删除当前活动项目（返回 `PROJECT_ACTIVE`）。
- 仅移除包含 `project.json` 与原图文件且无其他文件的项目目录。若存在额外文件，返回 `DELETE_FAILED` 并完整保留目录。删除后立即释放项目库容量名额。
- 成功返回 `{"disk_project_id": "<磁盘 UUID>"}`，并向有写权限的连接发送 `project.library_updated`。若目录已移除但项目库根目录同步未确认，核实目录不存在后返回成功并附带 `warning`（`code` 为 `DELETE_DURABILITY_UNCONFIRMED`）；无法核实时返回 `DELETE_FAILED`。

#### `project.save`

- 参数：`{"project_id": "<运行时 UUID>", "expected_revision": 12}`
- 仅允许有写权限的连接对已绑定磁盘且未处于切换保护中的活动项目调用。客户端请求前须先等待本标签页已排队的编辑提交完成。
- 服务端同步校验项目身份、编辑版本与磁盘绑定后，重新捕获当前完整项目快照并立即刷新，不等待 750 ms 自动保存防抖，也不改变 `revision`、历史记录、历史游标或建议生成时间。
- 成功响应 `{"revision": 12}` 表示本次请求对应的快照或更新快照已经实际写入磁盘。若写入期间又产生了更新的编辑，后续编辑仍可继续提交并按自动保存队列写入，客户端应以服务端广播的 `save` 状态为准，不得将界面强制覆盖为已保存。
- 保存失败时返回对应业务错误码（`SAVE_SNAPSHOT_FAILED`、`SAVE_FAILED` 或 `SAVE_DURABILITY_UNCONFIRMED`），同时保留最新内存编辑与待写快照供重试；磁盘 `PermissionError` 统一报告为 `SAVE_FAILED`。
- 请求超时或连接断开时，客户端无法确认本次写入结果，不自动重发；服务端已受理的写入继续执行，重连后通过 `session.initialized` 恢复权威保存状态。

#### `project.get_state`

- 参数：无
- 返回 `{"project": ..., "agent_busy": false, "disk_project_id": null, "save": null}`。没有活动项目时 `project` 为 `null`。内存项目仍返回完整快照。`agent_busy` 表示当前回合是否占用参数与历史编辑权。
- 项目绑定磁盘后，有写权限的连接可见磁盘 UUID 和保存状态，例如 `{"status":"pending","unresolved_error":null}`。未绑定或无写权限时，`disk_project_id` 与 `save` 均为 `null`。项目名称通过 `project.list` 查询。
- `status` 取 `saved`、`pending`、`saving` 或 `failed`，分别表示最新编辑已保存、等待写入、正在写入和保存失败。`unresolved_error` 为 `null` 或 `{"code":"SAVE_FAILED","message":"项目保存失败，请稍后重试"}`。重新登记或重试期间仍可能有未解决的错误。仅在覆盖相应修改的最新快照实际保存成功后清除。

| 快照字段            | 内容                                                                   |
| ------------------- | ---------------------------------------------------------------------- |
| `project_id`        | 本次导入的项目 UUID                                                    |
| `source_format`     | 解码时识别的原图格式，HEIC 统一记为 `HEIF`                             |
| `source_image`      | 原文件 `sha256`、原始位深 `bit_depth` 和方向校正后的 `width`、`height` |
| `original_metrics`  | 中性参数下的预览指标                                                   |
| `parameters`        | `revision`、`current_parameters`、`suggested_parameters` 和 `history`  |
| `suggestion_status` | 原图建议计算状态，`computing` 计算中、`idle` 空闲、`failed` 失败       |
| `preview`           | 当前预览的 `preview_key` 和 `metrics`，尚未就绪时为 `null`             |
| `preview_failed`    | 当前版本的预览是否生成失败                                             |

两组指标均包含 `brightness`、`contrast`、`noise`、`sharpness` 和 `color`。`brightness.luma_histogram` 为 256 个灰度区间的像素计数。

`color` 在 WebP 编码前统计，各占比均取值 0～1。

| 字段                                            | 含义                                                           |
| ----------------------------------------------- | -------------------------------------------------------------- |
| `rgb_mean`                                      | 编码 sRGB 各通道均值，按 R、G、B 排列                          |
| `rgb_histogram`                                 | 按 R、G、B 排列的三个数组，各含 256 个区间的像素计数           |
| `rgb_zero_ratio`、`rgb_one_ratio`               | R、G、B 各通道等于 0、等于 1 的像素占全图的比例                |
| `saturation_mean`                               | 全图 HSV 饱和度 S 的均值，纯黑取 S = 0                         |
| `low_saturation_ratio`、`high_saturation_ratio` | 全图 S < 0.25、S ≥ 0.9 的像素占比                              |
| `lab_mean`                                      | D65 白点下 L*、a*、b* 的样本均值                               |
| `neutral_sample_ratio`                          | 样本中近中性色的占比，要求 L* 在 [20, 90] 且 Lab 彩度不超过 12 |
| `neutral_ab_mean`                               | 近中性色的 a*、b* 均值，少于 64 个或占比低于 1% 时为 `null`    |

灰度与 RGB 直方图均将 [0, 1] 等分为 256 个左闭右开的区间，最后一个区间包含 1。每条直方图的计数总和等于预览像素数。

Lab 统计最多取 65,536 个像素，超出时按行序分段，每段取一个像素，同尺寸预览复用相同采样位置。

导入后后台计算原图建议。`parameters.suggested_parameters` 为 `null` 表示尚无建议快照。建议只包含曝光补偿、Gamma、对比度、降噪和锐化。应用全部建议时保留手动白平衡和饱和度。`denoising` 为 `null` 表示噪声无法可靠估计，应用时保留当前降噪强度，`0` 表示建议关闭降噪。

建议更新保持编辑版本和历史不变。手动调节、撤销和重做均保留原图建议。

#### 参数编辑、建议重算、历史操作与预览重试

以下方法仅允许本机客户端调用。`payload` 均需包含当前快照中的 `project_id` 和 `expected_revision`，后者取自 `parameters.revision`。

| 方法                      | 其他参数                   | 行为                                                 |
| ------------------------- | -------------------------- | ---------------------------------------------------- |
| `parameters.set`          | `parameters`，非空参数补丁 | 一次提交一个或多个调节值                             |
| `suggestions.recalculate` | 无                         | 基于原图重算建议或重试失败的计算，复用正在执行的任务 |
| `history.undo`            | 无                         | 撤销一步                                             |
| `history.redo`            | 无                         | 重做一步                                             |
| `history.restore`         | `target_id`，历史项 UUID   | 跳转到基线或指定记录                                 |
| `preview.retry`           | 无                         | 重新生成缺失的预览，复用正在执行的任务或已缓存的结果 |

成功返回 `{"revision": 28}`，表示操作后的版本。仅有效编辑递增版本。

建议重算请求成功表示任务已调度，结果由 `project.state` 同步。计算期间和失败时保留上次成功的建议。单项和全部应用均使用 `parameters.set`，跳过值为 `null` 的字段。

`parameters.set` 可附带 `source` 标记操作来源，手动调节为 `manual`（默认），应用建议为 `suggestion`，重置为 `reset`。Agent 调节由服务端标记为 `agent`。

`parameters.history` 中的 `cursor` 为已应用的操作数。值为 0 时指向 `baseline`，其余位置指向 `entries[cursor - 1]`。跳转使用对应项的 `id`。每项的 `source` 记录操作来源，初始基线和缺少来源的旧记录为 `null`。

`parameters.set` 请求示例：

```json
{
  "type": "request",
  "id": "edit-1",
  "method": "parameters.set",
  "payload": {
    "project_id": "08e61c59-3ec1-47ca-93d0-dfdf93399c1f",
    "expected_revision": 27,
    "parameters": {"exposure": 0.35, "gamma": 1.1}
  }
}
```

| 参数         | 范围（含端点） | 中性值 |
| ------------ | -------------- | ------ |
| `exposure`   | −3 至 3 EV     | 0      |
| `gamma`      | 0.25 至 4      | 1      |
| `contrast`   | −1 至 1        | 0      |
| `red_gain`   | 0.5 至 2       | 1      |
| `green_gain` | 0.5 至 2       | 1      |
| `blue_gain`  | 0.5 至 2       | 1      |
| `saturation` | 0 至 2         | 1      |
| `denoising`  | 0 至 1         | 0      |
| `sharpening` | 0 至 1         | 0      |

调节白平衡时，三个增益分别乘在线性 sRGB 的红、绿、蓝通道上。饱和度倍率缩放对比度调节后各编码通道相对加权灰度的偏差，0 输出灰度图。

#### `import.prepare`

本机客户端上传前发送 `{"size":123456}`，`size` 为原始文件的字节数，须为正整数。成功返回 `{"import_id":"<UUID>"}`，与项目打开共用唯一名额，与全分辨率导出互斥。查询容量后若仍有项目正在重命名或删除，返回 `PROJECT_BUSY`，不占用名额。

申请和确认时均检查项目库容量，不可用项目也计入上限。服务端须在批准后 15 秒内收到上传请求。使用反向代理时，缓冲整个请求体可能导致申请过期。接收请求体另有 120 秒时限。上传开始前断线立即释放名额，上传过程中断开 WebSocket 后不再进入命名等待。

#### `import.confirm`

收到 `awaiting_name` 后，申请连接发送 `{"import_id":"<UUID>","name":"校园晚霞"}`。名称去除首尾空白后须为 1～128 个可打印字符，按 `casefold()` 判重。名称无效或重复时保留本轮等待，可更正后再次确认，无需重新上传。客户端确认前先等待本标签页已排队的编辑提交完成。

成功响应 `{"import_id":"<UUID>"}` 仅表示已受理。服务端暂停旧项目的持久化提交，完成旧项目刷新后再解码、创建并激活新项目。已受理的创建在申请连接断开后继续执行。创建结果通过 `import.updated` 通知，创建成功后向有写权限的连接发送 `project.library_updated`。

#### `import.restore`

上传原图存在同源项目（`awaiting_name` 中 `matching_count > 0`）时，申请连接发送 `{"import_id":"<UUID>","disk_project_id":"<磁盘 UUID>"}` 恢复已有同源项目，复用当前导入名额且不增加磁盘项目数量。客户端请求前须先等待本标签页已排队的编辑提交完成。

服务端先核对索引摘要与本次上传原图的 SHA-256 一致，再在后台通过 `load_project()` 校验实际磁盘原图字节；目标非同源时拒绝并返回 `SOURCE_MISMATCH`。若目标已是当前活动项目，不重新加载、不重建历史、不更改运行时 UUID 与磁盘修改时间，直接结束本次导入并在 `import.updated` 中返回 `already_open: true`。否则先锁定并刷新旧项目，再加载并激活目标项目。

#### `import.overwrite`

上传原图存在同源项目时，申请连接在用户完成二次确认后发送 `{"import_id":"<UUID>","disk_project_id":"<磁盘 UUID>"}`，复用当前导入名额覆盖已有同源项目，不增加磁盘项目数量。客户端请求前须先等待本标签页已排队的编辑提交完成。

服务端核对连接归属、同源摘要以及目标名称自本轮 `awaiting_name` 下发以来未发生变化（若已变化返回 `PROJECT_CHANGED`），随后同步锁定退出中的旧项目并受理覆盖。后台先排空旧项目在途与待写的自动保存，再核验磁盘原图字节，保留原磁盘 UUID、名称、创建时间与原图文件，重建全新运行时 UUID、中性参数、空历史基线并重新计算建议。覆盖成功后激活新项目并向有写权限的连接发送 `project.library_updated`。

#### `import.cancel`

申请连接在命名等待期间发送 `{"import_id":"<UUID>"}`。成功返回同一标识，随后收到 `cancelled`。确认已受理、等待已结束或标识不符时拒绝取消。

#### `export.start`

本机客户端按当前项目和参数版本发起原始分辨率导出。示例载荷如下。

```json
{
  "project_id": "08e61c59-3ec1-47ca-93d0-dfdf93399c1f",
  "expected_revision": 27,
  "format": "PNG",
  "bit_depth": 16
}
```

- 必填 `project_id`、`expected_revision` 和 `format`。格式取自 `session.initialized` 的 `export_formats`，大小写不敏感，支持别名 `JPG` 和 `HEIC`。
- 可选 `bit_depth`、`quality`、`lossless`，传入 `null` 等同于省略。位深和质量默认值见 `export_formats`。质量为 1 到 100 的整数，WebP 默认有损，选择无损时质量控制压缩工作量。

成功立即返回 `{"export_id":"<UUID>","status":"running"}`。状态为 `queued`（排队）、`running`（运行）或 `completed`（可直接下载）。

服务端同时受理一个运行任务和一个等待任务。每条连接最多等待一项导出。相同项目、图像参数与有效编码选项共享任务或结果，后续编辑保留已受理的参数快照。断线后任务继续执行，重连后可按当前版本再次请求，复用相同任务或结果。

结果按最近使用顺序缓存，最多 3 项、128 MiB，单个超限结果单独保留。空闲 5 分钟后过期。

#### `export.cancel`

参数为 `{"export_id":"<UUID>"}`。成功返回 `{"export_id":"<UUID>","status":"cancelled"}`，仅撤销当前连接的等待。更换任务时先取消再提交。所有请求均主动取消后，等待任务立即移除，运行任务在处理阶段之间停止，工作线程结束后释放名额。

#### `agent.start`

- 参数：运行时项目标识 `project_id`、修图要求 `prompt`（最多 2,000 字符）、`provider`（`endpoint`、`model`、`api_key`）、可选的 `history`（已完成回合的原始消息数组，按轮分组，保留历史预览）
- 返回：`{"turn_id":"<UUID>"}`
- 仅允许本机连接调用。浏览器的 `Origin` 须使用 HTTP 或 HTTPS，主机和端口须与 `Host` 匹配。已有对话、导入或打开任务时返回 `AGENT_BUSY`。
- 受理后占用活动项目的参数与历史编辑权，通过 `agent.updated` 报告进度。有效调节与手动编辑共用历史和自动保存流程。切换受理后拒绝对退出项目的调参，激活新项目时停止旧回合。
- 本轮使用前端提供的模型配置，服务端在回合结束后释放客户端与模型上下文

#### `agent.cancel`

- 参数：`turn_id`
- 返回：`null`
- 发起连接可停止对应回合。已提交的修改保留在项目历史中

### 对话状态事件 `agent.updated`

只向本轮发起连接发送。载荷包含 `turn_id` 和 `status`。

| 状态            | 附加字段                                                                                   |
| --------------- | ------------------------------------------------------------------------------------------ |
| `thinking`      | `batch` 为本轮模型调用序号                                                                 |
| `record`        | `entry` 为本轮归档的一条用户、助手或工具消息，供浏览器保存                                 |
| `tool_started`  | `tool` 为工具名称                                                                          |
| `tool_finished` | `tool`、可选的 `error` 或调参结果 `revision` 与 `changes`。每个实际修改项记录 `from`、`to` |
| `completed`     | `answer` 为最终回答                                                                        |
| `failed`        | `message` 为失败说明                                                                       |

### 导入状态事件 `import.updated`

仅发送给申请连接，按 `import_id` 关联请求。事件与 HTTP 回执可能先后到达。

- `awaiting_name` 为非终态，附带 `matching_count`（同源项目数量）、`matches`（按修改时间降序排列的同源 `ProjectSummary` 数组）及 `active_project_id`（当前活动项目对应的磁盘 UUID 或 `null`）。每轮等待 120 秒，迟到的 HTTP 回执不能覆盖命名状态。发布阶段才发现重名时，先恢复原项目的编辑能力，再用原标识发送带刷新后的 `matches`、`NAME_CONFLICT` 和提示的下一轮命名事件。
- `cancelled` 表示等待已取消。等待期间断线或关闭服务也会结束等待，释放名额。
- `completed` 先向所有连接广播新项目的 `project.state`（恢复当前已打开项目时保留原状态不重载，载荷附带 `"already_open": true`），再向申请方发送 `{"import_id":"<UUID>","status":"completed","project_id":"<运行时 UUID>"}`。
- `failed` 携带 `code` 和 `message`。命名超时为 `IMPORT_EXPIRED`，旧项目无法刷新为 `PROJECT_FLUSH_FAILED`，解码失败为 `DECODE_FAILED`，目标原图不一致为 `SOURCE_MISMATCH`，目标缺失或损坏为 `PROJECT_NOT_FOUND` / `PROJECT_UNAVAILABLE`，覆盖失败为 `PROJECT_OVERWRITE_FAILED`，其他导入失败为 `IMPORT_FAILED`。发布前失败保留原活动项目。

首次创建或覆盖已发布但目录同步未确认时，结果附带 `warning`（首次创建 `code` 为 `CREATE_DURABILITY_UNCONFIRMED`，覆盖为 `OVERWRITE_DURABILITY_UNCONFIRMED`）。重新读取并核验成功后可以激活。无法核验时返回 `failed` 与 `PROJECT_BIND_FAILED` 及同一 `warning`；若覆盖的目标为当前活动项目，服务端同时解除旧内存会话的磁盘绑定（`save` 变为 `null`），避免后续编辑将旧历史写回已覆盖的磁盘项目。两种情况均不要重复创建或重复覆盖。

### 项目库变更通知 `project.library_updated`

仅发送给有写权限的连接，载荷为空对象 `{}`，不包含具体项目名称或磁盘标识。当服务端完成项目新建、覆盖、重命名或删除后发出，供其他已打开的本机标签页按需通过 `project.list` 刷新列表与顶栏名称。

单纯打开或恢复已有项目时，通过 `project.state` 同步活动项目。列表已打开的客户端发现运行时 `project_id` 变化时，须重新查询 `project.list`，按 `active_project_id` 更新当前项目标记与可用操作。待删除目标改名、消失或成为活动项目时，原删除确认失效。

```json
{
  "type": "event",
  "event": "project.library_updated",
  "payload": {}
}
```

### 项目打开状态事件 `project.open_updated`

仅发送给原请求连接，按 `open_id` 关联本次打开操作。

- 成功时先向所有连接广播恢复后的 `project.state`，再向申请方发送 `{"open_id":"<操作 UUID>","status":"completed","project_id":"<新运行时 UUID>"}`。
- 失败时保留原活动项目并解除切换保护，发送 `{"open_id":"<操作 UUID>","status":"failed","code":"...","message":"..."}`。

| code                   | 条件                                       |
| ---------------------- | ------------------------------------------ |
| `PROJECT_FLUSH_FAILED` | 切换前旧项目未能成功保存                   |
| `PROJECT_NOT_FOUND`    | 目标磁盘项目目录不存在                     |
| `PROJECT_UNAVAILABLE`  | 目标项目的 JSON、原图或恢复状态不可用      |
| `PROJECT_OPEN_FAILED`  | 其他项目打开异常                           |

### 保存失败事件 `project.save_failed`

仅发送给有写权限的连接。每次实际失败单独通知，按运行时项目标识过滤迟到事件。事件用于即时提示，重连或冲突恢复时读取完整状态。

```json
{
  "type": "event",
  "event": "project.save_failed",
  "payload": {
    "project_id": "<运行时 UUID>",
    "disk_project_id": "<磁盘 UUID>",
    "code": "SAVE_FAILED",
    "message": "项目保存失败，请稍后重试"
  }
}
```

| code | 含义 |
| --- | --- |
| `SAVE_SNAPSHOT_FAILED` | 最新编辑已经生效，暂未成功捕获或登记快照 |
| `SAVE_FAILED` | 写入失败，保留最新快照供重试 |
| `SAVE_DURABILITY_UNCONFIRMED` | JSON 已发布，项目目录同步未确认 |

### 导出状态事件 `export.updated`

仅向等待此任务的连接推送。载荷包含 `export_id` 与 `status`。排队转为运行时发送 `running`，成功发送 `completed`，失败发送 `failed` 并附带 `code` 与 `message`。

| code                            | 条件                                        |
| ------------------------------- | ------------------------------------------- |
| `DECODE_FAILED`                 | 原图重新解码失败                            |
| `ENCODER_INITIALIZATION_FAILED` | HEIC 整帧及原尺寸分块重试均无法初始化编码器 |
| `EXPORT_FAILED`                 | 其他渲染或编码错误                          |

### 成功响应

```json
{
  "type": "response",
  "request_id": "0123456789abcdef",
  "success": true,
  "payload": {
    "project": null,
    "agent_busy": false,
    "disk_project_id": null,
    "save": null
  }
}
```

`request_id` 对应请求的 `id`，成功响应的 `payload` 是方法结果，视具体方法而定。

### 业务失败响应

```json
{
  "type": "response",
  "request_id": "0123456789abcdef",
  "success": false,
  "code": "INVALID_PARAMS",
  "message": "参数值不符合要求",
  "payload": null
}
```

`request_id` 对应请求的 `id`，`payload` 为业务失败的附加数据，视具体失败原因而定。

| code                  | 条件                                                    |
| --------------------- | ------------------------------------------------------- |
| `INVALID_PARAMS`      | 必要参数缺失、类型或取值不符合方法要求                  |
| `FORBIDDEN`           | 客户端无写权限、并非申请方，或项目切换或关闭中暂停提交   |
| `LIBRARY_UNAVAILABLE` | 无法读取项目库目录                                      |
| `LIBRARY_FULL`        | 项目库已满，无法新建                                    |
| `IMPORT_EXPIRED`      | 申请已失效或当前不在命名等待阶段                        |
| `NAME_CONFLICT`       | 名称已存在，新建时保留上传并允许重新命名，改名时保留原名 |
| `SOURCE_MISMATCH`     | 目标项目的原图摘要与本次上传的原图不一致                 |
| `PROJECT_NOT_FOUND`   | 目标磁盘项目不存在                                       |
| `PROJECT_UNAVAILABLE` | 目标项目文件或原图不可用                                 |
| `PROJECT_ACTIVE`      | 目标是当前活动项目，禁止删除                             |
| `PROJECT_BUSY`        | 目标项目或项目库正执行删除、重命名或保存，暂时互斥       |
| `PROJECT_CHANGED`     | 无活动项目、项目标识已变化、覆盖目标信息变化或删除名称不符 |
| `PROJECT_NOT_BOUND`   | 当前活动项目尚未保存到项目库，无法执行手动保存           |
| `AGENT_BUSY`          | Agent 占用编辑权，或在导入、打开期间请求发起对话        |
| `REVISION_CONFLICT`   | 预期版本与当前版本不一致，`payload.revision` 为当前版本  |
| `RENAME_FAILED`       | 项目重命名失败或目录同步未确认且无法核实                 |
| `DELETE_FAILED`       | 项目删除失败（含目录包含额外文件）或结果无法核实         |
| `SAVE_SNAPSHOT_FAILED` | 手动保存时未能捕获或登记最新快照                        |
| `SAVE_FAILED`         | 手动保存写入磁盘失败，保留最新快照供重试                 |
| `SAVE_DURABILITY_UNCONFIRMED` | 手动保存已发布 JSON，但目录同步未确认          |
| `FILE_TOO_LARGE`      | 文件超过上传大小限制                                     |
| `IMPORT_IN_PROGRESS`  | 已有上传申请、正在导入图像或正在打开项目                 |
| `EXPORT_IN_PROGRESS`  | 导出任务尚未结束，暂时无法导入图像或打开项目            |
| `ENCODER_UNAVAILABLE` | 当前环境缺少所需编码器                                  |
| `EXPORT_PENDING`      | 本连接正在等待另一项导出                                |
| `EXPORT_QUEUE_FULL`   | 运行和等待名额均已占用                                  |
| `EXPORT_NOT_PENDING`  | 取消时本连接未等待指定任务                              |

### 项目状态事件

项目切换、有效编辑、保存、建议状态、预览与 Agent 编辑权变化时，服务端推送 `project.state`。连续变化可合并为最新快照，`payload` 与 `project.get_state` 的返回结构相同。

同一版本可收到多次更新。`preview` 为 `null` 时等待预览，若 `preview_failed` 为 `true` 则可调用 `preview.retry`。重试开始时仅向请求方返回响应，渲染结束后广播结果。预览就绪后使用快照中的 `preview_key` 获取图像。

```json
{
  "type": "event",
  "event": "project.state",
  "payload": {
    "project": null,
    "agent_busy": false,
    "disk_project_id": null,
    "save": null
  }
}
```

### 协议错误

无法正常解析或分派的请求返回 `error`：

```json
{
  "type": "error",
  "request_id": null,
  "code": "INVALID_REQUEST",
  "message": "请求不是有效的 JSON",
  "payload": null
}
```

能够从请求对象中取得字符串 `id` 时，错误响应通过 `request_id` 原样返回，其余情况为 `null`。

| code               | 条件                                   |
| ------------------ | -------------------------------------- |
| `INVALID_REQUEST`  | 二进制帧、非法 JSON 或请求信封结构不符 |
| `METHOD_NOT_FOUND` | 请求的方法不存在                       |
