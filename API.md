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

完整接收后返回 `202`，后台创建项目。提供 `Content-Length` 时须与申请大小一致。首次匹配申请的本机请求开始接收时即消耗标识，上传失败后可重新申请。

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
| `parameter_definitions` | 以参数名为键的调节定义                                       |
| `export_formats`        | 以格式标识为键的可用编码选项                                 |
| `agent_available`       | 当前连接是否可发起视觉对话                                   |
| `agent_history_limit`   | 单个浏览器项目最多可保存的对话轮数                           |
| `agent_history_bytes`   | 完整会话回放在控制面中的最大字节数                           |
| `agent_busy`            | Agent 是否占用项目的参数编辑权                               |
| `disk_project_id`       | 项目库中的稳定标识，当前项目未绑定时为 `null`                |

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

#### `project.get_state`

- 参数：无
- 返回：`{"project": ..., "agent_busy": false, "disk_project_id": null}`，无活动项目时 `project` 为 `null`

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

本机客户端上传前发送 `{"size":123456}`，`size` 为原始文件的字节数，须为正整数。成功返回 `{"import_id":"<UUID>"}`，占用唯一导入名额，与全分辨率导出互斥。

服务端须在批准后 15 秒内收到上传请求。使用反向代理时，缓冲整个请求体可能导致申请过期。开始接收前 WebSocket 断开即释放申请。开始接收后以 HTTP 上传结果为准，文件完整受理后独立完成后台处理。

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
- 受理后占用活动项目的参数与历史编辑权，后续通过 `agent.updated` 报告进度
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

- 成功时先向所有连接推送新项目的 `project.state`，再向申请方发送 `{"import_id":"<UUID>","status":"completed","project_id":"<UUID>"}`。
- 创建失败时保留原项目，发送 `{"import_id":"<UUID>","status":"failed","code":"DECODE_FAILED","message":"无法解码图像数据"}`。解码错误使用 `DECODE_FAILED`，其他处理错误使用 `IMPORT_FAILED`。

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
    "project": null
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
| `FORBIDDEN`           | 客户端无项目写入权限                                    |
| `LIBRARY_UNAVAILABLE` | 无法读取项目库目录                                      |
| `PROJECT_CHANGED`     | 无活动项目或项目标识已变化                              |
| `AGENT_BUSY`          | 对话正在运行并占用编辑权，或导入期间请求发起对话        |
| `REVISION_CONFLICT`   | 预期版本与当前版本不一致，`payload.revision` 为当前版本 |
| `FILE_TOO_LARGE`      | 文件超过上传大小限制                                    |
| `IMPORT_IN_PROGRESS`  | 已有上传申请或正在导入图像                              |
| `EXPORT_IN_PROGRESS`  | 导出任务尚未结束，暂时无法申请导入                      |
| `ENCODER_UNAVAILABLE` | 当前环境缺少所需编码器                                  |
| `EXPORT_PENDING`      | 本连接正在等待另一项导出                                |
| `EXPORT_QUEUE_FULL`   | 运行和等待名额均已占用                                  |
| `EXPORT_NOT_PENDING`  | 取消时本连接未等待指定任务                              |

### 项目状态事件

项目切换、有效编辑、建议状态、预览与 Agent 编辑权变化时，服务端推送 `project.state`。连续变化可合并为最新快照，`payload` 与 `project.get_state` 的返回结构相同。

同一版本可收到多次更新。`preview` 为 `null` 时等待预览，若 `preview_failed` 为 `true` 则可调用 `preview.retry`。重试开始时仅向请求方返回响应，渲染结束后广播结果。预览就绪后使用快照中的 `preview_key` 获取图像。

```json
{
  "type": "event",
  "event": "project.state",
  "payload": {
    "project": null,
    "agent_busy": false,
    "disk_project_id": null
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