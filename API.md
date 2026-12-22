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

### `POST /api/images`

以 `Content-Type: application/octet-stream` 直接发送单张图片的文件字节。文件上限为 50 MiB，图像上限为 48,000,000 像素，单边最多 16,383 像素。

支持 JPEG、PNG、WebP 和 HEIC/HEIF 静态照片。多图 HEIF 文件只读取主图，图像序列返回 `422`。16 位 PNG 和 10/12 位 HEIF 保留高位深样本，原始位深随项目快照返回。交互预览使用 8 位 WebP。

当前仅接受应用所见客户端地址为 `127.0.0.1` 或 `::1` 的上传。反向代理需正确传递客户端地址。

导入成功返回 `204`，服务端通过 WebSocket 向所有已连接客户端发送 `project.state`。导入失败保留原项目。

| 状态码 | 条件                                 |
| ------ | ------------------------------------ |
| 403    | 客户端地址不符合本机限制             |
| 409    | 已有导入、导出或导出附件发送正在进行 |
| 413    | 文件超过大小限制                     |
| 415    | 请求的 Content-Type 不符合要求       |
| 422    | 无法解码或图像不符合导入要求         |

以上错误的响应体为 `{"detail":"错误说明"}`。

### `GET /api/projects/{project_id}/preview/{preview_key}`

使用项目快照中的 `project_id` 和以下任一 `preview_key` 获取预览。

| `preview_key`              | 图像                           | 对应指标           |
| -------------------------- | ------------------------------ | ------------------ |
| `original`                 | 原图预览，整个项目打开期间可用 | `original_metrics` |
| `preview.preview_key` 的值 | 当前编辑结果预览               | `preview.metrics`  |

成功返回 `200` 和 `image/webp`。项目已切换、结果预览尚未就绪或参数摘要已过期时返回 `404`，项目标识格式无效时返回 `422`。

### `POST /api/projects/{project_id}/export`

按当前活动项目及客户端已确认的 `revision`，从不可变原始文件重新解码、执行统一渲染管线并导出原始分辨率图像。请求体为严格 JSON，禁止额外字段：

```json
{
  "revision": 0,
  "format": "PNG",
  "bit_depth": 16
}
```

- `format` 支持 `PNG`、`JPEG`（别名 `JPG`）、`WEBP`、`HEIF`（别名 `HEIC`），大小写不敏感；
- `bit_depth` 按所选格式的 `bit_depths` 取值，所有格式支持 `8`，PNG 另支持 `16`；
- `quality`（1–100 整数）适用于 `JPEG`、`WEBP`、`HEIC`，`PNG` 不接受 `quality`；
- `lossless`（布尔值）仅适用于 `WEBP`。

`revision` 和 `format` 必填且不能为 `null`。服务端将 `quality`、`lossless`、`bit_depth` 的显式 `null` 视为省略，包括不适用该选项的格式；上述格式限制针对非 `null` 值。默认质量为 JPEG 92、WebP 80、HEIC 85，WebP 默认使用有损编码，无损模式下 `quality` 控制压缩工作量。

未知格式返回可安全编码的中文错误说明，不回显原始格式字符串。

当前沿用与图像导入一致的本机访问限制（仅允许 `127.0.0.1` 或 `::1`）。单进程内同时仅允许一个高内存导入或导出任务执行。导出占用名额直至应用发送完响应或发送失败。若请求取消时工作线程仍在运行，名额在线程结束后释放。

成功返回 `200` 与对应二进制图像（`Content-Type` 为 `image/png`、`image/jpeg`、`image/webp` 或 `image/heic`），并附带 `Content-Disposition: attachment; filename="prismtune-<project_prefix>-r<revision>.<ext>"` 与 `Cache-Control: no-store`。

| 状态码 | 条件                                                                                       |
| ------ | ------------------------------------------------------------------------------------------ |
| 403    | 客户端地址不符合本机限制                                                                   |
| 404    | 无活动项目或 `project_id` 与当前活动项目不匹配                                             |
| 409    | `revision` 与服务端当前版本不一致，或已有导入/导出任务正在进行                             |
| 422    | 请求体字段非法、包含未知字段、格式与编码参数组合不合法，或 HEIC 整帧和分块编码均初始化失败 |
| 503    | 请求导出 HEIC/HEIF，但当前运行环境缺少 HEVC 编码器                                         |
| 500    | 服务端内部解码、渲染或编码失败                                                             |

业务错误返回 `{"detail":"错误说明"}`。路径或请求体未通过 FastAPI 校验时，`422` 的 `detail` 为校验错误数组，例如 `{"detail":[{"type":"int_type","loc":["body","revision"],"msg":"Input should be a valid integer","input":true}]}`。客户端可根据 `loc` 提示出错字段。

若原始输入无法序列化为 JSON（例如指数过大的数字），校验错误仍返回 `422`，数组项保留 `type`、`loc` 和 `msg`，省略 `input`。

HEIC 整帧编码时若 x265 初始化失败，服务端会保持原始尺寸重试分块编码。两次初始化均失败时返回 `422` 并提示图像尺寸，其他内部编码故障返回 `500`。

## WebSocket

端点为 `/`，与 HTTP 首页按协议区分，例如 `ws://localhost:6127/`，HTTPS 部署使用 WSS，消息使用 JSON 文本帧。

### 连接初始化事件 `session.initialized`

建立 WebSocket 连接后，服务端首先发送此事件。`payload` 包含以下字段，参数定义与导出格式仅在初始化时发送。

| 字段                    | 内容                                                         |
| ----------------------- | ------------------------------------------------------------ |
| `project`               | 与 `project.get_state` 相同的项目快照，未打开项目时为 `null` |
| `parameter_definitions` | 以参数名为键的调节定义                                       |
| `export_formats`        | 以格式标识为键的可用编码选项                                 |

#### `parameter_definitions`

`min` 和 `max` 为含端点的取值范围，`default` 为重置时的中性值，`step` 为手动调节步长。

```json
{
  "exposure": { "min": -3, "max": 3, "default": 0, "step": 0.05 },
  "gamma": { "min": 0.25, "max": 4, "default": 1, "step": 0.01 },
  "contrast": { "min": -1, "max": 1, "default": 0, "step": 0.01 },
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

#### `project.get_state`

- 参数：无
- 返回：`{"project": ...}`，`project` 为当前项目状态快照，无活动项目时为 `null`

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

导入后后台计算原图建议。`parameters.suggested_parameters` 为 `null` 表示尚无建议快照。有建议时各字段与当前参数对应，其中 `denoising` 为 `null` 表示噪声无法可靠估计，应用时保留当前降噪强度，`0` 表示建议关闭降噪。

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

`parameters.history` 中的 `cursor` 为已应用的操作数。值为 0 时指向 `baseline`，其余位置指向 `entries[cursor - 1]`。跳转使用对应项的 `id`。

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
| `denoising`  | 0 至 1         | 0      |
| `sharpening` | 0 至 1         | 0      |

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

| code                | 条件                                                    |
| ------------------- | ------------------------------------------------------- |
| `INVALID_PARAMS`    | 必要参数缺失、类型或取值不符合方法要求                  |
| `FORBIDDEN`         | 客户端无项目写入权限                                    |
| `PROJECT_CHANGED`   | 无活动项目或项目标识已变化                              |
| `REVISION_CONFLICT` | 预期版本与当前版本不一致，`payload.revision` 为当前版本 |

### 项目状态事件

项目切换、有效编辑、建议计算状态变化或预览生成结束时，服务端推送 `project.state`。连续变化可合并为最新快照，`payload` 与 `project.get_state` 的返回结构相同。

同一版本可收到多次更新。`preview` 为 `null` 时等待预览，若 `preview_failed` 为 `true` 则可调用 `preview.retry`。重试开始时仅向请求方返回响应，渲染结束后广播结果。预览就绪后使用快照中的 `preview_key` 获取图像。

```json
{
  "type": "event",
  "event": "project.state",
  "payload": {
    "project": null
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