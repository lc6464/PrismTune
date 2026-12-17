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

| 状态码 | 条件 |
| ------ | ---- |
| 403 | 客户端地址不符合本机限制 |
| 409 | 已有导入正在进行 |
| 413 | 文件超过大小限制 |
| 415 | 请求的 Content-Type 不符合要求 |
| 422 | 无法解码或图像不符合导入要求 |

以上错误的响应体为 `{"detail":"错误说明"}`。

### `GET /api/projects/{project_id}/preview/{preview_key}`

使用项目快照中的 `project_id` 和 `preview.preview_key` 获取当前预览。成功返回 `200` 和 `image/webp`。项目或参数已切换、预览尚未就绪时返回 `404`，项目标识格式无效时返回 `422`。

## WebSocket

端点为 `/`，与 HTTP 首页按协议区分，例如 `ws://localhost:6127/`，HTTPS 部署使用 WSS，消息使用 JSON 文本帧。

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

| 快照字段 | 内容 |
| -------- | ---- |
| `project_id` | 本次导入的项目 UUID |
| `source_image` | 原文件 `sha256`、原始位深 `bit_depth` 和方向校正后的 `width`、`height` |
| `original_metrics` | 中性参数下的预览指标 |
| `parameters` | `revision`、`current_parameters`、`suggested_parameters` 和 `history` |
| `preview` | 当前预览的 `preview_key` 和 `metrics`，尚未就绪时为 `null` |

两组指标均包含 `brightness`、`contrast`、`noise` 和 `sharpness`。`brightness.luma_histogram` 为 256 个灰度区间的像素计数。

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

| code             | 条件                                   |
| ---------------- | -------------------------------------- |
| `INVALID_PARAMS` | 必要参数缺失、类型或取值不符合方法要求 |

### 项目状态事件

每次连接建立或成功导入图片后，服务端主动发送 `project.state`，`payload` 与 `project.get_state` 的返回结构相同：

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