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
| POST | `/api/images`                 | 上传图片并设为新的活动项目，见下文                   |
| GET  | `/api/projects/current`       | 返回当前项目状态，见下文                             |
| GET  | `/api/projects/current/preview?v={token}` | 返回当前预览 WebP，见下文              |

### 项目状态对象

上传与状态查询接口返回同一结构；尚未接受任何图片时 `project` 为 `null`。

```json
{
  "success": true,
  "project": {
    "project_id": "b219573f76c74eb98be014a73dd81450",
    "revision": 1,
    "image": { "width": 1200, "height": 800, "format": "PNG" },
    "preview": {
      "status": "ready",
      "token": "18b784643a36bbfe.1",
      "url": "api/projects/current/preview?v=18b784643a36bbfe.1",
      "error": null
    }
  }
}
```

- `preview.status`：`pending`（当前 revision 尚未渲染完成）、`ready`（已显示当前 revision 的结果）、`failed`（当前 revision 渲染失败，`error` 为可展示的错误信息）。
- `preview.token`、`preview.url`：当前已安装预览的版本标识与相对 URL，尚无预览时为 `null`。token 形如 `{进程实例 ID}.{预览版本}`，版本在进程内只增不减，换图不清零；服务重启后实例 ID 改变，旧 URL 不会与新预览重复。`pending` 或 `failed` 时可能仍指向之前已安装的预览。
- 响应带有 `Cache-Control: no-store`，不包含服务器文件路径。

### `POST /api/images`

- 请求体为原始图片字节（不使用 multipart），`Content-Type` 须为 `image/*` 或 `application/octet-stream`；实际格式以解码结果为准，支持单帧 JPEG、PNG、WebP。
- 请求体上限 50 MiB，超过时立即停止接收。
- 成功接受后创建新的项目：参数恢复中性值、历史清空、revision 递增一次，原图保存为 `data/projects/{project_id}/source/original.{ext}`，并等待初始预览处理结束后返回 `201` 和项目状态对象。返回的状态总是属于本次上传，不会包含其他上传的项目数据。
- 失败时返回 `{"success": false, "code": ..., "message": ...}`，除 409 的第二种情况外，之前的活动项目保持不变：

| 状态 | code                    | 情况                                     |
| ---- | ----------------------- | ---------------------------------------- |
| 400  | `EMPTY_UPLOAD`          | 请求体为空                               |
| 400  | `INVALID_IMAGE`         | 损坏、截断、不支持的格式或模式、尺寸超限 |
| 400  | `CLIENT_DISCONNECTED`   | 请求体传完前客户端断开，客户端通常收不到 |
| 409  | `UPLOAD_SUPERSEDED`     | 接受前已有更新的上传；或已被接受，但在初始预览完成前被更新的上传取代（当前项目为后者，以 `GET /api/projects/current` 为准） |
| 413  | `UPLOAD_TOO_LARGE`      | 请求体超过 50 MiB                        |
| 415  | `UNSUPPORTED_MEDIA_TYPE`| `Content-Type` 不是图片类型              |
| 500  | `STORAGE_FAILED`        | 原图写入失败                             |
| 503  | `SHUTTING_DOWN`         | 服务正在关闭                             |

`INVALID_IMAGE` 的 `message` 保留项目自身的中文校验说明（格式、模式、位深、尺寸）；解码库产生的错误只返回固定提示，不含内部细节。其他意外错误返回 `500`，不包含异常内容，详细信息只写入服务端日志。

### `GET /api/projects/current/preview?v={token}`

- `v` 与当前 token 一致时返回 `200`、`Content-Type: image/webp`，带 `Cache-Control: private, max-age=31536000, immutable`。
- 没有图片、尚无预览、缺少 `v` 或 token 已过期时返回 `404`（`PREVIEW_NOT_AVAILABLE`）与 `no-store`，不会在旧 URL 下返回新图片。
- 只读取已安装的结果，不触发渲染。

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

### 初始状态事件

每次连接建立后，服务端主动发送 `project.state`，`payload` 与 `project.get_state` 的返回结构相同：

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