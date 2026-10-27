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