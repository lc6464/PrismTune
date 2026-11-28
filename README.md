# PrismTune
数字图像处理课程设计：基于确定性图像分析与视觉 Agent 的非破坏性全局图像增强工具，支持参数建议、自然语言调节与跨设备同步。

设计与分工见 [项目计划](PROJECT_PLAN.md)，已实现接口见 [API 文档](API.md)。

## 开发环境

Python 3.12+，在仓库根目录使用 PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m uvicorn prismtune.app:app --host localhost --port 6127 --reload --ws-ping-interval 5 --ws-ping-timeout 10
```

访问 `http://localhost:6127/`；局域网联调使用 `--host 0.0.0.0`。保持单 worker，依赖统一维护在 `pyproject.toml`。

反代到子目录（如 `/PrismTune/`）时，反代应当剥离该前缀后转发 HTTP 与 WebSocket，建议将 `/PrismTune` 重定向到 `/PrismTune/`。应用默认使用相对 URL，需要 FastAPI 文档等框架功能生成带前缀的 URL 时，可添加 Uvicorn 参数 `--root-path /PrismTune`。

## 测试

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m unittest discover -s tests -t . -v
```

在 WSL 中可直接调用 Windows 解释器，例如 `/mnt/e/.../envs/PrismTune/python.exe -m unittest discover -s tests -t . -v`。

## 图像 IO 与预览

- 解码 `prismtune.image.io.decode_image(data: bytes)`：支持单帧 JPEG、PNG（1/2/4/8 位）与 WebP，输出 `(H, W, 3)`、`float32`、sRGB 编码、`[0, 1]` 的独立数组。
  - 原图上限：压缩数据 50 MiB；全图 48,000,000 像素且单轴不超过 16,384 像素，在解码像素前按文件头检查。
  - 先按 EXIF Orientation 校正方向；嵌入 RGB / Gray ICC Profile 时经 Pillow ImageCms 转换到 sRGB，无 Profile 视为 sRGB；Profile 无效、颜色空间不受支持或与图像模式不匹配时报错，不静默忽略。
  - RGBA、LA、调色板透明以及 PNG 颜色键透明统一在白色背景上合成为 RGB。
  - 拒绝的输入：空数据、非 `bytes`、损坏或截断的数据、BMP / GIF 等其他格式、多帧图像、CMYK 等颜色模式、16 位 PNG；均抛出 `ValueError`（类型错误为 `TypeError`）。
- 编码 `encode_image(image, format, *, quality, lossless)`：PNG、JPEG（别名 JPG）、WebP，按 `np.rint(image * 255)` 量化到 8 位，不写入 EXIF 与 ICC。PNG 与无损 WebP 精确保留量化后的 RGB8；WebP 单轴最多 16,383 像素，更大的图请用 PNG 或 JPEG。
- 预览 `prismtune.image.preview.prepare_preview_source(source, *, max_width=1280, max_height=1280)`：保持宽高比缩小，逐通道 float32 LANCZOS 重采样，不放大；已在限制内时返回精确副本。预览渲染直接复用 `render_image(preview_source, to_render_params(parameters))`，每次都从同一预览源开始。
- 预览与原图导出使用同一参数和同一管线，但降噪、锐化作用于像素邻域，缩小后的预览中效果的视觉强度与原图不同，两者不保证逐像素一致。

演示脚本（输出写到指定目录，不覆盖输入）：

```powershell
.\.venv\Scripts\python.exe scripts\demo_preview.py --synthetic --output-dir out\preview
.\.venv\Scripts\python.exe scripts\demo_image_io.py input.jpg out\result.png --format PNG --exposure 0.5 --sharpening 0.3
```

## 代码与协作约定

- 后端位于 `prismtune/`；前端按 `styles/`、`scripts/` 分离，使用原生 ESM 与 `modulepreload`。
- 请求与业务逻辑和 DOM 更新分离；优先使用语义化标签，适度使用 class / id。
- 未实现的功能明确禁用，不用模拟数据或 CSS 滤镜冒充实际处理结果。
- 优先复用现有库，按需增加模块和依赖；测试聚焦模块边界与不变量，不引入 pytest。
- 使用简明中文注释，保持小粒度变更；不提交照片、运行数据、密钥或个人信息。