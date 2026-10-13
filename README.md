# PrismTune
数字图像处理课程设计：基于确定性图像分析与视觉 Agent 的非破坏性全局图像增强工具，支持参数建议、自然语言调节与跨设备同步。

设计与分工见 [项目计划](PROJECT_PLAN.md)。

## 开发环境

Python 3.12+，在仓库根目录使用 PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m uvicorn prismtune.app:app --host localhost --port 6127 --reload
```

访问 `http://localhost:6127/`；局域网联调使用 `--host 0.0.0.0`。保持单 worker，依赖统一维护在 `pyproject.toml`。

## 代码与协作约定

- 后端位于 `prismtune/`；前端按 `styles/`、`scripts/` 分离，使用原生 ESM 与 `modulepreload`。
- 请求与业务逻辑和 DOM 更新分离；优先使用语义化标签，适度使用 class / id。
- 未实现的功能明确禁用，不用模拟数据或 CSS 滤镜冒充实际处理结果。
- 优先复用现有库，按需增加模块和依赖；测试聚焦模块边界与不变量，不引入 pytest。
- 使用简明中文注释，保持小粒度变更；不提交照片、运行数据、密钥或个人信息。