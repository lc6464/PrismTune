"""PrismTune 参数协议与正式渲染安全边界。

本模块只保存标量常量，不依赖模型、图像算法、会话或通信层，是共享参数边界的
唯一来源。算法实验入口仍保留各自的数学合法性校验；这里的渲染上限只约束正式
渲染请求，避免无界的邻域或卷积资源消耗。
"""

# 用户参数范围：上下限均为闭区间，由 ImageParameters 与 RenderParams 共用。
EXPOSURE_MIN = -3.0
EXPOSURE_MAX = 3.0
GAMMA_MIN = 0.25
GAMMA_MAX = 4.0
DENOISING_MIN = 0.0
DENOISING_MAX = 1.0
SHARPENING_MIN = 0.0
SHARPENING_MAX = 1.0

# 正式渲染安全上限，均为闭区间上界。下界由算法数学约束决定：
# radius 与 amount 允许取 0（闭区间），sigma 必须严格大于 0（开区间）。
# 这些上限尚未经过系统性能实验，独立算法实验可以使用更宽的输入范围。
RENDER_RADIUS_MAX = 8
RENDER_SIGMA_SPACE_MAX = 8.0
RENDER_SIGMA_COLOR_MAX = 1.0
RENDER_GAUSSIAN_SIGMA_MAX = 8.0
RENDER_UNSHARP_AMOUNT_MAX = 3.0

# 第一阶段用户强度到算法参数的确定性映射，均为暂定工程值。
# 降噪 0.5 对应 scripts/evaluate_noise.py 的实验配置 sigma_color=0.1；
# 锐化 0.25 对应 SharpenParams 原默认值 amount=0.5。
MAPPED_DENOISE_RADIUS = 2
MAPPED_DENOISE_SIGMA_SPACE = 2.0
MAPPED_DENOISE_SIGMA_COLOR_SCALE = 0.2
MAPPED_DENOISE_SIGMA_COLOR_FLOOR = 0.001
MAPPED_SHARPEN_SIGMA = 1.0
MAPPED_SHARPEN_AMOUNT_SCALE = 2.0
