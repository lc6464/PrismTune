/**
 * @typedef {Object} ImageMetrics 当前预览的确定性指标
 * @property {{luma_mean: number, luma_median: number, luma_p5: number, luma_p95: number, luma_histogram: number[], luma_black_pixel_ratio: number, luma_white_pixel_ratio: number}} brightness
 * @property {{luma_std: number, luma_percentile_span: number}} contrast
 * @property {{flat_region_ratio: number, estimated_luma_noise_std: number | null, is_reliable: boolean}} noise
 * @property {{luma_gradient_magnitude_mean: number, luma_laplacian_variance: number}} sharpness
 */

const placeholder = document.querySelector(".analysis>p");
const content = document.querySelector(".analysis-content");
const canvas = content.querySelector("canvas");
const list = content.querySelector("dl");

/** @type {number[] | null} */
let histogram = null;

/** 按当前画布尺寸和最高区间的像素数绘制灰度直方图 */
function drawHistogram() {
	if (!histogram || !canvas.clientWidth || !canvas.clientHeight) {
		return;
	}

	// 按设备像素绘制，设置画布尺寸时同步清除旧图
	canvas.width = Math.round(canvas.clientWidth * window.devicePixelRatio);
	canvas.height = Math.round(canvas.clientHeight * window.devicePixelRatio);
	const context = canvas.getContext("2d");
	context.fillStyle = getComputedStyle(canvas).color;
	const peak = Math.max(...histogram);
	const step = canvas.width / histogram.length;
	histogram.forEach((count, index) => {
		if (!count) {
			return;
		}
		// 窄面板中多个灰度区间可能落在同一列，保留该列的最高峰
		const left = Math.floor(index * step);
		const width = Math.max(1, Math.floor((index + 1) * step) - left);
		const height = Math.ceil(count / peak * canvas.height);
		context.fillRect(left, canvas.height - height, width, height);
	});
}

new ResizeObserver(drawHistogram).observe(canvas);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", drawHistogram);

/**
 * 将像素占比显示为百分数
 * @param {number} ratio - 像素占比
 */
function percentage(ratio) {
	return ratio > 0 && ratio < 0.0001 ? "<0.01%" : `${(ratio * 100).toFixed(2)}%`;
}

/**
 * 展示与当前预览对应的灰度分布和指标
 * @param {ImageMetrics | null} metrics - 预览尚未载入时传入 null
 */
export function showAnalysis(metrics) {
	placeholder.hidden = !!metrics;
	content.hidden = !metrics;
	list.replaceChildren();
	if (!metrics) {
		histogram = null;
		canvas.width = 0;
		return;
	}

	const { brightness, contrast, noise, sharpness } = metrics;
	histogram = brightness.luma_histogram;
	drawHistogram();

	// 端点占比只统计灰度恰好为 0 或 1 的像素，首尾区间还包含相邻灰度
	/** @type {[string, number | string][]} */
	const values = [
		["灰度均值", brightness.luma_mean],
		["灰度中位数", brightness.luma_median],
		["灰度标准差", contrast.luma_std],
		["灰度 P5", brightness.luma_p5],
		["灰度 P95", brightness.luma_p95],
		["P95 − P5", contrast.luma_percentile_span],
		["黑端点占比", percentage(brightness.luma_black_pixel_ratio)],
		["白端点占比", percentage(brightness.luma_white_pixel_ratio)],
		["平坦区域占比", percentage(noise.flat_region_ratio)],
		["噪声标准差估计", noise.is_reliable && noise.estimated_luma_noise_std !== null ? noise.estimated_luma_noise_std : "无法可靠估计"],
		["平均梯度幅值", sharpness.luma_gradient_magnitude_mean],
		["Laplacian 方差", sharpness.luma_laplacian_variance],
	];
	for (const [label, value] of values) {
		const item = document.createElement("div");
		const term = document.createElement("dt");
		const description = document.createElement("dd");
		term.textContent = label;
		description.textContent = typeof value === "number" ? value.toFixed(4) : value;
		item.append(term, description);
		list.append(item);
	}
}