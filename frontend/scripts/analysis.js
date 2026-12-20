/**
 * @typedef {Object} ColorMetrics 编码 sRGB 通道、HSV 饱和度与 D65 Lab 样本统计
 * @property {number[]} rgb_mean
 * @property {number[]} rgb_zero_ratio
 * @property {number[]} rgb_one_ratio
 * @property {number} saturation_mean
 * @property {number} low_saturation_ratio
 * @property {number} high_saturation_ratio
 * @property {number[]} lab_mean
 * @property {number} neutral_sample_ratio
 * @property {number[] | null} neutral_ab_mean
 */

/**
 * @typedef {Object} ImageMetrics 当前预览的确定性指标
 * @property {ColorMetrics} color
 * @property {{luma_mean: number, luma_median: number, luma_p5: number, luma_p95: number, luma_histogram: number[], luma_black_pixel_ratio: number, luma_white_pixel_ratio: number}} brightness
 * @property {{luma_std: number, luma_percentile_span: number}} contrast
 * @property {{flat_region_ratio: number, estimated_luma_noise_std: number | null, is_reliable: boolean}} noise
 * @property {{luma_gradient_magnitude_mean: number, luma_laplacian_variance: number}} sharpness
 */

const placeholder = document.querySelector(".analysis>p");
const content = document.querySelector(".analysis-content");
const canvas = content.querySelector("canvas");
const list = content.querySelector("dl");
const view = document.querySelector(".analysis select");

/** @type {ImageMetrics | null} */
let currentMetrics = null;

/** 按当前画布尺寸和最高区间的像素数绘制灰度直方图 */
function drawHistogram() {
	if (!currentMetrics || !canvas.clientWidth || !canvas.clientHeight) {
		return;
	}

	// 按设备像素绘制，设置画布尺寸时同步清除旧图
	canvas.width = Math.round(canvas.clientWidth * window.devicePixelRatio);
	canvas.height = Math.round(canvas.clientHeight * window.devicePixelRatio);
	const context = canvas.getContext("2d");
	context.fillStyle = getComputedStyle(canvas).color;
	const histogram = currentMetrics.brightness.luma_histogram;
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
 * 列出当前预览的灰度与细节指标
 * @param {ImageMetrics} metrics
 * @returns {[string, number | string][]}
 */
function lumaValues(metrics) {
	const { brightness, contrast, noise, sharpness } = metrics;

	// 端点占比只统计灰度恰好为 0 或 1 的像素，首尾区间还包含相邻灰度
	return [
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
}

/**
 * 列出当前预览的颜色指标，按 RGB 顺序排列各通道
 * @param {ColorMetrics} color
 * @returns {[string, number | string][]}
 */
function colorValues(color) {
	const channels = ["R", "G", "B"];
	/** @type {[string, number | string][]} */
	const values = [];
	channels.forEach((name, i) => values.push([name + " 均值", color.rgb_mean[i]]));
	channels.forEach((name, i) => values.push([name + " = 0 占比", percentage(color.rgb_zero_ratio[i])]));
	channels.forEach((name, i) => values.push([name + " = 1 占比", percentage(color.rgb_one_ratio[i])]));
	return [
		...values,
		["HSV 饱和度均值", color.saturation_mean],
		["S < 0.25", percentage(color.low_saturation_ratio)],
		["S ≥ 0.9", percentage(color.high_saturation_ratio)],
		["采样 L* 均值", color.lab_mean[0]],
		["采样 a* 均值", color.lab_mean[1]],
		["采样 b* 均值", color.lab_mean[2]],
		["近中性色占比", percentage(color.neutral_sample_ratio)],
		["近中性 a* 均值", color.neutral_ab_mean?.[0] ?? "样本不足"],
		["近中性 b* 均值", color.neutral_ab_mean?.[1] ?? "样本不足"],
	];
}

/** 按选中的统计类型更新指标列表 */
function updateValues() {
	list.replaceChildren();
	if (!currentMetrics) {
		return;
	}
	const values = view.value === "color" ? colorValues(currentMetrics.color) : lumaValues(currentMetrics);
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

view.addEventListener("change", updateValues);

/**
 * 展示当前预览的灰度直方图与所选指标
 * @param {ImageMetrics | null} metrics - 预览尚未载入时传入 null
 */
export function showAnalysis(metrics) {
	currentMetrics = metrics;
	placeholder.hidden = !!metrics;
	content.hidden = !metrics;
	updateValues();
	if (metrics) {
		drawHistogram();
	} else {
		canvas.width = 0;
	}
}