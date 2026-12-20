/**
 * @typedef {Object} ColorMetrics 编码 sRGB 通道、HSV 饱和度与 D65 Lab 样本统计
 * @property {number[]} rgb_mean
 * @property {[number[], number[], number[]]} rgb_histogram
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
const caption = content.querySelector("figcaption");
const list = content.querySelector("dl");
const view = document.querySelector(".analysis select");

/** @type {ImageMetrics | null} */
let currentMetrics = null;

/**
 * 按设备像素列计算柱高，多个区间落在同一列时保留最高峰
 * @param {number[]} counts - 各区间的像素数
 * @param {number} peak - 当前直方图所有通道的最大计数
 */
function histogramHeights(counts, peak) {
	const heights = new Uint32Array(canvas.width);
	const step = canvas.width / counts.length;
	counts.forEach((count, index) => {
		const left = Math.floor(index * step);
		const right = Math.max(left + 1, Math.floor((index + 1) * step));
		const height = Math.ceil(count / peak * canvas.height);
		for (let x = left; x < right; x++) {
			heights[x] = Math.max(heights[x], height);
		}
	});
	return heights;
}

/** 按所选指标绘制灰度直方图或叠加的 RGB 通道直方图 */
function drawHistogram() {
	if (!currentMetrics || !canvas.clientWidth || !canvas.clientHeight) {
		return;
	}

	// 按设备像素绘制，设置画布尺寸时同步清除旧图
	canvas.width = Math.round(canvas.clientWidth * window.devicePixelRatio);
	canvas.height = Math.round(canvas.clientHeight * window.devicePixelRatio);
	const context = canvas.getContext("2d");
	const color = view.value === "color";
	const histograms = color ? currentMetrics.color.rgb_histogram : [currentMetrics.brightness.luma_histogram];
	const colors = color ? ["#ff0000", "#00ff00", "#0000ff"] : [getComputedStyle(canvas).color];
	caption.textContent = color ? "RGB 直方图" : "灰度直方图";

	// 填充与轮廓分别叠加三原色，保持轮廓颜色独立于下方的填充
	const outline = color ? new OffscreenCanvas(canvas.width, canvas.height).getContext("2d") : null;
	if (outline) {
		context.globalCompositeOperation = "lighter";
		context.globalAlpha = 0.5;
		outline.globalCompositeOperation = "lighter";
	}

	// 三个通道共用纵轴，保留相同像素数对应的柱高
	const peak = Math.max(...histograms.map(counts => Math.max(...counts)));
	histograms.forEach((counts, channel) => {
		const heights = histogramHeights(counts, peak);
		context.fillStyle = colors[channel];
		context.beginPath();
		outline?.beginPath();
		heights.forEach((height, x) => {
			if (!height) {
				return;
			}
			const top = canvas.height - height;
			context.rect(x, top, 1, height);
			if (outline) {
				// 每列描出顶部一个像素，左右任一侧露出的部分沿柱内侧向下延伸
				const neighbor = Math.min(heights[x - 1] ?? 0, heights[x + 1] ?? 0);
				outline.rect(x, top, 1, Math.max(1, height - neighbor));
			}
		});
		context.fill();
		if (outline) {
			outline.fillStyle = colors[channel];
			outline.fill();
		}
	});

	if (outline) {
		context.globalCompositeOperation = "source-over";
		context.globalAlpha = 1;
		context.drawImage(outline.canvas, 0, 0);
	}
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

/** 按选中的统计类型更新指标列表与直方图 */
function updateAnalysis() {
	list.replaceChildren();
	if (!currentMetrics) {
		canvas.width = 0;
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
	drawHistogram();
}

view.addEventListener("change", updateAnalysis);

/**
 * 展示当前预览的直方图与所选指标
 * @param {ImageMetrics | null} metrics - 预览尚未载入时传入 null
 */
export function showAnalysis(metrics) {
	currentMetrics = metrics;
	placeholder.hidden = !!metrics;
	content.hidden = !metrics;
	updateAnalysis();
}