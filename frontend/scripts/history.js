const PARAMETER_LABELS = {
	exposure: "曝光",
	gamma: "Gamma",
	contrast: "对比度",
	denoising: "降噪",
	sharpening: "锐化",
};

/**
 * 格式化单个参数值用于历史变化说明
 * @param {string} name - 参数名
 * @param {number} value - 参数值
 * @returns {string}
 */
function formatParamValue(name, value) {
	const fixed = value.toFixed(2);
	if (name === "exposure" || name === "contrast") {
		return value > 0 ? `+${fixed}` : fixed;
	}
	return fixed;
}

/**
 * 比较相邻历史快照生成简短的中文参数变化摘要，不猜测操作来源
 * @param {Record<string, number>} previous - 前一项参数
 * @param {Record<string, number>} current - 当前项参数
 * @returns {string}
 */
function describeParameterDelta(previous, current) {
	const parts = [];
	for (const [key, label] of Object.entries(PARAMETER_LABELS)) {
		if (typeof current[key] === "number" && current[key] !== previous[key]) {
			parts.push(`${label} ${formatParamValue(key, current[key])}`);
		}
	}
	return parts.length > 0 ? parts.join("、") : "参数无变化";
}

/**
 * 按服务端权威快照渲染操作历史面板
 * @param {HTMLElement} container - 历史面板容器
 * @param {import("./project.js").ProjectSnapshot | null} project - 当前项目快照
 * @param {Readonly<Record<string, number>> | undefined} defaults - 参数控件加载的中性值
 */
export function renderHistoryPanel(container, project, defaults) {
	if (!project?.parameters?.history) {
		container.replaceChildren();
		const empty = document.createElement("p");
		empty.textContent = "未打开项目";
		container.append(empty);
		return;
	}

	const { baseline, entries, cursor } = project.parameters.history;
	const list = document.createElement("ol");
	list.className = "history-list";

	// 历史淘汰后的基线也可能恰好是中性参数，参数值无法证明记录来源。
	const neutral = defaults &&
		Object.keys(baseline.parameters).length === Object.keys(defaults).length &&
		Object.keys(defaults).every(key => baseline.parameters[key] === defaults[key]);
	const items = [
		{
			index: 0,
			id: baseline.id,
			title: "历史起点",
			summary: neutral
				? "中性参数"
				: describeParameterDelta(defaults ?? {}, baseline.parameters),
		},
	];

	let previousParams = baseline.parameters;
	for (let idx = 0; idx < entries.length; idx += 1) {
		const entry = entries[idx];
		items.push({
			index: idx + 1,
			id: entry.id,
			title: `记录 #${idx + 1}`,
			summary: describeParameterDelta(previousParams, entry.parameters),
		});
		previousParams = entry.parameters;
	}

	for (const item of items) {
		const li = document.createElement("li");
		li.className = "history-item";
		li.dataset.entryId = item.id;

		if (item.index === cursor) {
			li.dataset.state = "current";
			li.setAttribute("aria-current", "step");
		} else if (item.index < cursor) {
			li.dataset.state = "applied";
		} else {
			li.dataset.state = "redoable";
		}

		const row = document.createElement("div");
		row.className = "history-item-head";

		const title = document.createElement("span");
		title.className = "history-item-title";
		title.textContent = item.title;
		row.append(title);

		if (item.index === cursor) {
			const badge = document.createElement("span");
			badge.className = "history-badge";
			badge.textContent = "当前";
			row.append(badge);
		} else if (item.index > cursor) {
			const badge = document.createElement("span");
			badge.className = "history-badge";
			badge.textContent = "可重做";
			row.append(badge);
		}

		const summary = document.createElement("p");
		summary.className = "history-item-summary";
		summary.textContent = item.summary;

		li.append(row, summary);
		list.append(li);
	}

	const note = document.createElement("p");
	note.className = "history-note";
	note.textContent = `版本 r${project.parameters.revision}`;

	container.replaceChildren(list, note);
}
