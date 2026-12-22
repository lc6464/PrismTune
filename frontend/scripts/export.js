import { downloadExport } from "./images.js";

const exportButton = /** @type {HTMLButtonElement} */ (document.querySelector("#export-image"));
const cancelExportButton = /** @type {HTMLButtonElement} */ (document.querySelector("#cancel-export"));
const exportStatus = document.querySelector("#export-status");
const exportDialog = /** @type {HTMLDialogElement} */ (document.querySelector("#export-dialog"));
const exportForm = /** @type {HTMLFormElement} */ (document.querySelector("#export-form"));
const exportFormat = /** @type {HTMLSelectElement} */ (document.querySelector("#export-format"));
const exportBitDepthField = document.querySelector("#export-bit-depth-field");
const exportBitDepth = /** @type {HTMLSelectElement} */ (document.querySelector("#export-bit-depth"));
const exportLosslessField = document.querySelector("#export-lossless-field");
const exportLossless = /** @type {HTMLInputElement} */ (document.querySelector("#export-lossless"));
const exportQualityField = document.querySelector("#export-quality-field");
const exportQuality = /** @type {HTMLInputElement} */ (document.querySelector("#export-quality"));
const exportBitDepthHint = document.querySelector("#export-bit-depth-hint");
const exportViewNotice = document.querySelector("#export-view-notice");
const exportCancel = /** @type {HTMLButtonElement} */ (document.querySelector("#export-cancel"));
const exportQualityLabel = document.querySelector("#export-quality-label");

/**
 * 触发浏览器下载并释放附件占用的对象 URL
 * @param {Blob} blob - 导出的图像
 * @param {string} filename - 下载文件名
 */
function downloadImage(blob, filename) {
	const link = document.createElement("a");
	const url = URL.createObjectURL(blob);
	try {
		link.href = url;
		link.download = filename;
		link.click();
	} finally {
		// 等待浏览器接管下载后再释放对象 URL
		setTimeout(() => URL.revokeObjectURL(url), 1000);
	}
}

/**
 * 绑定导出弹窗，按用户确认的项目与版本跟踪下载
 * @param {{connection: import("./socket.js").SocketConnection, canExport: () => boolean, getMode: () => string, onStateChange: () => void}} actions
 */
export function initializeExport({ connection, canExport, getMode, onStateChange }) {
	/** @type {import("./project.js").ProjectSnapshot | null} */
	let currentProject = null;
	/** @type {{projectId: string, revision: number, extension: string, id: string | null, cancelling: boolean, download: AbortController | null} | null} */
	let active = null;
	/** @type {Record<string, import("./images.js").ExportFormat> | null} */
	let formats = null;

	/** 同步导出和取消按钮的可用状态 */
	function updateButtons() {
		const exporting = active !== null;
		exportButton.disabled = exporting || !canExport();
		exportButton.textContent = active?.download ? "正在下载" : exporting ? "正在导出" : "导出图像";
		cancelExportButton.hidden = !exporting;
		cancelExportButton.disabled = !active?.id || active.cancelling;
		cancelExportButton.textContent = active?.download ? "取消下载" : "取消导出";
	}

	/** 根据实际输出位深提示量化和精度限制 */
	function updateDepthHint() {
		const source = currentProject?.source_image.bit_depth ?? 8;
		const depth = Number(exportBitDepth.value);
		if (source > depth) {
			exportBitDepthHint.textContent = `原图为 ${source} 位，导出时将量化为 ${depth} 位`;
		} else if (source < depth) {
			exportBitDepthHint.textContent = `原图为 ${source} 位，选择 ${depth} 位无法恢复已丢失的细节`;
		} else {
			exportBitDepthHint.textContent = `按原图分辨率以 ${depth} 位输出`;
		}
	}

	/** WebP 无损模式下质量参数控制压缩工作量 */
	function updateQualityLabel() {
		exportQualityLabel.textContent = !exportLossless.disabled && exportLossless.checked
			? "压缩工作量" : "压缩质量";
	}

	/** 按所选格式匹配原图位深，优先选择能保留原始精度的最低位深 */
	function updateFormatFields() {
		const info = formats[exportFormat.value];
		const depths = info.bit_depths;
		const sourceDepth = currentProject.source_image.bit_depth;
		exportBitDepth.replaceChildren(...depths.map(value => new Option(`${value} 位`, String(value))));
		exportBitDepth.value = String(depths.find(value => value >= sourceDepth) ?? Math.max(...depths));
		exportBitDepthField.hidden = exportBitDepth.disabled = info.bit_depths.length === 1;
		exportLosslessField.hidden = exportLossless.disabled = !info.accepts_lossless_option;
		exportQualityField.hidden = exportQuality.disabled = info.default_quality === null;
		exportQuality.placeholder = String(info.default_quality ?? "默认");
		updateQualityLabel();
		updateDepthHint();
	}

	/** 优先沿用原图格式，缺少对应编码器时优先保留原图位深 */
	function prepareExport() {
		const { source_format, source_image } = currentProject;
		if (formats[source_format]) {
			exportFormat.value = source_format;
		} else {
			const names = Object.keys(formats);
			exportFormat.value = names.find(name =>
				formats[name].bit_depths.some(depth => depth >= source_image.bit_depth)
			) ?? names[0];
		}
		exportQuality.value = "";
		exportLossless.checked = false;
		updateFormatFields();
	}

	/**
	 * 按本次连接的编码能力重建格式选项，重连后需重新确认导出
	 * @param {Record<string, import("./images.js").ExportFormat>} available
	 */
	function updateFormats(available) {
		if (exportDialog.open) {
			exportDialog.close();
		}
		formats = available;
		exportFormat.replaceChildren(...Object.entries(formats).map(([name, info]) => new Option(info.display_name, name)));
	}

	exportFormat.addEventListener("change", () => {
		exportQuality.value = "";
		updateFormatFields();
	});
	exportBitDepth.addEventListener("change", updateDepthHint);
	exportLossless.addEventListener("change", updateQualityLabel);

	exportButton.addEventListener("click", () => {
		if (active || !currentProject || !canExport()) {
			return;
		}
		prepareExport();
		exportViewNotice.hidden = getMode() === "result";
		exportViewNotice.textContent = `导出使用当前编辑结果（版本 r${currentProject.parameters.revision}）`;
		exportDialog.showModal();
	});

	exportCancel.addEventListener("click", () => exportDialog.close());

	/**
	 * 结束本次等待或下载，恢复操作按钮
	 * @param {string} message - 导出结果提示
	 * @param {boolean} failed - 是否以错误样式展示
	 */
	function finish(message, failed = false) {
		active = null;
		exportStatus.textContent = message;
		if (failed) {
			exportStatus.setAttribute("data-error", "");
		}
		onStateChange();
	}

	/**
	 * 处理受理响应与后续推送，缓存命中时直接开始下载
	 * @param {{status: string, message?: string}} result - 本次导出的状态
	 */
	async function updateExport(result) {
		const task = active;
		if (!task || task.cancelling || task.download) {
			return;
		}
		if (result.status === "failed") {
			finish(result.message, true);
			return;
		}
		if (result.status !== "completed") {
			const label = result.status === "queued" ? "等待导出" : "正在按原图分辨率导出";
			exportStatus.textContent = `${label}（版本 r${task.revision}）`;
			updateButtons();
			return;
		}

		// 共享附件只包含图像数据，版本号始终取自本次确认的快照
		task.download = new AbortController();
		onStateChange();
		const filename = `prismtune-${task.projectId.slice(0, 8)}-r${task.revision}.${task.extension}`;
		exportStatus.textContent = `正在下载 ${filename}`;
		try {
			const blob = await downloadExport(task.projectId, task.id, task.download.signal);
			if (task === active) {
				downloadImage(blob, filename);
				finish(`已开始下载 ${filename}`);
			}
		} catch (error) {
			if (task === active) {
				finish(error instanceof TypeError ? "下载中断，请检查服务连接" : error.message, true);
			}
		}
	}

	connection.addEventListener("message", event => {
		const message = /** @type {MessageEvent} */ (event).data;
		if (message.event === "export.updated" && active?.id === message.payload.export_id) {
			updateExport(message.payload);
		}
	});
	connection.addEventListener("statuschange", () => {
		// 断线后已受理的任务继续执行，独立的 HTTP 下载也可以继续
		if (active && !active.download) {
			finish("连接已断开，重连后可重新导出以复用结果", true);
		}
	});

	/** 计算阶段撤销本连接的等待，下载阶段仅中断 HTTP 请求 */
	async function cancelExport() {
		const task = active;
		if (!task?.id || task.cancelling) {
			return;
		}
		if (task.download) {
			task.download.abort();
			finish("已取消下载");
			return;
		}
		task.cancelling = true;
		updateButtons();
		try {
			await connection.request("export.cancel", { export_id: task.id });
		} catch (error) {
			// 任务恰好完成时仍按用户意愿放弃下载
			if (task === active && error.cause?.code !== "EXPORT_NOT_PENDING") {
				finish(error.message, true);
				return;
			}
		}
		if (task === active) {
			finish("已取消本次导出");
		}
	}

	cancelExportButton.addEventListener("click", cancelExport);
	document.addEventListener("keydown", event => {
		if (event.key === "Escape" && active) {
			event.preventDefault();
			cancelExport();
		}
	});

	exportForm.addEventListener("submit", async event => {
		event.preventDefault();
		if (!exportDialog.open || !currentProject || active || !canExport()) {
			return;
		}

		// 提交后继续编辑时，下载仍归属于提交时的参数版本
		const projectId = currentProject.project_id;
		const revision = currentProject.parameters.revision;
		const format = exportFormat.value;
		const info = formats[format];

		// 仅提交适用的选项，质量留空时沿用编码器默认值
		const request = { project_id: projectId, expected_revision: revision, format };
		if (!exportBitDepth.disabled) {
			request.bit_depth = Number(exportBitDepth.value);
		}
		if (!exportQuality.disabled && exportQuality.value !== "") {
			request.quality = Number(exportQuality.value);
		}
		if (!exportLossless.disabled) {
			request.lossless = exportLossless.checked;
		}
		exportDialog.close();
		const task = { projectId, revision, extension: info.extension, id: null, cancelling: false, download: null };
		active = task;
		onStateChange();
		exportStatus.removeAttribute("data-error");
		exportStatus.textContent = `正在提交导出请求（版本 r${revision}）`;
		try {
			const result = await connection.request("export.start", request);
			if (active === task) {
				task.id = result.export_id;
				updateExport(result);
			}
		} catch (error) {
			if (active === task) {
				finish(error.message, true);
			}
		}
	});

	/**
	 * 项目或版本变化时关闭待确认的弹窗，已开始的下载继续使用原版本
	 * @param {import("./project.js").ProjectSnapshot | null} project - 当前项目快照
	 */
	function updateProject(project) {
		const projectChanged = currentProject?.project_id !== project?.project_id;
		const revisionChanged = currentProject?.parameters.revision !== project?.parameters.revision;
		currentProject = project;
		if (projectChanged && !active) {
			exportStatus.removeAttribute("data-error");
			exportStatus.textContent = "";
		}
		if (exportDialog.open && (projectChanged || revisionChanged)) {
			exportDialog.close();
			exportStatus.removeAttribute("data-error");
			exportStatus.textContent = "项目或参数已变化，请重新确认后再导出";
		}
		updateButtons();
	}

	return { updateButtons, updateFormats, updateProject, isExporting: () => active !== null && !active.download };
}