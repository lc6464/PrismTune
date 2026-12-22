import { exportProjectImage, getExportFormats } from "./images.js";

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
const exportFormatsHint = document.querySelector("#export-formats-hint");
const exportCancel = /** @type {HTMLButtonElement} */ (document.querySelector("#export-cancel"));
const exportConfirm = /** @type {HTMLButtonElement} */ (document.querySelector("#export-confirm"));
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
 * @param {{canExport: () => boolean, getMode: () => string, onStateChange: () => void}} actions
 */
export function initializeExport({ canExport, getMode, onStateChange }) {
	/** @type {import("./project.js").ProjectSnapshot | null} */
	let currentProject = null;
	/** @type {AbortController | null} */
	let activeDownload = null;
	/** @type {Record<string, import("./images.js").ExportFormat> | null} */
	let formats = null;
	let loadingFormats = false;

	/** 同步导出和取消按钮的可用状态 */
	function updateButtons() {
		const exporting = activeDownload !== null;
		exportButton.disabled = exporting || !canExport();
		exportButton.textContent = exporting ? "正在导出" : "导出图像";
		cancelExportButton.hidden = !exporting;
		cancelExportButton.disabled = !exporting;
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

	/** 首次打开时加载格式，关闭并重开弹窗时复用正在进行的查询 */
	async function loadFormats() {
		loadingFormats = true;
		exportFormatsHint.textContent = "正在查询可用格式";
		try {
			formats = await getExportFormats();
		} catch {
			exportFormatsHint.textContent = "无法获取导出格式，请重新打开弹窗重试";
			return;
		} finally {
			loadingFormats = false;
		}

		exportFormat.replaceChildren(...Object.entries(formats).map(([name, info]) => new Option(info.display_name, name)));
		exportFormatsHint.hidden = true;
		exportFormat.disabled = exportConfirm.disabled = false;
		if (exportDialog.open) {
			prepareExport();
		}
	}

	exportFormat.addEventListener("change", () => {
		exportQuality.value = "";
		updateFormatFields();
	});
	exportBitDepth.addEventListener("change", updateDepthHint);
	exportLossless.addEventListener("change", updateQualityLabel);

	exportButton.addEventListener("click", () => {
		if (activeDownload || !currentProject || !canExport()) {
			return;
		}
		if (formats) {
			prepareExport();
		} else if (!loadingFormats) {
			loadFormats();
		}
		exportViewNotice.hidden = getMode() === "result";
		exportViewNotice.textContent = `导出使用当前编辑结果（版本 r${currentProject.parameters.revision}）`;
		exportDialog.showModal();
	});

	exportCancel.addEventListener("click", () => exportDialog.close());
	cancelExportButton.addEventListener("click", () => activeDownload?.abort());
	document.addEventListener("keydown", event => {
		if (event.key === "Escape" && activeDownload) {
			event.preventDefault();
			activeDownload.abort();
		}
	});

	exportForm.addEventListener("submit", async event => {
		event.preventDefault();
		if (!exportDialog.open || !currentProject || activeDownload || !canExport() || exportConfirm.disabled) {
			return;
		}

		// 提交后继续编辑时，下载仍归属于提交时的参数版本
		const projectId = currentProject.project_id;
		const revision = currentProject.parameters.revision;
		const format = exportFormat.value;
		const info = formats[format];

		// 仅提交适用的选项，质量留空时沿用编码器默认值
		/** @type {import("./images.js").ExportRequest} */
		const request = { revision, format };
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
		const controller = new AbortController();
		activeDownload = controller;
		onStateChange();
		exportStatus.removeAttribute("data-error");
		exportStatus.textContent = `正在按原图分辨率导出（版本 r${revision}）…`;

		try {
			const { blob, filename } = await exportProjectImage(projectId, request, info.extension, controller.signal);
			controller.signal.throwIfAborted();
			downloadImage(blob, filename);
			exportStatus.textContent = `已开始下载 ${filename}（版本 r${revision}）`;
		} catch (error) {
			// 切换项目后，旧请求的结束通知由新项目状态取代
			if (activeDownload !== controller) {
				return;
			}
			if (controller.signal.aborted) {
				exportStatus.textContent = "已取消下载，服务端可能仍在处理，请稍后重试";
			} else {
				exportStatus.setAttribute("data-error", "");
				exportStatus.textContent = error instanceof TypeError ? "导出中断，请检查服务连接" : error.message;
			}
		} finally {
			if (activeDownload === controller) {
				activeDownload = null;
				onStateChange();
			}
		}
	});

	/**
	 * 切换项目时中止旧下载，待确认的版本变化时关闭弹窗
	 * @param {import("./project.js").ProjectSnapshot | null} project - 当前项目快照
	 */
	function updateProject(project) {
		const projectChanged = currentProject?.project_id !== project?.project_id;
		const revisionChanged = currentProject?.parameters.revision !== project?.parameters.revision;
		currentProject = project;
		if (projectChanged) {
			activeDownload?.abort();
			activeDownload = null;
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

	return { updateButtons, updateProject, isExporting: () => activeDownload !== null };
}