import { exportProjectImage, supportsHeicExport } from "./images.js";

const exportButton = /** @type {HTMLButtonElement} */ (document.querySelector("#export-image"));
const cancelExportButton = /** @type {HTMLButtonElement} */ (document.querySelector("#cancel-export"));
const exportStatus = document.querySelector("#export-status");
const exportDialog = /** @type {HTMLDialogElement} */ (document.querySelector("#export-dialog"));
const exportForm = /** @type {HTMLFormElement} */ (document.querySelector("#export-form"));
const exportFormat = /** @type {HTMLSelectElement} */ (document.querySelector("#export-format"));
const exportPngDepthField = document.querySelector("#export-png-depth-field");
const exportPngDepth = /** @type {HTMLSelectElement} */ (document.querySelector("#export-png-depth"));
const exportLosslessField = document.querySelector("#export-lossless-field");
const exportLossless = /** @type {HTMLInputElement} */ (document.querySelector("#export-lossless"));
const exportQualityField = document.querySelector("#export-quality-field");
const exportQuality = /** @type {HTMLInputElement} */ (document.querySelector("#export-quality"));
const exportBitDepthHint = document.querySelector("#export-bit-depth-hint");
const exportViewNotice = document.querySelector("#export-view-notice");
const exportHeicHint = document.querySelector("#export-heic-hint");
const exportCancel = /** @type {HTMLButtonElement} */ (document.querySelector("#export-cancel"));
const exportConfirm = /** @type {HTMLButtonElement} */ (document.querySelector("#export-confirm"));
const heicOption = /** @type {HTMLOptionElement} */ (exportFormat.querySelector('option[value="HEIC"]'));

const DEFAULT_QUALITIES = { JPEG: 92, WEBP: 80, HEIC: 85 };

/**
 * 从表单读取所选格式适用的编码参数
 * @param {number} revision - 用户确认的项目版本
 * @returns {import("./images.js").ExportRequest}
 */
function readExportRequest(revision) {
	const format = exportFormat.value;
	if (format === "PNG") {
		return { revision, format, png_bit_depth: Number(exportPngDepth.value) };
	}

	// 质量范围由表单约束，WebP 无损模式下该值控制编码开销
	const quality = Number(exportQuality.value);
	if (format === "WEBP") {
		return { revision, format, quality, lossless: exportLossless.checked };
	}
	return { revision, format, quality };
}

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
	/** @type {"pending" | "available" | "unavailable" | "failed"} */
	let heicState = "pending";

	/** 同步导出和取消按钮的可用状态 */
	function updateButtons() {
		const exporting = activeDownload !== null;
		exportButton.disabled = exporting || !canExport();
		exportButton.textContent = exporting ? "正在导出" : "导出图像";
		cancelExportButton.hidden = !exporting;
		cancelExportButton.disabled = !exporting;
	}

	/** 按所选格式更新编码选项及输出位深提示 */
	function updateFormatFields() {
		const format = exportFormat.value;
		const isPng = format === "PNG";
		const isWebp = format === "WEBP";
		exportPngDepthField.hidden = !isPng;
		exportPngDepth.disabled = !isPng;
		exportLosslessField.hidden = !isWebp;
		exportLossless.disabled = !isWebp;
		exportQualityField.hidden = isPng;
		exportQuality.disabled = isPng;
		exportConfirm.disabled = format === "HEIC" && heicState !== "available";

		const sourceDepth = currentProject?.source_image.bit_depth ?? 8;
		const outputDepth = isPng ? Number(exportPngDepth.value) : 8;
		if (sourceDepth > 8 && outputDepth === 8) {
			exportBitDepthHint.textContent = `原图为 ${sourceDepth} 位，导出时将量化为 8 位`;
		} else if (sourceDepth === 8 && outputDepth === 16) {
			exportBitDepthHint.textContent = "原图为 8 位，选择 16 位 PNG 无法恢复已丢失的细节";
		} else {
			exportBitDepthHint.textContent = `按原图分辨率以 ${outputDepth} 位输出`;
		}
	}

	/** 查询 HEIC 编码支持并保留用户已选择的格式 */
	async function checkHeicSupport() {
		heicState = "pending";
		heicOption.disabled = true;
		exportHeicHint.hidden = false;
		exportHeicHint.textContent = "正在检查 HEIC 编码支持";
		try {
			const supported = await supportsHeicExport();
			heicState = supported ? "available" : "unavailable";
			heicOption.disabled = !supported;
			exportHeicHint.hidden = supported;
			if (!supported) {
				exportHeicHint.textContent = "当前服务端不支持 HEIC，请选择其他格式";
			}
		} catch {
			heicState = "failed";
			exportHeicHint.textContent = "无法确认 HEIC 支持，请选择其他格式或重新打开弹窗重试";
		}
		updateFormatFields();
	}

	exportFormat.addEventListener("change", () => {
		const preset = DEFAULT_QUALITIES[exportFormat.value];
		if (preset !== undefined) {
			exportQuality.value = String(preset);
		}
		updateFormatFields();
	});
	exportPngDepth.addEventListener("change", updateFormatFields);

	exportButton.addEventListener("click", () => {
		if (activeDownload || !currentProject || !canExport()) {
			return;
		}
		if (heicState === "failed") {
			checkHeicSupport();
		}

		// 高位深原图默认使用 16 位 PNG，避免沿用上一次的 8 位格式
		if (currentProject.source_image.bit_depth > 8) {
			exportFormat.value = "PNG";
			exportPngDepth.value = "16";
		} else if (exportFormat.value === "PNG") {
			exportPngDepth.value = "8";
		}
		exportViewNotice.hidden = getMode() === "result";
		exportViewNotice.textContent = `导出使用当前编辑结果（版本 r${currentProject.parameters.revision}）`;
		updateFormatFields();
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
		const request = readExportRequest(revision);
		exportDialog.close();
		const controller = new AbortController();
		activeDownload = controller;
		onStateChange();
		exportStatus.removeAttribute("data-error");
		exportStatus.textContent = `正在按原图分辨率导出（版本 r${revision}）…`;

		try {
			const { blob, filename } = await exportProjectImage(projectId, request, controller.signal);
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

	checkHeicSupport();
	return { updateButtons, updateProject, isExporting: () => activeDownload !== null };
}