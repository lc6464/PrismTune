import { exportProjectImage, fetchExportCapabilities } from "./images.js";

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
 * 绑定导出弹窗，按用户确认的项目与版本跟踪本次下载
 * @param {{canExport: () => boolean, getMode: () => string, onStateChange: () => void}} actions
 */
export function initializeExport({ canExport, getMode, onStateChange }) {
	let exporting = false;
	/** @type {"pending" | "available" | "unavailable" | "failed"} */
	let heicState = "pending";
	let exportRequestId = 0;
	/** @type {AbortController | null} */
	let exportAbortController = null;
	/** @type {{projectId: string, revision: number} | null} */
	let dialogSnapshot = null;
	/** @type {import("./project.js").ProjectSnapshot | null} */
	let currentProject = null;

	function updateButtons() {
		exportButton.disabled = exporting || !canExport();
		exportButton.textContent = exporting ? "正在导出" : "导出图像";
		cancelExportButton.hidden = !exporting;
		cancelExportButton.disabled = !exporting;
	}

	/** 按当前所选格式与原图位深同步导出选项可见性、禁用状态及位深提示 */
	function updateExportDialogFields() {
		const format = exportFormat.value;
		const isPng = format === "PNG";
		const isWebp = format === "WEBP";
		const needsQuality = !isPng;

		exportPngDepthField.hidden = !isPng;
		exportPngDepth.disabled = !isPng;
		exportLosslessField.hidden = !isWebp;
		exportLossless.disabled = !isWebp;
		exportQualityField.hidden = !needsQuality;
		exportQuality.disabled = !needsQuality;

		// 能力查询只能改变可选状态，不能代替用户选择另一种输出格式。
		heicOption.disabled = heicState !== "available";
		exportConfirm.disabled = format === "HEIC" && heicOption.disabled;
		exportHeicHint.hidden = !heicOption.disabled;
		if (heicState === "pending") {
			exportHeicHint.textContent = "正在检查 HEIC 编码支持";
		} else if (heicState === "failed") {
			exportHeicHint.textContent = "无法确认 HEIC 支持，请选择其他格式或重新打开弹窗重试";
		} else if (heicState === "unavailable") {
			exportHeicHint.textContent = "当前服务端不支持 HEIC，请选择其他格式";
		}

		const sourceBitDepth = currentProject?.source_image.bit_depth ?? 8;
		const outputBitDepth = isPng ? Number(exportPngDepth.value) : 8;
		if (sourceBitDepth > 8 && outputBitDepth === 8) {
			exportBitDepthHint.textContent = `原图为 ${sourceBitDepth} 位，当前格式将量化为 8 位输出`;
		} else if (sourceBitDepth <= 8 && outputBitDepth === 16) {
			exportBitDepthHint.textContent = `原图为 ${sourceBitDepth} 位，选择 16 位 PNG 不会恢复已丢失的细节`;
		} else if (sourceBitDepth > 8 && outputBitDepth === 16) {
			exportBitDepthHint.textContent = `原图为 ${sourceBitDepth} 位，将保留高位深精度输出 16 位 RGB PNG`;
		} else {
			exportBitDepthHint.textContent = "按原图分辨率以 8 位输出";
		}

		const viewingNonResult = getMode() !== "result";
		exportViewNotice.hidden = !viewingNonResult || !currentProject;
		if (viewingNonResult && currentProject) {
			exportViewNotice.textContent = `当前正在查看原图或对比视图，导出仍使用最新编辑结果（版本 r${currentProject.parameters.revision}）`;
		}
	}

	async function refreshExportCapabilities() {
		heicState = "pending";
		try {
			const capabilities = await fetchExportCapabilities();
			if (!Array.isArray(capabilities.formats)) {
				throw new Error("导出能力响应缺少格式列表");
			}
			heicState = capabilities.formats.includes("HEIF") ? "available" : "unavailable";
		} catch {
			heicState = "failed";
		}
		updateExportDialogFields();
	}

	/** 中止当前正在进行的浏览器导出请求 */
	function cancelActiveExport() {
		if (exporting && exportAbortController) {
			exportAbortController.abort();
		}
	}

	exportFormat.addEventListener("change", () => {
		const preset = DEFAULT_QUALITIES[exportFormat.value];
		if (preset !== undefined) {
			exportQuality.value = String(preset);
		}
		updateExportDialogFields();
	});
	exportPngDepth.addEventListener("change", updateExportDialogFields);

	exportButton.addEventListener("click", () => {
		if (exporting || !canExport()) {
			return;
		}
		if (heicState === "failed") {
			refreshExportCapabilities();
		}
		// 高位深原图每次打开弹窗默认选中 PNG 16 位，避免沿用上一次的 8 位格式
		if (currentProject.source_image.bit_depth > 8) {
			exportFormat.value = "PNG";
			exportPngDepth.value = "16";
		} else if (exportFormat.value === "PNG") {
			exportPngDepth.value = "8";
		}
		dialogSnapshot = {
			projectId: currentProject.project_id,
			revision: currentProject.parameters.revision,
		};
		updateExportDialogFields();
		exportDialog.showModal();
	});

	exportCancel.addEventListener("click", () => exportDialog.close());
	exportDialog.addEventListener("close", () => {
		if (!exportDialog.open) {
			dialogSnapshot = null;
		}
	});

	cancelExportButton.addEventListener("click", cancelActiveExport);
	document.addEventListener("keydown", event => {
		if (event.key === "Escape" && exporting && !exportDialog.open) {
			event.preventDefault();
			cancelActiveExport();
		}
	});


	exportForm.addEventListener("submit", async event => {
		event.preventDefault();
		if (exporting || !canExport()) {
			return;
		}

		const format = exportFormat.value;
		if (format === "HEIC" && heicState !== "available") {
			return;
		}
		const requestProjectId = currentProject.project_id;
		const sourceImage = currentProject.source_image;
		const requestRevision = currentProject.parameters.revision;
		/** @type {{revision: number, format: string, quality?: number, lossless?: boolean, png_bit_depth?: number}} */
		const payload = { revision: requestRevision, format };

		if (format === "PNG") {
			payload.png_bit_depth = Number(exportPngDepth.value);
		} else {
			const quality = Number(exportQuality.value);
			if (!Number.isInteger(quality) || quality < 1 || quality > 100) {
				exportStatus.setAttribute("data-error", "");
				exportStatus.textContent = "压缩质量必须是 1 到 100 的整数";
				return;
			}
			payload.quality = quality;
			if (format === "WEBP") {
				payload.lossless = exportLossless.checked;
			}
		}

		dialogSnapshot = null;
		exportDialog.close();

		const requestId = ++exportRequestId;
		const controller = new AbortController();
		exportAbortController = controller;
		exporting = true;
		onStateChange();
		exportStatus.removeAttribute("data-error");
		exportStatus.textContent = `正在按原图分辨率导出（版本 r${requestRevision}）...`;

		try {
			const { blob, filename } = await exportProjectImage(requestProjectId, payload, {
				sourceImage,
				signal: controller.signal,
			});
			// 项目切换或已被更新请求取代时丢弃旧响应，不触发下载也不改写当前状态
			if (requestId !== exportRequestId || currentProject?.project_id !== requestProjectId) {
				return;
			}
			controller.signal.throwIfAborted();
			const objectUrl = URL.createObjectURL(blob);
			const link = document.createElement("a");
			link.href = objectUrl;
			link.download = filename;
			document.body.append(link);
			link.click();
			link.remove();
			// 延迟释放对象 URL，确保浏览器已接管下载任务
			setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
			exportStatus.removeAttribute("data-error");
			exportStatus.textContent = `已触发下载：${filename}（版本 r${requestRevision}）`;
		} catch (error) {
			if (requestId !== exportRequestId || currentProject?.project_id !== requestProjectId) {
				return;
			}
			if (controller.signal.aborted) {
				exportStatus.removeAttribute("data-error");
				exportStatus.textContent = "已取消本次下载（服务端后台可能仍在处理，若立即重试遇 409 请稍后再试）";
			} else {
				exportStatus.setAttribute("data-error", "");
				exportStatus.textContent =
					error instanceof TypeError ? "导出中断，请检查服务连接" : error.message;
			}
		} finally {
			if (requestId === exportRequestId) {
				exportAbortController = null;
				exporting = false;
				onStateChange();
			}
		}
	});

	/** 同步项目快照，切换项目时丢弃旧请求，版本变化时要求重新确认 */
	function updateProject(project) {
		const projectChanged = currentProject?.project_id !== project?.project_id;
		currentProject = project;
		// 切换项目时中止旧项目的在途导出并清理旧状态
		if (projectChanged) {
			if (exportAbortController) {
				exportRequestId += 1;
				exportAbortController.abort();
				exportAbortController = null;
				exporting = false;
			}
			exportStatus.removeAttribute("data-error");
			exportStatus.textContent = "";
		}

		// 导出弹窗打开期间若项目切换或版本变化，关闭弹窗并提示重新确认，避免静默导出其他版本
		if (
			exportDialog.open &&
			dialogSnapshot &&
			(!project ||
				project.project_id !== dialogSnapshot.projectId ||
				project.parameters.revision !== dialogSnapshot.revision)
		) {
			dialogSnapshot = null;
			exportDialog.close();
			exportStatus.removeAttribute("data-error");
			exportStatus.textContent = "项目或参数已变化，请重新确认后再导出";
		}
		updateButtons();
	}

	refreshExportCapabilities();
	return { updateButtons, updateProject, isExporting: () => exporting };
}
