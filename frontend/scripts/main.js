import { showAnalysis } from "./analysis.js";
import { importImage, previewUrl } from "./images.js";
import { initializePanels } from "./panels.js";
import { initializeParameters } from "./parameters.js";
import { ProjectClient } from "./project.js";
import { SocketConnection } from "./socket.js";

initializePanels();

const serviceStatus = document.querySelector("#service-status");
const projectStatus = document.querySelector("#project-status");
const importButton = document.querySelector("#import-image");
const fileInput = document.querySelector('#files input[type="file"]');
const importStatus = document.querySelector("#import-status");
const sourceSize = document.querySelector("#source-size");
const bitDepthNotice = document.querySelector("#bit-depth-notice");
const previewStage = document.querySelector(".preview-stage");
const previewFooter = document.querySelector(".preview>footer");
const importHint = previewFooter.textContent;
const previewSize = document.querySelector("#preview-size");
const undoButton = document.querySelector("#undo");
const redoButton = document.querySelector("#redo");
const connection = new SocketConnection();
const client = new ProjectClient(connection);
initializeParameters(client, connection);

let synchronized = false;
let importing = false;
/** @type {HTMLImageElement | null} */
let currentImage = null;

/** 等待首份项目快照或上一次导入完成后再开放文件选择 */
function updateImportButton() {
	importButton.disabled = !synchronized || importing;
	importButton.textContent = importing ? "正在导入" : "导入图片";
}

importButton.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", async () => {
	const file = fileInput.files[0];
	// 清空选择以便再次导入同一个文件
	fileInput.value = "";
	if (!file || !synchronized || importing) {
		return;
	}

	importing = true;
	updateImportButton();
	importStatus.removeAttribute("data-error");
	importStatus.textContent = `正在导入 ${file.name}`;
	try {
		// 上传响应只确认本次操作，当前项目由 WebSocket 快照更新
		await importImage(file);
		importStatus.textContent = `本机上次导入：${file.name}`;
	} catch (error) {
		importStatus.setAttribute("data-error", "");
		importStatus.textContent = error instanceof TypeError ? "上传中断，请检查服务连接" : error.message;
	} finally {
		importing = false;
		updateImportButton();
	}
});

/**
 * 根据项目快照更新原图信息和预览
 * @param {import("./project.js").ProjectSnapshot | null} project - 当前项目
 */
async function showProject(project) {
	projectStatus.textContent = project ? "已打开项目" : "未打开项目";
	if (!project?.preview) {
		currentImage = null;
		showAnalysis(null);
	}
	if (!project) {
		sourceSize.textContent = "未载入图片";
		bitDepthNotice.textContent = "";
		previewStage.textContent = "未载入图片";
		previewFooter.textContent = importHint;
		previewSize.textContent = "未载入预览";
		return;
	}

	const { width, height, bit_depth: bitDepth } = project.source_image;
	sourceSize.textContent = `${width} × ${height} px`;
	bitDepthNotice.textContent = `原始位深 ${bitDepth} 位`;
	previewFooter.textContent = `原图 ${width} × ${height} px`;
	if (!project.preview) {
		if (project.preview_failed) {
			previewStage.replaceChildren(retryButton);
			previewSize.textContent = "预览生成失败";
		} else {
			showPreviewLoading("正在生成预览");
		}
		return;
	}

	// 同一项目和参数对应同一张预览，重连时可复用已载入的图像
	const url = previewUrl(project.project_id, project.preview.preview_key);
	if (currentImage?.getAttribute("src") === url) {
		return;
	}

	const image = new Image();
	showAnalysis(null);
	currentImage = image;
	image.alt = "当前项目预览";
	image.src = url;
	showPreviewLoading("正在载入预览");
	try {
		await image.decode();
	} catch {
		if (currentImage === image) {
			currentImage = null;
			previewStage.textContent = "预览载入失败，请刷新页面重试";
			previewSize.textContent = "预览载入失败";
		}
		return;
	}

	// 解码期间可能已切换项目或参数，仅显示最新快照对应的图像
	if (currentImage === image) {
		previewStage.replaceChildren(image);
		showAnalysis(project.preview.metrics);
		previewSize.textContent = `预览 ${image.naturalWidth} × ${image.naturalHeight} px`;
	}
}

/** 以不定进度条展示预览生成和载入状态 */
function showPreviewLoading(message) {
	const progress = document.createElement("progress");
	progress.setAttribute("aria-label", message);
	previewStage.replaceChildren(progress);
	previewSize.textContent = message;
}

const retryButton = document.createElement("button");
retryButton.type = "button";
retryButton.textContent = "重新生成预览";
retryButton.addEventListener("click", async () => {
	const project = client.snapshot;
	showPreviewLoading("正在生成预览");
	try {
		await client.retryPreview();
	} catch (error) {
		// 新快照可能已替换失败的预览
		if (client.snapshot === project) {
			previewStage.replaceChildren(retryButton);
			previewSize.textContent = error.message;
		}
	}
});

/** 根据历史游标和连接状态更新预览操作 */
function updatePreviewActions() {
	const history = client.snapshot?.parameters.history;
	undoButton.disabled = !history || history.cursor === 0;
	redoButton.disabled = !history || history.cursor === history.entries.length;
	retryButton.disabled = !synchronized;
}

/** 展示当前项目的历史操作错误 */
async function navigateHistory(operation) {
	const projectId = client.snapshot?.project_id;
	try {
		await operation;
	} catch (error) {
		if (client.snapshot?.project_id === projectId) {
			projectStatus.textContent = error.message;
		}
	}
}

undoButton.addEventListener("click", () => navigateHistory(client.undo()));
redoButton.addEventListener("click", () => navigateHistory(client.redo()));

connection.addEventListener("statuschange", event => {
	synchronized = false;
	updateImportButton();
	updatePreviewActions();
	const status = /** @type {CustomEvent<import("./socket.js").SocketStatus>} */ (event).detail;
	const labels = {
		closed: "连接已关闭",
		connecting: "正在连接服务",
		open: "正在同步状态",
		disconnected: "连接已断开，等待重连",
	};
	serviceStatus.textContent = labels[status];
	serviceStatus.dataset.state = (status === "disconnected" || status === "closed") ? "offline" : "pending";
});
client.addEventListener("change", () => {
	synchronized = true;
	updateImportButton();
	updatePreviewActions();
	showProject(client.snapshot);
	serviceStatus.textContent = "服务已连接";
	serviceStatus.dataset.state = "online";
});

connection.connect();
// pagehide 同时覆盖正常离开和进入浏览器往返缓存的情况
window.addEventListener("pagehide", () => connection.close());
window.addEventListener("pageshow", event => {
	// 从往返缓存恢复时模块不会重新执行，沿用原实例与监听器重新连接
	if (event.persisted) {
		connection.connect();
	}
});