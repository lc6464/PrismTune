import { initializeAgent } from "./agent.js";
import { showAnalysis } from "./analysis.js";
import { initializeExport } from "./export.js";
import { HistoryPanel } from "./history.js";
import { uploadImage } from "./images.js";
import { initializePanels } from "./panels.js";
import { initializeParameters } from "./parameters.js";
import { ProjectClient } from "./project.js";
import { SocketConnection } from "./socket.js";
import { PreviewViewer } from "./viewer.js";

initializePanels();

const serviceStatus = document.querySelector("#service-status");
const projectStatus = document.querySelector("#project-status");
const importButton = /** @type {HTMLButtonElement} */ (document.querySelector("#import-image"));
const fileInput = /** @type {HTMLInputElement} */ (document.querySelector('#files input[type="file"]'));
const importStatus = document.querySelector("#import-status");
const sourceSize = document.querySelector("#source-size");
const bitDepthNotice = document.querySelector("#bit-depth-notice");
const analysisSource = document.querySelector("#analysis-source");

let synchronized = false;
/** @type {{id: string | null, filename: string} | null} */
let activeImport = null;

const connection = new SocketConnection();
const client = new ProjectClient(connection);
initializeAgent(client, connection);
const undoButton = document.querySelector("#undo");
const redoButton = document.querySelector("#redo");
const historyPanel = new HistoryPanel(id => navigateHistory(client.restore(id)));
const updateDefinitions = initializeParameters(client, connection);

const viewer = new PreviewViewer(() => client.retryPreview(), syncDerivedUi);
const exporter = initializeExport({
	connection,
	canExport: () => synchronized && !activeImport && viewer.resultReady,
	getMode: () => viewer.mode,
	onStateChange: updateActionButtons,
});

/** 同步导入/导出/取消按钮及分析面板数据源 */
function syncDerivedUi() {
	updateActionButtons();
	syncAnalysisPanel();
}

/** 在预览、连接或导出状态变化后统一更新操作按钮 */
function updateActionButtons() {
	importButton.disabled = !synchronized || activeImport !== null || exporter.isExporting();
	importButton.textContent = activeImport ? "正在导入" : "导入图片";
	const history = client.snapshot?.parameters.history;
	undoButton.disabled = client.agentBusy || !history || history.cursor === 0;
	redoButton.disabled = client.agentBusy || !history || history.cursor === history.entries.length;
	exporter.updateButtons();
}

// 同一项目的建议状态变化会重发完整快照，按已显示的资源判断是否需要重绘
let analysisKey = null;

/** 按查看模式同步指标，对比模式沿用编辑结果 */
function syncAnalysisPanel() {
	const original = viewer.mode === "original";
	const project = client.snapshot;
	const metrics = project && viewer.metrics;
	const key = metrics ? `${project.project_id}/${original ? "original" : project.preview.preview_key}` : null;
	analysisSource.textContent = original ? "原图预览" : "当前预览";
	if (key !== analysisKey) {
		analysisKey = key;
		showAnalysis(metrics);
	}
}

importButton.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", async () => {
	const file = fileInput.files[0];
	// 清空选择以便再次导入同一个文件
	fileInput.value = "";
	if (!file || !synchronized || activeImport !== null || exporter.isExporting()) {
		return;
	}

	const task = { id: null, filename: file.name };
	activeImport = task;
	updateActionButtons();
	importStatus.removeAttribute("data-error");
	importStatus.textContent = `正在申请导入 ${file.name}`;
	try {
		const { import_id } = await connection.request("import.prepare", { size: file.size });
		if (task !== activeImport) {
			return;
		}

		// 先登记标识，较小的图片可能在 HTTP 回执到达前已完成处理
		task.id = import_id;
		importStatus.textContent = `正在上传 ${file.name}`;
		await uploadImage(import_id, file);
		if (task === activeImport) {
			importStatus.textContent = `正在处理 ${file.name}`;
		}
	} catch (error) {
		if (task === activeImport) {
			finishImport(error instanceof TypeError ? "上传中断，请检查服务连接" : error.message);
		}
	}
});

/** 结束本次导入等待，项目内容由 project.state 更新 */
function finishImport(error = "") {
	if (error) {
		importStatus.setAttribute("data-error", "");
		importStatus.textContent = error;
	} else {
		importStatus.textContent = `本机上次导入：${activeImport.filename}`;
	}
	activeImport = null;
	updateActionButtons();
}

connection.addEventListener("message", event => {
	const message = /** @type {MessageEvent} */ (event).data;
	if (message.event === "import.updated" && message.payload.import_id === activeImport?.id) {
		finishImport(message.payload.status === "failed" ? message.payload.message : "");
	}
});

/**
 * 根据服务端权威快照更新项目信息、历史面板、预览视图与弹窗状态
 * @param {import("./project.js").ProjectSnapshot | null} project - 当前项目快照
 */
function showProject(project) {
	exporter.updateProject(project);
	projectStatus.textContent = project ? "已打开项目" : "未打开项目";
	historyPanel.updateProject(project);

	if (!project) {
		sourceSize.textContent = "未载入图片";
		bitDepthNotice.textContent = "";
	} else {
		const { width, height, bit_depth: bitDepth } = project.source_image;
		sourceSize.textContent = `${width}x${height}`;
		bitDepthNotice.textContent = `原始位深 ${bitDepth} 位`;
	}

	viewer.updateProject(project);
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

// 参数输入框和对话框保留自身的撤销与重做行为
document.addEventListener("keydown", event => {
	if (!event.ctrlKey || event.altKey || event.metaKey || event.shiftKey || event.isComposing || event.defaultPrevented) {
		return;
	}
	const target = event.target;
	if (target.isContentEditable || target.closest('dialog, textarea, input:not([type="range"])')) {
		return;
	}
	const key = event.key.toLowerCase();
	if (key === "z" || key === "y") {
		event.preventDefault();
		if (!event.repeat) {
			(key === "z" ? undoButton : redoButton).click();
		}
	}
});

connection.addEventListener("statuschange", event => {
	synchronized = false;
	historyPanel.disabled = true;
	if (activeImport) {
		// 重连后以新快照为准，已上传的文件可能仍在处理中
		finishImport("连接已断开，重连后请确认当前项目");
	} else {
		updateActionButtons();
	}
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
// 先应用本次连接的控件定义，再由首份项目快照统一刷新界面
client.addEventListener("initialized", event => {
	const { parameter_definitions, export_formats } = /** @type {CustomEvent} */ (event).detail;
	updateDefinitions(parameter_definitions);
	historyPanel.updateDefinitions(parameter_definitions);
	exporter.updateFormats(export_formats);
});
client.addEventListener("change", () => {
	synchronized = true;
	historyPanel.disabled = client.agentBusy;
	updateActionButtons();
	showProject(client.snapshot);
	serviceStatus.textContent = "服务已连接";
	serviceStatus.dataset.state = "online";
});
// 发起端先更新历史操作按钮，再由项目广播同步其他客户端
client.addEventListener("editingchange", () => {
	historyPanel.disabled = !synchronized || client.agentBusy;
	updateActionButtons();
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