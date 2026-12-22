import { uploadImage } from "./images.js";

/**
 * 将服务端 UTC 时间格式化为本地可读日期时间
 * @param {string} value - ISO 8601 时间文本
 * @returns {string}
 */
function formatTimestamp(value) {
	const date = new Date(value);
	if (Number.isNaN(date.getTime())) {
		return value;
	}
	const pad = n => String(n).padStart(2, "0");
	return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

const SAVE_STATUS_LABELS = {
	pending: "有未保存的修改",
	saving: "正在保存",
	saved: "已保存",
	failed: "保存失败，点击重试",
};

/**
 * 管理图片上传命名、项目列表打开、手动保存及保存状态显示，项目内容仍由服务端快照同步
 * @param {{connection: import("./socket.js").SocketConnection, client: import("./project.js").ProjectClient, onStateChange: () => void}} actions
 */
export function initializeProjectManagement({ connection, client, onStateChange }) {
	const fileInput = /** @type {HTMLInputElement} */ (document.querySelector('#files input[type="file"]'));
	const button = /** @type {HTMLButtonElement} */ (document.querySelector("#import-image"));
	const openButton = /** @type {HTMLButtonElement} */ (document.querySelector("#open-project"));
	const saveButton = /** @type {HTMLButtonElement} */ (document.querySelector("#save-project"));
	const projectStatus = document.querySelector("#project-status");
	const saveStatus = document.querySelector("#save-status");
	const status = document.querySelector("#import-status");
	const dialog = /** @type {HTMLDialogElement} */ (document.querySelector("#name-dialog"));
	const nameTitle = document.querySelector("#name-title");
	const form = /** @type {HTMLFormElement} */ (document.querySelector("#name-form"));
	const name = /** @type {HTMLInputElement} */ (document.querySelector("#project-name"));
	const confirm = /** @type {HTMLButtonElement} */ (document.querySelector("#name-confirm"));
	const cancel = /** @type {HTMLButtonElement} */ (document.querySelector("#name-cancel"));
	const hint = document.querySelector("#name-hint");
	const error = document.querySelector("#name-error");
	const matchesSection = document.querySelector("#name-matches-section");
	const matchesList = document.querySelector("#name-matches");
	const matchTemplate = /** @type {HTMLTemplateElement} */ (document.querySelector("#name-match-template"));
	const confirmDialog = /** @type {HTMLDialogElement} */ (document.querySelector("#confirm-dialog"));
	const confirmTitle = document.querySelector("#confirm-title");
	const confirmTarget = document.querySelector("#confirm-target");
	const confirmDescription = document.querySelector("#confirm-description");
	const confirmError = document.querySelector("#confirm-error");
	const confirmBack = /** @type {HTMLButtonElement} */ (document.querySelector("#confirm-back"));
	const confirmSubmit = /** @type {HTMLButtonElement} */ (document.querySelector("#confirm-submit"));
	const projectsDialog = /** @type {HTMLDialogElement} */ (document.querySelector("#projects-dialog"));
	const projectsRefresh = /** @type {HTMLButtonElement} */ (document.querySelector("#projects-refresh"));
	const projectsClose = /** @type {HTMLButtonElement} */ (document.querySelector("#projects-close"));
	const projectsSummary = document.querySelector("#projects-summary");
	const projectsError = document.querySelector("#projects-error");
	const projectsEmpty = document.querySelector("#projects-empty");
	const projectsList = document.querySelector("#projects-list");
	const projectItemTemplate = /** @type {HTMLTemplateElement} */ (document.querySelector("#project-item-template"));
	const renameDialog = /** @type {HTMLDialogElement} */ (document.querySelector("#rename-dialog"));
	const renameForm = /** @type {HTMLFormElement} */ (document.querySelector("#rename-form"));
	const renameInput = /** @type {HTMLInputElement} */ (document.querySelector("#rename-input"));
	const renameError = document.querySelector("#rename-error");
	const renameCancel = /** @type {HTMLButtonElement} */ (document.querySelector("#rename-cancel"));
	const renameConfirm = /** @type {HTMLButtonElement} */ (document.querySelector("#rename-confirm"));
	const saveError = document.querySelector("#save-error");
	const creationWarning = document.querySelector("#creation-warning");

	/** @type {{id: string | null, phase: string, action?: string, targetName?: string} | null} */
	let active = null;
	// 覆盖和删除共用的二次确认状态，提交中禁用重复触发
	/** @type {{submitting: boolean, onConfirm: () => Promise<void>, deleteTarget?: {diskId: string, name: string}} | null} */
	let pendingConfirm = null;
	// 上传回执丢失后仍可能收到原申请的命名事件，记录标识以便自动取消释放名额
	/** @type {string | null} */
	let abandonedImportId = null;
	/** @type {{id: string | null, diskId: string, name: string} | null} */
	let opening = null;
	// 终态事件可能先于受理响应到达，按操作标识暂存后立即结算
	/** @type {Map<string, {open_id: string, status: string, project_id?: string, message?: string}>} */
	const earlyOpenResults = new Map();
	let loadingList = false;
	let listRefreshPending = false;
	let lastProjectId = null;
	let mutatingProject = false;
	let listRequestId = 0;
	let warningProjectId = null;
	// 正在重命名的目标项目信息与打开弹窗时的活动运行时标识
	/** @type {{diskId: string, runtimeProjectId: string | null, submitting: boolean} | null} */
	let renaming = null;

	// 手动保存按运行时项目标识跟踪，避免旧项目迟到结果污染新项目状态
	/** @type {{projectId: string} | null} */
	let manualSaving = null;
	let saveUncertain = false;
	let connectionReady = false;

	// 名称随活动项目和项目库变化更新，不随编辑和保存广播重复查询
	/** @type {{projectId: string, name: string} | null} */
	let activeName = null;
	let queriedNameForProjectId = null;
	let nameQueryId = 0;

	/** 判断当前是否正处于已受理的切换阶段，等待命名期间仍允许编辑和保存旧项目 */
	function isSwitching() {
		return opening !== null || active?.phase === "submitting" || active?.phase === "accepted";
	}

	/** 判断当前是否可发起手动保存 */
	function canSave() {
		return (
			connectionReady &&
			client.snapshot !== null &&
			client.save !== null &&
			manualSaving === null &&
			!isSwitching()
		);
	}

	/** 返回顶栏应展示的项目名称或状态文案 */
	function getProjectTitle(project) {
		if (!project) {
			return "未打开项目";
		}
		if (activeName && activeName.projectId === project.project_id) {
			return activeName.name;
		}
		return "已打开项目";
	}

	/** 根据服务端权威保存状态同步顶栏提示与保存按钮 */
	function syncSaveUi() {
		const project = client.snapshot;
		if (!connectionReady && saveUncertain) {
			saveStatus.hidden = false;
			saveStatus.textContent = "保存结果尚未确认";
			saveStatus.dataset.state = "failed";
			saveButton.disabled = true;
			saveButton.textContent = "保存项目";
			return;
		}
		if (!project) {
			saveStatus.hidden = true;
			saveStatus.textContent = "";
			delete saveStatus.dataset.state;
			saveButton.disabled = true;
			saveButton.textContent = "保存项目";
			return;
		}

		saveStatus.hidden = false;
		if (client.save === null) {
			saveStatus.textContent = "当前项目不可保存";
			saveStatus.dataset.state = "unavailable";
		} else if (manualSaving?.projectId === project.project_id && client.save.status !== "saving") {
			saveStatus.textContent = SAVE_STATUS_LABELS.saving;
			saveStatus.dataset.state = "saving";
		} else {
			const state = client.save.status;
			saveStatus.textContent = SAVE_STATUS_LABELS[state] ?? state;
			saveStatus.dataset.state = state;
		}

		saveButton.disabled = !canSave();
		saveButton.textContent = manualSaving ? "正在保存" : "保存项目";
	}

	/** 列表未打开时为获授权连接同步活动项目名称，跳过已有名称或已查询的项目 */
	async function syncProjectName(project) {
		if (!project) {
			activeName = null;
			queriedNameForProjectId = null;
			return;
		}
		if (activeName?.projectId !== project.project_id) {
			activeName = null;
		}
		if (client.save === null || activeName !== null || queriedNameForProjectId === project.project_id) {
			return;
		}
		queriedNameForProjectId = project.project_id;
		const queryId = ++nameQueryId;
		const targetProjectId = project.project_id;
		try {
			const library = await connection.request("project.list");
			if (queryId !== nameQueryId || client.snapshot?.project_id !== targetProjectId) {
				return;
			}
			const current = library.projects.find(item => item.project_id === library.active_project_id);
			if (current) {
				activeName = { projectId: targetProjectId, name: current.name };
				projectStatus.textContent = current.name;
			}
		} catch {
			// 名称展示为辅助信息，查询失败时保持默认“已打开项目”提示
		}
	}

	/** 立即执行一次手动保存，共用保存按钮和 Ctrl+S 入口 */
	async function triggerManualSave() {
		if (!canSave()) {
			return;
		}
		const targetProjectId = client.snapshot.project_id;
		const task = { projectId: targetProjectId };
		manualSaving = task;
		saveUncertain = false;
		syncSaveUi();
		try {
			await client.saveProject();
			if (manualSaving !== task) {
				return;
			}
			manualSaving = null;
			// 保存成功后仍以服务端权威状态为准，保留等待期间新增编辑的 pending/saving 状态
			if (client.snapshot?.project_id === targetProjectId) {
				saveError.textContent = client.save?.unresolved_error?.message ?? "";
			}
			syncSaveUi();
		} catch (reason) {
			if (manualSaving !== task) {
				return;
			}
			manualSaving = null;
			if (!reason?.cause) {
				// 请求超时或传输中断时写入结果未知，不自动重发，待重连同步权威状态
				saveUncertain = true;
				saveError.textContent = "保存结果尚未确认，重连后将同步最新状态";
			} else if (client.snapshot?.project_id === targetProjectId) {
				// 独立保存失败事件与请求失败共用同一错误区域，避免重复弹窗
				saveError.textContent = client.save?.unresolved_error?.message ?? reason.message;
			}
			syncSaveUi();
		}
	}

	/** 打开高风险操作二次确认弹窗，默认聚焦安全返回按钮 */
	function openConfirmDialog({ title, targetText, description, backLabel = "返回", submitLabel, onConfirm, deleteTarget }) {
		pendingConfirm = { submitting: false, onConfirm, deleteTarget };
		confirmTitle.textContent = title;
		confirmTarget.textContent = targetText;
		confirmDescription.textContent = description;
		confirmError.textContent = "";
		confirmBack.textContent = backLabel;
		confirmSubmit.textContent = submitLabel;
		confirmBack.disabled = false;
		confirmSubmit.disabled = false;
		if (!confirmDialog.open) {
			confirmDialog.showModal();
		}
		confirmBack.focus();
	}

	/** 关闭二次确认弹窗并清理本次确认回调 */
	function closeConfirmDialog() {
		pendingConfirm = null;
		confirmError.textContent = "";
		if (confirmDialog.open) {
			confirmDialog.close();
		}
	}

	/** 终态和断线均结束本地等待，已受理的创建由后台继续处理 */
	function finish(message, failed = false) {
		closeConfirmDialog();
		dialog.close();
		active = null;
		status.toggleAttribute("data-error", failed);
		status.textContent = message;
		onStateChange();
	}

	/** 同步项目列表弹窗内按钮的禁用状态 */
	function syncProjectsDialogControls() {
		const busy = loadingList || opening !== null || mutatingProject;
		projectsRefresh.disabled = busy;
		projectsClose.disabled = opening !== null || mutatingProject;
		if (pendingConfirm?.deleteTarget) {
			confirmSubmit.disabled = busy || pendingConfirm.submitting;
		}
		for (const itemButton of projectsList.querySelectorAll("button")) {
			itemButton.disabled = busy;
		}
	}

	/** 打开重命名弹窗并预填服务端当前项目名称 */
	function openRenameDialog(diskId, currentName, isCurrent) {
		if (opening || mutatingProject || loadingList) {
			return;
		}
		renaming = {
			diskId,
			runtimeProjectId: isCurrent ? client.snapshot?.project_id ?? null : null,
			submitting: false,
		};
		renameInput.value = currentName;
		renameError.textContent = "";
		renameInput.disabled = false;
		renameCancel.disabled = false;
		renameConfirm.disabled = false;
		if (!renameDialog.open) {
			renameDialog.showModal();
		}
		renameInput.select();
	}

	/** 关闭重命名弹窗并清理本次状态 */
	function closeRenameDialog() {
		renaming = null;
		renameError.textContent = "";
		if (renameDialog.open) {
			renameDialog.close();
		}
	}

	/** 结束打开项目的成功等待并关闭列表弹窗 */
	function finishOpen(message, projectId = null, projectName = null) {
		if (projectId && projectName) {
			activeName = { projectId, name: projectName };
			queriedNameForProjectId = projectId;
			if (client.snapshot?.project_id === projectId) {
				projectStatus.textContent = projectName;
			}
		}
		opening = null;
		listRefreshPending = false;
		earlyOpenResults.clear();
		projectsDialog.close();
		status.removeAttribute("data-error");
		status.textContent = message;
		onStateChange();
	}

	/** 打开项目失败时保留列表与错误提示，方便用户改选或重试 */
	function failOpen(message) {
		opening = null;
		earlyOpenResults.clear();
		projectsError.textContent = message;
		status.setAttribute("data-error", "");
		status.textContent = message;
		syncProjectsDialogControls();
		if (listRefreshPending) {
			loadProjectList();
		}
		onStateChange();
	}

	/** 处理项目打开的终态事件 */
	function applyOpenResult(payload) {
		if (!opening) {
			return;
		}
		if (payload.status === "completed") {
			finishOpen(`已打开项目：${opening.name}`, payload.project_id, opening.name);
		} else {
			failOpen(payload.message || "打开项目失败，请稍后重试");
		}
	}

	/** 从服务端拉取最新项目库摘要并渲染列表 */
	async function loadProjectList() {
		// 请求途中发生的切换或库变更只补查一次，旧响应不能覆盖最新项目的名称和操作按钮
		if (loadingList || mutatingProject || opening) {
			listRefreshPending = true;
			return;
		}
		listRefreshPending = false;
		const requestId = ++listRequestId;
		nameQueryId += 1;
		queriedNameForProjectId = null;
		loadingList = true;
		projectsSummary.textContent = "正在读取项目库...";
		projectsEmpty.hidden = true;
		syncProjectsDialogControls();
		try {
			const library = await connection.request("project.list");
			if (requestId !== listRequestId || !projectsDialog.open || listRefreshPending) {
				return;
			}
			// 确认只对用户看到的项目和名称有效，不能将确认框自动改成新的删除目标
			const target = pendingConfirm?.deleteTarget;
			if (target) {
				const item = library.projects.find(item => item.project_id === target.diskId);
				if (item?.name !== target.name || library.active_project_id === target.diskId) {
					closeConfirmDialog();
					projectsError.textContent = "待删除项目已变化，已取消本次确认，请重新核对项目列表";
				}
			}
			const activeSummary = library.projects.find(item => item.project_id === library.active_project_id);
			if (activeSummary && client.snapshot) {
				activeName = { projectId: client.snapshot.project_id, name: activeSummary.name };
				queriedNameForProjectId = client.snapshot.project_id;
				projectStatus.textContent = activeSummary.name;
			}

			const used = library.projects.length + library.unavailable.length;
			const unavailableHint = library.unavailable.length
				? `（含 ${library.unavailable.length} 个不可用项目）`
				: "";
			projectsSummary.textContent = `已使用 ${used} / ${library.limit}${unavailableHint}`;

			projectsList.replaceChildren();
			for (const item of library.projects) {
				const fragment = projectItemTemplate.content.cloneNode(true);
				fragment.querySelector("strong").textContent = item.name;
				fragment.querySelector("small").textContent =
					`${item.source_format} · ${item.source_image.width}x${item.source_image.height} · ${formatTimestamp(item.updated_at)}`;
				const isCurrent = item.project_id === library.active_project_id;
				const badge = fragment.querySelector(".project-current-badge");
				const openItem = fragment.querySelector('button[data-project-action="open"]');
				const renameItem = fragment.querySelector('button[data-project-action="rename"]');
				const deleteItem = fragment.querySelector('button[data-project-action="delete"]');
				badge.hidden = !isCurrent;
				openItem.hidden = isCurrent;
				deleteItem.hidden = isCurrent;
				for (const actionButton of [openItem, renameItem, deleteItem]) {
					actionButton.dataset.diskProjectId = item.project_id;
					actionButton.dataset.projectName = item.name;
					actionButton.dataset.isCurrent = String(isCurrent);
				}
				projectsList.append(fragment);
			}
			projectsEmpty.hidden = library.projects.length > 0;
			projectsList.hidden = library.projects.length === 0;
		} catch (reason) {
			if (requestId !== listRequestId || !projectsDialog.open || listRefreshPending) {
				return;
			}
			if (pendingConfirm?.deleteTarget) {
				closeConfirmDialog();
			}
			projectsList.replaceChildren();
			projectsSummary.textContent = "";
			projectsError.textContent = reason.message;
		} finally {
			if (requestId === listRequestId) {
				loadingList = false;
				if (listRefreshPending && projectsDialog.open) {
					loadProjectList();
				} else {
					syncProjectsDialogControls();
				}
			}
		}
	}

	/** 等待已排队编辑完成后向服务端请求打开指定磁盘项目 */
	async function openProject(diskId, projectName) {
		if (active || opening || loadingList) {
			return;
		}
		const task = { id: null, diskId, name: projectName };
		opening = task;
		earlyOpenResults.clear();
		projectsError.textContent = "";
		status.removeAttribute("data-error");
		status.textContent = `正在打开项目 ${projectName}`;
		syncProjectsDialogControls();
		onStateChange();
		try {
			await client.waitForEdits();
			if (opening !== task) {
				return;
			}
			const result = await connection.request("project.open", { disk_project_id: diskId });
			if (opening !== task) {
				return;
			}
			if (result.status === "already_open") {
				finishOpen(`已是当前项目：${task.name}`, result.project_id, task.name);
				return;
			}
			task.id = result.open_id;
			const early = earlyOpenResults.get(result.open_id);
			if (early) {
				earlyOpenResults.delete(result.open_id);
				applyOpenResult(early);
			}
		} catch (reason) {
			if (opening !== task) {
				return;
			}
			failOpen(reason.message);
		}
	}

	button.addEventListener("click", () => fileInput.click());
	saveButton.addEventListener("click", () => triggerManualSave());
	openButton.addEventListener("click", () => {
		if (openButton.disabled || active || opening) {
			return;
		}
		projectsError.textContent = "";
		projectsList.replaceChildren();
		projectsList.hidden = true;
		projectsEmpty.hidden = true;
		if (!projectsDialog.open) {
			projectsDialog.showModal();
		}
		loadProjectList();
	});
	/** 执行项目删除请求，完成后刷新列表并更新容量提示 */
	async function deleteProject(diskId, projectName) {
		if (active || opening || mutatingProject) {
			return;
		}
		mutatingProject = true;
		projectsError.textContent = "";
		syncProjectsDialogControls();
		try {
			const result = await connection.request("project.delete", {
				disk_project_id: diskId,
				expected_name: projectName,
			});
			closeConfirmDialog();
			if (result.warning?.message) {
				warningProjectId = client.snapshot?.project_id ?? null;
				creationWarning.textContent = result.warning.message;
			}
			status.removeAttribute("data-error");
			status.textContent = `已删除项目：${projectName}`;
			mutatingProject = false;
			if (projectsDialog.open) {
				loadProjectList();
			}
		} catch (reason) {
			mutatingProject = false;
			syncProjectsDialogControls();
			if (!reason?.cause) {
				closeConfirmDialog();
				const msg = "删除结果尚未确认，重连后请刷新项目列表核对";
				projectsError.textContent = msg;
				status.setAttribute("data-error", "");
				status.textContent = msg;
				return;
			}
			if (["PROJECT_CHANGED", "PROJECT_ACTIVE", "PROJECT_NOT_FOUND", "PROJECT_UNAVAILABLE"].includes(reason.cause.code)) {
				closeConfirmDialog();
				projectsError.textContent = reason.message;
				loadProjectList();
				return;
			}
			if (listRefreshPending) {
				loadProjectList();
			}
			confirmError.textContent = reason.message;
			confirmBack.focus();
		}
	}

	projectsRefresh.addEventListener("click", () => {
		if (!loadingList && !opening && !mutatingProject) {
			projectsError.textContent = "";
			loadProjectList();
		}
	});
	/** 关闭列表时丢弃迟到的列表响应，仍须补齐尚未同步的顶栏名称 */
	function closeProjectList() {
		if (opening || mutatingProject) {
			return;
		}
		projectsDialog.close();
		if (loadingList) {
			listRequestId += 1;
			loadingList = false;
			listRefreshPending = false;
			activeName = null;
			syncProjectName(client.snapshot);
		}
	}
	projectsClose.addEventListener("click", closeProjectList);
	projectsDialog.addEventListener("cancel", event => {
		event.preventDefault();
		closeProjectList();
	});
	projectsList.addEventListener("click", event => {
		const target = /** @type {HTMLElement} */ (event.target).closest("button[data-project-action]");
		if (!target || opening || mutatingProject || loadingList) {
			return;
		}
		const action = target.dataset.projectAction;
		const diskProjectId = target.dataset.diskProjectId;
		const projectName = target.dataset.projectName;
		if (action === "open") {
			openProject(diskProjectId, projectName);
		} else if (action === "rename") {
			openRenameDialog(diskProjectId, projectName, target.dataset.isCurrent === "true");
		} else if (action === "delete") {
			openConfirmDialog({
				title: "确认删除项目",
				targetText: `目标项目：${projectName}`,
				description: "将从服务器项目库永久删除该项目及其原图副本和编辑历史，不会影响您本地设备中的原始照片。此操作不可撤销。",
				backLabel: "取消",
				submitLabel: "确认删除",
				deleteTarget: { diskId: diskProjectId, name: projectName },
				onConfirm: async () => {
					await deleteProject(diskProjectId, projectName);
				},
			});
		}
	});

	renameCancel.addEventListener("click", () => {
		if (!renaming?.submitting) {
			closeRenameDialog();
		}
	});
	renameDialog.addEventListener("cancel", event => {
		if (renaming?.submitting) {
			event.preventDefault();
			return;
		}
		event.preventDefault();
		closeRenameDialog();
	});
	renameForm.addEventListener("submit", async event => {
		event.preventDefault();
		const task = renaming;
		if (!task || task.submitting || mutatingProject) {
			return;
		}
		task.submitting = true;
		mutatingProject = true;
		projectsError.textContent = "";
		renameInput.disabled = renameCancel.disabled = renameConfirm.disabled = true;
		renameError.textContent = "";
		syncProjectsDialogControls();
		try {
			const result = await connection.request("project.rename", {
				disk_project_id: task.diskId,
				name: renameInput.value,
			});
			if (renaming !== task) {
				return;
			}
			const updated = result.project;
			if (task.runtimeProjectId && client.snapshot?.project_id === task.runtimeProjectId) {
				activeName = { projectId: client.snapshot.project_id, name: updated.name };
				queriedNameForProjectId = client.snapshot.project_id;
				projectStatus.textContent = updated.name;
			}
			if (result.warning?.message) {
				warningProjectId = client.snapshot?.project_id ?? null;
				creationWarning.textContent = result.warning.message;
			}
			closeRenameDialog();
			status.removeAttribute("data-error");
			status.textContent = `已重命名项目：${updated.name}`;
			mutatingProject = false;
			if (projectsDialog.open) {
				loadProjectList();
			}
		} catch (reason) {
			mutatingProject = false;
			syncProjectsDialogControls();
			if (renaming !== task) {
				return;
			}
			task.submitting = false;
			renameInput.disabled = renameCancel.disabled = renameConfirm.disabled = false;
			if (!reason?.cause) {
				closeRenameDialog();
				const msg = "重命名结果尚未确认，重连后请刷新项目列表核对";
				projectsError.textContent = msg;
				status.setAttribute("data-error", "");
				status.textContent = msg;
				return;
			}
			if (listRefreshPending) {
				loadProjectList();
			}
			renameError.textContent = reason.message;
			renameInput.focus();
		}
	});

	fileInput.addEventListener("change", async () => {
		const file = fileInput.files[0];
		fileInput.value = "";
		if (!file || active || opening || button.disabled) {
			return;
		}
		const task = { id: null, phase: "uploading" };
		active = task;
		onStateChange();
		status.removeAttribute("data-error");
		status.textContent = `正在申请导入 ${file.name}`;
		const dot = file.name.lastIndexOf(".");
		name.value = dot > 0 ? file.name.slice(0, dot) : file.name;
		try {
			const { import_id } = await connection.request("import.prepare", { size: file.size });
			if (active !== task) {
				return;
			}
			task.id = import_id;
			abandonedImportId = null;
			status.textContent = `正在上传 ${file.name}`;
			await uploadImage(import_id, file);
			// 小图片的命名事件可能先于 HTTP 回执到达
			if (active === task && task.phase === "uploading") {
				status.textContent = "正在检查原图";
			}
		} catch (reason) {
			if (active === task && task.phase === "uploading") {
				if (task.id) {
					abandonedImportId = task.id;
				}
				finish(reason instanceof TypeError ? "上传中断，请检查服务连接" : reason.message, true);
			}
		}
	});

	/** 同步导入命名弹窗内所有输入与操作按钮的禁用状态 */
	function setNameDialogDisabled(disabled) {
		confirm.disabled = cancel.disabled = name.disabled = disabled;
		for (const itemButton of matchesList.querySelectorAll("button")) {
			itemButton.disabled = disabled;
		}
	}

	/** 渲染重复原图对应的同源项目选择列表 */
	function renderNameMatches(matches, activeDiskId) {
		matchesList.replaceChildren();
		const list = Array.isArray(matches) ? matches : [];
		matchesSection.hidden = list.length === 0;
		for (const item of list) {
			const fragment = matchTemplate.content.cloneNode(true);
			fragment.querySelector("strong").textContent = item.name;
			fragment.querySelector("small").textContent =
				`${item.source_format} · ${item.source_image.width}x${item.source_image.height} · ${formatTimestamp(item.updated_at)}`;
			const badge = fragment.querySelector(".project-current-badge");
			badge.hidden = item.project_id !== activeDiskId;
			const restoreBtn = fragment.querySelector('button[data-match-action="restore"]');
			restoreBtn.dataset.diskProjectId = item.project_id;
			restoreBtn.dataset.projectName = item.name;
			const overwriteBtn = fragment.querySelector('button[data-match-action="overwrite"]');
			overwriteBtn.dataset.diskProjectId = item.project_id;
			overwriteBtn.dataset.projectName = item.name;
			matchesList.append(fragment);
		}
	}

	/** 等待当前标签页已排队的编辑，避免新建、恢复或覆盖越过尚未发送的修改 */
	async function submitImportChoice(action, options = {}) {
		const task = active;
		if (task?.phase !== "naming") {
			return false;
		}
		task.phase = "submitting";
		task.action = action;
		task.targetName = action === "create" ? name.value.trim() : options.projectName;
		setNameDialogDisabled(true);
		error.textContent = "";
		syncSaveUi();
		let requestSent = false;
		try {
			if (action === "create") {
				await client.waitForEdits();
				if (task !== active) {
					return false;
				}
				requestSent = true;
				await connection.request("import.confirm", { import_id: task.id, name: name.value });
			} else if (action === "restore") {
				await client.waitForEdits();
				if (task !== active) {
					return false;
				}
				requestSent = true;
				await connection.request("import.restore", {
					import_id: task.id,
					disk_project_id: options.diskProjectId,
				});
			} else if (action === "overwrite") {
				await client.waitForEdits();
				if (task !== active) {
					return false;
				}
				requestSent = true;
				await connection.request("import.overwrite", {
					import_id: task.id,
					disk_project_id: options.diskProjectId,
				});
			} else {
				requestSent = true;
				await connection.request("import.cancel", { import_id: task.id });
			}
			if (task === active && task.phase === "submitting") {
				task.phase = "accepted";
				closeConfirmDialog();
				dialog.close();
				if (action === "create") {
					status.textContent = "正在创建项目";
				} else if (action === "restore") {
					status.textContent = `正在恢复项目 ${task.targetName}`;
				} else if (action === "overwrite") {
					status.textContent = `正在覆盖项目 ${task.targetName}`;
				} else {
					status.textContent = "正在取消导入";
				}
				syncSaveUi();
			}
			return true;
		} catch (reason) {
			if (task !== active) {
				return false;
			}
			if (reason.cause?.code === "IMPORT_EXPIRED") {
				finish(reason.message, true);
				return false;
			}
			// 请求发出后因超时或断线未能确认结果，立即收口，禁止重复提交高风险操作
			if (requestSent && !reason?.cause) {
				finish("操作结果尚未确认，重连后请检查项目库", true);
				return false;
			}
			task.phase = "naming";
			task.action = undefined;
			task.targetName = undefined;
			setNameDialogDisabled(false);
			syncSaveUi();
			if (action === "overwrite" && confirmDialog.open) {
				confirmError.textContent = reason.message;
				confirmBack.focus();
				return false;
			}
			error.textContent = reason.message;
			if (action === "create") {
				name.focus();
			}
			return false;
		}
	}

	confirmBack.addEventListener("click", () => {
		if (!pendingConfirm?.submitting) {
			closeConfirmDialog();
		}
	});
	confirmDialog.addEventListener("cancel", event => {
		if (pendingConfirm?.submitting) {
			event.preventDefault();
			return;
		}
		event.preventDefault();
		closeConfirmDialog();
	});
	confirmSubmit.addEventListener("click", async () => {
		const current = pendingConfirm;
		if (!current || current.submitting) {
			return;
		}
		current.submitting = true;
		confirmBack.disabled = true;
		confirmSubmit.disabled = true;
		confirmError.textContent = "";
		try {
			await current.onConfirm();
		} finally {
			if (pendingConfirm === current) {
				current.submitting = false;
				confirmBack.disabled = false;
				confirmSubmit.disabled = Boolean(current.deleteTarget && loadingList);
			}
		}
	});

	form.addEventListener("submit", event => {
		event.preventDefault();
		submitImportChoice("create");
	});
	cancel.addEventListener("click", () => submitImportChoice("cancel"));
	dialog.addEventListener("cancel", event => {
		event.preventDefault();
		submitImportChoice("cancel");
	});
	matchesList.addEventListener("click", event => {
		const target = /** @type {HTMLElement} */ (event.target).closest("button[data-match-action]");
		if (!target || active?.phase !== "naming") {
			return;
		}
		const diskProjectId = target.dataset.diskProjectId;
		const projectName = target.dataset.projectName;
		if (target.dataset.matchAction === "restore") {
			submitImportChoice("restore", { diskProjectId, projectName });
		} else if (target.dataset.matchAction === "overwrite") {
			openConfirmDialog({
				title: "确认覆盖已有项目",
				targetText: `目标项目：${projectName}`,
				description: "将保留原图、项目名称与创建时间，清空当前参数、操作历史和调节建议并重置为中性状态。此操作不可撤销。",
				backLabel: "返回",
				submitLabel: "确认覆盖",
				onConfirm: async () => {
					await submitImportChoice("overwrite", { diskProjectId, projectName });
				},
			});
		}
	});

	connection.addEventListener("message", event => {
		const message = /** @type {MessageEvent} */ (event).data;
		const payload = message.payload;
		if (message.event === "project.save_failed" && payload.project_id === client.snapshot?.project_id) {
			saveError.textContent = payload.message;
			return;
		}
		if (message.event === "project.library_updated") {
			if (projectsDialog.open) {
				loadProjectList();
			} else if (!mutatingProject && client.snapshot && client.save !== null && !isSwitching()) {
				queriedNameForProjectId = null;
				activeName = null;
				syncProjectName(client.snapshot);
			}
			return;
		}
		if (message.event === "project.open_updated") {
			if (!opening) {
				return;
			}
			if (opening.id === payload.open_id) {
				applyOpenResult(payload);
			} else if (opening.id === null) {
				earlyOpenResults.set(payload.open_id, payload);
			}
			return;
		}
		if (message.event !== "import.updated") {
			return;
		}
		if (payload.import_id === abandonedImportId) {
			abandonedImportId = null;
			if (payload.status === "awaiting_name") {
				connection.request("import.cancel", { import_id: payload.import_id }).catch(() => {});
			}
			return;
		}
		if (!active || payload.import_id !== active.id) {
			return;
		}
		switch (payload.status) {
			case "awaiting_name": {
				const matches = Array.isArray(payload.matches) ? payload.matches : [];
				const hasMatches = matches.length > 0;
				active.phase = "naming";
				status.textContent = hasMatches ? "发现相同原图的已有项目" : "等待确认项目名称";
				nameTitle.textContent = hasMatches ? "发现相同原图" : "新建项目";
				confirm.textContent = hasMatches ? "另存新建" : "创建项目";
				hint.textContent = hasMatches
					? `已有 ${matches.length} 个项目使用此原图。可恢复或覆盖已有项目，也可输入新名称另存为独立项目。`
					: "确认后将在服务器上保存原图和编辑记录。";
				error.textContent = payload.message ?? "";
				renderNameMatches(matches, payload.active_project_id ?? null);
				setNameDialogDisabled(false);
				if (!dialog.open) {
					dialog.showModal();
				}
				syncSaveUi();
				name.select();
				break;
			}
			case "completed": {
				const chosenName = active.targetName || name.value.trim();
				const action = active.action ?? "create";
				if (chosenName) {
					activeName = { projectId: payload.project_id, name: chosenName };
					queriedNameForProjectId = payload.project_id;
					if (client.snapshot?.project_id === payload.project_id) {
						projectStatus.textContent = chosenName;
					}
				}
				warningProjectId = payload.project_id;
				creationWarning.textContent = payload.warning?.message ?? "";
				let doneText = `已创建项目：${chosenName}`;
				if (action === "restore") {
					doneText = payload.already_open
						? `已是当前项目：${chosenName}`
						: `已恢复项目：${chosenName}`;
				} else if (action === "overwrite") {
					doneText = `已覆盖项目：${chosenName}`;
				}
				finish(doneText);
				break;
			}
			case "cancelled":
				finish("已取消导入");
				break;
			case "failed":
				if (payload.warning?.message) {
					warningProjectId = client.snapshot?.project_id ?? null;
					creationWarning.textContent = payload.warning.message;
				}
				finish(payload.message, true);
				break;
		}
	});

	client.addEventListener("change", () => {
		connectionReady = true;
		saveUncertain = false;
		const project = client.snapshot;
		const projectId = project?.project_id ?? null;
		const switched = lastProjectId !== projectId;
		lastProjectId = projectId;
		if (manualSaving && manualSaving.projectId !== project?.project_id) {
			manualSaving = null;
		}
		if (warningProjectId !== project?.project_id) {
			creationWarning.textContent = "";
		}
		saveError.textContent = client.save?.unresolved_error?.message ?? "";
		if (projectsDialog.open) {
			if (switched) {
				loadProjectList();
			}
		} else if (!isSwitching()) {
			syncProjectName(project);
		}
		syncSaveUi();
	});
	connection.addEventListener("statuschange", () => {
		connectionReady = false;
		listRequestId += 1;
		nameQueryId += 1;
		queriedNameForProjectId = null;
		activeName = null;
		loadingList = false;
		listRefreshPending = false;
		lastProjectId = null;
		mutatingProject = false;
		closeRenameDialog();
		abandonedImportId = null;
		earlyOpenResults.clear();
		if (manualSaving) {
			manualSaving = null;
			saveUncertain = true;
			saveError.textContent = "连接已断开，保存结果尚未确认，重连后将同步最新状态";
		} else if (!saveUncertain) {
			saveError.textContent = "";
		}
		if (active) {
			finish("连接已断开，重连后请确认当前项目", true);
		} else {
			closeConfirmDialog();
		}
		if (opening) {
			opening = null;
			projectsDialog.close();
			status.setAttribute("data-error", "");
			status.textContent = "连接已断开，重连后请确认当前项目";
			onStateChange();
		} else if (projectsDialog.open) {
			projectsDialog.close();
		}
		syncSaveUi();
	});

	return {
		isBusy: () => active !== null || opening !== null,
		getProjectTitle,
		saveProject: triggerManualSave,
		updateButtons(available) {
			const busy = active !== null || opening !== null;
			button.disabled = !available || busy;
			button.textContent = active ? "正在导入" : "导入图片";
			openButton.disabled = !available || busy;
			openButton.textContent = opening ? "正在打开" : "打开项目";
			syncSaveUi();
		},
	};
}
