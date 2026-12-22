import { uploadImage } from "./images.js";

/**
 * 管理一次上传、命名和创建，项目内容仍由服务端快照同步
 * @param {{connection: import("./socket.js").SocketConnection, client: import("./project.js").ProjectClient, onStateChange: () => void}} actions
 */
export function initializeProjectManagement({ connection, client, onStateChange }) {
	const fileInput = /** @type {HTMLInputElement} */ (document.querySelector('#files input[type="file"]'));
	const button = /** @type {HTMLButtonElement} */ (document.querySelector("#import-image"));
	const status = document.querySelector("#import-status");
	const dialog = /** @type {HTMLDialogElement} */ (document.querySelector("#name-dialog"));
	const form = /** @type {HTMLFormElement} */ (document.querySelector("#name-form"));
	const name = /** @type {HTMLInputElement} */ (document.querySelector("#project-name"));
	const confirm = /** @type {HTMLButtonElement} */ (document.querySelector("#name-confirm"));
	const cancel = /** @type {HTMLButtonElement} */ (document.querySelector("#name-cancel"));
	const hint = document.querySelector("#name-hint");
	const error = document.querySelector("#name-error");
	const saveError = document.querySelector("#save-error");
	const creationWarning = document.querySelector("#creation-warning");
	/** @type {{id: string | null, phase: string} | null} */
	let active = null;
	// 上传回执丢失后仍可能收到原申请的命名事件，记录标识以便自动取消释放名额
	/** @type {string | null} */
	let abandonedImportId = null;
	let warningProjectId = null;

	/** 终态和断线均结束本地等待，已受理的创建由后台继续处理 */
	function finish(message, failed = false) {
		dialog.close();
		active = null;
		status.toggleAttribute("data-error", failed);
		status.textContent = message;
		onStateChange();
	}

	button.addEventListener("click", () => fileInput.click());
	fileInput.addEventListener("change", async () => {
		const file = fileInput.files[0];
		fileInput.value = "";
		if (!file || active || button.disabled) {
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

	/** 等待当前标签页已排队的编辑，避免确认创建越过尚未发送的修改 */
	async function choose(create) {
		const task = active;
		if (task?.phase !== "naming") {
			return;
		}
		task.phase = "submitting";
		confirm.disabled = cancel.disabled = name.disabled = true;
		error.textContent = "";
		try {
			if (create) {
				await client.waitForEdits();
				if (task !== active) {
					return;
				}
				await connection.request("import.confirm", { import_id: task.id, name: name.value });
			} else {
				await connection.request("import.cancel", { import_id: task.id });
			}
			if (task === active && task.phase === "submitting") {
				task.phase = "accepted";
				dialog.close();
				status.textContent = create ? "正在创建项目" : "正在取消导入";
			}
		} catch (reason) {
			if (task !== active) {
				return;
			}
			if (reason.cause?.code === "IMPORT_EXPIRED") {
				finish(reason.message, true);
				return;
			}
			task.phase = "naming";
			error.textContent = reason.message;
			confirm.disabled = cancel.disabled = name.disabled = false;
			name.focus();
		}
	}

	form.addEventListener("submit", event => {
		event.preventDefault();
		choose(true);
	});
	cancel.addEventListener("click", () => choose(false));
	dialog.addEventListener("cancel", event => {
		event.preventDefault();
		choose(false);
	});

	connection.addEventListener("message", event => {
		const message = /** @type {MessageEvent} */ (event).data;
		const payload = message.payload;
		if (message.event === "project.save_failed" && payload.project_id === client.snapshot?.project_id) {
			saveError.textContent = payload.message;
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
			case "awaiting_name":
				active.phase = "naming";
				status.textContent = "等待确认项目名称";
				hint.textContent = payload.matching_count
					? `已有 ${payload.matching_count} 个项目使用此原图。请另取名称创建新项目。`
					: "确认后将在服务器上保存原图和编辑记录。";
				error.textContent = payload.message ?? "";
				confirm.disabled = cancel.disabled = name.disabled = false;
				if (!dialog.open) {
					dialog.showModal();
				}
				name.select();
				break;
			case "completed":
				warningProjectId = payload.project_id;
				creationWarning.textContent = payload.warning?.message ?? "";
				finish(`已创建项目：${name.value.trim()}`);
				break;
			case "cancelled":
				finish("已取消导入");
				break;
			case "failed":
				finish(payload.message, true);
				break;
		}
	});

	client.addEventListener("change", () => {
		if (warningProjectId !== client.snapshot?.project_id) {
			creationWarning.textContent = "";
		}
		saveError.textContent = client.save?.unresolved_error?.message ?? "";
	});
	connection.addEventListener("statuschange", () => {
		abandonedImportId = null;
		saveError.textContent = "";
		if (active) {
			finish("连接已断开，重连后请确认当前项目", true);
		}
	});

	return {
		isImporting: () => active !== null,
		updateButton(available) {
			button.disabled = !available || active !== null;
			button.textContent = active ? "正在导入" : "导入图片";
		},
	};
}
