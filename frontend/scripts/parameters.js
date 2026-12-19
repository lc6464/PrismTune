/**
 * 绑定手动调节控件，按项目快照同步已提交的参数
 * @param {import("./project.js").ProjectClient} client - 当前项目客户端
 * @param {import("./socket.js").SocketConnection} connection - 项目使用的控制连接
 */
export async function initializeParameters(client, connection) {
	const status = document.querySelector("#parameter-status");
	const resetAll = document.querySelector("#reset-parameters");
	const template = document.querySelector("#parameter-control");
	const controls = new Map();
	const inputs = document.querySelectorAll("#parameters input[name]");
	const defaults = {};
	let projectId;

	/** 将快照值或中性值同步到数值框和滑块 */
	function synchronize() {
		const project = client.snapshot;
		const changed = projectId !== project?.project_id;
		projectId = project?.project_id;
		if (changed) {
			status.textContent = "";
		}
		resetAll.disabled = !project;
		for (const [name, control] of controls) {
			// 换图和断线时丢弃草稿，预览到达时保留正在输入的值
			if (changed) {
				control.editing = false;
			}
			control.fieldset.disabled = !project;
			if (!control.editing) {
				const value = project?.parameters.current_parameters[name] ?? defaults[name];
				control.number.value = control.range.value = String(value);
			}
		}
	}

	/** 一次提交一个参数补丁，失败时恢复当前项目的有效值 */
	async function submit(patch) {
		const id = projectId;
		status.textContent = "";
		try {
			await client.setParameters(patch);
		} catch (error) {
			if (projectId === id) {
				synchronize();
				status.setAttribute("data-error", "");
				status.textContent = error.message;
			}
		}
	}

	// 参数定义独立于活动项目，首次载入后可供后续导入复用
	let definitions;
	try {
		const response = await fetch("api/parameters");
		if (!response.ok) {
			throw new Error(response.statusText);
		}
		definitions = await response.json();
		if ([...inputs].some(input => !definitions[input.name])) {
			throw new Error("参数定义不完整");
		}
	} catch {
		status.setAttribute("data-error", "");
		status.textContent = "参数定义加载失败，请刷新页面重试";
		return;
	}
	status.textContent = "";

	for (const number of inputs) {
		const name = number.name;
		const label = number.labels[0];
		const { min, max, step, default: neutral } = definitions[name];
		defaults[name] = neutral;

		// 每组控件共用同一份范围、步长与重置值
		const fragment = template.content.cloneNode(true);
		const range = fragment.querySelector("input");
		const reset = fragment.querySelector("button");
		range.setAttribute("aria-label", label.textContent);
		reset.setAttribute("aria-label", `重置${label.textContent}`);
		const [lower, center, upper] = fragment.querySelectorAll("span");
		lower.textContent = min;
		center.textContent = `中性 ${neutral}`;
		upper.textContent = max;
		label.after(fragment);

		const control = { number, range, fieldset: number.closest("fieldset"), editing: false };
		controls.set(name, control);
		for (const input of [number, range]) {
			Object.assign(input, { min, max, step });
			input.addEventListener("input", () => {
				control.editing = true;
				if (input.validity.valid) {
					const other = input === range ? number : range;
					other.value = input.value;
				}
			});
			// 输入回到原值时浏览器可能省略 change，失焦后仍需结束编辑
			input.addEventListener("blur", () => {
				if (control.editing) {
					control.editing = false;
					synchronize();
				}
			});
			// 拖动过程中只更新本地显示，确认后才生成一次历史操作
			input.addEventListener("change", () => {
				if (!control.editing) {
					return;
				}
				control.editing = false;
				if (!input.validity.valid) {
					status.setAttribute("data-error", "");
					status.textContent = `${label.textContent} 请输入 ${min} 至 ${max} 之间的数值，步长为 ${step}`;
					synchronize();
					return;
				}
				submit({ [name]: input.valueAsNumber });
			});
		}
		reset.addEventListener("click", () => submit({ [name]: neutral }));
	}
	resetAll.addEventListener("click", () => submit(defaults));
	connection.addEventListener("statuschange", synchronize);
	client.addEventListener("change", synchronize);
	synchronize();
}