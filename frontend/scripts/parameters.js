/** @typedef {Record<string, {min: number, max: number, step: number, default: number}>} ParameterDefinitions */

/**
 * 绑定参数调节控件，按项目快照同步当前值与原图建议
 * @param {import("./project.js").ProjectClient} client - 当前项目客户端
 * @param {import("./socket.js").SocketConnection} connection - 项目使用的控制连接
 * @returns {(definitions: ParameterDefinitions) => void} 首连和重连时应用参数定义
 */
export function initializeParameters(client, connection) {
	const status = document.querySelector("#parameter-status");
	const resetAll = document.querySelector("#reset-parameters");
	const recalculate = document.querySelector("#recalculate-suggestions");
	const applyAll = document.querySelector("#apply-suggestions");
	const suggestionStatus = document.querySelector("#suggestion-status");
	const template = document.querySelector("#parameter-control");
	const controls = new Map();
	const inputs = document.querySelectorAll("#parameters input[name]");
	let defaults = {};
	let projectId;

	/** 同步建议与已提交的参数，保留当前项目的输入草稿 */
	function synchronize() {
		const project = client.snapshot;
		const changed = projectId !== project?.project_id;
		projectId = project?.project_id;
		if (changed) {
			status.textContent = "";
		}
		const locked = client.agentBusy;
		resetAll.disabled = !project || locked;
		const computing = project?.suggestion_status === "computing";
		const failed = project?.suggestion_status === "failed";
		const suggestions = project?.parameters.suggested_parameters;
		recalculate.disabled = !project || computing;
		recalculate.textContent = computing ? "计算中" : failed ? "重试计算" : "重算建议";
		suggestionStatus.textContent = failed
			? (suggestions ? "重算失败，已保留上次建议" : "建议计算失败")
			: "";
		applyAll.disabled = true;
		for (const [name, control] of controls) {
			// 换图、断线或 Agent 接管时放弃草稿，普通预览更新保留正在输入的值
			if (changed || locked) {
				control.editing = false;
			}
			control.fieldset.disabled = !project || locked;
			const value = project?.parameters.current_parameters[name] ?? defaults[name];
			if (!control.editing && value !== undefined) {
				control.number.value = String(value);
				control.range.value = String(value);
			}

			// 重算时仍可应用上次成功的建议，零值表示有效的调节目标
			const target = suggestions?.[name];
			control.apply.textContent = target != null
				? `建议 ${target}`
				: target === null ? "无法可靠估计" : "暂无建议";
			control.apply.disabled = target == null || target === value;
			if (!locked && !control.apply.disabled) {
				applyAll.disabled = false;
			}
		}
	}

	/** 处理参数操作的失败提示，换图后丢弃旧项目的错误 */
	async function run(operation) {
		const id = projectId;
		status.textContent = "";
		try {
			await operation;
		} catch (error) {
			if (projectId === id) {
				synchronize();
				status.setAttribute("data-error", "");
				status.textContent = error.message;
			}
		}
	}

	/**
	 * 更新控件范围、步长及重置用的中性值
	 * @param {ParameterDefinitions} definitions
	 */
	function updateDefinitions(definitions) {
		defaults = {};
		for (const [name, control] of controls) {
			const { min, max, step, default: neutral } = definitions[name];
			defaults[name] = neutral;
			control.lower.textContent = min;
			control.upper.textContent = max;
			control.reset.title = `重置为中性值 ${neutral}`;
			for (const input of [control.number, control.range]) {
				Object.assign(input, { min, max, step });
			}
		}
	}

	for (const number of inputs) {
		const name = number.name;
		const label = number.labels[0];
		// 每组控件只创建一次，重连时沿用现有监听器
		const fragment = template.content.cloneNode(true);
		const range = fragment.querySelector("input");
		const reset = fragment.querySelector("button");
		range.setAttribute("aria-label", label.textContent);
		reset.setAttribute("aria-label", `重置${label.textContent}`);
		const apply = fragment.querySelector("small button");
		apply.title = `应用${label.textContent}建议`;
		const [lower, upper] = fragment.querySelectorAll("span");
		label.after(fragment);

		const control = { number, range, reset, apply, lower, upper, fieldset: number.closest("fieldset"), editing: false };
		controls.set(name, control);
		for (const input of [number, range]) {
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
					status.textContent = `${label.textContent} 请输入 ${input.min} 至 ${input.max} 之间的数值，步长为 ${input.step}`;
					synchronize();
					return;
				}
				run(client.setParameters({ [name]: input.valueAsNumber }));
			});
		}
		reset.addEventListener("click", () => run(client.setParameters({ [name]: defaults[name] }, "reset")));
		apply.addEventListener("click", () => {
			const value = client.snapshot?.parameters.suggested_parameters?.[name];
			if (value != null) {
				run(client.setParameters({ [name]: value }, "suggestion"));
			}
		});
	}
	resetAll.addEventListener("click", () => run(client.setParameters(defaults, "reset")));
	recalculate.addEventListener("click", () => run(client.recalculateSuggestions()));
	applyAll.addEventListener("click", () => {
		// 一次提交所有可用建议，撤销时整体恢复
		const suggestions = client.snapshot.parameters.suggested_parameters;
		const available = Object.entries(suggestions).filter(([, value]) => value != null);
		run(client.setParameters(Object.fromEntries(available), "suggestion"));
	});
	connection.addEventListener("statuschange", synchronize);
	client.addEventListener("change", synchronize);
	client.addEventListener("editingchange", synchronize);
	return updateDefinitions;
}