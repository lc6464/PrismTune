/** 以纯文本展示一条消息 */
function append(parent, title, text) {
	const article = document.createElement("article");
	const heading = document.createElement("strong");
	const body = document.createElement("p");
	heading.textContent = title;
	body.textContent = text;
	article.append(heading, body);
	parent.append(article);
}

/** 工具参数由模型生成，格式有误时仍可展示服务端返回的失败原因 */
function toolLabel({ name, arguments: args }) {
	switch (name) {
		case "get_metrics": return "读取当前指标";
		case "set_parameters": return "调节参数";
		case "get_preview":
			try {
				return JSON.parse(args).source === "original" ? "读取原图" : "读取当前预览";
			} catch {
				return "读取预览";
			}
		default: return name;
	}
}

/** 生成服务端实际提交的目标值列表 */
function parameterDetails(changes) {
	const details = document.createElement("details");
	const summary = document.createElement("summary");
	summary.textContent = `已调节 ${changes.length} 项参数`;
	details.append(summary);
	details.open = true;
	const list = document.createElement("dl");
	for (const [name, { to }] of changes) {
		const label = document.querySelector(`#parameters input[name="${CSS.escape(name)}"]`)?.labels[0];
		const term = document.createElement("dt");
		const value = document.createElement("dd");
		term.textContent = label?.textContent ?? name;
		value.textContent = to;
		list.append(term, value);
	}
	details.append(list);
	return details;
}

/** 按工具执行顺序展示实时对话和本地归档 */
export class AgentTranscript {
	#log;
	#group;
	#calls;
	#active;

	constructor(log) {
		this.#log = log;
	}

	/** 从完整协议记录恢复各轮的工具摘要与最终回答 */
	restore(rounds) {
		this.#log.replaceChildren();
		this.#active = null;
		this.#group = null;
		this.#calls = [];
		for (const round of rounds) {
			this.start(round.prompt);
			for (const entry of round.entries) {
				this.record(entry);
			}
			this.finish(round);
		}
	}

	/** 开始展示一轮对话 */
	start(prompt) {
		this.#group = document.createElement("div");
		this.#calls = [];
		append(this.#group, "你", prompt);
		this.#log.append(this.#group);
	}

	/** 收起本轮调参明细，保留其他轮次的展开状态 */
	#collapseChanges() {
		for (const details of this.#group.querySelectorAll("details[open]")) {
			details.open = false;
		}
	}

	/** 服务端按序执行同批工具，每次开始时只展示当前一项 */
	startTool(call = this.#calls[0]) {
		if (!call) return;
		if (call.function.name === "set_parameters") this.#collapseChanges();
		const row = document.createElement("p");
		row.textContent = `${toolLabel(call.function)} · 执行中`;
		this.#group.append(row);
		this.#active = row;
	}

	/** 按调用标识配对工具结果，图像消息的内容为多段数组 */
	record(entry) {
		if (entry.tool_calls) {
			this.#calls = [...entry.tool_calls];
		}
		if (entry.role !== "tool") return;
		const index = this.#calls.findIndex(call => call.id === entry.tool_call_id);
		if (index < 0) return;
		const [call] = this.#calls.splice(index, 1);
		// 回放没有实时开始事件，按工具结果顺序恢复折叠状态
		if (!this.#active) this.startTool(call);
		const row = this.#active;
		this.#active = null;
		const label = toolLabel(call.function);
		let result = {};
		if (typeof entry.content === "string") {
			try {
				result = JSON.parse(entry.content);
			} catch {
				row.textContent = `${label} · 无法读取工具结果`;
				return;
			}
		}
		const changes = Object.entries(result.changes ?? {});
		if (result.error) {
			row.textContent = `${label}失败 · ${result.error}`;
			row.dataset.error = "";
		} else if (changes.length) {
			row.replaceWith(parameterDetails(changes));
		} else {
			row.textContent = `${label} · ${result.changes ? "参数未变化" : "完成"}`;
		}
	}

	/** 收到最终回答时收起调参明细，中断时保留已执行的调节供核对 */
	finish(round) {
		if (this.#active) {
			this.#active.textContent = `${toolLabel(this.#calls[0].function)} · 已中断`;
			this.#active = null;
		}
		if (round.status === "completed") {
			this.#collapseChanges();
			append(this.#group, "Agent", round.answer);
		} else {
			const label = round.status === "failed" ? "本轮失败"
				: round.status === "stopped" ? "已停止" : "对话中断";
			append(this.#group, label, round.message ?? "没有收到最终回答，已完成的调节仍可撤销");
		}
	}
}