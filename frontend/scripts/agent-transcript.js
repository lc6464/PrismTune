/** 以纯文本展示一个对话条目 */
function append(parent, title, text) {
	const article = document.createElement("article");
	const heading = document.createElement("strong");
	const body = document.createElement("p");
	heading.textContent = title;
	body.textContent = text;
	article.append(heading, body);
	parent.append(article);
}

/** 从工具结果提取实际执行的调节和可展示的错误 */
export function showToolResult(parent, { changes, error }) {
	if (error) {
		append(parent, "工具未执行", error);
		return;
	}
	const lines = Object.entries(changes ?? {}).map(([name, { from, to }]) => {
		const label = document.querySelector(`#parameters input[name="${CSS.escape(name)}"]`)?.labels[0];
		return `${label?.textContent ?? name} ${from} → ${to}`;
	});
	if (lines.length) {
		append(parent, "已调节", lines.join("\n"));
	}
}

/** 渲染一个回合的可见内容，推理和原始视觉消息保留在归档中 */
export function renderRound(round, active = false) {
	const group = document.createElement("div");
	append(group, "你", round.prompt);
	// 从原始归档恢复可见的调节摘要，预览等多段内容无需渲染到聊天记录
	for (const entry of round.entries) {
		if (entry.role !== "tool" || typeof entry.content !== "string") {
			continue;
		}
		try {
			showToolResult(group, JSON.parse(entry.content));
		} catch {
			// 工具原始内容已归档，界面只呈现可用的摘要
		}
	}
	if (round.status === "completed") {
		append(group, "Agent", round.answer);
	} else if (!active) {
		const label = round.status === "failed" ? "本轮失败"
			: round.status === "stopped" ? "已停止" : "对话中断";
		append(group, label, round.message ?? "没有收到最终回答，已完成的调节仍可撤销");
	}
	return group;
}