/** 操作历史面板，按记录标识复用按钮并同步当前游标 */
export class HistoryPanel {
	#panel = document.querySelector("#history-details");
	#list = this.#panel.querySelector("ol");
	#template = this.#panel.querySelector("template");
	#fields = [];
	#projectId;
	#revision;

	/** @param {(id: string) => void} restore - 请求恢复指定记录或基线 */
	constructor(restore) {
		this.#list.addEventListener("click", event => {
			const button = event.target.closest("button");
			if (button && !button.hasAttribute("aria-current")) {
				restore(button.dataset.entryId);
			}
		});
	}

	/** 断线期间保留历史供查看，暂停跳转 */
	set disabled(value) {
		this.#list.inert = value;
	}

	/**
	 * 使用参数控件的显示名称和服务端定义生成摘要格式
	 * @param {import("./parameters.js").ParameterDefinitions} definitions
	 */
	updateDefinitions(definitions) {
		this.#fields = Array.from(document.querySelectorAll("#parameters input[name]"), input => {
			const { name } = input;
			const { min, step } = definitions[name];
			const format = new Intl.NumberFormat("zh-CN", {
				signDisplay: min < 0 ? "exceptZero" : "auto",
				minimumFractionDigits: String(step).split(".")[1]?.length ?? 0,
				maximumFractionDigits: 10,
			});
			return { name, label: input.labels[0].textContent, format };
		});
		this.#revision = undefined;
	}

	/** 按操作来源生成摘要，手动调节和旧项目的单项变化展示具体数值 */
	#describe(entry, previous) {
		if (!previous) {
			return "起始状态";
		}
		switch (entry.source) {
			case "suggestion": return "应用建议";
			case "reset": return "重置参数";
			case "agent": return "Agent 调节";
		}
		const changed = this.#fields.filter(({ name }) => entry.parameters[name] !== previous.parameters[name]);
		if (!changed.length) {
			return "参数无变化";
		}
		if (!entry.source && changed.length > 1) {
			return "批量参数调整";
		}
		return changed.map(({ label, name, format }) => `${label} ${format.format(entry.parameters[name])}`).join("、");
	}

	/**
	 * 同步历史列表和当前位置
	 * @param {import("./project.js").ProjectSnapshot | null} project
	 */
	updateProject(project) {
		if (project?.project_id !== this.#projectId) {
			this.#list.replaceChildren();
			this.#panel.querySelector("p").hidden = !!project;
			this.#list.hidden = !project;
			this.#projectId = project?.project_id;
			this.#revision = undefined;
		}

		// 建议和预览就绪时可能再次收到同一版本的快照
		if (!project || project.parameters.revision === this.#revision) {
			return;
		}
		const refreshSummaries = this.#revision === undefined;
		this.#revision = project.parameters.revision;
		const { baseline, entries, cursor } = project.parameters.history;
		const records = [baseline, ...entries];

		// 先移除淘汰的基线和被截断的重做分支
		const ids = new Set(records.map(entry => entry.id));
		for (const button of this.#list.querySelectorAll("button")) {
			if (!ids.has(button.dataset.entryId)) {
				button.closest("li").remove();
			}
		}

		let added = false;
		for (const [index, entry] of records.entries()) {
			// 按历史顺序从列表底部复用已有记录，新增记录依次插到顶部
			let item = this.#list.children[this.#list.children.length - 1 - index];
			const created = !item;
			if (created) {
				item = this.#template.content.firstElementChild.cloneNode(true);
				item.querySelector("button").dataset.entryId = entry.id;
				this.#list.prepend(item);
				added = true;
			}

			// 旧记录成为基线时，序号和摘要都会改变
			const title = index ? `记录 #${index}` : "历史起点";
			const heading = item.querySelector("strong");
			const changed = heading.textContent !== title;
			if (changed) {
				heading.textContent = title;
			}
			if (refreshSummaries || created || (changed && index === 0)) {
				item.querySelector("span").textContent = this.#describe(entry, records[index - 1]);
			}

			const button = item.querySelector("button");
			const badge = item.querySelector("small");
			const state = index === cursor ? "当前" : index > cursor ? "可重做" : "";
			if (badge.textContent !== state) {
				badge.textContent = state;
				button.ariaCurrent = index === cursor ? "step" : null;
				button.toggleAttribute("data-redoable", index > cursor);
			}
		}
		if (added) {
			this.#list.children[entries.length - cursor].scrollIntoView({ block: "nearest", container: "nearest" });
		}
	}
}