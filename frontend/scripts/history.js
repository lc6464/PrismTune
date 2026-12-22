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
			const { min, step, default: neutral } = definitions[name];
			const format = new Intl.NumberFormat("zh-CN", {
				signDisplay: min < 0 ? "exceptZero" : "auto",
				minimumFractionDigits: String(step).split(".")[1]?.length ?? 0,
				maximumFractionDigits: 10,
			});
			return { name, label: input.labels[0].textContent, neutral, format };
		});
		this.#revision = undefined;
	}

	/** 相邻记录间的参数变化，基线相对中性值计算 */
	#describe(current, previous) {
		const parts = [];
		for (const { name, label, neutral, format } of this.#fields) {
			if (current[name] !== (previous?.[name] ?? neutral)) {
				parts.push(`${label} ${format.format(current[name])}`);
			}
		}
		return parts.join("、") || (previous ? "参数无变化" : "中性参数");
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

		// 保留的记录顺序固定，淘汰旧基线和截断重做分支后只需在末尾追加
		const ids = new Set(records.map(entry => entry.id));
		for (const button of this.#list.querySelectorAll("button")) {
			if (!ids.has(button.dataset.entryId)) {
				button.closest("li").remove();
			}
		}

		let added = false;
		for (const [index, entry] of records.entries()) {
			let item = this.#list.children[index];
			const created = !item;
			if (created) {
				item = this.#template.content.firstElementChild.cloneNode(true);
				item.querySelector("button").dataset.entryId = entry.id;
				this.#list.append(item);
				added = true;
			}

			// 旧记录成为基线时，序号和摘要的参照值都会改变
			const title = index ? `记录 #${index}` : "历史起点";
			const heading = item.querySelector("strong");
			const changed = heading.textContent !== title;
			if (changed) {
				heading.textContent = title;
			}
			if (refreshSummaries || created || (changed && index === 0)) {
				item.querySelector("span").textContent = this.#describe(entry.parameters, records[index - 1]?.parameters);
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
			this.#list.children[cursor].scrollIntoView({ block: "nearest", container: "nearest" });
		}
	}
}