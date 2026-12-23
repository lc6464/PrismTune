/**
 * @typedef {{exposure: number, gamma: number, contrast: number, denoising: number, sharpening: number}} BasicParameters
 * @typedef {BasicParameters & {red_gain: number, green_gain: number, blue_gain: number, saturation: number}} ImageParameters
 * @typedef {{status: string, unresolved_error: {code: string, message: string} | null}} SaveState
 * @typedef {"manual" | "suggestion" | "reset"} ParameterSource
 * @typedef {{id: string, parameters: ImageParameters, source: ParameterSource | "agent" | null}} HistoryEntry
 * @typedef {{baseline: HistoryEntry, entries: HistoryEntry[], cursor: number, limit: number}} ParameterHistory
 * @typedef {Omit<BasicParameters, "denoising"> & {denoising: number | null}} SuggestedParameters
 * @typedef {{revision: number, current_parameters: ImageParameters, suggested_parameters: SuggestedParameters | null, history: ParameterHistory}} ParameterSnapshot
 */

/**
 * 当前项目的服务端快照
 * @typedef {object} ProjectSnapshot
 * @property {string} project_id
 * @property {string} source_format
 * @property {{width: number, height: number, bit_depth: number, sha256: string}} source_image
 * @property {import("./analysis.js").ImageMetrics} original_metrics
 * @property {ParameterSnapshot} parameters
 * @property {"idle" | "computing" | "failed"} suggestion_status
 * @property {{preview_key: string, metrics: import("./analysis.js").ImageMetrics} | null} preview
 * @property {boolean} preview_failed
 */

/**
 * 同步活动项目快照，按提交顺序执行带版本的项目操作
 * @fires ProjectClient#initialized 首连和重连时在应用项目快照前触发
 * @fires ProjectClient#change 每次收到完整快照时触发
 * @fires ProjectClient#editingchange 本地 Agent 编辑权变化时触发
 */
export class ProjectClient extends EventTarget {
	#connection;

	/** @type {ProjectSnapshot | null} */
	#snapshot = null;
	#diskProjectId = null;
	#agentBusy = false;
	#localAgentBusy = false;

	/** @type {SaveState | null} */
	#save = null;

	// 每次换图或重连后重新建立提交上下文
	/** @type {{id: string, revision: number, pending: Promise<void>} | null} */
	#session = null;

	/** @param {import("./socket.js").SocketConnection} connection - 项目使用的控制连接 */
	constructor(connection) {
		super();
		this.#connection = connection;
		connection.addEventListener("statuschange", () => {
			this.#session = null;
			this.#snapshot = null;
			this.#save = null;
			this.#diskProjectId = null;
			this.#agentBusy = false;
		});
		connection.addEventListener("message", event => {
			const message = /** @type {MessageEvent} */ (event).data;
			if (message.type !== "event") {
				return;
			}
			if (message.event === "session.initialized") {
				this.dispatchEvent(new CustomEvent("initialized", { detail: message.payload }));
				this.#update(message.payload);
			} else if (message.event === "project.state") {
				this.#update(message.payload);
			}
		});
	}

	/** 最近一次同步的完整项目快照 */
	get snapshot() {
		return this.#snapshot;
	}

	/** 当前连接可见的保存状态，未绑定时为空 */
	get save() {
		return this.#save;
	}

	/** 切换项目或启动对话前等候已登记的编辑，失败或换图时中止后续操作 */
	async waitForEdits() {
		const session = this.#session;
		if (!session) {
			await undefined;
			if (this.#session !== null) {
				throw new Error("项目已切换或连接已断开");
			}
			return;
		}
		await this.#drainEdits(session);
	}

	/** 依次排空当前会话已排队的编辑提交，先前编辑失败时向调用方传播错误 */
	async #drainEdits(session) {
		while (session === this.#session) {
			const pending = session.pending;
			await pending;
			if (session !== this.#session) {
				throw new Error("项目已切换或连接已断开");
			}
			if (session.pending === pending) {
				return;
			}
		}
		throw new Error("项目已切换或连接已断开");
	}

	/** 项目库中已绑定的稳定标识 */
	get diskProjectId() {
		return this.#diskProjectId;
	}

	/** 当前项目的参数编辑权是否由 Agent 占用 */
	get agentBusy() {
		// 发起端立即锁定，服务端状态同步其他连接和重连后的页面
		return this.#agentBusy || this.#localAgentBusy;
	}

	/** 在等待服务端广播时同步发起端的编辑锁 */
	setLocalAgentBusy(busy) {
		if (this.#localAgentBusy !== busy) {
			this.#localAgentBusy = busy;
			this.dispatchEvent(new Event("editingchange"));
		}
	}

	/**
	 * 首连、广播和冲突恢复共用完整快照，同一版本也可能更新预览、保存进度或编辑权
	 * @param {{project: ProjectSnapshot | null, agent_busy: boolean, disk_project_id: string | null, save: SaveState | null}} state - 完整项目状态
	 */
	#update({ project, agent_busy, disk_project_id, save }) {
		if (!project) {
			this.#session = null;
		} else if (this.#session?.id !== project.project_id) {
			this.#session = {
				id: project.project_id,
				revision: project.parameters.revision,
				pending: Promise.resolve(),
			};
		} else {
			// 已确认的编辑可能仍在等待对应的广播
			this.#session.revision = Math.max(this.#session.revision, project.parameters.revision);
		}
		this.#snapshot = project;
		this.#diskProjectId = disk_project_id;
		this.#save = save;
		this.#agentBusy = agent_busy;
		this.dispatchEvent(new Event("change"));
	}

	/**
	 * 依次发送项目操作，前一次提交失败时放弃依赖它的后续操作
	 * @param {string} method - 项目操作方法名
	 * @param {object} fields - 操作所需的附加参数
	 */
	async #submit(method, fields = {}) {
		const session = this.#session;
		if (!session) {
			throw new Error("当前没有已同步的项目");
		}

		// 串行等待响应，换图和断线会使旧操作失效
		const operation = session.pending.then(() => this.#send(session, method, fields));
		session.pending = operation;
		try {
			await operation;
		} finally {
			if (session.pending === operation) {
				session.pending = Promise.resolve();
			}
		}
	}

	/** 用最近确认的版本提交操作，冲突时重新同步完整快照 */
	async #send(session, method, fields) {
		if (session !== this.#session) {
			throw new Error("项目已切换或连接已断开");
		}
		try {
			const result = await this.#connection.request(method, {
				project_id: session.id,
				expected_revision: session.revision,
				...fields,
			});
			if (typeof result?.revision === "number") {
				session.revision = Math.max(session.revision, result.revision);
			}
		} catch (error) {
			if (session === this.#session && ["PROJECT_CHANGED", "REVISION_CONFLICT"].includes(error.cause?.code)) {
				const state = await this.#connection.request("project.get_state");
				if (session === this.#session) {
					this.#update(state);
				}
			}
			throw error;
		}
	}

	/**
	 * 一次提交一组调节值
	 * @param {Partial<ImageParameters>} parameters - 需要修改的参数
	 * @param {ParameterSource} source - 操作历史中的调节来源
	 */
	setParameters(parameters, source = "manual") {
		return this.#submit("parameters.set", { parameters: { ...parameters }, source });
	}

	/** 请求重新计算原图建议 */
	recalculateSuggestions() {
		return this.#submit("suggestions.recalculate");
	}

	/** 撤销一步 */
	undo() {
		return this.#submit("history.undo");
	}

	/** 重做一步 */
	redo() {
		return this.#submit("history.redo");
	}

	/**
	 * 恢复指定历史项或基线
	 * @param {string} targetId - 历史项或基线的 UUID
	 */
	restore(targetId) {
		return this.#submit("history.restore", { target_id: targetId });
	}

	/** 请求重新生成当前预览 */
	retryPreview() {
		return this.#submit("preview.retry");
	}

	/**
	 * 等待当前会话已排队的编辑完成后立即手动保存，不阻塞也不连带丢弃后续独立编辑
	 */
	async saveProject() {
		const session = this.#session;
		if (!session) {
			throw new Error("当前没有已同步的项目");
		}
		await this.#drainEdits(session);
		return this.#send(session, "project.save", {});
	}
}