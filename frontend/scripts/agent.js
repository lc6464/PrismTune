import { AgentProviderSettings } from "./agent-provider.js";
import { buildHistory, hasIncompleteRound, loadRounds, removeLastRound, reserveRound, saveRound, withAgentSession } from "./agent-store.js";
import { AgentTranscript } from "./agent-transcript.js";
import { initializeArchives } from "./agent-archives.js";

/**
 * 将项目对话、模型设置及本地归档接入现有控制连接
 * @param {import("./project.js").ProjectClient} client - 活动项目客户端
 * @param {import("./socket.js").SocketConnection} connection - 项目使用的控制连接
 */
export function initializeAgent(client, connection) {
	const panel = document.querySelector("#agent");
	const status = panel.querySelector('[role="status"]');
	const transcript = new AgentTranscript(panel.querySelector('[role="log"]'));
	const scroll = panel.querySelector(".panel-content");
	const form = panel.querySelector("form");
	const settings = form.querySelector("details");
	const provider = new AgentProviderSettings(settings);
	const prompt = form.querySelector("textarea");
	const send = form.querySelector('button[type="submit"]');
	const stop = form.querySelector('footer button[type="button"]');
	const remove = panel.querySelector("[data-delete-round]");
	// 每轮附带最新参数和预览，同一原图的不同编辑项目共享对话
	// 运行时标识仍用于隔离项目切换前后的写入
	let projectId;
	let sessionKey;
	let ready = false;
	let available = false;
	let limit = 0;
	let maxHistoryBytes = 0;
	let rounds = null;
	let turn = null;
	let notice = "";
	let removing = false;

	initializeArchives(panel, () => sessionKey);
	form.addEventListener("input", update);
	prompt.addEventListener("keydown", event => {
		if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
		event.preventDefault();
		if (!event.repeat && !send.disabled) form.requestSubmit(send);
	});

	/** 距离底部一行以内时跟随新消息，向上翻阅时保留阅读位置 */
	function nearEnd() {
		return scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 24;
	}

	/** 同步发送、停止、末轮删除以及本地编辑锁 */
	function update() {
		// 发起端从提交开始锁定控件，其他页面以服务端广播为准
		client.setLocalAgentBusy(turn !== null);
		const full = rounds !== null && rounds.length >= limit;
		const incomplete = rounds !== null && hasIncompleteRound(rounds);
		const busy = client.agentBusy || removing;
		prompt.disabled = !ready || !available || !projectId || !rounds || busy || full || incomplete;
		send.disabled = prompt.disabled || !prompt.value.trim() || !provider.ready;
		provider.disabled = turn !== null;
		stop.disabled = !ready || !turn?.id || turn.stopping;
		remove.hidden = !rounds?.length || !projectId || turn !== null;
		remove.disabled = !ready || !available || busy;
		status.textContent = turn?.progress || notice || (
			!ready ? "等待连接" : !available ? "当前不可用" : !projectId ? (rounds?.length ? "请重开原图以继续" : "请先导入图片")
				: !rounds ? "正在读取对话" : client.agentBusy ? "Agent 正在编辑"
					: incomplete ? "存在未完成的回合，请从末轮开始删除"
						: full ? "已满，请删除末轮" : `${rounds.length} / ${limit} 轮`
		);
	}

	/** 同一原图可能连续打开多次，按运行时标识过滤旧的异步读结果 */
	async function loadSession(target, id) {
		try {
			const saved = await loadRounds(target);
			if (id === projectId && !turn) {
				rounds = saved;
				transcript.restore(rounds);
				update();
				scroll.scrollTop = scroll.scrollHeight;
			}
		} catch {
			if (id === projectId) {
				notice = "无法读取浏览器对话记录";
			}
		} finally {
			update();
		}
	}

	connection.addEventListener("statuschange", () => {
		ready = false;
		// 断开时结束旧回合的本地等待，已收到的记录仍由原项目归档
		turn?.done.resolve({ status: "interrupted", message: "连接已断开，已完成的调节仍可撤销" });
		update();
	});
	client.addEventListener("initialized", event => {
		available = event.detail.agent_available;
		limit = event.detail.agent_history_limit;
		maxHistoryBytes = event.detail.agent_history_bytes;
		ready = true;
	});
	client.addEventListener("change", () => {
		const nextProject = client.snapshot?.project_id;
		if (nextProject !== projectId) {
			turn?.done.resolve({ status: "interrupted", message: "项目已切换" });
			turn = null;
			notice = "";
			prompt.value = "";
			projectId = nextProject;
			// 服务重启后可继续查看刚才的对话，重新打开图片后再恢复发送
			if (nextProject) {
				sessionKey = `image:${client.snapshot.source_image.sha256}`;
				rounds = null;
				transcript.restore([]);
				void loadSession(sessionKey, projectId);
			}
		}
		update();
	});

	form.addEventListener("submit", async event => {
		event.preventDefault();
		const text = prompt.value.trim();
		if (send.disabled || !text || turn) {
			return;
		}
		const target = sessionKey;
		const id = projectId;
		const configuration = provider.value;
		provider.save();
		const pending = {
			id: null, progress: "正在提交", stopping: false, done: Promise.withResolvers(),
			round: null, saving: Promise.resolve(),
		};
		turn = pending;
		notice = "";
		update();
		try {
			// 本页已锁定新输入，先提交排队的调节，让首帧包含用户最后的修改
			await client.waitForEdits();
			// 浏览器锁覆盖登记、请求和终态归档，避免另一标签页删除正在写入的末轮
			await withAgentSession(target, async () => {
				if (turn !== pending || !ready) {
					return;
				}
				const reserved = await reserveRound(target, text, limit);
				if (!reserved) {
					throw new Error("对话已满或存在未完成的回合，请从末轮开始删除");
				}
				const { rounds: previous, round } = reserved;
				pending.round = round;
				// 登记后再检查连接和项目，避免异步等待期间换图仍发出请求
				if (turn !== pending || !ready) {
					await removeLastRound(target, round.id);
					return;
				}
				let history;
				try {
					history = buildHistory(previous, maxHistoryBytes);
				} catch (error) {
					await removeLastRound(target, round.id);
					throw error;
				}
				try {
					const result = await connection.request("agent.start", {
						project_id: id, prompt: text, provider: configuration, history,
					});
					pending.id = result.turn_id;
				} catch (error) {
					// 明确拒绝时撤销占位，断线等无法确认受理结果时保留中断记录
					if (error.cause?.type === "response") {
						await removeLastRound(target, round.id);
					} else {
						await saveRound({ ...round, status: "interrupted", message: error.message });
					}
					throw error;
				}
				if (turn === pending) {
					pending.progress = "正在分析";
					prompt.value = "";
					rounds = [...previous, round];
					transcript.start(text);
					scroll.scrollTop = scroll.scrollHeight;
					update();
				}
				// 终态排在已收到的协议消息之后持久化
				const result = await pending.done.promise;
				await pending.saving;
				Object.assign(round, result);
				await saveRound(round);
				if (turn === pending) {
					const atEnd = nearEnd();
					transcript.finish(round);
					turn = null;
					update();
					if (atEnd) scroll.scrollTop = scroll.scrollHeight;
				}
			});
		} catch (error) {
			if (projectId === id) {
				notice = error.name === "QuotaExceededError" ? "浏览器空间不足，请在模型设置中清理本地对话"
					: error.message || "未能保存本轮对话";
			}
		} finally {
			// 请求失败或归档异常时，按实际写入结果恢复面板
			if (turn === pending) {
				turn = null;
				await loadSession(target, id);
			}
			update();
		}
	});

	stop.addEventListener("click", async () => {
		const pending = turn;
		if (!pending?.id || pending.stopping) {
			return;
		}
		pending.stopping = true;
		update();
		try {
			// 等待服务端收回编辑权，再归档用户主动停止的结果
			await connection.request("agent.cancel", { turn_id: pending.id });
			pending.done.resolve({ status: "stopped", message: "已停止，已完成的调节仍可撤销" });
		} catch (error) {
			if (turn === pending) {
				pending.stopping = false;
				pending.progress = error.message;
			}
		} finally {
			update();
		}
	});

	remove.addEventListener("click", async () => {
		const target = sessionKey;
		const id = projectId;
		const last = rounds?.at(-1);
		if (!last || !confirm("删除最后一轮对话？已经应用的参数修改会保留。")) {
			return;
		}
		removing = true;
		update();
		try {
			await withAgentSession(target, async () => {
				if (!await removeLastRound(target, last.id)) {
					throw new Error("末轮已变更，请重新确认");
				}
			});
			if (projectId === id) notice = "";
		} catch (error) {
			if (projectId === id) notice = error.message;
		} finally {
			removing = false;
			await loadSession(target, id);
		}
	});

	connection.addEventListener("message", event => {
		const { event: name, payload } = event.data;
		const pending = turn;
		if (name !== "agent.updated" || pending?.id !== payload.turn_id) {
			return;
		}
		const atEnd = nearEnd();
		switch (payload.status) {
			case "record": {
				const round = pending.round;
				round.entries.push(payload.entry);
				transcript.record(payload.entry);
				// 为每次写入固定消息列表，按 WebSocket 的接收顺序归档
				const snapshot = { ...round, entries: [...round.entries] };
				pending.saving = pending.saving.then(() => saveRound(snapshot)).catch(() => {
					pending.progress = "暂时无法归档对话";
				});
				break;
			}
			case "thinking":
				pending.progress = "正在分析";
				break;
			case "tool_started":
				transcript.startTool();
				pending.progress = payload.tool === "get_preview" ? "正在读取预览"
					: payload.tool === "get_metrics" ? "正在读取指标" : "正在调用工具";
				break;
			case "completed":
				pending.done.resolve({ status: "completed", answer: payload.answer });
				break;
			case "failed":
				pending.done.resolve({ status: "failed", message: payload.message });
				break;
		}
		update();
		if (atEnd) scroll.scrollTop = scroll.scrollHeight;
	});
	update();
}