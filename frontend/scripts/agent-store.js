// 同一站点下的不同部署路径各自保存对话
const scope = new URL("./", location.href).pathname;
let database;

/** 按原图和轮次编号保存记录，沿用原有的 project 键字段 */
function openDatabase() {
	database ??= new Promise((resolve, reject) => {
		const request = indexedDB.open(`PrismTune:${scope}:agent`, 1);
		request.onupgradeneeded = () => request.result.createObjectStore("rounds", { keyPath: ["project", "number"] });
		request.onsuccess = () => resolve(request.result);
		request.onerror = () => reject(request.error);
	});
	return database;
}

/** 在事务完成后返回结果，写入失败时由面板显示错误 */
async function storeRounds(mode, operation) {
	const db = await openDatabase();
	return new Promise((resolve, reject) => {
		const transaction = db.transaction("rounds", mode);
		let value;
		transaction.oncomplete = () => resolve(value);
		transaction.onabort = () => reject(transaction.error);
		operation(transaction.objectStore("rounds"), result => { value = result; });
	});
}

/** 同一原图的完整轮次键范围 */
function roundKeys(project) {
	return IDBKeyRange.bound([project, 0], [project, Number.MAX_SAFE_INTEGER]);
}

/** 读取记录，按发送顺序返回 */
export function loadRounds(project) {
	return storeRounds("readonly", (store, done) => {
		const request = store.getAll(roundKeys(project));
		request.onsuccess = () => done(request.result);
	});
}

/** 检查回放前是否需要删除未完成回合 */
export function hasIncompleteRound(rounds) {
	return rounds.some(round => round.status !== "completed");
}

/**
 * 在同一事务中检查余量并登记一个用户回合
 *
 * 占位记录先于服务端请求写入。收到终态后更新同一条记录。
 */
export function reserveRound(project, prompt, limit) {
	return storeRounds("readwrite", (store, done) => {
		const request = store.getAll(roundKeys(project));
		request.onsuccess = () => {
			const rounds = request.result;
			// 在写入事务中复核完整性，其他标签页可能已登记新回合
			if (rounds.length >= limit || hasIncompleteRound(rounds)) {
				done(null);
				return;
			}
			const last = rounds.at(-1);
			// 轮次编号用于排序，独立标识用于区分删除后占用同一编号的新回合
			const round = {
				project, number: (last?.number ?? 0) + 1,
				id: Array.from(crypto.getRandomValues(new Uint32Array(4))).join("-"),
				prompt, entries: [], status: "pending",
			};
			store.add(round);
			done({ rounds, round });
		};
	});
}

/** 更新当前轮的归档内容，写入前复核占位记录 */
export async function saveRound(round) {
	const saved = await storeRounds("readwrite", (store, done) => {
		const request = store.get([round.project, round.number]);
		request.onsuccess = () => {
			const current = request.result;
			// 删除后可能复用轮次编号，迟到的写入只能更新原占位
			if (current?.id === round.id && current.status === "pending") {
				store.put(round);
				done(true);
			} else {
				done(false);
			}
		};
	});
	if (!saved) {
		throw new Error("本轮记录已变更，无法保存");
	}
}

/** 原子删除对话末轮，确认期间末轮变化时保持原记录 */
export function removeLastRound(project, id) {
	return storeRounds("readwrite", (store, done) => {
		const request = store.openCursor(roundKeys(project), "prev");
		request.onsuccess = () => {
			const cursor = request.result;
			if (cursor?.value.id === id) {
				cursor.delete();
				done(true);
			} else {
				done(false);
			}
		};
	});
}

/** 在同一原图的浏览器锁内运行操作，持锁至操作完成 */
export function withAgentSession(project, operation) {
	if (!navigator.locks) {
		return operation();
	}
	return navigator.locks.request(`PrismTune:${scope}:agent:${project}`, { ifAvailable: true }, lock => {
		if (!lock) {
			throw new Error("此图片的对话正在另一个标签页中使用");
		}
		return operation();
	});
}

/**
 * 按原图汇总归档轮数和序列化大小
 *
 * 仅在打开管理界面时逐轮读取，避免将所有图片的预览同时载入内存。
 */
export function listArchives() {
	return storeRounds("readonly", (store, done) => {
		const archives = [];
		const request = store.openCursor();
		request.onsuccess = () => {
			const cursor = request.result;
			if (!cursor) {
				done(archives);
				return;
			}
			const round = cursor.value;
			let archive = archives.at(-1);
			if (archive?.project !== round.project) {
				archive = { project: round.project, prompt: round.prompt.slice(0, 40), count: 0, bytes: 0 };
				archives.push(archive);
			}
			archive.count++;
			archive.bytes += new Blob([JSON.stringify(round)]).size;
			archive.lastId = round.id;
			cursor.continue();
		};
	});
}

/** 清理已确认的整份归档，其他标签页发送或删除末轮后须重新确认 */
export function removeArchive({ project, lastId }) {
	return withAgentSession(project, () => storeRounds("readwrite", (store, done) => {
		const keys = roundKeys(project);
		const request = store.openCursor(keys, "prev");
		request.onsuccess = () => {
			if (request.result?.value.id !== lastId) {
				done(false);
				return;
			}
			store.delete(keys);
			done(true);
		};
	}));
}

/**
 * 按原顺序回放已完成回合，保留模型上下文缓存的公共前缀
 *
 * 回放要求此前各轮均完整。遇到未完成回合或超出大小预算时提示用户删除末轮。
 */
export function buildHistory(rounds, maxBytes) {
	if (hasIncompleteRound(rounds)) {
		throw new Error("存在未完成的回合，请从末轮开始删除");
	}
	const history = rounds.map(round => round.entries);
	if (new TextEncoder().encode(JSON.stringify(history)).byteLength > maxBytes) {
		throw new Error("对话上下文已达大小上限，请从末轮开始删除");
	}
	return history;
}