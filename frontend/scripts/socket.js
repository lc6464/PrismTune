// 控制请求等待响应的上限，单位为毫秒，预览渲染独立于请求完成
const REQUEST_TIMEOUT = 10000;

/**
 * 控制面传输连接的状态
 * @typedef {"closed" | "connecting" | "open" | "disconnected"} SocketStatus
 */

/**
 * 连接状态变化事件，detail 为新的传输连接状态
 * @event SocketConnection#statuschange
 * @type {CustomEvent<SocketStatus>}
 */

/**
 * 服务端主动事件和无法关联到请求的协议错误
 * @event SocketConnection#message
 * @type {MessageEvent}
 */

/**
 * WebSocket 控制面连接，负责请求响应、事件分发和退避重连
 *
 * 构造后通过 connect() 启动，通过 close() 停止，关闭后可使用同一实例重新连接
 * @fires SocketConnection#statuschange
 * @fires SocketConnection#message
 */
export class SocketConnection extends EventTarget {
	#url;

	/** @type {WebSocket | null} */
	#socket = null;

	/** @type {SocketStatus} */
	#status = "closed";

	/** @type {number | null} */
	#retryTimer = null;

	#retryDelay = 1000;
	#active = false;
	#requestId = 0;

	/** @type {Map<string, PromiseWithResolvers<object>>} */
	#pending = new Map();


	constructor() {
		super();
		// 连接沿用页面的 URL，清除查询参数和锚点，随页面协议选择 WS 或 WSS
		this.#url = new URL("./", location.href);
		this.#url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
	}

	/**
	 * 当前传输连接状态
	 * @returns {SocketStatus}
	 */
	get status() {
		return this.#status;
	}

	/** 启动连接及自动重连，已启动时保持现有连接或重连计划 */
	connect() {
		if (this.#active) {
			return;
		}

		this.#active = true;
		this.#retryDelay = 1000;
		this.#openSocket();
	}

	/**
	 * 发送请求并等待对应的响应载荷
	 * @param {string} method - 服务端方法名
	 * @param {object | null} payload - 请求参数
	 * @returns {Promise<any>}
	 */
	async request(method, payload = null) {
		const socket = this.#socket;
		if (socket?.readyState !== WebSocket.OPEN) {
			throw new Error("服务尚未连接");
		}

		const id = String(++this.#requestId);
		const pending = Promise.withResolvers();
		this.#pending.set(id, pending);
		const timer = setTimeout(() => {
			// 超时后提交结果未知，重连时重新取得完整状态
			pending.reject(new Error("请求超时，正在重新连接"));
			socket.close(4001, "Request timeout");
		}, REQUEST_TIMEOUT);
		try {
			socket.send(JSON.stringify({ type: "request", id, method, payload }));
			return await pending.promise;
		} finally {
			clearTimeout(timer);
			this.#pending.delete(id);
		}
	}

	/** 停止自动重连并关闭物理连接，重复调用保持关闭状态 */
	close() {
		this.#active = false;
		if (this.#retryTimer !== null) {
			clearTimeout(this.#retryTimer);
			this.#retryTimer = null;
		}

		// 先解除当前引用，让旧连接随后到达的事件失效
		const socket = this.#socket;
		this.#socket = null;
		socket?.close(1000);
		this.#setStatus("closed");
	}

	/** 建立一次物理连接，并注册消息接收与断线重连处理 */
	#openSocket() {
		const socket = new WebSocket(this.#url);
		this.#socket = socket;

		socket.addEventListener("open", () => {
			if (this.#socket !== socket) {
				return;
			}
			// 连接恢复后将重试间隔重置为初始值
			this.#retryDelay = 1000;
			this.#setStatus("open");
		});

		socket.addEventListener("message", event => {
			if (this.#socket !== socket) {
				return;
			}
			let message;
			try {
				message = JSON.parse(event.data);
			} catch {
				// 浏览器关闭接口使用应用自定义错误码表示消息格式异常
				socket.close(4002, "Invalid JSON");
				return;
			}

			// 业务失败和协议错误保留原始消息，供调用方按类型和错误码处理
			if (message.type === "response" || (message.type === "error" && message.request_id !== null)) {
				const pending = this.#pending.get(message.request_id);
				if (message.success) {
					pending?.resolve(message.payload);
				} else {
					pending?.reject(new Error(message.message, { cause: message }));
				}
				return;
			}
			this.dispatchEvent(new MessageEvent("message", { data: message }));
		});

		socket.addEventListener("close", () => {
			// 仅处理当前连接的关闭事件，旧连接事件在此忽略
			if (this.#socket !== socket) {
				return;
			}

			this.#socket = null;

			// 只在断开时安排下一次尝试，等待上限为 10 秒
			// 先登记重连计划，事件监听方调用 close() 时才能一并取消
			this.#retryTimer = setTimeout(() => {
				this.#retryTimer = null;
				this.#openSocket();
			}, this.#retryDelay);

			this.#retryDelay = Math.min(this.#retryDelay * 2, 10000);
			this.#setStatus("disconnected");
		});

		this.#setStatus("connecting");
	}

	/**
	 * 更新连接状态，并在状态变化时发送 statuschange 事件
	 * @param {SocketStatus} status - 目标连接状态
	 */
	#setStatus(status) {
		if (this.#status === status) {
			return;
		}

		this.#status = status;
		if (status === "closed" || status === "disconnected") {
			for (const pending of this.#pending.values()) {
				pending.reject(new Error("服务连接已断开"));
			}
		}
		this.dispatchEvent(new CustomEvent("statuschange", { detail: status }));
	}
}