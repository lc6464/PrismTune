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
 * 服务端消息事件，data 为解析后的 JSON 值
 * @event SocketConnection#message
 * @type {MessageEvent}
 */

/**
 * WebSocket 控制面连接，负责消息接收、退避重连和主动关闭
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
			// 将解析后的 JSON 值通过消息事件交给业务层
			try {
				const message = JSON.parse(event.data);
				this.dispatchEvent(new MessageEvent("message", { data: message }));
			} catch {
				// 浏览器关闭接口使用应用自定义错误码表示消息格式异常
				socket.close(4002, "Invalid JSON");
			}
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
		this.dispatchEvent(new CustomEvent("statuschange", { detail: status }));
	}
}