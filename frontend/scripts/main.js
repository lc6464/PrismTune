import { initializePanels } from "./panels.js";
import { SocketConnection } from "./socket.js";

initializePanels();

const serviceStatus = document.querySelector("#service-status");

const connection = new SocketConnection();
connection.addEventListener("statuschange", event => {
	const status = /** @type {CustomEvent<import("./socket.js").SocketStatus>} */ (event).detail;
	const labels = {
		closed: "连接已关闭",
		connecting: "正在连接服务",
		open: "正在同步状态",
		disconnected: "连接已断开，等待重连",
	};
	serviceStatus.textContent = labels[status];
	serviceStatus.dataset.state = (status === "disconnected" || status === "closed") ? "offline" : "pending";
});
connection.addEventListener("message", event => {
	const message = /** @type {MessageEvent} */ (event).data;
	// 收到服务端权威快照后，将界面标记为同步就绪
	if (message.type === "event" && message.event === "project.state") {
		serviceStatus.textContent = "服务已连接";
		serviceStatus.dataset.state = "online";
	}
});

connection.connect();
// pagehide 同时覆盖正常离开和进入浏览器往返缓存的情况
window.addEventListener("pagehide", () => connection.close());
window.addEventListener("pageshow", event => {
	// 从往返缓存恢复时模块不会重新执行，沿用原实例与监听器重新连接
	if (event.persisted) {
		connection.connect();
	}
});