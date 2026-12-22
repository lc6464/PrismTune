import { listArchives, removeArchive } from "./agent-store.js";

/** 展示本地归档的估算大小，允许用户清理其他图片的完整会话 */
export function initializeArchives(panel, currentKey) {
	const dialog = panel.querySelector("dialog");
	const status = dialog.querySelector("p");
	const list = dialog.querySelector("ul");
	const size = bytes => `${(bytes / 1024 / 1024).toFixed(2)} MiB`;

	dialog.querySelector("button").addEventListener("click", () => dialog.close());
	panel.querySelector("[data-storage]").addEventListener("click", async () => {
		list.replaceChildren();
		status.textContent = "正在统计本地对话";
		dialog.showModal();
		try {
			const archives = await listArchives();
			let total = archives.reduce((sum, item) => sum + item.bytes, 0);
			const update = () => {
				status.textContent = `共 ${list.childElementCount} 份对话，内容约 ${size(total)}`;
			};
			for (const archive of archives) {
				const item = document.createElement("li");
				const label = document.createElement("span");
				const button = document.createElement("button");
				const key = archive.project;
				const id = key.startsWith("image:") ? key.slice(6, 14) : "旧版归档";
				label.textContent = `${id} · ${archive.count} 轮 · ${size(archive.bytes)}\n${archive.prompt}`;
				button.disabled = key === currentKey();
				button.textContent = button.disabled ? "当前对话" : "删除";
				button.addEventListener("click", async () => {
					if (key === currentKey() || !confirm(`删除以下全部 ${archive.count} 轮对话？此操作无法撤销。\n${archive.prompt}`)) return;
					button.disabled = true;
					try {
						if (!await removeArchive(archive)) {
							throw new Error("对话已变更，请重新打开管理窗口");
						}
						item.remove();
						total -= archive.bytes;
						update();
					} catch (error) {
						status.textContent = error.message;
						button.disabled = false;
					}
				});
				item.append(label, button);
				list.append(item);
			}
			update();
		} catch {
			status.textContent = "无法读取本地对话";
		}
	});
}