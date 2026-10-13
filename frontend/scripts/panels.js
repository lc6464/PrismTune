/** 初始化窄屏工作区的面板切换，不修改项目状态 */
export function initializePanels() {
	const tabs = document.querySelectorAll("nav [data-panel]");
	for (const tab of tabs) {
		tab.addEventListener("click", () => {
			for (const candidate of tabs) {
				const active = candidate === tab;
				candidate.setAttribute("aria-pressed", String(active));
				document.getElementById(candidate.dataset.panel).classList.toggle("is-active", active);
			}
		});
	}
}