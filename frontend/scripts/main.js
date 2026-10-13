import { initializePanels } from "./panels.js";
import { checkServiceStatus } from "./service-status.js";

initializePanels();

const serviceStatus = document.querySelector("#service-status");
try {
	const available = await checkServiceStatus();
	serviceStatus.textContent = available ? "API 可访问" : "API 未就绪";
	serviceStatus.dataset.state = available ? "online" : "offline";
} catch {
	serviceStatus.textContent = "API 不可访问";
	serviceStatus.dataset.state = "offline";
}