/** 检查测试 API 的可达性，不代表图像处理或 Agent 服务已经就绪 */
export async function checkServiceStatus() {
	const response = await fetch("/api/hello");
	if (!response.ok) {
		throw new Error("API check failed.");
	}
	const result = await response.json();
	return result.success === true;
}