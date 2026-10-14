/** API 可达性检测，返回测试接口的就绪状态 */
export async function checkServiceStatus() {
	const response = await fetch("/api/hello");
	if (!response.ok) {
		throw new Error("API check failed.");
	}
	const result = await response.json();
	return result.success === true;
}