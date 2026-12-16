/**
 * 将单张图片的原始文件内容上传到当前工作区
 * @param {File} file - 用户选择的本地图片
 * @returns {Promise<void>}
 */
export async function importImage(file) {
	const response = await fetch("api/images", {
		method: "POST",
		headers: { "Content-Type": "application/octet-stream" },
		body: file,
	});
	if (!response.ok) {
		// 反向代理和服务端内部错误可能返回纯文本或 HTML
		const error = await response.json().catch(() => null);
		throw new Error(error?.detail ?? `图片导入失败（HTTP ${response.status}）`);
	}
}

/**
 * 构造当前项目预览的相对地址
 * @param {string} projectId - 项目标识
 * @param {string} previewKey - 当前预览的参数摘要
 * @returns {string}
 */
export function previewUrl(projectId, previewKey) {
	return `api/projects/${projectId}/preview/${previewKey}`;
}