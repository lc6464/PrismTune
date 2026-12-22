/**
 * @typedef {object} ExportFormat
 * @property {string} display_name
 * @property {string} media_type
 * @property {string} extension
 * @property {number[]} bit_depths
 * @property {number | null} default_quality - null 表示该格式不接受质量参数
 * @property {boolean} accepts_lossless_option
 */

/**
 * 提取响应的媒体类型，忽略大小写及字符集等参数
 * @param {Response} response - HTTP 响应
 */
function mediaType(response) {
	return response.headers.get("Content-Type")?.split(";")[0].trim().toLowerCase();
}

/**
 * 从导入或导出响应中提取用户可读的错误说明
 * @param {Response} response - 失败的 HTTP 响应
 * @param {string} fallback - 缺少业务错误说明时的提示
 * @returns {Promise<string>}
 */
async function readImageError(response, fallback) {
	// 仅解析接口约定的业务错误，代理错误页面按状态码提示
	if ((response.status === 409 || response.status === 422 || response.status === 404) &&
		mediaType(response) === "application/json") {
		const body = await response.json().catch(() => null);
		const detail = body?.detail;
		if (typeof detail === "string" && detail.trim()) {
			return detail;
		}
	}

	switch (response.status) {
		case 403: return "当前仅支持本机执行此操作";
		case 404: return "导出结果已过期或项目已切换";
		case 408: return "上传超时，请重新导入";
		case 409: return "正在处理其他任务，请稍后重试";
		case 413: return "图片超过上传大小限制";
		case 415: return "请以原始文件方式上传图片";
		case 422: return fallback;
		case 503: return "服务暂不可用，请稍后重试";
		case 500: return "服务端处理失败，请稍后重试";
		default: return `请求失败（HTTP ${response.status}）`;
	}
}

/**
 * 使用本次申请上传原始文件，等待服务端受理
 * @param {string} importId - 一次性上传标识
 * @param {File} file - 用户选择的本地图片
 * @returns {Promise<void>}
 */
export async function uploadImage(importId, file) {
	const response = await fetch(`api/imports/${importId}`, {
		method: "POST",
		headers: { "Content-Type": "application/octet-stream" },
		body: file,
	});
	if (!response.ok) {
		throw new Error(await readImageError(response, "上传失败，请重新选择图片"));
	}
	// 代理返回成功状态的错误页时，避免一直等待导入通知
	if (response.status !== 202 || mediaType(response) === "text/html") {
		throw new Error("未收到上传确认，请检查服务连接");
	}
}

/**
 * 构造当前项目预览的相对地址
 * @param {string} projectId - 项目标识
 * @param {string} previewKey - 原图标识或当前参数摘要
 * @returns {string}
 */
export function previewUrl(projectId, previewKey) {
	return `api/projects/${projectId}/preview/${previewKey}`;
}

/**
 * 下载已完成的原始分辨率图像
 * @param {string} projectId - 导出时的项目标识
 * @param {string} exportId - 导出结果标识
 * @param {AbortSignal} signal - 下载取消信号
 * @returns {Promise<Blob>}
 */
export async function downloadExport(projectId, exportId, signal) {
	const response = await fetch(`api/projects/${projectId}/exports/${exportId}`, { signal });
	if (!response.ok) {
		throw new Error(await readImageError(response, "无法下载导出结果"));
	}

	// 反向代理可能以成功状态返回登录页或错误页
	if (mediaType(response) === "text/html") {
		throw new Error("服务返回了网页，请检查连接后重试");
	}

	// 浏览器会自动解压响应，压缩传输时 Content-Length 表示压缩后的字节数
	const blob = await response.blob();
	const length = response.headers.get("Content-Length");
	if (response.status !== 200 || !blob.size || (length !== null && !response.headers.has("Content-Encoding") && blob.size !== Number(length))) {
		throw new Error("导出文件不完整，请稍后重试");
	}
	return blob;
}