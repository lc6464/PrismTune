/** @typedef {{revision: number, format: string, quality?: number, lossless?: boolean, bit_depth?: number}} ExportRequest */

/**
 * @typedef {object} ExportFormat
 * @property {string} display_name
 * @property {string} media_type
 * @property {string} extension
 * @property {number[]} bit_depths
 * @property {number | null} default_quality - null 表示该格式不接受质量参数
 * @property {boolean} accepts_lossless_option
 */

const EXPORT_FIELDS = {
	revision: "项目版本",
	format: "输出格式",
	quality: "压缩质量",
	lossless: "无损选项",
	bit_depth: "输出位深",
};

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
	if ((response.status === 409 || response.status === 422 || response.status === 503) &&
		mediaType(response) === "application/json") {
		const body = await response.json().catch(() => null);
		const detail = body?.detail;
		if (typeof detail === "string" && detail.trim()) {
			return detail;
		}

		// FastAPI 对同一字段可能返回多条校验错误
		if (Array.isArray(detail)) {
			const fields = new Set();
			for (const error of detail) {
				const field = Array.isArray(error?.loc) ? error.loc.at(-1) : null;
				if (typeof field === "string" && Object.hasOwn(EXPORT_FIELDS, field)) {
					fields.add(EXPORT_FIELDS[field]);
				}
			}
			if (fields.size) {
				return `导出参数无效，请检查${[...fields].join("、")}`;
			}
		}
	}

	switch (response.status) {
		case 403: return "当前仅支持本机执行此操作";
		case 404: return "当前项目不存在或已切换";
		case 409: return "项目版本已变化或后台正在处理其他任务，请稍后重试";
		case 413: return "图片超过上传大小限制";
		case 415: return "请以原始文件方式上传图片";
		case 422: return fallback;
		case 503: return "服务暂不可用，请稍后重试";
		case 500: return "服务端处理失败，请稍后重试";
		default: return `请求失败（HTTP ${response.status}）`;
	}
}

/**
 * 将单张图片的原始文件上传到当前工作区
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
		throw new Error(await readImageError(response, "无法导入图片，请检查格式、尺寸和文件内容"));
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

/**
 * 获取当前服务端可用的输出格式及编码选项
 * @returns {Promise<Record<string, ExportFormat>>}
 */
export async function getExportFormats() {
	const response = await fetch("api/export/capabilities");
	if (!response.ok) {
		throw new Error(`无法读取导出能力（HTTP ${response.status}）`);
	}
	const { formats } = await response.json();
	return formats;
}

/**
 * 按确认的项目版本获取原始分辨率图像和下载文件名
 * @param {string} projectId - 项目标识
 * @param {ExportRequest} payload - 导出参数
 * @param {string} extension - 默认下载文件扩展名
 * @param {AbortSignal} [signal] - 下载取消信号
 * @returns {Promise<{blob: Blob, filename: string}>}
 */
export async function exportProjectImage(projectId, payload, extension, signal) {
	const response = await fetch(`api/projects/${projectId}/export`, {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify(payload),
		signal,
	});
	if (!response.ok) {
		throw new Error(await readImageError(response, "导出参数无效，请检查格式和选项"));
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

	// 代理未转发附件名时按项目和版本生成
	const disposition = response.headers.get("Content-Disposition");
	const filename = disposition?.match(/(?:^|;)\s*filename="([a-z0-9_-]+\.[a-z0-9]+)"/i)?.[1]
		?? `prismtune-${projectId.slice(0, 8)}-r${payload.revision}.${extension}`;
	return { blob, filename };
}