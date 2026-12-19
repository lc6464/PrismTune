/**
 * 规范化 HTTP 错误响应，兼容字符串 detail、FastAPI 422 校验数组及代理 HTML
 * @param {Response} response - 失败的 HTTP 响应
 * @param {string} fallbackPrefix - 兜底提示前缀
 * @returns {Promise<string>}
 */
async function formatHttpError(response, fallbackPrefix) {
	const statusMessages = {
		403: "当前仅支持本机执行此操作",
		404: "当前项目不存在或已切换",
		409: "项目版本已变化或后台正在处理其他任务，请稍后重试",
		413: "图片超过上传大小限制",
		415: "请以原始文件方式上传图片",
		422: fallbackPrefix === "图片导入失败" ? "无法导入图片，请检查格式、尺寸和文件内容" : "导出参数无效，请检查格式和选项",
		500: "服务端处理失败，请稍后重试",
		503: "当前服务端环境不支持所选输出格式",
	};
	const fallback = statusMessages[response.status] ?? `${fallbackPrefix}（HTTP ${response.status}）`;

	// 只解释已知校验字段，不将代理或服务端的原始错误内容写入界面。
	if (response.status !== 422 || !response.headers.get("content-type")?.includes("application/json")) {
		return fallback;
	}
	const payload = await response.json().catch(() => null);
	if (typeof payload?.detail === "string") {
		if (/^当前 HEIC 编码器无法编码 [1-9]\d{0,4} × [1-9]\d{0,4} 像素的图像，请手动选择其他导出格式$/.test(payload.detail)) {
			return payload.detail;
		}
		const knownErrors = [
			"PNG 不接受 quality 参数",
			"PNG 固定使用无损压缩，不接受 lossless 参数",
			"仅 PNG 格式支持 png_bit_depth 参数",
			"图像数据不能为空",
			"无法解码图像数据",
			"无效的 ICC Profile",
			"无法按嵌入的 ICC Profile 将图像转换为 sRGB",
			"仅支持 HEIC/HEIF 静态照片，请选择单张图片",
		];
		return knownErrors.includes(payload.detail) ? payload.detail : fallback;
	}
	if (Array.isArray(payload?.detail) && payload.detail.length > 0) {
		const fieldLabels = {
			revision: "项目版本",
			format: "输出格式",
			quality: "压缩质量",
			lossless: "无损选项",
			png_bit_depth: "PNG 位深",
		};
		const fields = [];
		for (const item of payload.detail) {
			if (item && typeof item === "object" && Array.isArray(item.loc)) {
				const last = item.loc[item.loc.length - 1];
				if (typeof last === "string" && Object.hasOwn(fieldLabels, last) && !fields.includes(fieldLabels[last])) {
					fields.push(fieldLabels[last]);
				}
			}
		}
		return fields.length > 0
			? `导出参数无效：请检查${fields.join("、")}`
			: "导出参数格式无效，请检查后重试";
	}
	return fallback;
}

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
		throw new Error(await formatHttpError(response, "图片导入失败"));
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
 * 查询当前运行环境实际支持的输出格式和 PNG 位深
 * @returns {Promise<{formats: string[], png_bit_depths: number[]}>}
 */
export async function fetchExportCapabilities() {
	const response = await fetch("api/export/capabilities");
	if (!response.ok) {
		throw new Error(`无法读取导出能力（HTTP ${response.status}）`);
	}
	return response.json();
}

const EXPORT_TYPES = {
	PNG: { mime: "image/png", extension: "png" },
	JPEG: { mime: "image/jpeg", extension: "jpg" },
	WEBP: { mime: "image/webp", extension: "webp" },
	HEIC: { mime: "image/heic", extension: "heic" },
};

/** 核对服务端生成的 RGB JPEG 的帧头、扫描起点与文件尾 */
async function matchesJpeg(blob, sourceImage) {
	// 导出不携带源文件的元数据，只需读取短标记段和末尾的 EOI。
	const head = new DataView(await blob.slice(0, 4096).arrayBuffer());
	if (head.byteLength < 4 || head.getUint16(0) !== 0xffd8) {
		return false;
	}
	let hasFrame = false;
	for (let offset = 2; offset + 4 <= head.byteLength;) {
		const marker = head.getUint16(offset);
		const length = head.getUint16(offset + 2);
		const next = offset + 2 + length;
		if ((marker >> 8) !== 0xff || length < 2 || next > head.byteLength) {
			return false;
		}
		if (marker === 0xffc0 || marker === 0xffc2) {
			hasFrame = length === 17 && head.getUint8(offset + 4) === 8 &&
				head.getUint16(offset + 5) === sourceImage.height &&
				head.getUint16(offset + 7) === sourceImage.width &&
				head.getUint8(offset + 9) === 3;
		}
		if (marker === 0xffda) {
			const end = new DataView(await blob.slice(-2).arrayBuffer());
			return hasFrame && length >= 8 && next < blob.size - 2 && end.getUint16(0) === 0xffd9;
		}
		offset = next;
	}
	return false;
}

/** 检查当前编码器的单区段定位表，逐项移除已定位的图像 ID 以防重复 */
function matchesHeicLocations(view, locations, images, gridId, media) {
	// 当前编码器将每项写成一个连续区段，基址、相对偏移和长度各占四字节。
	// 网格主图指向 idat，其余图像数据必须落在当前附件的 mdat 内。
	if (!locations || locations.end - locations.start < 8) {
		return false;
	}
	const version = view.getUint32(locations.start);
	const hasMethod = version === 0x01000000;
	const stride = hasMethod ? 20 : 18;
	if ((!hasMethod && version !== 0) || view.getUint16(locations.start + 4) !== 0x4440 ||
		view.getUint16(locations.start + 6) !== images.size ||
		locations.end - locations.start !== 8 + images.size * stride) {
		return false;
	}
	for (let i = locations.start + 8; i < locations.end; i += stride) {
		const id = view.getUint16(i);
		const method = hasMethod ? view.getUint16(i + 2) : 0;
		const ref = i + (hasMethod ? 4 : 2);
		if (!images.has(id) || view.getUint16(ref) !== 0 || view.getUint16(ref + 6) !== 1) {
			return false;
		}
		images.delete(id);
		const start = view.getUint32(ref + 2) + view.getUint32(ref + 8);
		const length = view.getUint32(ref + 12);
		if (id === gridId) {
			if (method !== 1 || start !== 0 || length !== 8) {
				return false;
			}
		} else if (method !== 0 || !length || start < media.start || start + length > media.end) {
			return false;
		}
	}
	return true;
}

/** 核对当前 libheif 导出的主图、网格覆盖和数据位置，不验证压缩码流或像素内容 */
function matchesHeicMetadata(bytes, sourceImage, media) {
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	const tag = offset => String.fromCharCode(...bytes.subarray(offset, offset + 4));
	// 仅遍历已知层级，不递归；元数据总量和每层块数均有上限。
	function children(start, end) {
		const result = [];
		while (start + 8 <= end && result.length < 4096) {
			const size = view.getUint32(start);
			if (size < 8 || start + size > end) {
				return null;
			}
			result.push({type: tag(start + 4), start: start + 8, end: start + size});
			start += size;
		}
		return start === end ? result : null;
	}
	function one(boxes, type) {
		const found = boxes?.filter(box => box.type === type);
		return found?.length === 1 ? found[0] : null;
	}
	if (bytes.length < 4 || view.getUint32(0) !== 0) {
		return false;
	}
	// 当前输出使用 16 位主图 ID、8 位属性关联及版本 2 的图像条目。
	const boxes = children(4, bytes.length);
	const primary = one(boxes, "pitm");
	const info = one(boxes, "iinf");
	const locations = one(boxes, "iloc");
	const properties = one(boxes, "iprp");
	if (!primary || primary.end - primary.start !== 6 || view.getUint32(primary.start) !== 0 ||
		!info || info.end - info.start < 6 || view.getUint32(info.start) !== 0 || !properties) {
		return false;
	}
	const primaryId = view.getUint16(primary.start + 4);
	const entries = children(info.start + 6, info.end);
	if (!entries || entries.length !== view.getUint16(info.start + 4)) {
		return false;
	}
	// 先登记图像 ID，再按属性关联填入尺寸。只有已登记且尚未关联的项为 null。
	const images = new Map();
	let primaryType = null;
	for (const entry of entries) {
		if (entry.type !== "infe" || entry.end - entry.start < 13 || view.getUint8(entry.start) !== 2) {
			return false;
		}
		const id = view.getUint16(entry.start + 4);
		if (!id || images.has(id)) {
			return false;
		}
		images.set(id, null);
		if (id === primaryId) {
			primaryType = tag(entry.start + 8);
		} else if (tag(entry.start + 8) !== "hvc1") {
			return false;
		}
	}
	if (primaryType !== "hvc1" && primaryType !== "grid") {
		return false;
	}
	const propertyBoxes = children(properties.start, properties.end);
	const container = one(propertyBoxes, "ipco");
	const associations = one(propertyBoxes, "ipma");
	if (!container || !associations || associations.end - associations.start < 8 ||
		view.getUint32(associations.start) !== 0) {
		return false;
	}
	const values = children(container.start, container.end);
	if (!values) {
		return false;
	}
	const count = view.getUint32(associations.start + 4);
	if (count !== images.size) {
		return false;
	}
	let offset = associations.start + 8;
	let selected = null;
	for (let i = 0; i < count; i++) {
		if (offset + 3 > associations.end) {
			return false;
		}
		const id = view.getUint16(offset);
		const length = view.getUint8(offset + 2);
		offset += 3;
		if (images.get(id) !== null || offset + length > associations.end) {
			return false;
		}
		const linked = [];
		for (let j = 0; j < length; j++) {
			const index = view.getUint8(offset++) & 0x7f;
			if (index > values.length) {
				return false;
			}
			if (index) {
				linked.push(values[index - 1]);
			}
		}
		const dimensions = one(linked, "ispe");
		if (!dimensions || dimensions.end - dimensions.start !== 12 || view.getUint32(dimensions.start) !== 0) {
			return false;
		}
		const width = view.getUint32(dimensions.start + 4);
		const height = view.getUint32(dimensions.start + 8);
		const coded = id !== primaryId || primaryType === "hvc1";
		if (!width || !height || (coded && !one(linked, "hvcC"))) {
			return false;
		}
		images.set(id, {width, height});
		if (id === primaryId) {
			selected = linked;
		}
	}
	if (offset !== associations.end || !selected) {
		return false;
	}
	let {width, height} = images.get(primaryId);
	// 网格描述和主图属性分别声明画布大小。当前输出只在 idat 中存放一份短网格描述。
	const grid = primaryType === "grid";
	if (grid) {
		const data = one(boxes, "idat");
		const references = one(boxes, "iref");
		if (!data || data.end - data.start !== 8 || view.getUint16(data.start) !== 0 ||
			view.getUint16(data.start + 4) !== width || view.getUint16(data.start + 6) !== height ||
			!references || references.end - references.start < 4 || view.getUint32(references.start) !== 0) {
			return false;
		}
		const rows = view.getUint8(data.start + 2) + 1;
		const columns = view.getUint8(data.start + 3) + 1;
		const tiles = rows * columns;
		const links = one(children(references.start + 4, references.end), "dimg");
		if (!links || links.end - links.start !== 4 + tiles * 2 ||
			view.getUint16(links.start) !== primaryId || view.getUint16(links.start + 2) !== tiles) {
			return false;
		}
		// 当前编码器使用等尺寸图块。行列互换不改变总数，仍须分别核对两个方向的覆盖。
		let tileSize = null;
		for (let i = links.start + 4; i < links.end; i += 2) {
			const id = view.getUint16(i);
			const tile = images.get(id);
			if (id === primaryId || !tile ||
				(tileSize && (tile.width !== tileSize.width || tile.height !== tileSize.height))) {
				return false;
			}
			tileSize = tile;
		}
		if (tileSize.width * columns < width || tileSize.height * rows < height) {
			return false;
		}
	}

	// 小图或奇数边长可能有编码填充，主图关联的 clap 才是可见画布。
	const crops = selected.filter(box => box.type === "clap");
	if (crops.length > 1) {
		return false;
	}
	if (crops.length) {
		const crop = crops[0];
		if (crop.end - crop.start !== 32) {
			return false;
		}
		const ratios = [];
		for (let i = 0; i < 4; i++) {
			const denominator = view.getUint32(crop.start + i * 8 + 4);
			if (!denominator) {
				return false;
			}
			const numerator = i < 2 ? view.getUint32(crop.start + i * 8) : view.getInt32(crop.start + i * 8);
			ratios.push(numerator / denominator);
		}
		const [cw, ch, x, y] = ratios;
		if (!Number.isInteger(cw) || !Number.isInteger(ch) || cw <= 0 || ch <= 0 ||
			Math.abs(x) + cw / 2 > width / 2 || Math.abs(y) + ch / 2 > height / 2) {
			return false;
		}
		width = cw;
		height = ch;
	}
	// 当前导出已烘焙方向，不产生旋转或镜像属性；网格主图的 ispe 是整体画布。
	if (selected.some(box => box.type === "irot" || box.type === "imir")) {
		return false;
	}
	return width === sourceImage.width && height === sourceImage.height &&
		matchesHeicLocations(view, locations, images, grid ? primaryId : null, media);
}

/** 检查顶层容器并限量读取主图元数据，不读取压缩像素 */
async function matchesHeic(blob, sourceImage) {
	let metadata = null;
	let media = null;
	let offset = 0;
	// 限制异常响应触发的异步读取次数，正常导出只有文件类型、元数据和媒体数据三块。
	for (let count = 0; count < 32 && offset + 8 <= blob.size; count++) {
		const bytes = new Uint8Array(await blob.slice(offset, offset + (offset ? 8 : 12)).arrayBuffer());
		const size = new DataView(bytes.buffer).getUint32(0);
		const type = String.fromCharCode(...bytes.subarray(4, 8));
		if (size < 8 || offset + size > blob.size) {
			return false;
		}
		if (offset === 0) {
			const brand = String.fromCharCode(...bytes.subarray(8, 12));
			if (type !== "ftyp" || size < 16 || !["heic", "heix", "mif1"].includes(brand)) {
				return false;
			}
		} else if (type === "meta") {
			// 当前服务端不复制源文件元数据；为异常附件设置固定读取上限。
			if (metadata || size <= 12 || size > 256 * 1024) {
				return false;
			}
			metadata = new Uint8Array(await blob.slice(offset + 8, offset + size).arrayBuffer());
		} else if (type === "mdat") {
			if (media || size === 8) {
				return false;
			}
			media = {start: offset + 8, end: offset + size};
		}
		offset += size;
	}
	return offset === blob.size && metadata !== null && media !== null &&
		matchesHeicMetadata(metadata, sourceImage, media);
}

/** 核对服务端静态 RGB 导出的容器、尺寸和位深，无需再次解码全图 */
async function matchesExport(blob, payload, sourceImage) {
	if (payload.format === "JPEG") {
		return matchesJpeg(blob, sourceImage);
	}
	if (payload.format === "HEIC") {
		return matchesHeic(blob, sourceImage);
	}
	const bytes = new Uint8Array(await blob.slice(0, 33).arrayBuffer());
	const signature = String.fromCharCode(...bytes);
	switch (payload.format) {
		case "PNG": {
			// 排除只含签名或图像头的响应，并核对图像头校验和及文件结尾。
			if (blob.size <= 8 + 25 + 12 + 12 || !signature.startsWith("\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR")) {
				return false;
			}
			const header = new DataView(bytes.buffer);
			let crc = 0xffffffff;
			for (const byte of bytes.subarray(12, 29)) {
				crc ^= byte;
				for (let bit = 0; bit < 8; bit++) {
					crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
				}
			}
			if (((crc ^ 0xffffffff) >>> 0) !== header.getUint32(29)) {
				return false;
			}
			const end = new Uint8Array(await blob.slice(-12).arrayBuffer());
			return header.getUint32(16) === sourceImage.width &&
				header.getUint32(20) === sourceImage.height &&
				bytes[24] === (payload.png_bit_depth ?? 8) && bytes[25] === 2 &&
				bytes[26] === 0 && bytes[27] === 0 && bytes[28] <= 1 &&
				String.fromCharCode(...end) === "\x00\x00\x00\x00IEND\xaeB\x60\x82";
		}
		case "WEBP": {
			if (bytes.length < 26 || !signature.startsWith("RIFF") || signature.slice(8, 12) !== "WEBP") {
				return false;
			}
			// 静态 RGB 输出只有一个图像块，奇数字节的块末需补齐到偶数。
			const header = new DataView(bytes.buffer);
			const length = header.getUint32(16, true);
			if (header.getUint32(4, true) + 8 !== blob.size || 20 + length + (length & 1) !== blob.size) {
				return false;
			}
			const type = signature.slice(12, 16);
			if (type === "VP8L" && length > 5 && bytes[20] === 0x2f) {
				const dimensions = header.getUint32(21, true);
				return (dimensions & 0x3fff) + 1 === sourceImage.width &&
					((dimensions >>> 14) & 0x3fff) + 1 === sourceImage.height;
			}
			return type === "VP8 " && length > 10 && signature.slice(23, 26) === "\x9d\x01\x2a" &&
				(header.getUint16(26, true) & 0x3fff) === sourceImage.width &&
				(header.getUint16(28, true) & 0x3fff) === sourceImage.height;
		}
		default:
			return false;
	}
}

/**
 * 从 Content-Disposition 响应头解析附件文件名
 * @param {string | null} header - 响应头值
 * @param {string} fallback - 兜底文件名
 * @returns {string}
 */
function parseAttachmentFilename(header, fallback) {
	const match = header?.match(/filename="([^"]+)"/i);
	return match?.[1] ?? fallback;
}

/**
 * 按已确认的项目版本请求导出原始分辨率图像
 * @param {string} projectId - 项目标识
 * @param {{revision: number, format: string, quality?: number, lossless?: boolean, png_bit_depth?: number}} payload - 导出参数
 * @param {{sourceImage: {width: number, height: number}, signal?: AbortSignal}} options - 导出时的原图尺寸和可选取消信号
 * @returns {Promise<{blob: Blob, filename: string}>}
 */
export async function exportProjectImage(projectId, payload, options) {
	const response = await fetch(`api/projects/${projectId}/export`, {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		body: JSON.stringify(payload),
		signal: options.signal,
	});
	if (!response.ok) {
		throw new Error(await formatHttpError(response, "图像导出失败"));
	}

	const expected = EXPORT_TYPES[payload.format];
	const contentType = response.headers.get("content-type")?.split(";")[0].trim().toLowerCase();
	if (response.status !== 200 || !expected || contentType !== expected.mime) {
		throw new Error("服务端返回的图像格式与所选格式不符，请稍后重试");
	}
	const blob = await response.blob();
	if (!blob.size || !(await matchesExport(blob, payload, options.sourceImage))) {
		throw new Error("导出文件不完整，或格式、位深、尺寸与请求不符，请稍后重试");
	}
	options.signal?.throwIfAborted();

	const fallback = `prismtune-${projectId.slice(0, 8)}-r${payload.revision}.${expected.extension}`;
	const attachment = parseAttachmentFilename(response.headers.get("Content-Disposition"), fallback);
	const filename = /^[a-z0-9_-]+\.[a-z0-9]+$/i.test(attachment) &&
		attachment.toLowerCase().endsWith(`.${expected.extension}`) ? attachment : fallback;
	return { blob, filename };
}
