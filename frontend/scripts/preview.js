import { previewUrl } from "./images.js";

/** 单个项目预览资源，共用正在进行的请求与已解码的图像 */
export class PreviewImage {
	#url;
	#alt;
	#onChange;
	#loading = false;

	/** @type {HTMLImageElement | null} */
	image = null;
	failed = false;

	/**
	 * 记录预览地址，首次显示时再加载
	 * @param {string} projectId - 项目标识
	 * @param {string} key - 原图标识或参数摘要
	 * @param {(resource: PreviewImage) => void} onChange - 解码结束后的通知
	 */
	constructor(projectId, key, onChange) {
		this.#url = previewUrl(projectId, key);
		this.#alt = key === "original" ? "中性原图预览" : "当前编辑结果预览";
		this.#onChange = onChange;
	}

	/** 载入预览，失败后允许用户再次请求 */
	async load() {
		if (this.image || this.#loading) {
			return;
		}
		this.#loading = true;
		this.failed = false;
		const image = new Image();
		image.draggable = false;
		image.alt = this.#alt;
		image.src = this.#url;
		try {
			await image.decode();
			this.image = image;
		} catch {
			this.failed = true;
		}
		this.#loading = false;
		this.#onChange(this);
	}
}