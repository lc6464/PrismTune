import { PreviewImage } from "./preview.js";

const MIN_ZOOM = 1;
const MAX_ZOOM = 4;
const ZOOM_STEP = 1.25;

/** 将数值限制在指定闭区间内 */
function clamp(value, min, max) {
	return Math.min(max, Math.max(min, value));
}

/** 管理当前项目的预览资源、查看模式与画布交互 */
export class PreviewViewer {
	#stage = document.querySelector(".preview-stage");
	#viewport = this.#stage.querySelector(".preview-viewport");
	#base = this.#viewport.querySelector(".preview-base");
	#overlay = this.#viewport.querySelector(".preview-compare-original");
	#divider = this.#viewport.querySelector(".compare-divider");
	#placeholder = this.#stage.querySelector("p");
	#progress = this.#stage.querySelector("progress");
	#retry = this.#stage.querySelector("button");
	#footer = document.querySelector(".preview>footer");
	#importHint = this.#footer.textContent;
	#size = document.querySelector("#preview-size");
	#zoomLabel = document.querySelector("#zoom-level");
	#zoomIn = document.querySelector("#zoom-in");
	#zoomOut = document.querySelector("#zoom-out");
	#fit = document.querySelector("#zoom-fit");
	#modes = {
		original: document.querySelector("#view-original"),
		result: document.querySelector("#view-result"),
		compare: document.querySelector("#view-compare"),
	};

	/** @type {import("./project.js").ProjectSnapshot | null} */
	#project = null;
	/** @type {PreviewImage | null} */
	#original = null;
	/** @type {PreviewImage | null} */
	#result = null;
	#mode = "result";
	#zoom = MIN_ZOOM;
	#panX = 0;
	#panY = 0;
	#split = 50;
	#retryPreview;
	#onChange;

	/**
	 * 绑定预览区控件与项目操作，画布和分割线在切换模式时复用
	 * @param {() => Promise<void>} retryPreview - 重新生成当前项目预览
	 * @param {() => void} onChange - 同步统计面板和导出状态
	 */
	constructor(retryPreview, onChange) {
		this.#retryPreview = retryPreview;
		this.#onChange = onChange;
		for (const [mode, button] of Object.entries(this.#modes)) {
			button.addEventListener("click", () => {
				this.#mode = mode;
				if (mode !== "result") {
					this.#original.load();
				}
				this.#render();
			});
		}
		this.#retry.addEventListener("click", () => this.#retryFailedPreview());
		this.#zoomOut.addEventListener("click", () => this.#setZoom(this.#zoom / ZOOM_STEP));
		this.#zoomIn.addEventListener("click", () => this.#setZoom(this.#zoom * ZOOM_STEP));
		this.#fit.addEventListener("click", () => this.#setZoom(MIN_ZOOM));
		this.#stage.addEventListener("wheel", event => {
			if (this.#viewport.hidden || !event.deltaY) {
				return;
			}
			event.preventDefault();
			this.#setZoom(this.#zoom * (event.deltaY < 0 ? ZOOM_STEP : 1 / ZOOM_STEP));
		}, { passive: false });

		this.#bindDivider();
		this.#bindPan();
		// 窄屏切换面板和横竖屏变化都会改变画布的可用尺寸
		new ResizeObserver(() => this.#applyTransform()).observe(this.#stage);
	}

	/** 当前选择的查看模式 */
	get mode() {
		return this.#mode;
	}

	/** 当前编辑结果是否已完成解码 */
	get resultReady() {
		return !!this.#result?.image;
	}

	/** 当前画面对应的统计数据，对比模式使用编辑结果 */
	get metrics() {
		if (this.#mode === "original") {
			return this.#original?.image ? this.#project.original_metrics : null;
		}
		return this.resultReady ? this.#project.preview.metrics : null;
	}

	/**
	 * 切换项目或预览资源，同一项目的建议广播复用当前加载状态
	 * @param {import("./project.js").ProjectSnapshot | null} project
	 */
	updateProject(project) {
		const previous = this.#project;
		this.#project = project;
		const changed = previous?.project_id !== project?.project_id;
		if (changed) {
			this.#mode = "result";
			this.#zoom = MIN_ZOOM;
			this.#panX = this.#panY = 0;
			this.#setSplit(50);
			this.#original = project ? this.#createImage("original") : null;
		}
		const key = project?.preview?.preview_key;
		const resourceChanged = changed || key !== previous?.preview?.preview_key;
		if (resourceChanged) {
			// 中性参数与原图共享同一份下载、解码结果和失败状态
			this.#result = !key ? null : key === "original" ? this.#original : this.#createImage(key);
			this.#result?.load();
		}
		// 建议计算等同版本广播无需重排画布，渲染失败后的再次广播仍要恢复重试入口
		if (resourceChanged || project?.preview_failed || previous?.preview_failed) {
			this.#render();
		} else {
			this.#onChange();
		}
	}

	/** 只发布仍属于当前项目的原图或当前结果 */
	#createImage(key) {
		return new PreviewImage(this.#project.project_id, key, resource => {
			if (resource === this.#original || resource === this.#result) {
				this.#render();
			}
		});
	}

	/** 当前模式下需要重新下载的资源 */
	get #failedImage() {
		if (this.#mode !== "original" && this.#result?.failed) {
			return this.#result;
		}
		return this.#mode !== "result" && this.#original?.failed ? this.#original : null;
	}

	/** 浏览器加载失败时重新请求资源，服务端生成失败时重新调度渲染 */
	async #retryFailedPreview() {
		const resource = this.#failedImage;
		if (resource) {
			resource.load();
			this.#render();
			return;
		}
		const project = this.#project;
		this.#retry.hidden = true;
		this.#progress.hidden = false;
		this.#size.textContent = "正在生成预览";
		try {
			await this.#retryPreview();
		} catch (error) {
			if (this.#project === project && this.#mode !== "original") {
				this.#render();
				this.#size.textContent = error.message;
			}
		}
	}

	/** 按当前模式显示已就绪的图层，原图与结果一致时只绘制一层 */
	#render() {
		const original = this.#original?.image;
		const result = this.#result?.image;
		const base = this.#mode === "original" ? original : result;
		const compare = this.#mode === "compare" && original && result && original !== result;
		const failed = this.#failedImage;
		const renderFailed = this.#mode !== "original" && this.#project?.preview_failed;

		for (const [mode, button] of Object.entries(this.#modes)) {
			button.disabled = !this.#project;
			button.setAttribute("aria-pressed", String(mode === this.#mode));
		}
		this.#placeholder.hidden = !!this.#project;
		this.#viewport.hidden = !base;
		this.#overlay.hidden = this.#divider.hidden = !compare;
		this.#retry.hidden = !failed && !renderFailed;
		this.#retry.textContent = failed ? "重新载入预览" : "重新生成预览";
		this.#progress.hidden = !!base || !this.#project || !this.#retry.hidden;

		// 模式切换时只移动必要的图片节点，释放不再展示的旧结果
		if (!compare && this.#overlay.firstChild) {
			this.#overlay.replaceChildren();
		}
		if (this.#base.firstChild !== (base ?? null)) {
			this.#base.replaceChildren();
			if (base) {
				this.#base.append(base);
			}
		}
		if (compare && this.#overlay.firstChild !== original) {
			this.#overlay.replaceChildren(original);
		}

		if (!this.#project) {
			this.#footer.textContent = this.#importHint;
			this.#size.textContent = "未载入预览";
		} else {
			const { width, height } = this.#project.source_image;
			this.#footer.textContent = `原图 ${width}x${height} · ${this.#modeHint()}`;
			if (failed || renderFailed) {
				this.#size.textContent = failed ? "预览载入失败" : "预览生成失败";
			} else if (base) {
				this.#size.textContent = `预览 ${base.naturalWidth}x${base.naturalHeight}`;
			} else {
				this.#size.textContent = this.#mode === "original" || this.#result ? "正在载入预览" : "正在生成预览";
			}
		}
		this.#applyTransform();
		this.#onChange();
	}

	/** 当前查看模式与原图加载提示 */
	#modeHint() {
		if (this.#mode === "result") {
			return "正在查看当前编辑结果";
		}
		if (!this.#original.image) {
			return this.#original.failed ? "原图载入失败" : "正在载入原图预览";
		}
		if (this.#mode === "original") {
			return "正在查看中性原图预览";
		}
		if (!this.resultReady) {
			return this.#result?.failed || this.#project.preview_failed ? "结果预览不可用" : "正在准备结果预览";
		}
		return this.#original === this.#result
			? "当前结果与原图一致"
			: "左侧原图 / 右侧结果（拖动或方向键调整分割线）";
	}

	/** 调整相对于适应窗口尺寸的放大倍数 */
	#setZoom(value) {
		this.#zoom = clamp(value, MIN_ZOOM, MAX_ZOOM);
		this.#applyTransform();
	}

	/** 两层共用适配矩形，平移范围限制在超出画布的部分 */
	#applyTransform() {
		const image = this.#base.firstChild;
		const { clientWidth, clientHeight } = this.#stage;
		if (image && clientWidth && clientHeight) {
			const fit = Math.min(1, clientWidth / image.naturalWidth, clientHeight / image.naturalHeight);
			const width = image.naturalWidth * fit * this.#zoom;
			const height = image.naturalHeight * fit * this.#zoom;
			const maxX = Math.max(0, (width - clientWidth) / 2);
			const maxY = Math.max(0, (height - clientHeight) / 2);
			this.#panX = clamp(this.#panX, -maxX, maxX);
			this.#panY = clamp(this.#panY, -maxY, maxY);
			// 仅改变图像显示尺寸，分割线和触控区域保持固定宽度
			this.#viewport.style.width = `${width}px`;
			this.#viewport.style.height = `${height}px`;
			this.#viewport.style.translate = `${this.#panX}px ${this.#panY}px`;
			this.#viewport.dataset.zoomed = String(this.#zoom > MIN_ZOOM);
		}
		this.#zoomLabel.textContent = `${Math.round(this.#zoom * 100)}%`;
		this.#zoomOut.disabled = this.#fit.disabled = !image || this.#zoom <= MIN_ZOOM;
		this.#zoomIn.disabled = !image || this.#zoom >= MAX_ZOOM;
	}

	/** 同步原图裁剪范围与分割线位置 */
	#setSplit(percent) {
		this.#split = clamp(percent, 0, 100);
		this.#viewport.style.setProperty("--split", `${this.#split}%`);
		this.#divider.setAttribute("aria-valuenow", String(Math.round(this.#split)));
	}

	/** 绑定分割线拖动与键盘调节 */
	#bindDivider() {
		const divider = this.#divider;
		const update = event => {
			const rect = this.#viewport.getBoundingClientRect();
			if (rect.width > 0) {
				this.#setSplit((event.clientX - rect.left) / rect.width * 100);
			}
		};
		divider.addEventListener("pointerdown", event => {
			if (!event.isPrimary || event.button !== 0) {
				return;
			}
			divider.setPointerCapture(event.pointerId);
			update(event);
		});
		divider.addEventListener("pointermove", event => {
			if (divider.hasPointerCapture(event.pointerId)) {
				update(event);
			}
		});
		divider.addEventListener("keydown", event => {
			const step = event.shiftKey ? 10 : 2;
			const values = { ArrowLeft: this.#split - step, ArrowRight: this.#split + step, Home: 0, End: 100 };
			if (Object.hasOwn(values, event.key)) {
				event.preventDefault();
				this.#setSplit(values[event.key]);
			}
		});
	}

	/** 使用指针捕获跟踪平移，松开或取消时由浏览器释放捕获 */
	#bindPan() {
		const viewport = this.#viewport;
		let offsetX, offsetY;
		viewport.addEventListener("pointerdown", event => {
			if (!event.isPrimary || event.button !== 0 || event.target === this.#divider || this.#zoom <= MIN_ZOOM) {
				return;
			}
			offsetX = event.clientX - this.#panX;
			offsetY = event.clientY - this.#panY;
			viewport.setPointerCapture(event.pointerId);
		});
		viewport.addEventListener("pointermove", event => {
			if (viewport.hasPointerCapture(event.pointerId)) {
				this.#panX = event.clientX - offsetX;
				this.#panY = event.clientY - offsetY;
				this.#applyTransform();
			}
		});
	}
}