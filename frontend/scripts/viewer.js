import { previewUrl } from "./images.js";

const MIN_ZOOM = 1;
const MAX_ZOOM = 4;
const ZOOM_STEP = 1.25;

/**
 * 限制数值在指定闭区间内
 * @param {number} value - 原始值
 * @param {number} min - 下限
 * @param {number} max - 上限
 * @returns {number}
 */
function clamp(value, min, max) {
	return Math.min(max, Math.max(min, value));
}

/**
 * 创建预览视图控制器，负责原图/结果/分割对比、缩放平移与适应窗口
 * @param {{
 *   stage: HTMLElement,
 *   retryButton: HTMLButtonElement,
 *   footer: HTMLElement,
 *   sizeLabel: HTMLElement,
 *   originalButton: HTMLButtonElement,
 *   resultButton: HTMLButtonElement,
 *   compareButton: HTMLButtonElement,
 *   zoomOutButton: HTMLButtonElement,
 *   zoomInButton: HTMLButtonElement,
 *   fitButton: HTMLButtonElement,
 *   zoomLabel: HTMLElement,
 *   importHint: string,
 *   onStateChange: () => void,
 * }} elements - 视图关联的 DOM 元素与回调
 */
export function createPreviewViewer(elements) {
	const {
		stage,
		retryButton,
		footer,
		sizeLabel,
		originalButton,
		resultButton,
		compareButton,
		zoomOutButton,
		zoomInButton,
		fitButton,
		zoomLabel,
		importHint,
		onStateChange,
	} = elements;

	/** @type {"original" | "result" | "compare"} */
	let mode = "result";
	let zoom = MIN_ZOOM;
	let panX = 0;
	let panY = 0;
	let splitPercent = 50;

	/** @type {string | null} */
	let activeProjectId = null;
	/** @type {import("./project.js").ProjectSnapshot | null} */
	let activeProject = null;
	/** @type {{projectId: string, previewKey: string, image: HTMLImageElement} | null} */
	let loadedResult = null;
	/** @type {HTMLImageElement | null} */
	let originalImage = null;
	let originalFailed = false;
	/** @type {{previewKey: string, image: HTMLImageElement} | null} */
	let pendingResult = null;

	/** @type {HTMLElement | null} */
	let viewportEl = null;
	/** @type {HTMLElement | null} */
	let dividerEl = null;
	/** @type {HTMLElement | null} */
	let originalLayerEl = null;

	/** 原图独立于编辑版本，换图时丢弃上个项目尚未完成的解码结果 */
	async function loadOriginal(projectId) {
		const image = new Image();
		image.draggable = false;
		image.src = previewUrl(projectId, "original");
		try {
			await image.decode();
		} catch {
			if (projectId === activeProjectId) {
				originalFailed = true;
				updateModeControls();
			}
			return;
		}
		if (projectId === activeProjectId) {
			originalImage = image;
			updateModeControls();
		}
	}

	/** 当前结果图是否已成功解码且匹配最新项目标识与预览键 */
	function isResultReadyFor(project) {
		return Boolean(
			project &&
			project.preview &&
			loadedResult &&
			loadedResult.projectId === project.project_id &&
			loadedResult.previewKey === project.preview.preview_key,
		);
	}

	/** 两层使用同一个按比例适配的显示矩形，仅允许平移超出画布的部分 */
	function applyTransform() {
		if (viewportEl && loadedResult && stage.clientWidth && stage.clientHeight) {
			const { naturalWidth, naturalHeight } = loadedResult.image;
			const fit = Math.min(1, stage.clientWidth / naturalWidth, stage.clientHeight / naturalHeight);
			const width = naturalWidth * fit;
			const height = naturalHeight * fit;
			viewportEl.style.width = `${width}px`;
			viewportEl.style.height = `${height}px`;
			const maxX = Math.max(0, (width * zoom - stage.clientWidth) / 2);
			const maxY = Math.max(0, (height * zoom - stage.clientHeight) / 2);
			panX = clamp(panX, -maxX, maxX);
			panY = clamp(panY, -maxY, maxY);
			viewportEl.style.transform = `translate3d(${panX.toFixed(1)}px, ${panY.toFixed(1)}px, 0) scale(${zoom.toFixed(4)})`;
			viewportEl.dataset.zoomed = zoom > MIN_ZOOM ? "true" : "false";
		}
		zoomLabel.textContent = `${Math.round(zoom * 100)}%`;
		const ready = isResultReadyFor(activeProject);
		zoomOutButton.disabled = !ready || zoom <= MIN_ZOOM;
		zoomInButton.disabled = !ready || zoom >= MAX_ZOOM;
		fitButton.disabled = !ready || (zoom === MIN_ZOOM && panX === 0 && panY === 0);
	}

	function applySplit() {
		splitPercent = clamp(splitPercent, 0, 100);
		if (originalLayerEl) {
			originalLayerEl.style.setProperty("--split", `${splitPercent.toFixed(2)}%`);
		}
		if (dividerEl) {
			dividerEl.style.left = `${splitPercent.toFixed(2)}%`;
			dividerEl.setAttribute("aria-valuenow", String(Math.round(splitPercent)));
		}
	}

	function updateModeControls() {
		const ready = isResultReadyFor(activeProject);
		const canUseOriginal = ready && originalImage !== null;
		if (!originalImage && mode !== "result") {
			mode = "result";
		}

		resultButton.disabled = !ready;
		originalButton.disabled = !canUseOriginal;
		compareButton.disabled = !canUseOriginal;

		const unavailableHint = ready && !canUseOriginal
			? (originalFailed ? "原图载入失败，请刷新页面重试" : "正在载入原图预览")
			: "";
		originalButton.title = unavailableHint;
		compareButton.title = unavailableHint;

		originalButton.setAttribute("aria-pressed", String(mode === "original"));
		resultButton.setAttribute("aria-pressed", String(mode === "result"));
		compareButton.setAttribute("aria-pressed", String(mode === "compare"));

		if (!activeProject) {
			footer.textContent = importHint;
			return;
		}
		const { width, height } = activeProject.source_image;
		if (!ready) {
			footer.textContent = `原图 ${width} × ${height} px`;
		} else if (!canUseOriginal) {
			footer.textContent = `原图 ${width} × ${height} px · ${unavailableHint}`;
		} else if (mode === "compare") {
			footer.textContent = `原图 ${width} × ${height} px · 左侧原图 / 右侧结果（拖动或方向键调整分割线）`;
		} else if (mode === "original") {
			footer.textContent = `原图 ${width} × ${height} px · 正在查看中性原图预览`;
		} else {
			footer.textContent = `原图 ${width} × ${height} px · 正在查看当前编辑结果`;
		}
	}

	function showPreviewLoading(message) {
		const progress = document.createElement("progress");
		progress.setAttribute("aria-label", message);
		stage.replaceChildren(progress);
		sizeLabel.textContent = message;
	}

	function showPreviewFailure(message) {
		stage.replaceChildren(retryButton);
		sizeLabel.textContent = message;
	}

	function renderStageContent() {
		viewportEl = null;
		dividerEl = null;
		originalLayerEl = null;

		if (!activeProject) {
			stage.textContent = "未载入图片";
			sizeLabel.textContent = "未载入预览";
			updateModeControls();
			applyTransform();
			return;
		}
		if (!activeProject.preview) {
			if (activeProject.preview_failed) {
				showPreviewFailure("预览生成失败");
			} else {
				showPreviewLoading("正在生成预览");
			}
			updateModeControls();
			applyTransform();
			return;
		}
		if (!isResultReadyFor(activeProject)) {
			updateModeControls();
			applyTransform();
			return;
		}

		// 复用已解码的原图与结果节点，切换查看模式时无需重新请求
		const viewport = document.createElement("div");
		viewport.className = "preview-viewport";
		viewportEl = viewport;
		const original = originalImage;
		const showOriginal = mode === "original" && original !== null;
		const base = showOriginal ? original : loadedResult.image;
		base.alt = showOriginal ? "中性原图预览" : "当前编辑结果预览";
		base.className = showOriginal
			? "preview-layer preview-layer-original-solo"
			: "preview-layer preview-layer-result";
		viewport.append(base);

		if (mode === "compare" && original) {
			const origWrap = document.createElement("div");
			origWrap.className = "preview-compare-original";
			original.alt = "中性原图预览";
			original.className = "preview-layer";
			origWrap.append(original);
			originalLayerEl = origWrap;
			viewport.append(origWrap);

			const divider = document.createElement("div");
			divider.className = "compare-divider";
			divider.setAttribute("role", "slider");
			divider.setAttribute("tabindex", "0");
			divider.setAttribute("aria-label", "原图与结果分割位置");
			divider.setAttribute("aria-valuemin", "0");
			divider.setAttribute("aria-valuemax", "100");
			divider.setAttribute("aria-valuenow", String(Math.round(splitPercent)));
			dividerEl = divider;

			attachDividerInteraction(divider, viewport);
			viewport.append(divider);
		}

		attachPanInteraction(viewport);
		stage.replaceChildren(viewport);
		sizeLabel.textContent = `预览 ${loadedResult.image.naturalWidth} × ${loadedResult.image.naturalHeight} px`;
		updateModeControls();
		applySplit();
		applyTransform();
	}

	/**
	 * 绑定分割线的鼠标、触摸和键盘拖动交互
	 * @param {HTMLElement} divider - 分割线滑块元素
	 * @param {HTMLElement} viewport - 对齐后的预览画布容器
	 */
	function attachDividerInteraction(divider, viewport) {
		const updateFromClientX = clientX => {
			const rect = viewport.getBoundingClientRect();
			if (rect.width <= 0) {
				return;
			}
			splitPercent = ((clientX - rect.left) / rect.width) * 100;
			applySplit();
		};

		divider.addEventListener("pointerdown", event => {
			event.stopPropagation();
			event.preventDefault();
			divider.setPointerCapture(event.pointerId);
			updateFromClientX(event.clientX);
		});
		divider.addEventListener("pointermove", event => {
			if (!divider.hasPointerCapture(event.pointerId)) {
				return;
			}
			event.stopPropagation();
			updateFromClientX(event.clientX);
		});
		divider.addEventListener("pointerup", event => {
			if (divider.hasPointerCapture(event.pointerId)) {
				divider.releasePointerCapture(event.pointerId);
			}
		});
		divider.addEventListener("keydown", event => {
			const step = event.shiftKey ? 10 : 2;
			if (event.key === "ArrowLeft") {
				event.preventDefault();
				splitPercent -= step;
				applySplit();
			} else if (event.key === "ArrowRight") {
				event.preventDefault();
				splitPercent += step;
				applySplit();
			} else if (event.key === "Home") {
				event.preventDefault();
				splitPercent = 0;
				applySplit();
			} else if (event.key === "End") {
				event.preventDefault();
				splitPercent = 100;
				applySplit();
			}
		});
	}

	/**
	 * 绑定放大状态下的拖拽平移交互
	 * @param {HTMLElement} viewport - 共享缩放变换的容器
	 */
	function attachPanInteraction(viewport) {
		let dragging = false;
		let startX = 0;
		let startY = 0;
		let originPanX = 0;
		let originPanY = 0;

		viewport.addEventListener("pointerdown", event => {
			if (zoom <= MIN_ZOOM || event.target === dividerEl) {
				return;
			}
			dragging = true;
			startX = event.clientX;
			startY = event.clientY;
			originPanX = panX;
			originPanY = panY;
			viewport.setPointerCapture(event.pointerId);
		});
		viewport.addEventListener("pointermove", event => {
			if (!dragging || !viewport.hasPointerCapture(event.pointerId)) {
				return;
			}
			panX = originPanX + (event.clientX - startX);
			panY = originPanY + (event.clientY - startY);
			applyTransform();
		});
		const endDrag = event => {
			dragging = false;
			if (viewport.hasPointerCapture(event.pointerId)) {
				viewport.releasePointerCapture(event.pointerId);
			}
		};
		viewport.addEventListener("pointerup", endDrag);
		viewport.addEventListener("pointercancel", endDrag);
	}

	function setMode(nextMode) {
		if (nextMode !== "result" && !originalImage) {
			return;
		}
		if (mode === nextMode) {
			return;
		}
		mode = nextMode;
		renderStageContent();
		onStateChange();
	}

	function setZoom(nextZoom) {
		if (!isResultReadyFor(activeProject)) {
			return;
		}
		zoom = clamp(nextZoom, MIN_ZOOM, MAX_ZOOM);
		applyTransform();
	}

	function resetView() {
		zoom = MIN_ZOOM;
		panX = 0;
		panY = 0;
		applyTransform();
	}

	originalButton.addEventListener("click", () => setMode("original"));
	resultButton.addEventListener("click", () => setMode("result"));
	compareButton.addEventListener("click", () => setMode("compare"));
	zoomOutButton.addEventListener("click", () => setZoom(zoom / ZOOM_STEP));
	zoomInButton.addEventListener("click", () => setZoom(zoom * ZOOM_STEP));
	fitButton.addEventListener("click", resetView);

	stage.addEventListener(
		"wheel",
		event => {
			if (!isResultReadyFor(activeProject)) {
				return;
			}
			event.preventDefault();
			const factor = event.deltaY < 0 ? ZOOM_STEP : 1 / ZOOM_STEP;
			setZoom(zoom * factor);
		},
		{ passive: false },
	);

	// 窗口尺寸、窄屏面板切换或横竖屏变化时重新约束平移范围
	const resizeObserver = new ResizeObserver(() => applyTransform());
	resizeObserver.observe(stage);
	window.addEventListener("orientationchange", () => applyTransform());

	/**
	 * 响应最新项目快照并加载或复用当前预览
	 * @param {import("./project.js").ProjectSnapshot | null} project - 服务端权威项目快照
	 */
	async function updateProject(project) {
		const nextProjectId = project?.project_id ?? null;
		const projectChanged = nextProjectId !== activeProjectId;
		activeProject = project;
		activeProjectId = nextProjectId;

		if (projectChanged) {
			pendingResult = null;
			loadedResult = null;
			originalImage = null;
			originalFailed = false;
			if (nextProjectId) {
				loadOriginal(nextProjectId);
			}
			mode = "result";
			zoom = MIN_ZOOM;
			panX = 0;
			panY = 0;
			splitPercent = 50;
		}

		if (!project || !project.preview) {
			pendingResult = null;
			loadedResult = null;
			renderStageContent();
			onStateChange();
			return;
		}

		const previewKey = project.preview.preview_key;
		// 建议计算也会广播快照，同一项目的相同结果无需重新下载或解码
		if (isResultReadyFor(project)) {
			onStateChange();
			return;
		}
		if (pendingResult?.previewKey === previewKey) {
			return;
		}

		const image = new Image();
		pendingResult = { previewKey, image };
		loadedResult = null;
		showPreviewLoading("正在载入预览");
		renderStageContent();
		onStateChange();

		image.draggable = false;
		image.src = previewUrl(project.project_id, previewKey);
		try {
			await image.decode();
		} catch {
			if (pendingResult?.image === image) {
				pendingResult = null;
				stage.textContent = "预览载入失败，请刷新页面重试";
				sizeLabel.textContent = "预览载入失败";
				onStateChange();
			}
			return;
		}

		// 换图、参数改变或预览失效时，旧图即使解码成功也不能覆盖新结果
		if (pendingResult?.image !== image) {
			return;
		}
		pendingResult = null;
		loadedResult = { projectId: project.project_id, previewKey, image };
		renderStageContent();
		onStateChange();
	}

	return {
		updateProject,
		isResultReadyFor,
		getMode: () => mode,
		showPreviewLoading,
		showPreviewFailure,
		refit: () => applyTransform(),
	};
}
