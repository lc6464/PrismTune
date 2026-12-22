const scope = new URL("./", location.href).pathname;
const settingsKey = `PrismTune:${scope}:agent-provider`;
const secretKey = `PrismTune:${scope}:agent-key`;

/** 绑定模型设置和与接口地址关联的标签页密钥 */
export class AgentProviderSettings {
	#details;
	#endpoint;
	#model;
	#key;
	#savedEndpoint;

	/**
	 * 绑定模型字段并恢复本地配置
	 * @param {HTMLDetailsElement} details - 模型设置区域
	 */
	constructor(details) {
		this.#details = details;
		this.#endpoint = details.querySelector('[name="endpoint"]');
		this.#model = details.querySelector('[name="model"]');
		this.#key = details.querySelector('[name="api_key"]');
		this.#restore();
		this.#savedEndpoint = this.#endpoint.value.trim();
		details.open = !this.#key.value;
		// 地址输入变化时立即解除旧密钥的绑定，避免在失焦前提交到新地址
		details.addEventListener("input", () => {
			if (this.#endpoint.value.trim() !== this.#savedEndpoint) {
				this.#key.value = "";
				this.#savedEndpoint = this.#endpoint.value.trim();
				this.save();
			}
		});
		details.addEventListener("change", () => this.save());
	}

	/** 当前输入的模型配置 */
	get value() {
		return {
			endpoint: this.#endpoint.value.trim(),
			model: this.#model.value.trim(),
			api_key: this.#key.value.trim(),
		};
	}

	/** 当前是否已填写发送所需的配置 */
	get ready() {
		const { endpoint, model, api_key } = this.value;
		return Boolean(endpoint && model && api_key);
	}

	/** 活动回合使用固定配置 */
	set disabled(disabled) {
		this.#details.querySelector("fieldset").disabled = disabled;
	}

	/** 从地址相同的当前标签页会话中恢复密钥 */
	#restore() {
		this.#endpoint.value = "https://api.deepseek.com";
		this.#model.value = "deepseek-flash";
		try {
			const stored = JSON.parse(localStorage.getItem(settingsKey));
			const secret = JSON.parse(sessionStorage.getItem(secretKey));
			this.#endpoint.value = stored?.endpoint ?? this.#endpoint.value;
			this.#model.value = stored?.model ?? this.#model.value;
			this.#key.value = secret?.endpoint === this.#endpoint.value ? secret.api_key : "";
		} catch {
			// 浏览器存储不可用时，仍可直接填写配置
		}
	}

	/** 分开保存常规设置与绑定接口的密钥 */
	save() {
		const { endpoint, model, api_key } = this.value;
		try {
			localStorage.setItem(settingsKey, JSON.stringify({ endpoint, model }));
			if (api_key) {
				sessionStorage.setItem(secretKey, JSON.stringify({ endpoint, api_key }));
			} else {
				sessionStorage.removeItem(secretKey);
			}
		} catch {
			// 当前页面继续使用输入值
		}
	}
}