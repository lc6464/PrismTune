"""前端导出请求、下载交互与历史展示测试"""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

from prismtune.editor import ParameterEditor
from prismtune.models.parameters import ImageParameters
from prismtune.models.requests import ParameterUpdate

_SCRIPTS = Path(__file__).resolve().parents[1] / "frontend/scripts"

# 保留真实事件分发和请求取消信号，手动控制导出响应的到达时机
_EXPORT_DIALOG = """
const elements = new Map();
globalThis.Option = class {
    constructor(text, value) { this.text = text; this.value = value; }
};
class Control extends EventTarget {
    value = "";
    replaceChildren(...items) {
        this.options = items;
        this.value = items[0]?.value ?? "";
    }
    querySelector(key) {
        if (!elements.has(key)) elements.set(key, new Control());
        return elements.get(key);
    }
    showModal() { this.open = true; }
    close() { this.open = false; }
    setAttribute() {}
    removeAttribute() {}
}
globalThis.document = new Control();
const downloads = [], requests = [], transfers = [];
document.createElement = () => ({click() { downloads.push(this.download); }});
globalThis.fetch = (url, options) => new Promise(resolve => {
    transfers.push({url, signal: options.signal, resolve});
});
const connection = new EventTarget();
connection.request = (method, body) => new Promise((resolve, reject) => {
    requests.push({method, body, resolve, reject});
});
const update = (status, export_id = "id") => connection.dispatchEvent(new MessageEvent("message", {
    data: {event: "export.updated", payload: {status, export_id}},
}));
const { initializeExport } = await import("./export.js");
const ui = initializeExport({
    connection,
    canExport: () => true, getMode: () => "result", onStateChange: () => ui.updateButtons(),
});
const showProject = (project_id, revision, bit_depth = 8, source_format = "PNG") =>
    ui.updateProject({project_id, source_format, parameters: {revision}, source_image: {bit_depth}});
const control = key => elements.get(key);
const click = key => control(key).dispatchEvent(new Event("click"));
const submit = () => control("#export-form").dispatchEvent(new Event("submit"));
const format = control("#export-format");
const formats = {
    PNG: {display_name: "PNG", extension: "png", bit_depths: [8, 16], default_quality: null, accepts_lossless_option: false},
    JPEG: {display_name: "JPEG", extension: "jpg", bit_depths: [8], default_quality: 87, accepts_lossless_option: false},
    WEBP: {display_name: "WebP", extension: "webp", bit_depths: [8], default_quality: 80, accepts_lossless_option: true},
    HEIF: {display_name: "HEIC", extension: "heic", bit_depths: [8], default_quality: 85, accepts_lossless_option: false},
};
ui.updateFormats(formats);
const change = value => {
    format.value = value;
    format.dispatchEvent(new Event("change"));
};
const tick = () => new Promise(resolve => setImmediate(resolve));
"""


@unittest.skipUnless(shutil.which("node"), "前端模块验证需要 Node.js")
class FrontendExportTests(unittest.TestCase):
    def _run_module(self, script: str, payload: object = None):
        """在 Node.js 中执行前端模块并读取 JSON 结果"""
        result = subprocess.run(
            [shutil.which("node"), "--input-type=module", "-e", script],
            cwd=_SCRIPTS,
            input=json.dumps(payload),
            capture_output=True,
            encoding="utf-8",
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_rejects_invalid_responses_and_reports_api_errors(self) -> None:
        result = self._run_module("""
import { downloadExport } from "./images.js";
const headers = {"Content-Type": "image/png"};
const messages = [];
for (const response of [
    new Response("abc", {status: 206, headers}),
    new Response("<html>proxy</html>", {headers: {"Content-Type": "text/html"}}),
    new Response(null, {headers}),
    new Response("abc", {headers: {...headers, "Content-Length": "4"}}),
    Response.json({detail: "导出结果已过期"}, {status: 404}),
]) {
    globalThis.fetch = async () => response;
    try {
        await downloadExport("project", "id");
        messages.push(null);
    } catch (error) {
        messages.push(error.message);
    }
}
process.stdout.write(JSON.stringify(messages));
""")
        self.assertIn("不完整", result[0])
        self.assertIn("网页", result[1])
        for message in result[2:4]:
            self.assertIn("不完整", message)
        self.assertEqual(result[4], "导出结果已过期")

    def test_reconnect_refreshes_formats_and_closes_dialog(self) -> None:
        result = self._run_module(_EXPORT_DIALOG + """
showProject("project", 0);
click("#export-image");
change("HEIF");
const {HEIF, ...available} = formats;
ui.updateFormats(available);
submit();
const closed = !control("#export-dialog").open;
click("#export-image");
change("JPEG");
const quality = control("#export-quality");
quality.value = "95";
submit();
process.stdout.write(JSON.stringify([closed, format.options.length, quality.placeholder, requests.map(post => post.body)]));
""")
        self.assertEqual(
            result,
            [
                True,
                3,
                "87",
                [
                    {
                        "project_id": "project",
                        "expected_revision": 0,
                        "format": "JPEG",
                        "quality": 95,
                    }
                ],
            ],
        )

    def test_heic_submission_and_recovery(self) -> None:
        result = self._run_module(_EXPORT_DIALOG + """
showProject("project", 7);
click("#export-image");
change("HEIF");
control("#export-quality").value = "91";
submit();
submit();
const busy = [ui.isExporting(), control("#export-image").disabled, requests.length];
requests[0].reject(new Error("HEIC 不可用"));
await tick();
const recovered = [ui.isExporting(), control("#export-image").disabled, control("#export-status").textContent];
click("#export-image");
change("JPEG");
submit();

process.stdout.write(JSON.stringify({busy, recovered, requests}));
""")
        self.assertEqual(result["busy"], [True, True, 1])
        self.assertEqual(result["recovered"][:2], [False, False])
        self.assertIn("HEIC", result["recovered"][2])
        self.assertEqual(
            result["requests"],
            [
                {
                    "method": "export.start",
                    "body": {
                        "project_id": "project",
                        "expected_revision": 7,
                        "format": "HEIF",
                        "quality": 91,
                    },
                },
                {
                    "method": "export.start",
                    "body": {
                        "project_id": "project",
                        "expected_revision": 7,
                        "format": "JPEG",
                    },
                },
            ],
        )

    def test_lossless_and_depth_options_follow_selected_format(self) -> None:
        result = self._run_module(_EXPORT_DIALOG + """
showProject("project", 4, 16);
click("#export-image");
const depth = control("#export-bit-depth");
const initial = depth.value;
change("WEBP");
const lossless = control("#export-lossless");
lossless.checked = true;
lossless.dispatchEvent(new Event("change"));
submit();
process.stdout.write(JSON.stringify([
    initial, depth.disabled, control("#export-quality-label").textContent, requests[0].body,
]));
""")
        self.assertEqual(result[:2], ["16", True])
        self.assertIn("压缩工作量", result[2])
        self.assertEqual(
            result[3],
            {
                "project_id": "project",
                "expected_revision": 4,
                "format": "WEBP",
                "lossless": True,
            },
        )

    def test_source_format_and_missing_encoder_fallback(self) -> None:
        result = self._run_module(_EXPORT_DIALOG + """
showProject("first", 0, 10, "HEIF");
click("#export-image");
const depth = control("#export-bit-depth");
const initial = [format.value, depth.value];
change("PNG");
const selected = depth.value;
showProject("second", 0, 8, "WEBP");
click("#export-image");
process.stdout.write(JSON.stringify([initial, selected, format.value]));
""")
        self.assertEqual(result, [["HEIF", "8"], "16", "WEBP"])

    def test_download_uses_confirmed_revision(self) -> None:
        result = self._run_module(_EXPORT_DIALOG + """
const {HEIF, ...available} = formats;
ui.updateFormats(available);
showProject("project", 7, 10, "HEIF");
click("#export-image");
showProject("project", 8, 10, "HEIF");
const closed = !control("#export-dialog").open;
click("#export-image");
submit();
showProject("project", 9, 10);
requests[0].resolve({status: "queued", export_id: "id"});
await tick();
update("running");
update("completed", "stale");
update("completed");
showProject("other", 0);
transfers[0].resolve(new Response("abc", {headers: {"Content-Type": "image/png"}}));
await tick();
process.stdout.write(JSON.stringify([closed, requests[0].body, downloads]));
""")
        self.assertEqual(
            result,
            [
                True,
                {
                    "project_id": "project",
                    "expected_revision": 8,
                    "format": "PNG",
                    "bit_depth": 16,
                },
                ["prismtune-project-r8.png"],
            ],
        )

    def test_cancel_disconnect_and_cached_download(self) -> None:
        result = self._run_module(_EXPORT_DIALOG + """
showProject("first", 0);
click("#export-image");
submit();
requests[0].resolve({status: "running", export_id: "id"});
await tick();
click("#cancel-export");
update("completed");
requests[1].resolve({status: "cancelled"});
await tick();
click("#export-image");
submit();
requests[2].resolve({status: "queued", export_id: "other"});
await tick();
connection.dispatchEvent(new Event("statuschange"));
update("completed", "other");
click("#export-image");
submit();
requests[3].resolve({status: "completed", export_id: "other"});
await tick();
click("#cancel-export");
transfers[0].resolve(new Response("abc"));
await tick();
process.stdout.write(JSON.stringify([requests.map(r => r.method), transfers.map(t => [t.url, t.signal.aborted]), downloads]));
""")
        self.assertEqual(
            result[0], ["export.start", "export.cancel", "export.start", "export.start"]
        )
        self.assertEqual(result[1], [["api/projects/first/exports/other", True]])
        self.assertEqual(result[2], [])

    def test_history_does_not_infer_origin_from_neutral_parameters(self) -> None:
        editor = ParameterEditor(history_limit=1)
        initial_id = editor.snapshot.history.baseline.id
        for revision, contrast in enumerate((0.1, 0.0, 0.2)):
            editor.commit(
                ParameterUpdate(
                    expected_revision=revision, parameters={"contrast": contrast}
                )
            )
        self.assertNotEqual(initial_id, editor.snapshot.history.baseline.id)
        view = self._run_module(
            """
import { renderHistoryPanel } from "./history.js";
const [parameters, defaults] = JSON.parse(await new Response(process.stdin).text());
globalThis.document = {createElement: () => ({
    dataset: {}, children: [], setAttribute() {},
    append(...items) { this.children.push(...items); }
})};
renderHistoryPanel({replaceChildren(list) {
    const [title, summary] = list.children[0].children;
    process.stdout.write(JSON.stringify([title.children[0].textContent, summary.textContent]));
}}, {parameters}, defaults);
""",
            [editor.snapshot.model_dump(mode="json"), ImageParameters().model_dump()],
        )
        self.assertEqual(view, ["历史起点", "中性参数"])

    def test_history_renders_non_neutral_baseline_and_stable_ids(self) -> None:
        editor = ParameterEditor(history_limit=1)
        snapshots = [editor.snapshot.model_dump(mode="json")]
        for revision, contrast in enumerate((0.1, 0.0, 0.2)):
            editor.commit(
                ParameterUpdate(
                    expected_revision=revision, parameters={"contrast": contrast}
                )
            )
            snapshots.append(editor.snapshot.model_dump(mode="json"))
        views = self._run_module(
            """
import {renderHistoryPanel} from "./history.js";
const [snapshots, defaults] = JSON.parse(await new Response(process.stdin).text());
globalThis.document = {createElement: () => ({dataset: {}, children: [], setAttribute() {},
    append(...items) {this.children.push(...items);}})};
const views = [];
for (const parameters of snapshots) {
    renderHistoryPanel({replaceChildren(list) {
        views.push(list.children.map(li => ({id: li.dataset.entryId,
            title: li.children[0].children[0].textContent, summary: li.children[1].textContent})));
    }}, {parameters}, defaults);
}
process.stdout.write(JSON.stringify(views));
""",
            [snapshots, ImageParameters().model_dump()],
        )
        for snapshot, view in zip(snapshots, views, strict=True):
            history = snapshot["history"]
            self.assertEqual(
                [item["id"] for item in view],
                [
                    history["baseline"]["id"],
                    *[item["id"] for item in history["entries"]],
                ],
            )
            self.assertEqual(view[0]["title"], "历史起点")
        self.assertEqual(views[0][0]["summary"], "中性参数")
        self.assertEqual(views[2][0]["summary"], "对比度 +0.10")
        self.assertEqual(views[3][0]["summary"], "中性参数")
        self.assertNotEqual(views[0][0]["id"], views[3][0]["id"])
