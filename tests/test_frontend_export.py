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

# 保留真实事件分发和请求取消信号，手动控制能力查询及导出响应的到达时机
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
document.querySelector("#export-confirm").disabled = true;
document.querySelector("#export-format").disabled = true;
const downloads = [], queries = [], posts = [];
document.createElement = () => ({click() { downloads.push(this.download); }});
globalThis.fetch = (url, options) => new Promise(resolve => {
    if (!options) queries.push(resolve);
    else posts.push({url, body: JSON.parse(options.body), signal: options.signal, resolve});
});
const { initializeExport } = await import("./export.js");
const ui = initializeExport({
    canExport: () => true, getMode: () => "result", onStateChange: () => ui.updateButtons(),
});
const showProject = (project_id, revision, bit_depth = 8, source_format = "PNG") =>
    ui.updateProject({project_id, source_format, parameters: {revision}, source_image: {bit_depth}});
const control = key => elements.get(key);
const click = key => control(key).dispatchEvent(new Event("click"));
const submit = () => control("#export-form").dispatchEvent(new Event("submit"));
const format = control("#export-format");
const disabled = () => control("#export-confirm").disabled;
const formats = {
    PNG: {display_name: "PNG", extension: "png", bit_depths: [8, 16], default_quality: null, accepts_lossless_option: false},
    JPEG: {display_name: "JPEG", extension: "jpg", bit_depths: [8], default_quality: 87, accepts_lossless_option: false},
    WEBP: {display_name: "WebP", extension: "webp", bit_depths: [8], default_quality: 80, accepts_lossless_option: true},
    HEIF: {display_name: "HEIC", extension: "heic", bit_depths: [8], default_quality: 85, accepts_lossless_option: false},
};
const openDialog = async () => {
    click("#export-image");
    queries.at(-1)(Response.json({formats}));
    await tick();
};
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

    def test_attachment_names_and_transfer_lengths(self) -> None:
        result = self._run_module("""
import { exportProjectImage } from "./images.js";
const results = [];
for (const [format, mime, name, extra] of [
    ["PNG", "image/png", "edited.png", {"Content-Length": "3"}],
    ["JPEG", "image/jpeg", "../unsafe.jpg", {}],
    ["WEBP", "image/webp", "other.png", {"Content-Encoding": "gzip", "Content-Length": "23"}],
    ["HEIC", "image/heic", null, {}],
]) {
    const headers = new Headers({"Content-Type": mime, ...extra});
    if (name) headers.set("Content-Disposition", 'attachment; filename="' + name + '"');
    globalThis.fetch = async () => new Response("abc", {headers});
    const extension = format === "JPEG" ? "jpg" : format.toLowerCase();
    const {blob, filename} = await exportProjectImage("12345678-abcd", {revision: 3, format}, extension);
    results.push([filename, blob.size]);
}
process.stdout.write(JSON.stringify(results));
""")
        self.assertEqual(
            result,
            [
                ["edited.png", 3],
                ["prismtune-12345678-r3.jpg", 3],
                ["other.png", 3],
                ["prismtune-12345678-r3.heic", 3],
            ],
        )

    def test_rejects_invalid_responses_and_reports_api_errors(self) -> None:
        result = self._run_module("""
import { exportProjectImage } from "./images.js";
const headers = {"Content-Type": "image/png"};
const messages = [];
for (const response of [
    new Response("abc", {status: 206, headers}),
    new Response("<html>proxy</html>", {headers: {"Content-Type": "text/html"}}),
    new Response(null, {headers}),
    new Response("abc", {headers: {...headers, "Content-Length": "4"}}),
    new Response("<html>proxy</html>", {status: 422}),
    Response.json({detail: "项目版本已变化"}, {status: 409}),
    Response.json({detail: ["quality", "quality", "format"].map(key => ({loc: ["body", key]}))}, {status: 422}),
]) {
    globalThis.fetch = async () => response;
    try {
        await exportProjectImage("project", {revision: 1, format: "PNG"}, "png");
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
        self.assertIn("导出参数无效", result[4])
        self.assertEqual(result[5], "项目版本已变化")
        self.assertIn("压缩质量、输出格式", result[6])
        self.assertEqual(result[6].count("压缩质量"), 1)

    def test_pending_query_blocks_export_and_survives_reopening(self) -> None:
        result = self._run_module(_EXPORT_DIALOG + """
showProject("project", 0);
click("#export-image");
submit();
click("#export-cancel");
click("#export-image");
const pending = [disabled(), queries.length, posts.length];
delete formats.HEIF;
queries[0](Response.json({formats}));
await tick();
change("JPEG");
const quality = control("#export-quality");
quality.value = "95";
submit();
process.stdout.write(JSON.stringify([pending, format.options.length, quality.placeholder, posts[0].body]));
""")
        self.assertEqual(
            result,
            [[True, 1, 0], 3, "87", {"revision": 0, "format": "JPEG", "quality": 95}],
        )

    def test_heic_support_retry_submission_and_recovery(self) -> None:
        result = self._run_module(_EXPORT_DIALOG + """
showProject("project", 7);
click("#export-image");
queries[0](new Response(null, {status: 503}));
await tick();
submit();
const failed = [disabled(), posts.length];
click("#export-cancel");
click("#export-image");
queries[1](Response.json({formats}));
await tick();
const supported = [disabled(), format.options.at(-1).text];
change("HEIF");
control("#export-quality").value = "91";
submit();
submit();
const busy = [ui.isExporting(), control("#export-image").disabled, posts.length];
posts[0].resolve(Response.json({detail: "HEIC 不可用"}, {status: 503}));
await tick();
const recovered = [ui.isExporting(), control("#export-image").disabled, control("#export-status").textContent];
click("#export-image");
change("JPEG");
submit();
const requests = posts.map(({url, body}) => ({url, body}));
process.stdout.write(JSON.stringify({failed, supported, busy, recovered, requests}));
""")
        self.assertEqual(result["failed"], [True, 0])
        self.assertEqual(result["supported"], [False, "HEIC"])
        self.assertEqual(result["busy"], [True, True, 1])
        self.assertEqual(result["recovered"][:2], [False, False])
        self.assertIn("HEIC", result["recovered"][2])
        self.assertEqual(
            result["requests"],
            [
                {
                    "url": "api/projects/project/export",
                    "body": {"revision": 7, "format": "HEIF", "quality": 91},
                },
                {
                    "url": "api/projects/project/export",
                    "body": {"revision": 7, "format": "JPEG"},
                },
            ],
        )

    def test_lossless_and_depth_options_follow_selected_format(self) -> None:
        result = self._run_module(_EXPORT_DIALOG + """
showProject("project", 4, 16);
await openDialog();
const depth = control("#export-bit-depth");
const initial = depth.value;
change("WEBP");
const lossless = control("#export-lossless");
lossless.checked = true;
lossless.dispatchEvent(new Event("change"));
submit();
process.stdout.write(JSON.stringify([
    initial, depth.disabled, control("#export-quality-label").textContent, posts[0].body,
]));
""")
        self.assertEqual(result[:2], ["16", True])
        self.assertIn("压缩工作量", result[2])
        self.assertEqual(result[3], {"revision": 4, "format": "WEBP", "lossless": True})

    def test_source_format_and_missing_encoder_fallback(self) -> None:
        result = self._run_module(_EXPORT_DIALOG + """
showProject("first", 0, 10, "HEIF");
await openDialog();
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
delete formats.HEIF;
showProject("project", 7, 10, "HEIF");
await openDialog();
showProject("project", 8, 10, "HEIF");
const closed = !control("#export-dialog").open;
click("#export-image");
submit();
showProject("project", 9, 10);
posts[0].resolve(new Response("abc", {headers: {"Content-Type": "image/png"}}));
await tick();
process.stdout.write(JSON.stringify([closed, posts[0].body, downloads]));
""")
        self.assertEqual(
            result,
            [
                True,
                {"revision": 8, "format": "PNG", "bit_depth": 16},
                ["prismtune-project-r8.png"],
            ],
        )

    def test_cancel_and_switch_ignore_late_downloads(self) -> None:
        result = self._run_module(_EXPORT_DIALOG + """
const response = () => new Response("abc", {headers: {"Content-Type": "image/jpeg"}});
showProject("first", 0);
await openDialog();
change("JPEG");
submit();
click("#cancel-export");
posts[0].resolve(response());
await tick();
const cancelled = [posts[0].signal.aborted, ui.isExporting()];
click("#export-image");
submit();
showProject("second", 0, 8, "JPEG");
click("#export-image");
submit();
posts[1].resolve(response());
await tick();
const switched = [posts[1].signal.aborted, ui.isExporting(), control("#export-status").textContent];
posts[2].resolve(response());
await tick();
process.stdout.write(JSON.stringify([cancelled, switched, downloads]));
""")
        self.assertEqual(result[0], [True, False])
        self.assertEqual(result[1][:2], [True, True])
        self.assertIn("正在", result[1][2])
        self.assertEqual(result[2], ["prismtune-second-r0.jpg"])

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
