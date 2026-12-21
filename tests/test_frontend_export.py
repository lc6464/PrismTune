"""使用实际前端模块核对图像响应、导出选项和历史基线"""

import base64
import json
import shutil
import struct
import subprocess
import unittest
import zlib
from io import BytesIO
from pathlib import Path

from PIL import Image

from prismtune.editor import ParameterEditor
from prismtune.image.io import OUTPUT_FORMATS
from prismtune.models.parameters import ImageParameters
from prismtune.models.requests import ParameterUpdate

_SCRIPTS = Path(__file__).resolve().parents[1] / "frontend/scripts"


def _png(width: int, height: int, depth: int, color: int = 2) -> bytes:
    """按 PNG 规范写入无滤波的常量像素，不调用生产编码器"""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", width, height, depth, color, 0, 0, 0)
    row = b"\0" + b"\x80" * (width * (4 if color == 6 else 3) * depth // 8)
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(row * height)) + chunk(b"IEND", b"")
    )


@unittest.skipUnless(shutil.which("node"), "前端模块验证需要 Node.js")
class FrontendExportTests(unittest.TestCase):
    def test_png_response_matches_requested_dimensions_and_depth(self) -> None:
        png16 = _png(3, 2, 16)
        corrupt_crc = bytearray(png16)
        corrupt_crc[29] ^= 1
        cases = (
            ("合法 PNG16", png16, 16, True),
            ("合法 PNG8", _png(3, 2, 8), 8, True),
            ("位深不符", _png(3, 2, 8), 16, False),
            ("只有签名", png16[:8], 16, False),
            ("截断图像头", png16[:30], 16, False),
            ("宽度不符", _png(4, 2, 16), 16, False),
            ("高度不符", _png(3, 4, 16), 16, False),
            ("带透明通道", _png(3, 2, 16, 6), 16, False),
            ("图像头校验和不符", bytes(corrupt_crc), 16, False),
            ("缺少文件结尾", png16[:-12], 16, False),
        )
        self._check_responses("PNG", "image/png", cases)

    def test_other_formats_reject_incomplete_attachments(self) -> None:
        for name, mime, signature in (
            ("JPEG", "image/jpeg", b"\xff\xd8\xff"),
            ("WEBP", "image/webp", b"RIFF0000WEBP"),
            ("HEIC", "image/heic", b"0000ftypheic"),
        ):
            fmt = "HEIF" if name == "HEIC" else name
            cases = [("只有签名", signature, 8, False)]
            if name == "HEIC":
                # 结构拒绝不应依赖本机是否能编码 HEIC。
                def box(tag, data):
                    return struct.pack(">I", len(data) + 8) + tag + data

                fake = box(b"ftyp", b"heic" + bytes(4)) + box(b"meta", bytes(5)) + box(b"mdat", b"x")
                cases.extend([
                    ("伪元数据", fake, 8, False),
                    ("容器长度越界", struct.pack(">I", 9999) + fake[4:], 8, False),
                ])
            if fmt in OUTPUT_FORMATS:
                for options in ([{}, {"lossless": True}] if fmt == "WEBP" else [{}]):
                    with BytesIO() as buffer, Image.new("RGB", (3, 2), "blue") as image:
                        image.save(buffer, format=fmt, **options)
                        data = buffer.getvalue()
                    cases.extend([
                        ("完整编码", data, 8, True),
                        ("末尾截断", data[:-1], 8, False),
                        ("只有文件头", data[:24], 8, False),
                    ])
            with self.subTest(format=name):
                self._check_responses(name, mime, cases)

    def _check_responses(self, name, mime, cases, *, size=(3, 2)) -> None:
        script = """
import { exportProjectImage } from "./images.js";
const {format, mime, cases, width, height} = JSON.parse(await new Response(process.stdin).text());
const results = [];
for (const item of cases) {
    globalThis.fetch = async () => new Response(Buffer.from(item.data, 'base64'), {
        status: 200, headers: {'content-type': mime},
    });
    try {
        const payload = {revision: 0, format};
        if (format === "PNG") payload.png_bit_depth = item.depth;
        const result = await exportProjectImage('12345678', payload, {sourceImage: {width, height}});
        results.push({accepted: true, size: result.blob.size});
    } catch (error) {
        results.push({accepted: false, error: error.message});
    }
}
process.stdout.write(JSON.stringify(results));
"""
        # 只替换网络响应，Blob、Response 和导出校验均运行真实实现。
        actual = self._run_module(script, {
            "format": name,
            "width": size[0],
            "height": size[1],
            "mime": mime,
            "cases": [
                {"data": base64.b64encode(data).decode(), "depth": depth}
                for _, data, depth, _ in cases
            ],
        })
        self.assertEqual(len(actual), len(cases))
        for (name, data, _, accepted), outcome in zip(cases, actual, strict=True):
            with self.subTest(case=name):
                self.assertEqual(outcome["accepted"], accepted)
                if accepted:
                    self.assertEqual(outcome["size"], len(data))
                else:
                    self.assertIn("导出文件不完整", outcome["error"])

    def _run_module(self, script: str, payload: object):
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

    def test_history_does_not_infer_origin_from_neutral_parameters(self) -> None:
        editor = ParameterEditor(history_limit=1)
        initial_id = editor.snapshot.history.baseline.id
        for revision, contrast in enumerate((0.1, 0.0, 0.2)):
            editor.commit(ParameterUpdate(
                expected_revision=revision, parameters={"contrast": contrast}
            ))
        self.assertNotEqual(initial_id, editor.snapshot.history.baseline.id)
        view = self._run_module("""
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
""", [editor.snapshot.model_dump(mode="json"), ImageParameters().model_dump()])
        self.assertEqual(view, ["历史起点", "中性参数"])

    def test_pending_capability_does_not_replace_selected_format(self) -> None:
        result = self._run_module("""
const elements = new Map();
class Control extends EventTarget {
    querySelector(key) {
        if (!elements.has(key)) elements.set(key, new Control());
        return elements.get(key);
    }
    showModal() { this.open = true; }
    close() { this.open = false; }
    removeAttribute() {}
    setAttribute() {}
}
globalThis.document = new Control();
let finish;
const posts = [];
globalThis.fetch = async (url, options) => {
    if (!options) return new Promise(resolve => { finish = resolve; });
    posts.push(JSON.parse(options.body).format);
    return new Response(null, {status: 409});
};
const {initializeExport} = await import("./export.js");
const ui = initializeExport({canExport: () => true, getMode: () => "result", onStateChange() {}});
ui.updateProject({project_id: "p", parameters: {revision: 0}, source_image: {bit_depth: 8}});
const format = elements.get("#export-format");
format.value = "PNG";
elements.get("#export-image").dispatchEvent(new Event("click"));
const pending = format.querySelector('option[value="HEIC"]').disabled;
// 模拟浏览器恢复的旧选项，即使绕过禁用的下拉项，也不能提交其他格式。
format.value = "HEIC";
format.dispatchEvent(new Event("change"));
finish(Response.json({formats: ["PNG", "JPEG", "WEBP"]}));
await new Promise(resolve => setImmediate(resolve));
elements.get("#export-form").dispatchEvent(new Event("submit"));
const unavailable = [format.value, elements.get("#export-confirm").disabled, posts.length];
format.value = "JPEG";
format.dispatchEvent(new Event("change"));
elements.get("#export-form").dispatchEvent(new Event("submit"));
process.stdout.write(JSON.stringify([pending, unavailable, elements.get("#export-confirm").disabled, posts]));
""", None)
        self.assertEqual(result, [True, ["HEIC", True, 0], False, ["JPEG"]])

    @unittest.skipUnless("HEIF" in OUTPUT_FORMATS, "当前环境缺少 HEVC 编码器")
    def test_heic_primary_dimensions_and_metadata(self) -> None:
        with BytesIO() as buffer, Image.new("RGB", (4, 4), "blue") as image:
            image.save(buffer, format="HEIF")
            wrong_size = buffer.getvalue()
        for size in ((3, 2), (3, 4), (4, 3)):
            with self.subTest(expected_size=size):
                self._check_responses("HEIC", "image/heic", [
                    ("主图尺寸不符", wrong_size, 8, False),
                ], size=size)
        mime_error = self._run_module("""
import {exportProjectImage} from "./images.js";
const data = JSON.parse(await new Response(process.stdin).text());
globalThis.fetch = async () => new Response(Buffer.from(data, 'base64'), {
    headers: {'content-type': 'image/png'},
});
try {
    await exportProjectImage('p', {revision: 0, format: 'HEIC'}, {sourceImage: {width: 4, height: 4}});
    process.stdout.write(JSON.stringify(null));
} catch (error) {process.stdout.write(JSON.stringify(error.message));}
""", base64.b64encode(wrong_size).decode())
        self.assertIsInstance(mime_error, str)
        self.assertIn("格式与所选格式不符", mime_error)
        for size, options in (((3, 2), {}), ((320, 240), {}),
                              ((513, 257), {"tile_size": 256, "chroma": "444"}),
                              ((8192, 16), {"tile_size": 256, "chroma": "444"})):
            with self.subTest(size=size, grid=bool(options)):
                with BytesIO() as buffer, Image.new("RGB", size, "blue") as image:
                    image.save(buffer, format="HEIF", **options)
                    data = buffer.getvalue()
                missing_primary = data.replace(b"pitm", b"free", 1)
                bad_association = bytearray(data)
                association = data.index(b"ipma")
                # 当前库使用单字节属性索引；首个关联改为不存在的第 127 项。
                bad_association[association + 15] = 127
                # 同步缩短媒体块的声明长度，只有核对图像区段才能看出尾部缺失。
                media = data.index(b"mdat") - 4
                self.assertEqual(struct.unpack_from(">I", data, media)[0], len(data) - media)
                short_media = bytearray(data[:-1])
                struct.pack_into(">I", short_media, media, len(short_media) - media)
                cases = [
                    ("合法主图", data, 8, True),
                    ("元数据截断", data[:80], 8, False),
                    ("缺少主图身份", missing_primary, 8, False),
                    ("属性关联越界", bytes(bad_association), 8, False),
                    ("缺少图像定位", data.replace(b"iloc", b"free", 1), 8, False),
                    ("图像区段越过媒体块", bytes(short_media), 8, False),
                ]
                if options:
                    # 确认真实网格描述，再单独改变画布的一条边，保留主图属性不变。
                    width, height = size
                    descriptor = struct.pack(">HH", width, height)
                    canvas = data.index(b"idat") + 8
                    self.assertEqual(data[canvas:canvas + 4], descriptor)
                    for tag in (b"idat", b"iref", b"dimg"):
                        self.assertIn(tag, data)
                        cases.append((f"缺少 {tag.decode()}", data.replace(tag, b"free", 1), 8, False))
                    missing_tile = bytearray(data)
                    struct.pack_into(">H", missing_tile, data.index(b"dimg") + 8, 65535)
                    cases.append(("引用不存在的图块", bytes(missing_tile), 8, False))
                    for edge, delta in (("宽度", 0), ("高度", 2)):
                        mismatch = bytearray(data)
                        mismatch[canvas + delta + 1] ^= 1
                        cases.append((f"网格{edge}冲突", bytes(mismatch), 8, False))
                elif size == (3, 2):
                    crop = bytearray(data)
                    struct.pack_into(">i", crop, data.index(b"clap") + 20, 10000)
                    cases.append(("裁剪偏移越界", bytes(crop), 8, False))
                self._check_responses("HEIC", "image/heic", cases, size=size)

    @unittest.skipUnless("HEIF" in OUTPUT_FORMATS, "当前环境缺少 HEVC 编码器")
    def test_heic_grid_coverage_and_tile_associations(self) -> None:
        # 互换行列后分别差一列或一行像素，另用不同边长的图块验证恰好覆盖的情况。
        for size, tile_size, rows, columns in (
            ((513, 257), 256, 2, 3),
            ((257, 513), 256, 3, 2),
            ((513, 256), 256, 1, 3),
            ((256, 513), 256, 3, 1),
            ((1024, 512), 512, 1, 2),
        ):
            with self.subTest(size=size, tile_size=tile_size):
                with BytesIO() as buffer, Image.new("RGB", size, "blue") as image:
                    image.save(buffer, format="HEIF", tile_size=tile_size, chroma="444")
                    data = buffer.getvalue()

                def changed(offset, value, source=data):
                    return source[:offset] + value + source[offset + len(value):]

                grid = data.index(b"idat") + 4
                self.assertEqual(struct.unpack_from(">HBBHH", data, grid), (0, rows - 1, columns - 1, *size))
                cases = [
                    ("合法网格", data, 8, True),
                    ("行列互换后无法覆盖画布", changed(grid + 2, bytes([columns - 1, rows - 1])), 8, False),
                ]
                # 画布有一边与图块等长时，首个图块误用画布尺寸只会改变另一个方向。
                primary = data.index(b"ipma") + 12
                tile = primary + 3 + data[primary + 2]
                self.assertEqual(struct.unpack_from(">H5B", data, tile), (2, 4, 0x82, 3, 4, 5))
                if size in ((513, 256), (256, 513)):
                    canvas = data.index(b"ispe")
                    dimensions = data.index(b"ispe", canvas + 4)
                    self.assertEqual(struct.unpack_from(">II", data, canvas + 8), size)
                    self.assertEqual(struct.unpack_from(">II", data, dimensions + 8), (tile_size, tile_size))
                    axis = "宽度" if size[1] == tile_size else "高度"
                    cases.append((f"仅图块{axis}不一致", changed(tile + 5, b"\x01"), 8, False))
                elif size == (513, 257):
                    # 先核对当前编码器的记录布局，再逐个改写字段，其他字节保持不变。
                    locations = data.index(b"iloc") + 4
                    links = data.index(b"dimg") + 4
                    media = data.index(b"mdat") + 4
                    self.assertEqual(struct.unpack_from(">I4H", data, locations), (1 << 24, 0x4440, 7, 1, 1))
                    self.assertEqual(struct.unpack_from(">I", data, locations + 34)[0], media)
                    self.assertEqual(struct.unpack_from(">H", data, locations + 48)[0], 3)
                    self.assertEqual(struct.unpack_from(">8H", data, links), (1, 6, 2, 3, 4, 5, 6, 7))
                    # 让前两个位置都引用图块 3，避免图块 2 缺少尺寸掩盖重复属性关联。
                    reused = changed(links + 4, b"\x00\x03")
                    cases.extend([
                        ("网格主图定位方式错误", changed(locations + 10, bytes(2)), 8, False),
                        ("媒体区段提前一字节", changed(locations + 34, struct.pack(">I", media - 1)), 8, False),
                        ("重复定位同一图像", changed(locations + 48, b"\x00\x02"), 8, False),
                        # 增加一行仍能覆盖画布，仅图块数与引用数不符。
                        ("网格多声明一行", changed(grid + 2, b"\x02"), 8, False),
                        ("引用来源不是主图", changed(links, b"\x00\x02"), 8, False),
                        ("允许重复引用同一图块", changed(links + 6, b"\x00\x02"), 8, True),
                        ("关联未知图像", changed(tile, b"\x00\x08"), 8, False),
                        ("重复关联图像", changed(tile, b"\x00\x03"), 8, False),
                        ("不再引用图块 2", reused, 8, True),
                        ("图块 3 的属性重复关联", changed(tile, b"\x00\x03", reused), 8, False),
                        ("图块缺少编码配置", changed(tile + 3, b"\x00"), 8, False),
                        ("图块缺少尺寸", changed(tile + 5, b"\x00"), 8, False),
                        ("首个图块误用画布尺寸", changed(tile + 5, b"\x01"), 8, False),
                    ])
                self._check_responses("HEIC", "image/heic", cases, size=size)

    def test_history_renders_non_neutral_baseline_and_stable_ids(self) -> None:
        editor = ParameterEditor(history_limit=1)
        snapshots = [editor.snapshot.model_dump(mode="json")]
        for revision, contrast in enumerate((0.1, 0.0, 0.2)):
            editor.commit(ParameterUpdate(expected_revision=revision, parameters={"contrast": contrast}))
            snapshots.append(editor.snapshot.model_dump(mode="json"))
        views = self._run_module("""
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
""", [snapshots, ImageParameters().model_dump()])
        for snapshot, view in zip(snapshots, views, strict=True):
            history = snapshot["history"]
            self.assertEqual([item["id"] for item in view],
                             [history["baseline"]["id"], *[item["id"] for item in history["entries"]]])
            self.assertEqual(view[0]["title"], "历史起点")
        self.assertEqual(views[0][0]["summary"], "中性参数")
        self.assertEqual(views[2][0]["summary"], "对比度 +0.10")
        self.assertEqual(views[3][0]["summary"], "中性参数")
        self.assertNotEqual(views[0][0]["id"], views[3][0]["id"])

    def test_heic_support_retry_submission_and_recovery(self) -> None:
        result = self._run_module("""
const elements = new Map();
class Control extends EventTarget {
    querySelector(key) {if (!elements.has(key)) elements.set(key, new Control()); return elements.get(key);}
    showModal() {this.open = true;} close() {this.open = false;}
    setAttribute() {} removeAttribute() {}
}
globalThis.document = new Control();
const queries = [], posts = [];
let complete;
globalThis.fetch = (url, options) => {
    if (!options) return new Promise(resolve => queries.push(resolve));
    posts.push({url, body: JSON.parse(options.body)});
    return new Promise(resolve => {complete = resolve;});
};
const {initializeExport} = await import("./export.js");
let ui;
ui = initializeExport({canExport: () => true, getMode: () => "result", onStateChange: () => ui.updateButtons()});
ui.updateProject({project_id: "project", parameters: {revision: 7}, source_image: {bit_depth: 8, width: 3, height: 2}});
const control = key => elements.get(key);
const click = key => control(key).dispatchEvent(new Event("click"));
const format = control("#export-format");
const disabled = () => format.querySelector('option[value="HEIC"]').disabled;
const change = value => {format.value = value; format.dispatchEvent(new Event("change"));};
const tick = () => new Promise(resolve => setImmediate(resolve));
change("JPEG"); click("#export-image");
const pending = disabled();
queries[0](new Response(null, {status: 503})); await tick();
const failed = [disabled(), format.value];
click("#export-cancel"); click("#export-image");
const retryCount = queries.length;
queries[1](Response.json({formats: ["HEIF", "JPEG", "PNG"]})); await tick();
const supported = [disabled(), format.value];
change("HEIC");
control("#export-quality").value = "91";
control("#export-form").dispatchEvent(new Event("submit"));
control("#export-form").dispatchEvent(new Event("submit"));
const busy = [ui.isExporting(), control("#export-image").disabled, posts.length];
if (complete) complete(new Response(null, {status: 500})); await tick();
const recovered = [ui.isExporting(), control("#export-image").disabled];
click("#export-image"); change("JPEG"); control("#export-form").dispatchEvent(new Event("submit"));
complete(new Response(null, {status: 409})); await tick();
process.stdout.write(JSON.stringify({pending, failed, retryCount, supported, busy, recovered, posts}));
""", None)
        self.assertTrue(result["pending"])
        self.assertEqual(result["failed"], [True, "JPEG"])
        self.assertEqual(result["retryCount"], 2)
        self.assertEqual(result["supported"], [False, "JPEG"])
        self.assertEqual(result["busy"], [True, True, 1])
        self.assertEqual(result["recovered"], [False, False])
        self.assertEqual(result["posts"], [
            {"url": "api/projects/project/export", "body": {"revision": 7, "format": "HEIC", "quality": 91}},
            {"url": "api/projects/project/export", "body": {"revision": 7, "format": "JPEG", "quality": 92}},
        ])
