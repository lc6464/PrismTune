"""历史面板的基线、记录复用与跳转测试"""

from prismtune.editor import ParameterEditor
from prismtune.models.parameters import ImageParameters
from prismtune.models.requests import ParameterUpdate
from tests.frontend import FrontendTestCase


class FrontendHistoryTests(FrontendTestCase):
    def test_history_rollover(self) -> None:
        """记录升为基线后保留标识，摘要改为相对中性值"""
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
import { HistoryPanel } from "./history.js";
const [snapshots, definitions] = JSON.parse(await new Response(process.stdin).text());
const list = {
    children: [],
    addEventListener(_, handler) { this.click = handler; },
    replaceChildren() { this.children = []; },
    append(item) { this.children.push(item); },
    querySelectorAll() { return this.children.map(item => item.button); }
};
function createItem() {
    const parts = {strong: {}, small: {}, span: {}};
    const item = {
        querySelector: name => parts[name],
        remove() { list.children.splice(list.children.indexOf(this), 1); },
        scrollIntoView() {}
    };
    item.button = parts.button = {
        dataset: {}, toggleAttribute() {},
        hasAttribute: () => !!item.button.ariaCurrent,
        closest: name => name === "li" ? item : item.button
    };
    return item;
}
const template = {content: {firstElementChild: {cloneNode: createItem}}};
globalThis.document = {
    querySelector: () => ({querySelector: name => ({ol: list, template, p: {}})[name]}),
    querySelectorAll: () => [{name: "contrast", labels: [{textContent: "对比度"}]}]
};
let target;
const panel = new HistoryPanel(id => target = id);
panel.updateDefinitions(definitions);
const views = snapshots.map(parameters => {
    const previous = list.children.at(-1);
    panel.updateProject({project_id: "test", parameters});
    const baseline = list.children[0];
    list.click({target: baseline.button});
    return [baseline.querySelector("strong").textContent, baseline.querySelector("span").textContent,
        list.children.map(item => item.button.dataset.entryId), previous === baseline, target];
});
process.stdout.write(JSON.stringify(views));
""",
            [snapshots, ImageParameters.definitions()],
        )
        for snapshot, view in zip(snapshots, views, strict=True):
            history = snapshot["history"]
            self.assertEqual(view[0], "历史起点")
            self.assertEqual(
                view[2],
                [history["baseline"]["id"], *[e["id"] for e in history["entries"]]],
            )
            if history["cursor"]:
                self.assertEqual(view[4], history["baseline"]["id"])
        self.assertIsNone(views[0][4])
        self.assertEqual(views[0][1], "中性参数")
        self.assertEqual(views[2][1], "对比度 +0.10")
        self.assertEqual(views[3][1], "中性参数")
        self.assertTrue(views[2][3] and views[3][3])
