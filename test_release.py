"""发布前回归测试：不需要 GPU 或模型权重。"""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from xml.etree import ElementTree

from PIL import Image

# 这些测试只覆盖纯 Python 控制流。替换重型依赖，避免在没有 GPU 的
# 发布检查环境中，仅因导入 CUDA 动态库而无法执行回归测试。
torch = types.ModuleType("torch")
torch.OutOfMemoryError = RuntimeError
torch.cuda = SimpleNamespace()
sys.modules["torch"] = torch
safetensors = types.ModuleType("safetensors")
safetensors.safe_open = Mock()
safetensors_torch = types.ModuleType("safetensors.torch")
safetensors_torch.load_file = Mock()
sys.modules["safetensors"] = safetensors
sys.modules["safetensors.torch"] = safetensors_torch
transformers = types.ModuleType("transformers")
transformers.AutoModel = Mock()
transformers.AutoTokenizer = Mock()
transformers.StoppingCriteria = type("StoppingCriteria", (), {})
transformers.StoppingCriteriaList = list
sys.modules["transformers"] = transformers

from app_gui import App
from svg_engine import SvgEngine, flatten_alpha
from infer_svg import main as cli_main


class _Value:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


class _Button:
    def state(self, _states):
        return None


class _Tree:
    def __init__(self, selected=()):
        self._selected = list(selected)

    def selection(self):
        return self._selected


class _FakeDecoder:
    instances = []

    def __init__(self, model, tokenizer, max_len, log):
        self.model = model
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.log = log
        self.prepared = False
        self.run_kwargs = None
        self.__class__.instances.append(self)

    def prepare(self):
        self.prepared = True

    def describe(self):
        return f"fake max_len={self.max_len}"

    def run(self, input_ids, images, images_seq_mask, images_spatial_crop, **kwargs):
        self.run_kwargs = kwargs
        return "ok"


def _bare_engine():
    engine = SvgEngine.__new__(SvgEngine)
    engine.model = SimpleNamespace(generate=lambda *args, **kwargs: "original")
    engine.tokenizer = object()
    engine._graph = None
    engine._max_new_tokens = 30000
    engine._temperature = 0.0
    engine._on_progress = None
    engine.log = Mock()
    return engine


class EngineTests(unittest.TestCase):
    def test_flatten_alpha_uses_white_background(self):
        image = Image.new("RGBA", (1, 1), (255, 0, 0, 0))
        self.assertEqual(flatten_alpha(image).getpixel((0, 0)), (255, 255, 255))

    def test_salvage_closes_truncated_svg(self):
        raw = '<svg xmlns="http://www.w3.org/2000/svg"><g><path d="M0 0L1 1"/></g>'
        with tempfile.TemporaryDirectory() as directory:
            path = SvgEngine._salvage(raw, Path(directory), "sample")
            self.assertIsNotNone(path)
            ElementTree.fromstring(path.read_text(encoding="utf-8"))
            self.assertTrue(path.name.endswith(".partial.svg"))

    def test_invalid_size_fails_before_model_loading(self):
        engine = SvgEngine()
        with self.assertRaisesRegex(ValueError, "64"):
            engine.convert("missing.png", "unused", size=1000)

    def test_graph_reuses_large_cache_and_rebuilds_small_cache(self):
        fake_module = types.SimpleNamespace(GraphDecoder=_FakeDecoder)
        _FakeDecoder.instances.clear()
        engine = _bare_engine()
        with patch.dict(sys.modules, {"fastpath.decode": fake_module}):
            self.assertTrue(engine._activate_graph(max_len=6000))
            first = engine._graph
            self.assertTrue(engine._activate_graph(max_len=5000))
            self.assertIs(engine._graph, first)
            self.assertEqual(len(_FakeDecoder.instances), 1)

            engine._disable_graph = Mock(side_effect=lambda: setattr(engine, "_graph", None))
            self.assertTrue(engine._activate_graph(max_len=7000))
            engine._disable_graph.assert_called_once()
            self.assertEqual(engine._graph.max_len, 7000)
            self.assertEqual(len(_FakeDecoder.instances), 2)

    def test_graph_generate_uses_user_token_budget(self):
        fake_module = types.SimpleNamespace(GraphDecoder=_FakeDecoder)
        engine = _bare_engine()
        engine._max_new_tokens = 24000
        with patch.dict(sys.modules, {"fastpath.decode": fake_module}):
            self.assertTrue(engine._activate_graph(max_len=25200))
            result = engine.model.generate("input", max_new_tokens=8192)
        self.assertEqual(result, "ok")
        self.assertEqual(engine._graph.run_kwargs["max_new_tokens"], 24000)


class GuiTests(unittest.TestCase):
    @staticmethod
    def _app(rows, selected=()):
        app = App.__new__(App)
        app.busy = False
        app.rows = rows
        app.tree = _Tree(selected)
        app.temp_var = _Value(0.0)
        app.tokens_var = _Value(30000)
        app.size_var = _Value("2048（细节优先）")
        app.fit_var = _Value("完整保留（补灰边）")
        app.graph_var = _Value(True)
        app.start_btn = _Button()
        app._log = lambda message: None
        return app

    def test_start_skips_completed_rows(self):
        app = self._app({
            "r1": {"path": Path("done.png"), "done": True},
            "r2": {"path": Path("pending.png"), "done": False},
        })
        with patch("app_gui.threading.Thread") as thread:
            App._start(app)
        pending = thread.call_args.kwargs["args"][0]
        self.assertEqual(pending, [("r2", Path("pending.png"))])
        self.assertTrue(app.busy)

    def test_start_reruns_selected_completed_row(self):
        app = self._app({"r1": {"path": Path("done.png"), "done": True}}, selected=["r1"])
        with patch("app_gui.threading.Thread") as thread:
            App._start(app)
        pending = thread.call_args.kwargs["args"][0]
        self.assertEqual(pending, [("r1", Path("done.png"))])
        self.assertTrue(app.busy)

    def test_start_with_empty_list_shows_hint(self):
        app = self._app({})
        with patch("app_gui.threading.Thread") as thread, patch("app_gui.messagebox.showinfo") as info:
            App._start(app)
        thread.assert_not_called()
        info.assert_called_once()
        self.assertFalse(app.busy)


    def test_pad_restores_original_portrait_canvas(self):
        raw = '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024"><path d="M0 0L1 1"/></svg>'
        result = SvgEngine._restore_svg_aspect(raw, (698, 1114), 2048)
        root = ElementTree.fromstring(result)
        self.assertEqual(root.attrib["width"], "698")
        self.assertEqual(root.attrib["height"], "1114")
        box = [float(v) for v in root.attrib["viewBox"].split()]
        self.assertAlmostEqual(box[2] / box[3], 698 / 1114, places=5)
        self.assertGreater(box[0], 0)
        self.assertEqual(box[1], 0)

    def test_pad_keeps_square_canvas(self):
        raw = '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024"/>'
        result = SvgEngine._restore_svg_aspect(raw, (800, 800), 2048)
        root = ElementTree.fromstring(result)
        self.assertEqual(root.attrib["viewBox"], "0 0 1024 1024")
        self.assertEqual(root.attrib["width"], "800")
        self.assertEqual(root.attrib["height"], "800")


class CliTests(unittest.TestCase):
    def test_cli_passes_crop_fit_mode_to_engine(self):
        result = {"seconds": 1.0, "chars": 10, "vram": 0.0, "svg": Path("out.svg")}
        with patch("infer_svg.SvgEngine") as engine_class, \
                patch("infer_svg.Path.is_file", return_value=True), \
                patch.object(sys, "argv", ["infer_svg.py", "portrait.jpg", "--fit", "crop"]):
            engine = engine_class.return_value
            engine.convert.return_value = result
            cli_main()
        self.assertEqual(engine.convert.call_args.kwargs["fit_mode"], "crop")


if __name__ == "__main__":
    unittest.main()
