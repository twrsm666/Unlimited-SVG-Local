"""Unlimited-SVG 推理引擎：图形界面与命令行共用。"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path
from xml.etree import ElementTree

import torch
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer, StoppingCriteria, StoppingCriteriaList


def app_root() -> Path:
    """打包后为 exe 所在目录，开发时为脚本目录。"""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def flatten_alpha(image: Image.Image) -> Image.Image:
    """透明像素铺白底，避免转成黑色。"""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


class _TokenProgress(StoppingCriteria):
    """统计生成进度，不会提前停止。"""

    def __init__(self, on_tick=None, every=100):
        super().__init__()
        self.on_tick = on_tick
        self.every = every
        self.count = 0
        self.started = time.time()

    def __call__(self, input_ids, scores, **kwargs):
        self.count += 1
        if self.on_tick and self.count % self.every == 0:
            elapsed = max(time.time() - self.started, 1e-6)
            self.on_tick(self.count, self.count / elapsed)
        return False


class SvgEngine:
    def __init__(self, model_dir=None, log=None):
        self.root = app_root()
        configured_model_dir = model_dir or os.environ.get("UNLIMITED_SVG_MODEL_DIR")
        self.model_dir = Path(configured_model_dir) if configured_model_dir else self.root / "model"
        self.log = log or print
        self.tokenizer = None
        self.model = None
        self._temperature = 0.0
        self._max_new_tokens = 30000
        self._on_progress = None
        self.use_fast = False
        self.use_graph = False
        self._graph = None
        self._fast_backends = {}

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self, device="cuda", wrap_generate=True):
        if self.model is not None:
            return
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"模型目录不存在：{self.model_dir}")

        if device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("未检测到可用的 CUDA GPU。请安装 NVIDIA 驱动和 CUDA 版 PyTorch。")
            torch.cuda.set_device(0)
        started = time.time()
        self.log(f"加载模型：{self.model_dir}")
        tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), trust_remote_code=True)

        options = {"low_cpu_mem_usage": True}
        weights = list(self.model_dir.glob("model*.safetensors"))
        if len(weights) == 1:
            with safe_open(weights[0], framework="pt", device="cpu") as shard:
                if shard.metadata() is None:
                    self.log("单文件权重，直接读取状态字典")
                    options = {"low_cpu_mem_usage": False, "state_dict": load_file(weights[0])}

        model = AutoModel.from_pretrained(
            str(self.model_dir), trust_remote_code=True, use_safetensors=True,
            torch_dtype=torch.bfloat16, attn_implementation="eager", **options,
        ).eval()
        model = model.cuda() if device == "cuda" else model.to(device)

        self.tokenizer, self.model = tokenizer, model
        try:
            from fastpath.vision_patch import patch_sam_attention
            if patch_sam_attention(model.model.sam_model):
                self.log("视觉编码已启用分块注意力（显存约省 5 GB）")
        except Exception:
            pass
        if wrap_generate:
            self._wrap_generate()
        usage = (f"显存 {torch.cuda.memory_allocated() / 2**30:.2f} GB"
                 if device == "cuda" else f"设备 {device}")
        self.log(f"模型就绪，{usage}，用时 {time.time() - started:.0f} 秒")

    def _activate_graph(self, size=1024, max_len=None, max_new_tokens=30000):
        """启用 CUDA Graph 解码，并在用户提高长度时重建静态缓存。

        不做显存预判——预判会低估实际峰值并误砍缓存长度。
        放不下时由 convert 捕获 OOM 并回退到原速。
        """
        if max_len is None:
            # 静态缓存要覆盖「提示词 + 生成长度」，上限受模型 32768 限制
            max_len = min(32768, 1200 + int(max_new_tokens))
        required_max_len = max(4096, min(32768, int(max_len)))

        if self._graph is not None:
            if self._graph.max_len >= required_max_len:
                return True
            self.log(f"生成长度提高，重建静态缓存：{self._graph.max_len} → {required_max_len}")
            self._disable_graph()

        try:
            from fastpath.decode import GraphDecoder
        except ImportError:
            self.log("fastpath 模块不可用，保持原始解码")
            return False

        try:
            decoder = GraphDecoder(self.model, self.tokenizer, max_len=required_max_len, log=self.log)
            decoder.prepare()
        except Exception as exc:
            self.log(f"CUDA Graph 初始化失败，保持原始解码：{exc}")
            return False

        engine = self

        def graph_generate(input_ids, **kwargs):
            # 模型 infer() 内部写死了 max_new_tokens=8192，会盖掉界面设置的长度；
            # 这里统一以引擎侧的用户设置为准。
            if kwargs.get("max_new_tokens") not in (None, engine._max_new_tokens):
                engine.log(f"忽略模型内置长度 {kwargs.get('max_new_tokens')}，"
                           f"使用界面设置 {engine._max_new_tokens}")
            return decoder.run(
                input_ids,
                kwargs.get("images"), kwargs.get("images_seq_mask"),
                kwargs.get("images_spatial_crop"),
                max_new_tokens=engine._max_new_tokens,
                eos_token_id=kwargs.get("eos_token_id"),
                temperature=engine._temperature,
                on_progress=engine._on_progress,
            )

        self._graph = decoder
        self._fallback_generate = self.model.generate
        self.model.generate = graph_generate
        self.log(f"CUDA Graph 解码已启用：{decoder.describe()}")
        return True

    def _disable_graph(self):
        """显存不足时退回原始解码，并彻底释放图相关资源。"""
        if self._graph is None:
            return
        decoder = self._graph
        self._graph = None
        if getattr(self, "_fallback_generate", None) is not None:
            self.model.generate = self._fallback_generate
        try:
            from fastpath.model_patch import release_static_moe
            release_static_moe(self.model.model)
        except Exception:
            pass
        for attr in ("graph", "cache", "out", "mask_buf", "input_buf", "pos_buf",
                     "pos_ids_buf", "seq_mask_buf", "spatial_buf", "blank"):
            if hasattr(decoder, attr):
                setattr(decoder, attr, None)
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    def _activate_fast(self, size):
        """启用编译后的视觉编码后端；缺少产物或依赖时静默回退。"""
        backend = self._fast_backends.get(size)
        try:
            from fastpath.patch import patch_vision
            from fastpath.ort_backend import OrtVision
        except ImportError:
            self.log("未安装 onnxruntime，保持 PyTorch 视觉编码")
            return False

        if backend is None:
            onnx_path = self.root / "fastpath" / "cache" / f"vision_{size}.onnx"
            if not onnx_path.is_file():
                self.log(f"缺少 {onnx_path.name}，保持 PyTorch 视觉编码")
                return False
            try:
                backend = OrtVision(onnx_path)
            except Exception as exc:
                self.log(f"加速后端初始化失败，回退 PyTorch：{exc}")
                return False
            self._fast_backends[size] = backend
            self.log(f"视觉加速已启用：{backend.describe()}")

        try:
            patch_vision(self.model, backend)
        except Exception as exc:
            self.log(f"注入加速失败，保持原实现：{exc}")
            return False
        return True

    def _deactivate_fast(self):
        if self._fast_backends and not self.use_fast:
            self.log("加速已注入，无法热回退；如需关闭请重启程序")

    def _wrap_generate(self):
        original_generate = self.model.generate
        engine = self

        def generate(*args, **kwargs):
            kwargs.pop("temperature", None)
            kwargs.update(
                max_new_tokens=engine._max_new_tokens,
                no_repeat_ngram_size=0,
                repetition_penalty=1.0,
                do_sample=engine._temperature > 0,
                stopping_criteria=StoppingCriteriaList([_TokenProgress(engine._on_progress)]),
            )
            if engine._temperature > 0:
                kwargs["temperature"] = engine._temperature
                kwargs["top_p"] = 1.0
            return original_generate(*args, **kwargs)

        self.model.generate = generate

    def convert(self, image_path, out_dir, temperature=0.0, max_new_tokens=30000,
                size=2048, prompt="<image> SVG:", on_progress=None, use_fast=None,
                use_graph=None, fit_mode="pad"):
        """把一张图片转成 SVG，返回结果字典。"""
        if size <= 0 or size % 64:
            raise ValueError(f"处理尺寸必须是正的 64 倍数，收到 {size}")
        if not 1 <= int(max_new_tokens) <= 31200:
            raise ValueError("最大生成长度必须在 1～31200 token 之间")

        self._temperature = float(temperature)
        self._max_new_tokens = int(max_new_tokens)
        self._on_progress = on_progress
        self.load()

        want_fast = self.use_fast if use_fast is None else bool(use_fast)
        self.use_fast = want_fast
        if want_fast:
            self._activate_fast(size)
        else:
            self._deactivate_fast()

        want_graph = self.use_graph if use_graph is None else bool(use_graph)
        self.use_graph = want_graph
        if want_graph:
            self._activate_graph(size, max_new_tokens=self._max_new_tokens)
        elif self._graph is not None:
            self._disable_graph()
            self.log("极速模式已关闭，使用原始解码")

        image_path = Path(image_path)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        work = out_dir / "_input"
        work.mkdir(exist_ok=True)

        if fit_mode not in ("pad", "crop"):
            raise ValueError("fit_mode 必须是 'pad' 或 'crop'")
        prepared = work / f"{image_path.stem}_{fit_mode}_{size}.png"
        prep_started = time.time()
        with Image.open(image_path) as image:
            original = image.size
            normalized = flatten_alpha(ImageOps.exif_transpose(image))
            if fit_mode == "crop":
                processed = ImageOps.fit(
                    normalized, (size, size), method=Image.Resampling.LANCZOS,
                    centering=(0.5, 0.5),
                )
            else:
                processed = ImageOps.pad(
                    normalized, (size, size), method=Image.Resampling.BICUBIC,
                    color=(127, 127, 127),
                )
            processed.save(prepared)
        fit_label = "居中裁方" if fit_mode == "crop" else "完整保留并补灰边"
        self.log(f"预处理：{image_path.name} {original[0]}×{original[1]} → {size}×{size}"
                 f"（{fit_label}，{time.time() - prep_started:.2f}s）")
        if fit_mode == "crop":
            self.log("注意：居中裁方会永久丢弃裁掉的边缘；完整人像请选择“完整保留”。")

        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats()
        started = time.time()

        def _infer():
            with torch.inference_mode():
                return self.model.infer(
                    self.tokenizer, prompt=prompt, image_file=str(prepared),
                    output_path=str(work), base_size=size, image_size=size,
                    crop_mode=False, eval_mode=True,
                )

        try:
            raw = _infer()
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            self._write_diag("转换失败（极速模式运行中）", exc, {
                "image": str(image_path), "size": size, "fit_mode": fit_mode, "temperature": temperature,
                "max_new_tokens": max_new_tokens, "prompt_tokens": None,
                "graph": self._graph is not None,
            })
            if self._graph is None or "out of memory" not in str(exc).lower():
                raise
            self.log("显存不足，已关闭极速模式并用原速重新转换（诊断已写入 diagnostics.log）")
            self._disable_graph()
            try:
                raw = _infer()
            except Exception:
                self._write_diag("回退原速后仍失败", sys.exc_info()[1], {
                    "image": str(image_path), "size": size,
                })
                raise
        except Exception as exc:
            self._write_diag("转换失败", exc, {
                "image": str(image_path), "size": size, "fit_mode": fit_mode, "temperature": temperature,
                "max_new_tokens": max_new_tokens, "graph": self._graph is not None,
            })
            raise
        elapsed = time.time() - started
        peak = torch.cuda.max_memory_allocated() / 2**30
        stats = getattr(self._graph, "last_stats", None) if self._graph is not None else None
        stop_reason = stats["reason"] if stats else None
        if stats:
            self.log(f"解码统计：生成 {stats['tokens']} token / 预算 {stats['budget']}，"
                     f"提示词 {stats['prompt_len']}，缓存上限 {stats['max_len']}，"
                     f"停止原因：{'模型输出结束符' if stop_reason == 'eos' else '达到长度上限'}")
        self.log(f"生成完成：{elapsed:.1f}s，峰值显存 {peak:.2f} GB，"
                 f"{'极速模式' if self._graph is not None else '原速'}")

        # 输出文件名带秒级时间戳与温度，便于同一张图反复生成不同结果
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = f"{image_path.stem}_{stamp}_t{float(temperature):.2f}"

        txt_path = out_dir / f"{base}.txt"
        txt_path.write_text(raw, encoding="utf-8")

        match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
        svg_path = None
        truncated = False
        if match is None:
            truncated = True
            svg_path = self._salvage(raw, out_dir, base, original=original, size=size)
            if svg_path:
                if stop_reason == "eos":
                    self.log(f"模型自行结束但 SVG 未闭合，已截断保存：{svg_path.name}")
                else:
                    self.log(f"达到长度上限且 SVG 未闭合，已截断保存：{svg_path.name}")
            else:
                self.log("输出里没有完整的 <svg> 标签，只保存了文本")
        else:
            svg_path = out_dir / f"{base}.svg"
            svg_text = match.group()
            if fit_mode == "pad":
                svg_text = self._restore_svg_aspect(svg_text, original, size)
                self.log(f"输出画布：已去除补边并恢复原图比例 {original[0]}×{original[1]}")
            svg_path.write_text(svg_text, encoding="utf-8")
            try:
                ElementTree.fromstring(svg_text)
            except ElementTree.ParseError as exc:
                self.log(f"SVG 校验告警：{exc}")

        return {
            "svg": svg_path, "txt": txt_path, "chars": len(raw),
            "seconds": elapsed, "vram": peak, "truncated": truncated,
            "stop_reason": stop_reason, "fit_mode": fit_mode,
        }

    @staticmethod
    def _restore_svg_aspect(svg, original, size):
        """按 ImageOps.pad 的逆变换裁掉补边，并恢复原始像素尺寸。"""
        try:
            root = ElementTree.fromstring(svg)
            values = [float(v) for v in root.attrib["viewBox"].replace(",", " ").split()]
            if len(values) != 4 or size <= 0 or min(original) <= 0:
                return svg
            vb_x, vb_y, vb_w, vb_h = values
            scale = min(size / original[0], size / original[1])
            content_w, content_h = original[0] * scale, original[1] * scale
            left, top = (size - content_w) / 2, (size - content_h) / 2
            sx, sy = vb_w / size, vb_h / size
            box = (vb_x + left * sx, vb_y + top * sy,
                   content_w * sx, content_h * sy)
            tag = re.search(r"<svg\b[^>]*>", svg, re.DOTALL)
            if tag is None:
                return svg
            root_tag = tag.group()

            def set_attr(name, value):
                nonlocal root_tag
                pattern = rf'(\s{name}=")[^"]*(")'
                if re.search(pattern, root_tag):
                    root_tag = re.sub(pattern, lambda m: m.group(1) + str(value) + m.group(2), root_tag, count=1)
                else:
                    root_tag = root_tag[:-1] + f' {name}="{value}">'

            numbers = [f"{v:.6f}".rstrip("0").rstrip(".") for v in box]
            set_attr("viewBox", " ".join(numbers))
            set_attr("width", original[0])
            set_attr("height", original[1])
            return svg[:tag.start()] + root_tag + svg[tag.end():]
        except (KeyError, ValueError, ElementTree.ParseError, ZeroDivisionError):
            return svg

    def _write_diag(self, title, exc, extra=None):
        """把异常现场完整写入 diagnostics.log，便于直接回传分析。"""
        import datetime
        import platform
        import traceback

        lines = ["=" * 78, f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {title}", "=" * 78]
        try:
            free, total = torch.cuda.mem_get_info()
            lines += [
                f"GPU：{torch.cuda.get_device_name(0)}",
                f"显存：已分配 {torch.cuda.memory_allocated() / 2**30:.2f} GB | "
                f"峰值 {torch.cuda.max_memory_allocated() / 2**30:.2f} GB | "
                f"预留 {torch.cuda.memory_reserved() / 2**30:.2f} GB | "
                f"可用 {free / 2**30:.2f} / 总计 {total / 2**30:.2f} GB",
            ]
        except Exception:
            lines.append("GPU：信息不可用")

        try:
            import psutil
            mem = psutil.virtual_memory()
            lines.append(f"内存：可用 {mem.available / 2**30:.1f} / 总计 {mem.total / 2**30:.1f} GB")
        except Exception:
            lines.append("内存：psutil 不可用")

        lines += [
            f"环境：Python {platform.python_version()} | torch {torch.__version__} | "
            f"CUDA {torch.version.cuda} | frozen={getattr(sys, 'frozen', False)}",
        ]

        if self._graph is not None:
            try:
                lines.append(f"极速模式：max_len={self._graph.max_len} | "
                             f"图已捕获={self._graph._captured} | 静态MoE={self._graph._moe_ready}")
            except Exception:
                pass
        else:
            lines.append("极速模式：未启用")

        if extra:
            lines.append("参数：" + " | ".join(f"{k}={v}" for k, v in extra.items() if v is not None))

        lines += ["-" * 78,
                  f"异常：{type(exc).__name__}: {exc}",
                  "-" * 78,
                  traceback.format_exc()]

        path = self.root / "diagnostics.log"
        try:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")
            self.log(f"诊断已写入 {path.name}")
        except Exception:
            pass
        return path

    @staticmethod
    def _salvage(raw, out_dir, stem, original=None, size=None):
        """把被长度上限截断的输出截到最后一个完整标签，补齐闭合标签。"""
        cut = raw.rfind("/>")
        if cut < 0:
            return None
        prefix = raw[: cut + 2]
        stack = []
        for m in re.finditer(r"<(/?)([A-Za-z]+)([^>]*)>", prefix):
            closing, name, rest = m.group(1), m.group(2), m.group(3)
            if closing:
                if stack and stack[-1] == name:
                    stack.pop()
            elif not rest.rstrip().endswith("/"):
                stack.append(name)
        closers = "".join(f"</{t}>" for t in reversed(stack) if t != "svg")
        fixed = prefix + closers + "\n</svg>\n"
        if original is not None and size is not None:
            fixed = SvgEngine._restore_svg_aspect(fixed, original, size)
        try:
            ElementTree.fromstring(fixed)
        except ElementTree.ParseError:
            return None
        path = out_dir / f"{stem}.partial.svg"
        path.write_text(fixed, encoding="utf-8")
        return path
