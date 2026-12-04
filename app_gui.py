"""Unlimited SVG 本地版：图形界面（双击 exe 即用）。"""

import ctypes
import io
import os
import queue
import re
import sys
import threading
import time
import traceback
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from PIL import Image, ImageOps, ImageTk

from svg_engine import SvgEngine, app_root
from ui_theme import (ACCENT_HI, ACCENT_SOFT, BASE, BORDER, DANGER, LOG_BG, SUCCESS,
                      SURFACE, TEXT, TEXT_DIM, TEXT_MUTE, WARN, apply_ttk_style,
                      font, mono)
from ui_widgets import (Card, LogoMark, NumberField, ProgressLine, RoundedButton,
                        Segmented, Slider, Stage, StatusPill, Toggle, rgb)
import fastpath  # noqa: F401  供 PyInstaller 静态分析收集

try:
    import resvg_py
except ImportError:  # 缺少渲染组件时降级为文字提示
    resvg_py = None

LOG_FILE = app_root() / "runtime.log"
SUPPORTED = ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp", "*.gif", "*.tif", "*.tiff")

THUMB = 44
PREVIEW_MAX = 1400  # 预览源图最长边：够清晰，重绘开销可忽略


def _ensure_streams():
    """窗口模式下没有控制台，stdout/stderr 统一落到日志文件。"""
    if sys.stdout is not None and sys.stderr is not None:
        return
    handle = open(LOG_FILE, "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = handle
    if sys.stderr is None:
        sys.stderr = handle


def _enable_dpi():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def _human_size(size):
    return f"{size / 1024:.1f} KB" if size < 1024 * 1024 else f"{size / 2**20:.2f} MB"


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Unlimited SVG 本地版")
        self.configure(bg=BASE)

        self.queue = queue.Queue()
        self.load_lock = threading.Lock()
        self.engine = SvgEngine(log=lambda msg: self.queue.put(("log", msg)))
        self.rows = {}
        self.thumbs = {}
        self.counter = 0
        self.busy = False
        self.out_dir = app_root() / "out"

        apply_ttk_style(self, rowheight=THUMB + 8)
        self._build_ui()
        self._fit_window()
        self._set_icon()
        self.after(80, self._drain)
        self.after(150, self._load_model_async)

    def _fit_window(self):
        """固定窗口尺寸（Tk 逻辑像素，实际显示会按系统缩放放大）。"""
        width = min(980, int((self.winfo_screenwidth() - 40) / 1.5))
        height = min(860, int((self.winfo_screenheight() - 80) / 1.5))
        x = max((self.winfo_screenwidth() - int(width * 1.5)) // 2, 0)
        y = max((self.winfo_screenheight() - int(height * 1.5)) // 3, 0)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.minsize(width, height)

    def _set_icon(self):
        base = Path(getattr(sys, "_MEIPASS", app_root()))
        icon = base / "assets" / "app.ico"
        if icon.is_file():
            try:
                self.iconbitmap(str(icon))
            except Exception:
                pass

    # ---------- 界面 ----------
    def _build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        self._build_header()
        self.progress = ProgressLine(self)
        self.progress.grid(row=1, column=0, sticky="ew")

        body = tk.Frame(self, bg=BASE)
        body.grid(row=2, column=0, sticky="nsew", padx=24, pady=(14, 20))
        body.columnconfigure(0, weight=0, minsize=480)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = tk.Frame(body, bg=BASE)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)

        right = tk.Frame(body, bg=BASE)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)

        self._build_files_card(left)
        self._build_params_card(left)
        self._build_preview_card(right)
        self._build_log_card(right)

    def _build_header(self):
        header = tk.Frame(self, bg=BASE)
        header.grid(row=0, column=0, sticky="ew", padx=24, pady=(18, 12))
        header.columnconfigure(1, weight=1)

        LogoMark(header, 42).grid(row=0, column=0, rowspan=2, sticky="w", padx=(0, 14))
        tk.Label(header, text="Unlimited SVG", bg=BASE, fg=TEXT,
                 font=font(19, "bold")).grid(row=0, column=1, sticky="w")
        tk.Label(header, text="把图片重绘成可编辑的矢量图 · 本地离线运行",
                 bg=BASE, fg=TEXT_MUTE, font=font(9)).grid(
            row=1, column=1, sticky="w", pady=(3, 0))
        self.status_pill = StatusPill(header, text="启动中…", tone="busy")
        self.status_pill.grid(row=0, column=2, rowspan=2, sticky="e")

    def _build_files_card(self, parent):
        card = Card(parent, "待转换图片", hint="单击预览 · 双击打开 SVG")
        card.grid(row=0, column=0, sticky="nsew")
        self.count_label = tk.Label(card.header, text="", bg=SURFACE, fg=TEXT_MUTE,
                                    font=font(9))
        self.count_label.pack(side="right")

        buttons = tk.Frame(card.body, bg=SURFACE)
        buttons.pack(fill="x", pady=(0, 10))
        for index, (text, command) in enumerate((
            ("添加图片", self._add_files),
            ("移除选中", self._remove_selected),
            ("清空列表", self._clear_rows),
        )):
            buttons.columnconfigure(index, weight=1)
            RoundedButton(buttons, text, command=command).grid(
                row=0, column=index, sticky="ew", padx=(0 if index == 0 else 8, 0))

        wrap = tk.Frame(card.body, bg=SURFACE)
        wrap.pack(fill="both", expand=True)
        wrap.columnconfigure(0, weight=1)
        wrap.rowconfigure(0, weight=1)

        columns = ("name", "size", "weight", "status")
        self.tree = ttk.Treeview(wrap, columns=columns, show="tree headings",
                                 selectmode="extended", height=4)
        self.tree.heading("#0", text="预览")
        self.tree.heading("name", text="文件")
        self.tree.heading("size", text="尺寸")
        self.tree.heading("weight", text="大小")
        self.tree.heading("status", text="状态")
        self.tree.column("#0", width=THUMB + 18, minwidth=THUMB + 18, stretch=False,
                         anchor="center")
        self.tree.column("name", width=130, minwidth=90, anchor="w")
        self.tree.column("size", width=96, minwidth=96, anchor="center", stretch=False)
        self.tree.column("weight", width=64, minwidth=64, anchor="e", stretch=False)
        self.tree.column("status", width=92, minwidth=92, anchor="center", stretch=False)
        scroll = ttk.Scrollbar(wrap, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        for tag, color in (("wait", TEXT_DIM), ("run", ACCENT_HI), ("ok", SUCCESS),
                           ("warn", WARN), ("fail", DANGER)):
            self.tree.tag_configure(tag, foreground=color)
        self.tree.bind("<Double-1>", self._open_row_svg)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        self.empty_state = tk.Frame(wrap, bg=SURFACE)
        tk.Label(self.empty_state, text="还没有图片", bg=SURFACE, fg=TEXT_DIM,
                 font=font(11, "bold")).pack()
        tk.Label(self.empty_state, text="点击上方「添加图片」导入 PNG / JPG / WebP",
                 bg=SURFACE, fg=TEXT_MUTE, font=font(9)).pack(pady=(6, 0))
        self._refresh_list_state()

    def _build_params_card(self, parent):
        card = Card(parent, "转换参数")
        card.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        form = card.body
        form.columnconfigure(0, minsize=62)
        form.columnconfigure(1, weight=1)

        def label(row, text):
            tk.Label(form, text=text, bg=SURFACE, fg=TEXT_DIM, font=font(9)).grid(
                row=row, column=0, sticky="w", pady=(0, 8))

        label(0, "采样温度")
        self.temp_var = tk.DoubleVar(value=0.0)
        self.temp_slider = Slider(form, self.temp_var, 0.0, 1.0,
                                  command=self._on_temp_slide)
        self.temp_slider.grid(row=0, column=1, sticky="ew", padx=(8, 8), pady=(0, 8))
        self.temp_field = NumberField(form, width=6, decimals=2)
        self.temp_field.grid(row=0, column=2, sticky="e", pady=(0, 8))
        self.temp_field.set("0.00")
        self.temp_field.entry.bind("<Return>", self._apply_temp_entry)
        self.temp_field.entry.bind("<FocusOut>", self._apply_temp_entry)
        self.temp_field.entry.bind("<Up>", lambda _event: self._nudge_temp(0.01))
        self.temp_field.entry.bind("<Down>", lambda _event: self._nudge_temp(-0.01))

        label(1, "处理尺寸")
        self.size_var = tk.StringVar(value="2048（细节优先）")
        Segmented(form, [("2048 细节优先", "2048（细节优先）"),
                         ("1024 省显存", "1024（省显存）")],
                  self.size_var).grid(row=1, column=1, columnspan=2, sticky="ew",
                                      padx=(8, 0), pady=(0, 8))

        label(2, "最大长度")
        self.tokens_var = tk.IntVar(value=30000)
        NumberField(form, width=8, textvariable=self.tokens_var, step=1000,
                    minimum=500, maximum=31200, decimals=0, fallback=30000).grid(
            row=2, column=1, sticky="w", padx=(8, 8), pady=(0, 8))
        tk.Label(form, text="token", bg=SURFACE, fg=TEXT_MUTE, font=font(9)).grid(
            row=2, column=2, sticky="w", pady=(0, 8))

        label(3, "画面适配")
        self.fit_var = tk.StringVar(value="完整保留（补灰边）")
        Segmented(form, [("完整保留", "完整保留（补灰边）"),
                         ("居中裁方", "居中裁方（会裁掉边缘）")],
                  self.fit_var).grid(row=3, column=1, columnspan=2, sticky="ew",
                                     padx=(8, 0), pady=(0, 10))

        self.graph_var = tk.BooleanVar(value=True)
        fast = tk.Frame(form, bg=SURFACE)
        fast.grid(row=4, column=0, columnspan=3, sticky="w", pady=(0, 12))
        Toggle(fast, self.graph_var).pack(side="left")
        tk.Label(fast, text="极速模式", bg=SURFACE, fg=TEXT,
                 font=font(10, "bold")).pack(side="left", padx=(10, 6))
        tk.Label(fast, text="CUDA Graph 加速 · 实测约 2.5–5 倍", bg=SURFACE,
                 fg=TEXT_MUTE, font=font(9)).pack(side="left")

        actions = tk.Frame(form, bg=SURFACE)
        actions.grid(row=5, column=0, columnspan=3, sticky="ew")
        actions.columnconfigure(0, weight=3)
        actions.columnconfigure(1, weight=2)
        self.start_btn = RoundedButton(actions, "开始转换", command=self._start,
                                       variant="primary", height=38)
        self.start_btn.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        RoundedButton(actions, "打开输出目录", command=self._open_out,
                      height=38).grid(row=0, column=1, sticky="ew")

    def _build_preview_card(self, parent):
        card = Card(parent, "预览")
        card.grid(row=0, column=0, sticky="nsew")
        body = card.body
        body.columnconfigure(0, weight=1)
        body.rowconfigure(1, weight=1)
        body.rowconfigure(3, weight=1)

        self.image_info, self.image_stage = self._preview_block(
            body, 0, "原始图片", "选中左侧图片后显示")
        self.svg_info, self.svg_stage = self._preview_block(
            body, 2, "SVG 结果", "转换完成后显示", checker=True, last=True)

    def _preview_block(self, body, row, title, placeholder, checker=False, last=False):
        """标题 + 指标一行、舞台一行；指标单独一行，长文本也不会压到标题。"""
        head = tk.Frame(body, bg=SURFACE)
        head.grid(row=row, column=0, sticky="ew")
        tk.Label(head, text=title, bg=SURFACE, fg=TEXT,
                 font=font(10, "bold")).pack(anchor="w")
        info = tk.Label(head, text="—", bg=SURFACE, fg=TEXT_MUTE, font=font(9))
        info.pack(anchor="w", pady=(2, 0))
        stage = Stage(body, placeholder, checker=checker)
        stage.grid(row=row + 1, column=0, sticky="nsew", pady=(8, 0 if last else 16))
        return info, stage

    def _build_log_card(self, parent):
        card = Card(parent, "运行日志", padding=14)
        card.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        tk.Label(card.header, text=LOG_FILE.name, bg=SURFACE, fg=TEXT_MUTE,
                 font=mono(8)).pack(side="right")
        wrap = tk.Frame(card.body, bg=SURFACE)
        wrap.pack(fill="both", expand=True)
        self.log_text = tk.Text(wrap, height=7, relief="flat", bd=0, bg=LOG_BG,
                                fg=TEXT_DIM, insertbackground=TEXT, font=mono(9),
                                wrap="word", state="disabled", padx=12, pady=10,
                                highlightthickness=1, highlightbackground=BORDER,
                                selectbackground=ACCENT_SOFT, selectforeground=TEXT)
        scroll = ttk.Scrollbar(wrap, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        for tag, color in (("time", TEXT_MUTE), ("ok", SUCCESS),
                           ("warn", WARN), ("error", DANGER)):
            self.log_text.tag_configure(tag, foreground=color)

    # ---------- 温度输入 ----------
    def _set_temp_text(self, text):
        self.temp_field.set(text)

    def _on_temp_slide(self, value):
        self._set_temp_text(f"{float(value):.2f}")

    def _apply_temp_entry(self, _event=None):
        try:
            value = float(self.temp_field.get().strip())
        except ValueError:
            self._set_temp_text(f"{self.temp_var.get():.2f}")
            return
        value = min(max(value, 0.0), 1.0)
        self.temp_var.set(value)
        self._set_temp_text(f"{value:.2f}")

    def _nudge_temp(self, delta):
        try:
            value = float(self.temp_field.get().strip()) + delta
        except ValueError:
            value = self.temp_var.get() + delta
        value = min(max(value, 0.0), 1.0)
        self.temp_var.set(value)
        self._set_temp_text(f"{value:.2f}")
        return "break"

    # ---------- 预览 ----------
    def _make_thumb(self, path):
        try:
            with Image.open(path) as image:
                image.draft("RGB", (THUMB * 4, THUMB * 4))
                thumb = ImageOps.exif_transpose(image).convert("RGB")
                thumb.thumbnail((THUMB, THUMB), Image.LANCZOS)
                canvas = Image.new("RGB", (THUMB, THUMB), rgb(SURFACE))
                canvas.paste(thumb, ((THUMB - thumb.width) // 2,
                                     (THUMB - thumb.height) // 2))
                return ImageTk.PhotoImage(canvas)
        except Exception:
            return None

    def _show_image_preview(self, record):
        path = record["path"]
        try:
            with Image.open(path) as image:
                image.draft("RGB", (PREVIEW_MAX, PREVIEW_MAX))
                picture = ImageOps.exif_transpose(image).convert("RGB")
                width, height = picture.size
                fmt = image.format or path.suffix.lstrip(".").upper()
                picture.thumbnail((PREVIEW_MAX, PREVIEW_MAX), Image.LANCZOS)
            size = path.stat().st_size
        except Exception as exc:
            self.image_stage.show_text(f"无法读取：{exc}")
            self.image_info.configure(text="—")
            return
        self.image_stage.show(picture)
        self.image_info.configure(
            text=f"{width} × {height} · {fmt} · {_human_size(size)}")

    def _show_svg_preview(self, svg_path, result=None):
        if resvg_py is None:
            self.svg_stage.show_text("缺少 resvg 渲染组件，无法预览")
            self.svg_info.configure(text="—")
            return
        try:
            data = resvg_py.svg_to_bytes(svg_path=str(svg_path), width=PREVIEW_MAX)
            picture = Image.open(io.BytesIO(bytes(data))).convert("RGBA")
            picture.thumbnail((PREVIEW_MAX, PREVIEW_MAX), Image.LANCZOS)
        except Exception as exc:
            self.svg_stage.show_text(f"预览失败：{exc}")
            self.svg_info.configure(text="—")
            return

        self.svg_stage.show(picture)
        svg_size = "—"
        try:
            head = Path(svg_path).read_text(encoding="utf-8", errors="ignore")[:400]
            found = re.search(r'width="([\d.]+)"\s+height="([\d.]+)"', head)
            if found:
                svg_size = f"{float(found.group(1)):.0f} × {float(found.group(2)):.0f}"
        except OSError:
            pass
        parts = [svg_size, _human_size(Path(svg_path).stat().st_size)]
        if result:
            parts.append(f"{result['chars']} 字符")
            parts.append(f"{result['seconds']:.1f}s")
            parts.append("已截断" if result.get("truncated") else "完整")
        self.svg_info.configure(text=" · ".join(parts))

    def _clear_svg_preview(self):
        self.svg_stage.show_text("转换完成后显示")
        self.svg_info.configure(text="—")

    def _clear_image_preview(self):
        self.image_stage.show_text("选中左侧图片后显示")
        self.image_info.configure(text="—")

    def _on_select(self, _event=None):
        iid = self.tree.focus()
        record = self.rows.get(iid)
        if not record:
            return
        self._show_image_preview(record)
        if record.get("svg"):
            self._show_svg_preview(Path(record["svg"]), record.get("result"))
        else:
            self._clear_svg_preview()

    # ---------- 日志与队列 ----------
    def _log_tag(self, message):
        """按内容给日志行着色。关键词要够具体，避免“注意力”这类误判。"""
        text = message.strip()
        if any(key in text for key in ("失败", "错误", "Traceback", "Error")):
            return "error"
        if text.startswith("注意") or any(key in text for key in (
                "告警", "截断", "未闭合", "没有完整", "不完整", "显存不足")):
            return "warn"
        if text.startswith("已生成") or text.startswith("生成完成"):
            return "ok"
        return "info"

    def _log(self, message):
        stamp = time.strftime("%H:%M:%S")
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"[{stamp}] ", "time")
        self.log_text.insert("end", f"{message}\n", self._log_tag(message))
        self.log_text.see("end")
        self.log_text.configure(state="disabled")
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as handle:
                handle.write(f"[{stamp}] {message}\n")
        except OSError:
            pass

    def _set_status(self, text, tone=None):
        if tone is None:
            if "失败" in text:
                tone = "error"
            elif "加载" in text or "生成中" in text:
                tone = "busy"
            else:
                tone = "ok"
        self.status_pill.set(text, tone)

    def _drain(self):
        while True:
            try:
                kind, *payload = self.queue.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self._log(payload[0])
            elif kind == "status":
                self._set_status(payload[0])
            elif kind == "busy":
                self.progress.start()
                self.start_btn.set_text("转换中…")
                self._set_status(f"正在转换 {payload[0]} 张", "busy")
            elif kind == "progress":
                count, speed = payload
                self._set_status(f"生成中 {count} tokens · {speed:.1f} tok/s", "busy")
            elif kind == "row":
                iid, status = payload
                self._set_row_status(iid, status)
            elif kind == "ok":
                iid, result = payload
                record = self.rows.get(iid)
                if record:
                    record["svg"] = result["svg"]
                    record["result"] = result
                    record["done"] = bool(result["svg"] and not result.get("truncated"))
                if result.get("truncated"):
                    text = f"不完整 {result['seconds']:.0f}s"
                elif result["svg"]:
                    text = f"完成 {result['seconds']:.0f}s"
                else:
                    text = "仅文本"
                self._set_row_status(iid, text)
                if result["svg"]:
                    self._log(f"已生成 {result['svg']}")
                self._log(f"耗时 {result['seconds']:.1f}s，{result['chars']} 字符，峰值显存 {result['vram']:.2f} GB")
                if result.get("truncated"):
                    if result.get("stop_reason") == "eos":
                        self._log("注意：模型自行结束输出，但 SVG 没有闭合，已截断保存。"
                                  "可换一张更简单的图，或把处理尺寸改 1024。")
                    else:
                        self._log("注意：结果撞到最大长度上限被截断，SVG 只包含已生成的部分。"
                                  "请把最大长度调大；显存不足时可改处理尺寸 1024 或分块转换。")
                if result["svg"] and self.tree.focus() == iid:
                    self._show_svg_preview(Path(result["svg"]), result)
                self._refresh_list_state()
            elif kind == "fail":
                iid, detail = payload
                self._set_row_status(iid, "失败")
                self._log("转换失败：")
                for line in detail.strip().splitlines():
                    self._log(line)
            elif kind == "idle":
                self.busy = False
                self.progress.stop()
                self.start_btn.state(["!disabled"])
                self.start_btn.set_text("开始转换")
                self._set_status("就绪", "ok")
        self.after(80, self._drain)

    @staticmethod
    def _status_tag(status):
        if status.startswith("转换中"):
            return "run"
        if status.startswith("完成"):
            return "ok"
        if status.startswith("不完整") or status == "仅文本":
            return "warn"
        if status == "失败":
            return "fail"
        return "wait"

    def _set_row_status(self, iid, status):
        record = self.rows.get(iid)
        if record:
            record["status"] = status
            self.tree.item(iid, values=(record["path"].name, record["dimension"],
                                        record["weight"], status),
                           tags=(self._status_tag(status),))

    def _refresh_list_state(self):
        total = len(self.rows)
        done = sum(1 for record in self.rows.values() if record.get("done"))
        self.count_label.configure(
            text=f"{total} 张" + (f" · {done} 完成" if done else ""))
        if total:
            self.empty_state.place_forget()
        else:
            self.empty_state.place(relx=0.5, rely=0.5, anchor="center")

    # ---------- 操作 ----------
    def _add_files(self):
        paths = filedialog.askopenfilenames(title="选择图片", filetypes=[("图片", " ".join(SUPPORTED)), ("所有文件", "*.*")])
        existing = {str(r["path"]) for r in self.rows.values()}
        for path in paths:
            if path not in existing:
                self._append_row(path)

    def _append_row(self, path):
        path = Path(path)
        self.counter += 1
        iid = f"r{self.counter}"
        try:
            with Image.open(path) as image:
                dimension = f"{image.size[0]}×{image.size[1]}"
        except Exception:
            dimension = "无效图片"
        try:
            weight = _human_size(path.stat().st_size)
        except OSError:
            weight = "—"
        thumb = self._make_thumb(path)
        if thumb is not None:
            self.thumbs[iid] = thumb
        self.tree.insert("", "end", iid=iid, image=thumb,
                         values=(path.name, dimension, weight, "等待"), tags=("wait",))
        self.rows[iid] = {
            "path": path, "status": "等待", "svg": None, "done": False,
            "dimension": dimension, "weight": weight, "result": None,
        }
        self.tree.selection_set(iid)
        self.tree.focus(iid)
        self._refresh_list_state()

    def _remove_selected(self):
        for iid in self.tree.selection():
            self.rows.pop(iid, None)
            self.thumbs.pop(iid, None)
            self.tree.delete(iid)
        self._refresh_list_state()

    def _clear_rows(self):
        for iid in list(self.rows):
            self.tree.delete(iid)
        self.rows.clear()
        self.thumbs.clear()
        self._clear_svg_preview()
        self._clear_image_preview()
        self._refresh_list_state()

    def _open_row_svg(self, event):
        iid = self.tree.focus()
        record = self.rows.get(iid)
        if record and record["svg"] and Path(record["svg"]).is_file():
            os.startfile(record["svg"])
        else:
            messagebox.showinfo("提示", "这一项还没有生成 SVG")

    def _open_out(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        os.startfile(self.out_dir)

    # ---------- 后台任务 ----------
    def _ensure_loaded(self):
        with self.load_lock:
            if self.engine.loaded:
                return
            self.queue.put(("status", "模型加载中…"))
            self.engine.load()

    def _load_model_async(self):
        threading.Thread(target=self._guarded_load, daemon=True).start()

    def _guarded_load(self):
        try:
            self._ensure_loaded()
            self.queue.put(("status", "就绪"))
        except Exception:
            self.queue.put(("status", "模型加载失败"))
            self.queue.put(("log", traceback.format_exc(limit=4)))

    def _read_tokens(self):
        try:
            value = int(self.tokens_var.get())
        except (ValueError, tk.TclError):
            value = 30000
        clamped = min(max(value, 500), 31200)
        if clamped != value:
            self._log(f"最大长度 {value} 超出范围，已按 {clamped} 处理")
            self.tokens_var.set(clamped)
        return clamped

    def _start(self):
        if self.busy:
            return
        pending = [(iid, r["path"]) for iid, r in self.rows.items() if not r.get("done")]
        if not pending:
            selected = [iid for iid in self.tree.selection() if iid in self.rows]
            targets = selected or list(self.rows)
            pending = [(iid, self.rows[iid]["path"]) for iid in targets]
            if not pending:
                messagebox.showinfo("提示", "列表是空的，先添加图片。")
                return
            self._log(f"全部已完成，按当前参数重新生成 {len(pending)} 张（可改温度后再次点击）")
        self.busy = True
        self.start_btn.state(["disabled"])
        params = {
            "temperature": float(self.temp_var.get()),
            "max_new_tokens": self._read_tokens(),
            "size": 2048 if self.size_var.get().startswith("2048") else 1024,
            "fit_mode": "crop" if self.fit_var.get().startswith("居中") else "pad",
            "use_graph": bool(self.graph_var.get()),
        }
        threading.Thread(target=self._work, args=(pending, params), daemon=True).start()

    def _work(self, pending, params):
        try:
            self.queue.put(("busy", len(pending)))
            self._ensure_loaded()
            for iid, path in pending:
                self.queue.put(("row", iid, "转换中…"))
                try:
                    result = self.engine.convert(
                        path, self.out_dir,
                        temperature=params["temperature"],
                        max_new_tokens=params["max_new_tokens"],
                        size=params["size"],
                        fit_mode=params["fit_mode"],
                        use_graph=params.get("use_graph"),
                        on_progress=lambda n, s: self.queue.put(("progress", n, s)),
                    )
                    self.queue.put(("ok", iid, result))
                except Exception:
                    self.queue.put(("fail", iid, traceback.format_exc(limit=3)))
        finally:
            self.queue.put(("idle",))


def _selftest():
    """打包后无人值守自检：写 selftest.log，返回 0 表示通过。"""
    report = app_root() / "selftest.log"
    with open(report, "w", encoding="utf-8") as handle:
        def log(message):
            handle.write(f"{message}\n")
            handle.flush()

        try:
            log("selftest start")
            root = tk.Tk()
            root.withdraw()
            root.update()
            root.destroy()
            log("tkinter ok")
            engine = SvgEngine(log=log)
            engine.load()
            base = Path(getattr(sys, "_MEIPASS", app_root()))
            image = base / "images" / "test_chart.png"
            result = engine.convert(image, app_root() / "out" / "_selftest", max_new_tokens=600)
            log(f"svg={result['svg']}")
            log(f"chars={result['chars']} seconds={result['seconds']:.1f}")
            log("selftest OK")
            return 0
        except Exception:
            log(traceback.format_exc())
            return 1


def main():
    _ensure_streams()
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    _enable_dpi()
    App().mainloop()


if __name__ == "__main__":
    main()
