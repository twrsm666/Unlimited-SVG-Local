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
import fastpath  # noqa: F401  供 PyInstaller 静态分析收集

try:
    import resvg_py
except ImportError:  # 缺少渲染组件时降级为文字提示
    resvg_py = None

LOG_FILE = app_root() / "runtime.log"
SUPPORTED = ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp", "*.gif", "*.tif", "*.tiff")

THUMB = 44
PREVIEW_W = 360
PREVIEW_H = 164
SVG_H = 178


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
    BG = "#f4f6fb"
    CARD = "#ffffff"
    ACCENT = "#1f6feb"
    TEXT = "#1b2333"
    MUTED = "#6b7688"
    STAGE = "#eef2f9"

    def __init__(self):
        super().__init__()
        self.title("Unlimited SVG 本地版")
        self.configure(bg=self.BG)

        self.queue = queue.Queue()
        self.load_lock = threading.Lock()
        self.engine = SvgEngine(log=lambda msg: self.queue.put(("log", msg)))
        self.rows = {}
        self.thumbs = {}
        self.counter = 0
        self.busy = False
        self.out_dir = app_root() / "out"

        self._build_style()
        self._build_ui()
        self._fit_window()
        self._set_icon()
        self.after(80, self._drain)
        self.after(150, self._load_model_async)

    def _fit_window(self):
        """固定窗口尺寸（Tk 逻辑像素，实际显示会按系统缩放放大）。"""
        width = min(910, int((self.winfo_screenwidth() - 40) / 1.5))
        height = min(815, int((self.winfo_screenheight() - 80) / 1.5))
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
    def _build_style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", background=self.BG, foreground=self.TEXT,
                        font=("Microsoft YaHei UI", 10))
        style.configure("Card.TFrame", background=self.CARD)
        style.configure("Card.TLabel", background=self.CARD, foreground=self.TEXT)
        style.configure("Muted.TLabel", background=self.CARD, foreground=self.MUTED,
                        font=("Microsoft YaHei UI", 9))
        style.configure("Title.TLabel", background=self.BG, foreground=self.TEXT,
                        font=("Microsoft YaHei UI", 18, "bold"))
        style.configure("Accent.TButton", background=self.ACCENT, foreground="#ffffff",
                        borderwidth=0, padding=(16, 9), font=("Microsoft YaHei UI", 10, "bold"))
        style.map("Accent.TButton",
                  background=[("active", "#1558b0"), ("disabled", "#a9c2ea")])
        style.configure("TButton", padding=(11, 6))
        style.configure("Treeview", rowheight=THUMB + 8, background=self.CARD,
                        fieldbackground=self.CARD, borderwidth=0, font=("Microsoft YaHei UI", 9))
        style.configure("Treeview.Heading", font=("Microsoft YaHei UI", 9, "bold"),
                        background="#e9eefa", foreground=self.MUTED)
        style.configure("TCombobox", padding=4)
        style.configure("TSpinbox", padding=4)

    def _build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        header = ttk.Frame(self)
        header.grid(row=0, column=0, sticky="ew", padx=22, pady=(16, 10))
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="Unlimited SVG", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(header, text="把图片重绘成可编辑的矢量图（本地离线运行）",
                  background=self.BG, foreground=self.MUTED).grid(row=1, column=0, sticky="w", pady=(2, 0))
        self.status = ttk.Label(header, text="启动中…", background=self.BG,
                                foreground=self.ACCENT, font=("Microsoft YaHei UI", 10, "bold"))
        self.status.grid(row=0, column=1, rowspan=2, sticky="e")

        body = ttk.Frame(self)
        body.grid(row=1, column=0, sticky="nsew", padx=22, pady=0)
        body.columnconfigure(0, weight=0, minsize=440)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = ttk.Frame(body, width=452)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left.grid_propagate(False)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)

        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)

        self._build_files_card(left)
        self._build_params_card(left)
        self._build_preview_card(right)
        self._build_log_card(right)

    def _card(self, parent, title):
        frame = ttk.Frame(parent, style="Card.TFrame", padding=14)
        ttk.Label(frame, text=title, style="Card.TLabel",
                  font=("Microsoft YaHei UI", 11, "bold")).pack(anchor="w", pady=(0, 10))
        body = ttk.Frame(frame, style="Card.TFrame")
        body.pack(fill="both", expand=True)
        return frame, body

    def _build_files_card(self, parent):
        card, inner = self._card(parent, "待转换图片")
        card.grid(row=0, column=0, sticky="nsew")

        columns = ("name", "size", "weight", "status")
        self.tree = ttk.Treeview(inner, columns=columns, show="tree headings",
                                 selectmode="extended", height=5)
        self.tree.heading("#0", text="预览")
        self.tree.heading("name", text="文件")
        self.tree.heading("size", text="尺寸")
        self.tree.heading("weight", text="大小")
        self.tree.heading("status", text="状态")
        self.tree.column("#0", width=THUMB + 8, minwidth=THUMB + 8, stretch=False, anchor="center")
        self.tree.column("name", width=110, anchor="w")
        self.tree.column("size", width=70, anchor="center", stretch=False)
        self.tree.column("weight", width=54, anchor="e", stretch=False)
        self.tree.column("status", width=70, anchor="center")
        scroll = ttk.Scrollbar(inner, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        inner.rowconfigure(0, weight=1)
        inner.columnconfigure(0, weight=1)
        self.tree.bind("<Double-1>", self._open_row_svg)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        buttons = ttk.Frame(card, style="Card.TFrame")
        buttons.pack(fill="x", pady=(12, 0))
        for index, (text, command) in enumerate((
            ("添加图片", self._add_files),
            ("移除选中", self._remove_selected),
            ("清空列表", self._clear_rows),
        )):
            buttons.columnconfigure(index, weight=1)
            ttk.Button(buttons, text=text, command=command).grid(
                row=0, column=index, sticky="ew", padx=(0 if index == 0 else 6, 0))
        ttk.Label(card, text="单击查看预览，双击打开生成的 SVG",
                  style="Muted.TLabel").pack(anchor="w", pady=(10, 0))

    def _build_preview_card(self, parent):
        card, body = self._card(parent, "预览")
        card.grid(row=0, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)

        ttk.Label(body, text="原始图片", style="Card.TLabel",
                  font=("Microsoft YaHei UI", 10, "bold")).grid(row=0, column=0, sticky="w")
        self.image_canvas = tk.Canvas(body, width=PREVIEW_W, height=PREVIEW_H,
                                      bg=self.STAGE, highlightthickness=0)
        self.image_canvas.grid(row=1, column=0, pady=(4, 2))
        self.image_info = ttk.Label(body, text="选中左侧图片后显示", style="Muted.TLabel")
        self.image_info.grid(row=2, column=0, sticky="w", pady=(0, 8))

        ttk.Label(body, text="SVG 结果", style="Card.TLabel",
                  font=("Microsoft YaHei UI", 10, "bold")).grid(row=3, column=0, sticky="w")
        self.svg_canvas = tk.Canvas(body, width=PREVIEW_W, height=SVG_H,
                                    bg=self.STAGE, highlightthickness=0)
        self.svg_canvas.grid(row=4, column=0, pady=(4, 2))
        self.svg_info = ttk.Label(body, text="转换完成后显示", style="Muted.TLabel")
        self.svg_info.grid(row=5, column=0, sticky="w")

    def _build_params_card(self, parent):
        card, form = self._card(parent, "转换参数")
        card.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        form.columnconfigure(1, weight=1)
        form.columnconfigure(3, weight=1)

        ttk.Label(form, text="采样温度", style="Card.TLabel").grid(row=0, column=0, sticky="w")
        self.temp_var = tk.DoubleVar(value=0.0)
        slider = ttk.Frame(form, style="Card.TFrame")
        slider.grid(row=0, column=1, sticky="ew", padx=(6, 4))
        slider.columnconfigure(0, weight=1)
        self.temp_scale = ttk.Scale(slider, from_=0.0, to=1.0, variable=self.temp_var,
                                    command=self._on_temp_slide)
        self.temp_scale.grid(row=0, column=0, sticky="ew")
        self.temp_entry = ttk.Entry(slider, width=6, justify="center")
        self.temp_entry.insert(0, "0.00")
        self.temp_entry.grid(row=0, column=1, sticky="e", padx=(6, 0))
        self.temp_entry.bind("<Return>", self._apply_temp_entry)
        self.temp_entry.bind("<FocusOut>", self._apply_temp_entry)
        self.temp_entry.bind("<Up>", lambda e: self._nudge_temp(0.01))
        self.temp_entry.bind("<Down>", lambda e: self._nudge_temp(-0.01))

        ttk.Label(form, text="处理尺寸", style="Card.TLabel").grid(row=0, column=2, sticky="w", padx=(12, 0))
        self.size_var = tk.StringVar(value="2048（细节优先）")
        ttk.Combobox(form, textvariable=self.size_var, state="readonly", width=17,
                     values=["2048（细节优先）", "1024（省显存）"]).grid(row=0, column=3, sticky="ew", padx=(6, 0))

        ttk.Label(form, text="最大长度", style="Card.TLabel").grid(row=1, column=0, sticky="w", pady=(10, 0))
        self.tokens_var = tk.IntVar(value=30000)
        ttk.Spinbox(form, from_=500, to=30000, increment=1000, textvariable=self.tokens_var,
                    width=9).grid(row=1, column=1, sticky="ew", padx=(6, 4), pady=(10, 0))

        ttk.Label(form, text="画面适配", style="Card.TLabel").grid(row=1, column=2, sticky="w", padx=(12, 0), pady=(10, 0))
        self.fit_var = tk.StringVar(value="完整保留（补灰边）")
        ttk.Combobox(form, textvariable=self.fit_var, state="readonly", width=17,
                     values=["完整保留（补灰边）", "居中裁方（会裁掉边缘）"]).grid(
            row=1, column=3, sticky="ew", padx=(6, 0), pady=(10, 0))

        self.graph_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(form, text="极速模式（CUDA Graph，实测约 2.5–5 倍）", variable=self.graph_var).grid(
            row=2, column=0, columnspan=4, sticky="w", pady=(10, 0))

        self.start_btn = ttk.Button(form, text="开始转换", style="Accent.TButton", command=self._start)
        self.start_btn.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(12, 0), padx=(0, 6))
        ttk.Button(form, text="打开输出目录", command=self._open_out).grid(
            row=3, column=2, columnspan=2, sticky="ew", pady=(12, 0), padx=(6, 0))

    # ---------- 温度输入 ----------
    def _set_temp_text(self, text):
        self.temp_entry.delete(0, "end")
        self.temp_entry.insert(0, text)

    def _on_temp_slide(self, value):
        self._set_temp_text(f"{float(value):.2f}")

    def _apply_temp_entry(self, _event=None):
        try:
            value = float(self.temp_entry.get().strip())
        except ValueError:
            self._set_temp_text(f"{self.temp_var.get():.2f}")
            return
        value = min(max(value, 0.0), 1.0)
        self.temp_var.set(value)
        self._set_temp_text(f"{value:.2f}")

    def _nudge_temp(self, delta):
        try:
            value = float(self.temp_entry.get().strip()) + delta
        except ValueError:
            value = self.temp_var.get() + delta
        value = min(max(value, 0.0), 1.0)
        self.temp_var.set(value)
        self._set_temp_text(f"{value:.2f}")
        return "break"

    def _build_log_card(self, parent):
        card = ttk.Frame(parent, style="Card.TFrame", padding=(14, 10))
        card.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        ttk.Label(card, text="运行日志", style="Card.TLabel",
                  font=("Microsoft YaHei UI", 9, "bold")).pack(anchor="w")
        wrap = ttk.Frame(card, style="Card.TFrame")
        wrap.pack(fill="both", expand=True, pady=(6, 0))
        self.log_text = tk.Text(wrap, height=3, relief="flat", bg="#0f1626", fg="#cfe1ff",
                                insertbackground="#cfe1ff", font=("Consolas", 9),
                                wrap="word", state="disabled", padx=10, pady=8)
        scroll = ttk.Scrollbar(wrap, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

    # ---------- 预览 ----------
    def _make_thumb(self, path):
        try:
            with Image.open(path) as image:
                image.draft("RGB", (THUMB * 4, THUMB * 4))
                thumb = ImageOps.exif_transpose(image).convert("RGB")
                thumb.thumbnail((THUMB, THUMB), Image.LANCZOS)
                canvas = Image.new("RGB", (THUMB, THUMB), (238, 242, 249))
                canvas.paste(thumb, ((THUMB - thumb.width) // 2, (THUMB - thumb.height) // 2))
                return ImageTk.PhotoImage(canvas)
        except Exception:
            return None

    def _show_image_preview(self, record):
        path = record["path"]
        try:
            with Image.open(path) as image:
                image.draft("RGB", (PREVIEW_W * 3, PREVIEW_H * 3))
                picture = ImageOps.exif_transpose(image).convert("RGB")
                width, height = picture.size
                ratio = min(PREVIEW_W / width, PREVIEW_H / height)
                show_w = max(int(width * ratio), 1)
                show_h = max(int(height * ratio), 1)
                picture = picture.resize((show_w, show_h), Image.LANCZOS)
                photo = ImageTk.PhotoImage(picture)
        except Exception as exc:
            self.image_canvas.configure(width=PREVIEW_W, height=PREVIEW_H)
            self.image_canvas.delete("all")
            self.image_canvas.create_text(PREVIEW_W // 2, PREVIEW_H // 2,
                                          text=f"无法读取：{exc}", fill=self.MUTED)
            self.image_info.configure(text="—")
            return

        self.image_canvas.configure(width=show_w, height=show_h)
        self.image_canvas.delete("all")
        self.image_canvas.create_image(show_w // 2, show_h // 2, image=photo)
        self.image_canvas.image = photo
        size = path.stat().st_size
        self.image_info.configure(
            text=f"{width} × {height} · {image.format or path.suffix.lstrip('.')} · {_human_size(size)}")

    def _show_svg_preview(self, svg_path, result=None):
        if resvg_py is None:
            self.svg_info.configure(text="缺少 resvg 渲染组件，无法预览")
            return
        try:
            data = resvg_py.svg_to_bytes(svg_path=str(svg_path), width=PREVIEW_W * 3)
            picture = Image.open(io.BytesIO(bytes(data))).convert("RGBA")
            ratio = min(PREVIEW_W / picture.width, SVG_H / picture.height)
            show_w = max(int(picture.width * ratio), 1)
            show_h = max(int(picture.height * ratio), 1)
            picture = picture.resize((show_w, show_h), Image.LANCZOS)
            photo = ImageTk.PhotoImage(picture)
        except Exception as exc:
            self.svg_canvas.configure(width=PREVIEW_W, height=SVG_H)
            self.svg_canvas.delete("all")
            self.svg_canvas.create_text(PREVIEW_W // 2, SVG_H // 2,
                                        text=f"预览失败：{exc}", fill=self.MUTED)
            self.svg_info.configure(text="—")
            return

        self.svg_canvas.configure(width=show_w, height=show_h)
        self.svg_canvas.delete("all")
        self.svg_canvas.create_image(show_w // 2, show_h // 2, image=photo)
        self.svg_canvas.image = photo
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
        self.svg_canvas.delete("all")
        self.svg_canvas.create_text(PREVIEW_W // 2, SVG_H // 2,
                                    text="转换完成后显示", fill=self.MUTED)
        self.svg_info.configure(text="—")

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
    def _log(self, message):
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {message}"
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"{line}\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as handle:
                handle.write(f"{line}\n")
        except OSError:
            pass

    def _drain(self):
        while True:
            try:
                kind, *payload = self.queue.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self._log(payload[0])
            elif kind == "status":
                self.status.configure(text=payload[0])
            elif kind == "progress":
                count, speed = payload
                self.status.configure(text=f"生成中 {count} tokens · {speed:.1f} tok/s")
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
            elif kind == "fail":
                iid, detail = payload
                self._set_row_status(iid, "失败")
                self._log("转换失败：")
                for line in detail.strip().splitlines():
                    self._log(line)
            elif kind == "idle":
                self.busy = False
                self.start_btn.state(["!disabled"])
                self.status.configure(text="就绪")
        self.after(80, self._drain)

    def _set_row_status(self, iid, status):
        record = self.rows.get(iid)
        if record:
            record["status"] = status
            self.tree.item(iid, values=(record["path"].name, record["dimension"],
                                        record["weight"], status))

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
        self.tree.insert("", "end", iid=iid, image=thumb, values=(path.name, dimension, weight, "等待"))
        self.rows[iid] = {
            "path": path, "status": "等待", "svg": None, "done": False,
            "dimension": dimension, "weight": weight, "result": None,
        }
        self.tree.selection_set(iid)
        self.tree.focus(iid)

    def _remove_selected(self):
        for iid in self.tree.selection():
            self.rows.pop(iid, None)
            self.thumbs.pop(iid, None)
            self.tree.delete(iid)

    def _clear_rows(self):
        for iid in list(self.rows):
            self.tree.delete(iid)
        self.rows.clear()
        self.thumbs.clear()
        self._clear_svg_preview()
        self.image_canvas.delete("all")
        self.image_info.configure(text="选中左侧图片后显示")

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
            "max_new_tokens": int(self.tokens_var.get()),
            "size": 2048 if self.size_var.get().startswith("2048") else 1024,
            "fit_mode": "crop" if self.fit_var.get().startswith("居中") else "pad",
            "use_graph": bool(self.graph_var.get()),
        }
        threading.Thread(target=self._work, args=(pending, params), daemon=True).start()

    def _work(self, pending, params):
        try:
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
