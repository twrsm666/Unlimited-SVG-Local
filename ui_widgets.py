"""自绘控件库：卡片、圆角按钮、分段选择、开关、滑块、数字输入、状态胶囊、
进度线、预览舞台与应用图标。

全部基于 tkinter Canvas 实现，不引入任何第三方 GUI 依赖，
因此 PyInstaller 打包脚本与 start_gui.cmd 都不需要改动。
"""

from __future__ import annotations

import tkinter as tk

from PIL import Image, ImageDraw, ImageTk

from ui_theme import (ACCENT, ACCENT_DN, ACCENT_HI, BASE, BORDER, BORDER_HI, DANGER,
                      STAGE, STAGE_CHECK_A, STAGE_CHECK_B, SUCCESS, SURFACE, SURFACE_2,
                      SURFACE_3, TEXT, TEXT_DIM, TEXT_MUTE, WARN, font, measure,
                      mono, mix, rgb, round_rect)

_CHECKER_CACHE = {}


def _bg_of(widget, fallback=SURFACE):
    """取父容器背景色，让 Canvas 控件和所在容器融在一起。"""
    try:
        color = widget.cget("bg")
    except tk.TclError:
        return fallback
    return color or fallback


def _size_of(widget, axis):
    """优先用实际尺寸，未布局时退回请求尺寸。"""
    actual = widget.winfo_width() if axis == "x" else widget.winfo_height()
    if actual > 1:
        return actual
    try:
        requested = int(widget[axis == "x" and "width" or "height"])
    except (tk.TclError, ValueError):
        return 1
    return max(requested, 1)


class Card(tk.Frame):
    """带 1px 描边的卡片：可选标题行 + 内容区。"""

    def __init__(self, parent, title=None, hint=None, padding=16, **kwargs):
        super().__init__(parent, bg=SURFACE, highlightbackground=BORDER,
                         highlightthickness=1, bd=0, **kwargs)
        self.header = None
        if title:
            self.header = tk.Frame(self, bg=SURFACE)
            self.header.pack(fill="x", padx=padding, pady=(padding, 0))
            tk.Label(self.header, text=title, bg=SURFACE, fg=TEXT,
                     font=font(11, "bold")).pack(side="left")
            if hint:
                tk.Label(self.header, text=hint, bg=SURFACE, fg=TEXT_MUTE,
                         font=font(9)).pack(side="left", padx=(10, 0))
        self.body = tk.Frame(self, bg=SURFACE)
        self.body.pack(fill="both", expand=True, padx=padding,
                       pady=(12 if title else padding, padding))


class RoundedButton(tk.Canvas):
    """圆角按钮。variant: primary / ghost / subtle / danger。"""

    def __init__(self, parent, text, command=None, variant="ghost", icon=None,
                 height=34, radius=8, padx=18, min_width=0, text_spec=None):
        self._text = text
        self._icon = icon
        self._command = command
        self._variant = variant
        self._radius = radius
        self._padx = padx
        self._spec = text_spec or font(10, "bold" if variant == "primary" else "normal")
        self._hover = False
        self._pressed = False
        self._disabled = False
        self._bg = _bg_of(parent)
        width = max(self._label_width() + padx * 2, min_width)
        super().__init__(parent, width=width, height=height, bd=0,
                         highlightthickness=0, bg=self._bg, cursor="hand2")
        self.bind("<Configure>", lambda _event: self._draw())
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<ButtonRelease-1>", self._on_release)
        self._draw()

    # ---- 对外接口 ----
    def state(self, states=None):
        """兼容 ttk 的 state() 调用：state(["disabled"]) / state(["!disabled"])。"""
        if states is None:
            return ("disabled",) if self._disabled else ("!disabled",)
        for item in states:
            if item == "disabled":
                self._disabled = True
            elif item in ("!disabled", "normal"):
                self._disabled = False
        self.configure(cursor="arrow" if self._disabled else "hand2")
        self._draw()
        return ("disabled",) if self._disabled else ("!disabled",)

    def set_text(self, text, icon=None):
        self._text = text
        if icon is not None:
            self._icon = icon
        self.configure(width=max(self._label_width() + self._padx * 2, 1))
        self._draw()

    # ---- 内部 ----
    def _label(self):
        return f"{self._icon} {self._text}" if self._icon else self._text

    def _label_width(self):
        return measure(self._label(), self._spec)

    def _colors(self):
        variant = self._variant
        if self._disabled:
            if variant == "primary":
                return "#263247", "#8492a8", "#263247"
            return SURFACE_2, TEXT_MUTE, BORDER
        if variant == "primary":
            fill = ACCENT_DN if self._pressed else (ACCENT_HI if self._hover else ACCENT)
            return fill, "#ffffff", fill
        if variant == "danger":
            fill = "#3a1f26" if (self._hover or self._pressed) else SURFACE_2
            return fill, DANGER, BORDER
        if variant == "subtle":
            fill = SURFACE_3 if self._hover else self._bg
            return fill, TEXT if self._hover else TEXT_DIM, fill
        if self._pressed:
            return SURFACE_2, TEXT, BORDER_HI
        if self._hover:
            return SURFACE_3, TEXT, BORDER_HI
        return SURFACE_2, TEXT, BORDER

    def _draw(self):
        self.delete("all")
        width, height = _size_of(self, "x"), _size_of(self, "y")
        fill, fg, outline = self._colors()
        round_rect(self, 0.5, 0.5, width - 0.5, height - 0.5, self._radius,
                   fill=fill, outline=outline, width=1)
        self.create_text(width / 2, height / 2, text=self._label(), fill=fg,
                         font=self._spec)

    def _on_enter(self, _event):
        self._hover = True
        self._draw()

    def _on_leave(self, _event):
        self._hover = False
        self._pressed = False
        self._draw()

    def _on_press(self, _event):
        if self._disabled:
            return
        self._pressed = True
        self._draw()

    def _on_release(self, event):
        if self._disabled:
            return
        was_pressed = self._pressed
        self._pressed = False
        self._draw()
        inside = 0 <= event.x <= _size_of(self, "x") and 0 <= event.y <= _size_of(self, "y")
        if was_pressed and inside and self._command:
            self._command()


class Segmented(tk.Canvas):
    """分段选择器：options 为 [(显示文字, 变量取值), ...]。"""

    def __init__(self, parent, options, variable, command=None, height=32):
        self._items = list(options)
        self._variable = variable
        self._command = command
        self._hover = None
        self._spec = font(9)
        natural = sum(measure(label, self._spec) + 28 for label, _ in self._items)
        super().__init__(parent, width=natural, height=height, bd=0,
                         highlightthickness=0, bg=_bg_of(parent), cursor="hand2")
        self.bind("<Configure>", lambda _event: self._draw())
        self.bind("<Button-1>", self._on_click)
        self.bind("<Motion>", self._on_motion)
        self.bind("<Leave>", lambda _event: self._set_hover(None))
        self._variable.trace_add("write", lambda *_: self._draw())
        self._draw()

    def _index_at(self, x):
        segment = _size_of(self, "x") / max(len(self._items), 1)
        return min(max(int(x / segment), 0), len(self._items) - 1)

    def _on_motion(self, event):
        self._set_hover(self._index_at(event.x))

    def _set_hover(self, index):
        if index != self._hover:
            self._hover = index
            self._draw()

    def _on_click(self, event):
        _, value = self._items[self._index_at(event.x)]
        if value != self._variable.get():
            self._variable.set(value)
        if self._command:
            self._command(value)

    def _draw(self):
        self.delete("all")
        width, height = _size_of(self, "x"), _size_of(self, "y")
        if width <= 1:
            return
        round_rect(self, 0.5, 0.5, width - 0.5, height - 0.5, 9,
                   fill=SURFACE_2, outline=BORDER, width=1)
        segment = width / len(self._items)
        current = self._variable.get()
        for index, (label, value) in enumerate(self._items):
            x1, x2 = index * segment, (index + 1) * segment
            selected = value == current
            if selected:
                round_rect(self, x1 + 3, 3.5, x2 - 3, height - 3.5, 7,
                           fill=ACCENT, outline=ACCENT, width=1)
            elif index == self._hover:
                round_rect(self, x1 + 3, 3.5, x2 - 3, height - 3.5, 7,
                           fill=SURFACE_3, outline=SURFACE_3, width=1)
            self.create_text((x1 + x2) / 2, height / 2, text=label,
                             fill="#ffffff" if selected else TEXT_DIM,
                             font=font(9, "bold") if selected else self._spec)


class Toggle(tk.Canvas):
    """胶囊开关，绑定 BooleanVar。"""

    def __init__(self, parent, variable, command=None, width=40, height=22):
        self._variable = variable
        self._command = command
        super().__init__(parent, width=width, height=height, bd=0,
                         highlightthickness=0, bg=_bg_of(parent), cursor="hand2")
        self.bind("<Button-1>", self._on_click)
        self._variable.trace_add("write", lambda *_: self._draw())
        self._draw()

    def _on_click(self, _event):
        self._variable.set(not bool(self._variable.get()))
        if self._command:
            self._command(bool(self._variable.get()))

    def _draw(self):
        self.delete("all")
        width, height = _size_of(self, "x"), _size_of(self, "y")
        on = bool(self._variable.get())
        track = ACCENT if on else "#323c4f"
        round_rect(self, 1, 1, width - 1, height - 1, (height - 2) / 2,
                   fill=track, outline=track)
        center = width - height / 2 - 1 if on else height / 2 + 1
        self.create_oval(center - 7, height / 2 - 7, center + 7, height / 2 + 7,
                         fill="#ffffff", outline="")


class Slider(tk.Canvas):
    """自绘滑块，绑定 DoubleVar，拖动时回调 command(数值)。"""

    PAD = 9

    def __init__(self, parent, variable, from_=0.0, to=1.0, command=None,
                 width=160, height=24):
        self._variable = variable
        self._from = float(from_)
        self._to = float(to)
        self._command = command
        self._drag = False
        super().__init__(parent, width=width, height=height, bd=0, highlightthickness=0,
                         bg=_bg_of(parent), cursor="hand2")
        self.bind("<Configure>", lambda _event: self._draw())
        self.bind("<Button-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", lambda _event: setattr(self, "_drag", False))
        self._variable.trace_add("write", lambda *_: self._draw())
        self._draw()

    def _ratio(self):
        try:
            value = float(self._variable.get())
        except (ValueError, tk.TclError):
            value = self._from
        if self._to == self._from:
            return 0.0
        return min(max((value - self._from) / (self._to - self._from), 0.0), 1.0)

    def _set_from_x(self, x):
        width = _size_of(self, "x")
        span = max(width - self.PAD * 2, 1)
        ratio = min(max((x - self.PAD) / span, 0.0), 1.0)
        value = self._from + ratio * (self._to - self._from)
        self._variable.set(round(value, 2))
        if self._command:
            self._command(value)

    def _on_press(self, event):
        self._drag = True
        self._set_from_x(event.x)

    def _on_drag(self, event):
        if self._drag:
            self._set_from_x(event.x)

    def _draw(self):
        self.delete("all")
        width, height = _size_of(self, "x"), _size_of(self, "y")
        if width <= 1:
            return
        center = height / 2
        x = self.PAD + self._ratio() * (width - self.PAD * 2)
        self.create_line(self.PAD, center, width - self.PAD, center,
                         fill="#2b3547", width=4, capstyle="round")
        self.create_line(self.PAD, center, x, center,
                         fill=ACCENT, width=4, capstyle="round")
        self.create_oval(x - 7, center - 7, x + 7, center + 7,
                         fill="#ffffff", outline=ACCENT, width=2)


class NumberField(tk.Frame):
    """带描边的数字输入框，可选左右步进按钮。"""

    def __init__(self, parent, width=7, textvariable=None, justify="center",
                 step=None, minimum=None, maximum=None, decimals=0,
                 fallback=0.0, spec=None):
        super().__init__(parent, bg=BORDER, bd=0, highlightthickness=0)
        inner = tk.Frame(self, bg=SURFACE_2)
        inner.pack(fill="both", expand=True, padx=1, pady=1)
        self._step = step
        self._min = minimum
        self._max = maximum
        self._decimals = decimals
        self._fallback = fallback
        self.entry = tk.Entry(inner, width=width, justify=justify, bd=0, relief="flat",
                              bg=SURFACE_2, fg=TEXT, insertbackground=ACCENT_HI,
                              font=spec or mono(10), textvariable=textvariable,
                              highlightthickness=0)
        if step is None:
            self.entry.pack(fill="both", expand=True, padx=10, pady=5)
        else:
            RoundedButton(inner, "−", command=lambda: self.nudge(-step),
                          variant="subtle", height=26, radius=6, padx=9,
                          text_spec=font(12)).pack(side="left", padx=(3, 0))
            self.entry.pack(side="left", fill="both", expand=True, pady=5)
            RoundedButton(inner, "+", command=lambda: self.nudge(step),
                          variant="subtle", height=26, radius=6, padx=9,
                          text_spec=font(12)).pack(side="right", padx=(0, 3))
        self.entry.bind("<FocusIn>", lambda _event: self.configure(bg=ACCENT))
        self.entry.bind("<FocusOut>", lambda _event: self.configure(bg=BORDER))

    def get(self):
        return self.entry.get()

    def set(self, text):
        self.entry.delete(0, "end")
        self.entry.insert(0, text)

    def nudge(self, delta):
        try:
            current = float(self.entry.get().strip())
        except ValueError:
            current = float(self._fallback)
        value = current + delta
        if self._min is not None:
            value = max(value, self._min)
        if self._max is not None:
            value = min(value, self._max)
        self.set(f"{value:.{self._decimals}f}")


class StatusPill(tk.Canvas):
    """右上角状态胶囊：圆点 + 文字，忙碌时圆点呼吸闪烁。"""

    TONES = {"idle": TEXT_MUTE, "busy": ACCENT, "ok": SUCCESS,
             "warn": WARN, "error": DANGER}

    def __init__(self, parent, text="", tone="idle", height=30):
        self._text = text
        self._tone = tone
        self._spec = font(9, "bold")
        self._pulse = False
        self._job = None
        super().__init__(parent, width=measure(text, self._spec) + 46, height=height,
                         bd=0, highlightthickness=0, bg=_bg_of(parent))
        self.bind("<Configure>", lambda _event: self._draw())
        self._draw()
        self._sync_pulse()

    def set(self, text, tone=None):
        self._text = text
        if tone:
            self._tone = tone
        self.configure(width=measure(text, self._spec) + 46)
        self._draw()
        self._sync_pulse()

    def _sync_pulse(self):
        if self._tone == "busy" and self._job is None:
            self._job = self.after(520, self._tick)
        elif self._tone != "busy" and self._job is not None:
            self.after_cancel(self._job)
            self._job = None
            self._pulse = False
            self._draw()

    def _tick(self):
        self._job = None
        if self._tone != "busy":
            return
        self._pulse = not self._pulse
        self._draw()
        self._sync_pulse()

    def _draw(self):
        self.delete("all")
        width, height = _size_of(self, "x"), _size_of(self, "y")
        color = self.TONES.get(self._tone, TEXT_MUTE)
        if self._tone == "busy" and self._pulse:
            color = mix(color, BASE, 0.45)
        round_rect(self, 0.5, 0.5, width - 0.5, height - 0.5, height / 2,
                   fill=SURFACE_2, outline=BORDER, width=1)
        self.create_oval(13, height / 2 - 4, 21, height / 2 + 4, fill=color, outline="")
        self.create_text(30, height / 2, text=self._text, anchor="w",
                         fill=TEXT_DIM, font=self._spec)


class ProgressLine(tk.Canvas):
    """标题下方的细进度线：任务进行时循环滑动。"""

    def __init__(self, parent, height=2):
        super().__init__(parent, width=1, height=height, bd=0, highlightthickness=0,
                         bg=BASE)
        self._offset = 0.0
        self._job = None
        self.bind("<Configure>", lambda _event: self._draw())

    def start(self):
        if self._job is None:
            self._tick()

    def stop(self):
        if self._job is not None:
            self.after_cancel(self._job)
            self._job = None
        self.delete("all")

    def _tick(self):
        width = self.winfo_width()
        if width > 1:
            self._offset = (self._offset + 6) % (width + 180)
            self._draw()
        self._job = self.after(16, self._tick)

    def _draw(self):
        self.delete("all")
        width, height = self.winfo_width(), self.winfo_height()
        if width <= 1:
            return
        x = self._offset - 180
        self.create_rectangle(max(x, 0), 0, min(x + 180, width), height,
                              fill=ACCENT, outline="")


class Stage(tk.Canvas):
    """预览舞台：按可用空间等比缩放显示图片，或居中显示占位文字。"""

    def __init__(self, parent, placeholder="", checker=False, width=160, height=110):
        self._source = None
        self._photo = None
        self._text = placeholder
        self._checker = checker
        super().__init__(parent, width=width, height=height, bg=STAGE, bd=0,
                         highlightthickness=1, highlightbackground=BORDER)
        self.bind("<Configure>", lambda _event: self._render())

    def show(self, picture):
        self._source = picture
        self._render()

    def show_text(self, text):
        self._source = None
        self._text = text
        self._render()

    def _render(self):
        width, height = self.winfo_width(), self.winfo_height()
        self.delete("all")
        if width <= 1 or height <= 1:
            return
        if self._source is None:
            self.create_text(width / 2, height / 2, text=self._text,
                             fill=TEXT_MUTE, font=font(9), justify="center")
            return
        source = self._source
        ratio = min(width / source.width, height / source.height)
        size = (max(int(source.width * ratio), 1), max(int(source.height * ratio), 1))
        picture = source if size == source.size else source.resize(size, Image.LANCZOS)
        if self._checker and picture.mode == "RGBA":
            picture = _on_checker(picture)
        self._photo = ImageTk.PhotoImage(picture)
        self.create_image(width / 2, height / 2, image=self._photo)


def _on_checker(picture, tile=10):
    """把带透明通道的图叠在棋盘格上，一眼看出哪里是透明的。"""
    size = picture.size
    base = _CHECKER_CACHE.get(size)
    if base is None:
        base = Image.new("RGB", size, STAGE_CHECK_A)
        draw = ImageDraw.Draw(base)
        for y in range(0, size[1], tile):
            for x in range(0, size[0], tile):
                if (x // tile + y // tile) % 2:
                    draw.rectangle([x, y, x + tile - 1, y + tile - 1],
                                   fill=STAGE_CHECK_B)
        if len(_CHECKER_CACHE) > 24:
            _CHECKER_CACHE.clear()
        _CHECKER_CACHE[size] = base
    base = base.copy()
    base.paste(picture, (0, 0), picture)
    return base


class LogoMark(tk.Canvas):
    """应用图标：蓝色圆角方块 + 一条贝塞尔曲线和两个锚点。"""

    def __init__(self, parent, size=42):
        super().__init__(parent, width=size, height=size, bd=0,
                         highlightthickness=0, bg=_bg_of(parent))
        round_rect(self, 0, 0, size, size, size * 0.28, fill=ACCENT, outline=ACCENT)
        self.create_line(size * 0.24, size * 0.68, size * 0.42, size * 0.34,
                         size * 0.62, size * 0.60, size * 0.78, size * 0.30,
                         fill="#ffffff", width=max(size / 18, 1.6), smooth=True,
                         capstyle="round", joinstyle="round")
        for x, y in ((0.24, 0.68), (0.78, 0.30)):
            self.create_oval(size * x - 3, size * y - 3, size * x + 3, size * y + 3,
                             fill="#ffffff", outline="")


__all__ = ["Card", "LogoMark", "NumberField", "ProgressLine", "RoundedButton",
           "Segmented", "Slider", "Stage", "StatusPill", "Toggle", "rgb"]
