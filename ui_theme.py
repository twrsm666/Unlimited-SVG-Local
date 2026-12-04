"""Unlimited SVG 界面主题：Graphite Studio 深色风格。

配色、字体与 ttk 样式全部集中在这里，控件只从本模块取色，
保证整体风格统一；以后想换肤只需要改这一个文件。
"""

from __future__ import annotations

import math
import tkinter as tk
from tkinter import font as tkfont, ttk

# ---------- 配色 ----------
BASE = "#0c0f16"          # 窗口底色
SURFACE = "#151a23"       # 卡片
SURFACE_2 = "#1c2230"     # 内嵌区、表头、输入框
SURFACE_3 = "#262e3d"     # 悬停
BORDER = "#283142"
BORDER_HI = "#3b475d"
TEXT = "#e9eef7"
TEXT_DIM = "#a3afc2"
TEXT_MUTE = "#6c788c"
ACCENT = "#4f8cff"
ACCENT_HI = "#74a4ff"
ACCENT_DN = "#3870dd"
ACCENT_SOFT = "#1d2a44"   # 选中行底色
SUCCESS = "#3ecf8e"
WARN = "#f0b429"
DANGER = "#ff6b6b"
STAGE = "#0f131b"         # 预览舞台底色
STAGE_CHECK_A = "#161b25"  # 透明棋盘格
STAGE_CHECK_B = "#1e2532"
LOG_BG = "#0a0d13"

# ---------- 字体 ----------
UI_FONT = "Microsoft YaHei UI"
MONO_FONT = "Consolas"


def font(size=10, weight="normal"):
    """界面字体。"""
    return (UI_FONT, size, weight)


def mono(size=9, weight="normal"):
    """数字与日志用的等宽字体。"""
    return (MONO_FONT, size, weight)


_FONT_CACHE = {}


def measure(text, spec, root=None):
    """量出文字的像素宽度（带缓存），供自绘控件排版。"""
    key = (spec, root)
    cached = _FONT_CACHE.get(key)
    if cached is None:
        cached = tkfont.Font(root=root, font=spec)
        _FONT_CACHE[key] = cached
    return cached.measure(text)


def rgb(color):
    """'#rrggbb' → (r, g, b)。"""
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def mix(color_a, color_b, ratio):
    """在两个 #rrggbb 之间线性插值，用于呼吸灯等过渡效果。"""
    a, b = rgb(color_a), rgb(color_b)
    return "#%02x%02x%02x" % tuple(
        int(round(x + (y - x) * ratio)) for x, y in zip(a, b))


def round_rect(canvas, x1, y1, x2, y2, radius, **kwargs):
    """在 Canvas 上画圆角矩形（用多边形近似四角圆弧）。"""
    radius = max(min(radius, (x2 - x1) / 2, (y2 - y1) / 2), 0)
    steps = 6
    points = []

    def corner(cx, cy, start):
        for step in range(steps + 1):
            angle = math.radians(start + 90 * step / steps)
            points.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))

    corner(x1 + radius, y1 + radius, 180)
    corner(x2 - radius, y1 + radius, 270)
    corner(x2 - radius, y2 - radius, 0)
    corner(x1 + radius, y2 - radius, 90)
    return canvas.create_polygon(points, **kwargs)


def apply_ttk_style(root, rowheight=56):
    """把仍在使用的 ttk 控件（列表、滚动条）统一到深色主题。"""
    style = ttk.Style(root)
    style.theme_use("clam")

    style.configure("Treeview", background=SURFACE, fieldbackground=SURFACE,
                    foreground=TEXT, borderwidth=0, relief="flat",
                    rowheight=rowheight, font=font(9))
    style.map("Treeview", background=[("selected", ACCENT_SOFT)],
              foreground=[("selected", TEXT)])
    # 去掉 clam 主题自带的列表外框，让列表和卡片融成一体
    style.layout("Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
    style.configure("Treeview.Heading", background=SURFACE_2, foreground=TEXT_DIM,
                    borderwidth=0, relief="flat", padding=(8, 7), font=font(9, "bold"))
    style.map("Treeview.Heading", background=[("active", SURFACE_3)],
              foreground=[("active", TEXT)])

    style.configure("Vertical.TScrollbar", background=SURFACE_2, troughcolor=SURFACE,
                    bordercolor=SURFACE, arrowcolor=TEXT_MUTE, darkcolor=SURFACE_2,
                    lightcolor=SURFACE_2, relief="flat", borderwidth=0, arrowsize=11)
    style.map("Vertical.TScrollbar",
              background=[("active", SURFACE_3), ("pressed", BORDER_HI)])
    return style
