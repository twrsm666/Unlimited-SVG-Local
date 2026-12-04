# Unlimited SVG Local

**把图片重绘成可编辑的 SVG，而不是把位图塞进 `<image>` 标签。**

面向 Windows 的本地图形界面与命令行工具，基于 [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG)，加入长 SVG 生成、批量任务、透明图预处理、断图抢救、详细诊断，以及实测约 **4.3×** 的 CUDA Graph 解码加速。

![Windows](https://img.shields.io/badge/Windows-10%2F11-0078D4?logo=windows)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia)
![License](https://img.shields.io/badge/License-MIT-green)
[![Windows regression tests](https://github.com/twrsm666/Unlimited-SVG-Local/actions/workflows/ci.yml/badge.svg)](https://github.com/twrsm666/Unlimited-SVG-Local/actions/workflows/ci.yml)

## 从照片到真正的矢量路径

下面是一组真实本地转换的输入与输出。输出保留为 SVG，可在浏览器、Figma、Illustrator 或 Inkscape 中继续编辑。

<table>
  <tr>
    <th align="center">原始图片</th>
    <th align="center">本地生成的 SVG</th>
  </tr>
  <tr>
    <td><img src="docs/assets/example-input.jpg" width="420" alt="原始人像"></td>
    <td><img src="docs/assets/example-output.png" width="420" alt="转换后的矢量人像"></td>
  </tr>
</table>

[下载这组示例的原始 SVG](docs/assets/example-output.svg)

## 为什么做这个版本

- **CUDA Graph 极速模式**：上游示例的逐 token 调用路径生成一张图要 **65.6 秒**（41.8 ms/token，GPU 利用率只有 31.8%），本项目用静态 MoE + StaticCache + 图回放压到 **15.8 秒**（9.8 ms/token），实测 **4.1–4.3×**。详见下方实测对比。
- **真正离线**：模型下载后，无需 API Key，不依赖在线生成服务。
- **开箱即用的桌面界面**：列表直接显示缩略图、原始尺寸与文件大小；选中即预览原图，转换完成后在同一窗口内渲染 SVG 结果，同时显示字符数、耗时与是否完整。
- **温度可直接输入**：滑块旁边可以手输 `0.00–1.00`（上下键微调 0.01）；同一张图改完温度再点一次“开始转换”就会重新生成，不会因为“已完成”被跳过。
- **结果不覆盖**：输出文件名带秒级时间戳和温度，例如 `anime_girl_20261202-190117_t0.50.svg`，反复调参各自留档。
- **批量添加**：支持多选图片、逐 token 进度、双击结果直接打开。
- **最长 31,200 个生成 token**：面向复杂插画与长 SVG，并提供明确的截断状态与停止原因（模型自行结束 / 撞到长度上限）。
- **16GB 显卡可运行**：分块视觉注意力降低峰值显存；极速模式 OOM 时自动释放图资源并回退原始解码。
- **失败也有现场**：保留原始文本、可抢救的 `.partial.svg`、运行日志和 `diagnostics.log`，不靠猜排错。
- **重复任务保护**：已经完成的列表项会跳过，不会再次消耗时间重新转换。
- **保持原图比例**：完整保留模式会自动去掉补边，竖图输出仍是竖图，不再强制变成正方形。

![Unlimited SVG Local 实际运行界面](docs/assets/app-screenshot.png)

界面左侧是任务列表与参数：每行带缩略图、原始尺寸与文件大小，状态按颜色区分（等待 / 转换中 / 完成 / 不完整 / 失败）；右侧上半是原图预览，下半是转换完成后的 SVG 渲染结果（透明区域显示棋盘格），指标单独一行给出画布尺寸、字符数、耗时与是否完整；底部日志按内容着色。截图展示的是 `images/anime_girl.jpg` 的发布版真实转换结果（2048 尺寸、完整保留、温度 0.55、极速模式、21474 字符、完整闭合）。

## 实测性能：加速前 vs 加速后

同一张图片（`images/anime_girl.jpg`）、同样 **1500 个输出 token**、同样温度 0，只切换"极速模式"开关。两组数字都是本机真实运行，不是估算。

测试环境：**RTX 5060 Ti 16GB · Windows 11 · PyTorch 2.8.0+cu128**

| 处理尺寸 | 模式 | 生成 1500 token 总耗时 | 解码每 token | 解码速度 | 峰值显存 |
|---|---|---:|---:|---:|---:|
| 2048 | 原始 Transformers | 65.6 s | 41.8 ms | 23.9 tok/s | 7.47 GB |
| 2048 | **极速模式（CUDA Graph）** | **15.8 s** | **9.8 ms** | **102.3 tok/s** | 11.28 GB |
| 1024 | 原始 Transformers | 64.9 s | 43.1 ms | 23.2 tok/s | 6.62 GB |
| 1024 | **极速模式（CUDA Graph）** | **15.2 s** | **9.8 ms** | **102.0 tok/s** | 11.22 GB |

- 端到端加速：**4.1×（2048）/ 4.3×（1024）**
- 解码段加速：**4.3×（2048）/ 4.4×（1024）**
- 输出 4300 字符左右的 SVG，原始路径要等 **65 秒**，极速模式 **15 秒**完成

### 时间到底花在哪

以 2048 为例，把固定开销（视觉编码 + prefill + 首 token）和解码分开测量：

| 阶段 | 原始 Transformers | 极速模式 |
|---|---:|---:|
| 视觉编码 + prefill + 首 token | 2.93 s | 1.15 s |
| 解码 1499 个 token | 62.63 s | 14.66 s |
| **合计** | **65.56 s** | **15.81 s** |

极速模式的固定开销反而更低，因为视觉编码顺带启用了分块注意力（SAM 的全局注意力原本要物化一个约 6.4 GB 的 `[1,12,16384,16384]` 广播矩阵）。

### 为什么能快 4 倍

原始路径每生成一个 token 要经过约 **5572 次算子调用**，CPU 调度占 46 ms，GPU 利用率只有 31.8%——瓶颈根本不在算力，而在"每步都要重新排队"。

| 问题 | 做法 |
|---|---|
| 64 个专家逐个 Python 循环 | 专家权重堆叠成 fp16 张量，一次 `index_select` + `bmm` 算完 top-6 |
| 每步新建 KV cache 张量 | `StaticCache` 预分配 31200 个位置，固定地址复用 |
| 每步重新准备 mask / position | 全部预分配成固定 buffer，只改几个标量 |
| 每步 5572 次 CPU 派发 | 把单步解码录成一个 CUDA Graph，之后每 token 只回放一次 |

结果：单 token 从 41.8 ms 降到 9.8 ms，**每个 token 只要回放一次图**。

### 代价

- 极速模式峰值显存更高（11.3 GB vs 7.5 GB），因为要常驻专家堆叠副本和 31200 位置的静态缓存
- 首次启用有一次性的堆叠与图捕获开销（约 1 秒）
- 输出因浮点累加顺序变化，可能与原始路径不完全逐字一致；结构与视觉效果不做逐字承诺

完整技术细节见 [fastpath/README.md](fastpath/README.md)。

### 发布版真实转换验证

仓库首页的人像示例与界面截图来自同一次最终运行，不是手工拼接的示意结果：

| 项目 | 实测值 |
|---|---|
| 输入 | `images/anime_girl.jpg`，698 × 1114 二次元插画 |
| 参数 | 2048、完整保留、温度 **0.55**、极速模式、最大长度 30000 |
| 输出 | **8,744 token / 21,474 字符**，完整闭合 SVG，模型主动结束 |
| 画布 | 自动去除补边，输出 **698 × 1114**，与原图宽高比一致 |
| 耗时 | **131.6 秒**（含视觉编码与图捕获） |
| 峰值显存 | **12.82 GB** |
| 环境 | RTX 5060 Ti 16GB · Windows 11 · PyTorch 2.8.0+cu128 |

二次元插画可优先尝试 `0.5–0.6`；若出现重复或偏差，再微调温度、尺寸或画面适配方式。

## 快速开始

### 环境要求

- Windows 10/11 x64
- Python 3.12
- NVIDIA 显卡、最新驱动；推荐 **16GB 显存**
- 模型约 6.7GB，建议预留 20GB 以上磁盘空间

### 一键安装

在项目目录打开 PowerShell：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

脚本会创建 `.venv`，安装 CUDA 12.8 版 PyTorch 与其余依赖，并用多连接、可续传方式下载模型。

如果只想安装代码依赖：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -SkipModel
powershell -ExecutionPolicy Bypass -File .\download_model.ps1
```

### 打开图形界面

双击：

```text
start_gui.cmd
```

然后添加图片并点击“开始转换”。结果默认写入 `out/`，包含 `.svg` 和模型原始 `.txt`。

每个结果的文件名是 `原图名_年月日-时分秒_t温度.svg`，例如 `anime_girl_20261202-190117_t0.50.svg`。同一张图反复调整温度生成，每次都会留下独立文件，不会互相覆盖。

### 命令行批处理

```powershell
# 单张图片，默认 2048、最多 30000 token
.\run.ps1 images\test_chart.png

# 二次元插画完整保留画面，并启用极速模式
.\run.ps1 images\anime_girl.jpg --fit pad --temperature 0.55 --graph

# 多张图片与自定义输出目录
.\run.ps1 images\test_anime.png images\test_photo.png --size 1024 --max-new-tokens 20000 --out-dir out\batch
```

也可以直接调用 Python：

```powershell
.\.venv\Scripts\python.exe .\infer_svg.py .\images\test_chart.png --graph
```

## 参数怎么选

| 参数 | 建议 |
|---|---|
| 采样温度 | 图表、CAD 用 `0`；二次元插画、人像推荐 `0.5–0.6`；自然照片可尝试 `0.5–0.8`。输入框可直接手输，改完再点“开始转换”即可重新生成 |
| 处理尺寸 | `2048` 保留更多细节；显存紧张或希望更快时用 `1024` |
| 画面适配 | `pad` 完整保留画面、去除补边并恢复原图宽高比；`crop` 会永久丢弃裁掉的边缘，不适合完整人像 |
| 最大长度 | 简单图可较低；复杂 SVG 建议 `20000–30000`，上限 `31200` |
| 极速模式 | 长输出收益更明显；显存不足会自动回退，也可关闭排查差异 |

如果结果标记为“不完整”，先查看 `.txt` 与日志：达到长度上限时可提高最大长度；模型自行结束但仍未闭合时，可换更简单的图、降低尺寸或调整温度。

## 工作原理

```text
PNG / JPG / WebP
      │
      ├─ EXIF 校正、透明像素铺白、pad / crop
      ▼
SAM + CLIP 视觉编码（分块注意力降低显存）
      ▼
64 专家 MoE 自回归解码
      ├─ 原始 Transformers 路径
      └─ 静态 MoE + StaticCache + CUDA Graph
      ▼
SVG 提取与 XML 校验
      ├─ 完整：.svg
      └─ 截断：原始 .txt + 可抢救的 .partial.svg
```

这里的输出是模型生成的 SVG 结构和路径，**不是传统描摹算法，也不是 Base64 位图封装**。它适合希望利用多模态模型理解画面语义、再生成可编辑矢量结构的场景。

## 构建 Windows 应用

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller
powershell -ExecutionPolicy Bypass -File .\build.ps1
```

构建结果位于 `dist/UnlimitedSVG/`。模型权重有意不打入安装目录；发布或迁移应用时，将 `model/` 复制到 `dist/UnlimitedSVG/model/`，或设置环境变量：

```powershell
$env:UNLIMITED_SVG_MODEL_DIR = "D:\models\Unlimited-SVG"
```

打包后自检：

```powershell
.\dist\UnlimitedSVG\UnlimitedSVG.exe --selftest
```

## 测试

无需 GPU 或模型权重的发布前回归测试：

```powershell
.\.venv\Scripts\python.exe -m unittest test_release.py -v
```

当前覆盖 11 项：透明背景处理、截断 SVG 抢救、尺寸校验、Graph 缓存复用与重建、用户 token 预算传递、命令行 `--fit crop` 透传、竖图与方图画布比例、已完成项跳过、全部完成时按当前温度重跑选中项、空列表提示。真实 GPU 转换与界面实拍另作发布验证，不用 mock 测试代替。

## 已知限制

- 目前主要面向单张 NVIDIA GPU 的 Windows 本地推理；未提供 AMD、macOS 或纯 CPU 的可用性承诺。
- 复杂图片仍可能需要数分钟和很长输出；结果可能出现重复、几何偏差、文字错误或截断。
- 极速模式并非逐 token 复现原始路径；关键任务请同时检查 SVG 结构与视觉效果。
- ONNX / TensorRT 视觉后端属于实验功能，端到端收益远小于 CUDA Graph 解码优化。
- 模型通过脚本单独下载，不随 Git 仓库分发；上游模型及其代码遵循 MIT 许可证。

## 项目结构

```text
Unlimited-SVG-Local/
├─ app_gui.py             Tkinter 桌面界面与批量任务
├─ ui_theme.py            界面配色、字体与 ttk 样式（换肤只改这里）
├─ ui_widgets.py          自绘控件：卡片、圆角按钮、分段选择、开关、滑块、预览舞台
├─ svg_engine.py          预处理、推理、回退、诊断与 SVG 抢救
├─ infer_svg.py           命令行入口
├─ fastpath/              CUDA Graph、MoE 与视觉加速实验
├─ images/                可复现测试图片
├─ docs/assets/           真实运行截图与示例
├─ setup.ps1              一键安装
├─ download_model.ps1     多连接断点续传模型下载
├─ run.ps1                命令行启动器
├─ start_gui.cmd          双击启动桌面版
└─ test_release.py        无 GPU 回归测试
```

## 致谢与许可

- 模型与原始推理方案：[Baidu Unlimited SVG Works](https://github.com/baidu/Unlimited-SVG)
- 模型镜像：[Hugging Face](https://huggingface.co/baidu/Unlimited-SVG) · [ModelScope](https://modelscope.cn/models/baidu/Unlimited-SVG)
- 本仓库保留上游 MIT 许可与版权声明；本地 GUI、加速和工程化修改同样以 MIT 发布。
