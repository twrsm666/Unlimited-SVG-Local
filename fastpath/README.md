# fastpath — Unlimited-SVG 视觉编码器加速

把 `baidu/Unlimited-SVG` 的视觉编码器（SAM + CLIP + 投影层）单独编译成 ONNX，
交给 ONNX Runtime 或 TensorRT 执行，其余部分保持原样。

## 为什么只加速视觉部分

Unlimited-SVG 是「视觉编码器 + 64 专家 MoE 解码器」的复合结构：

| 部分 | 特征 | 能否编译 |
|---|---|---|
| SAM + CLIP 视觉编码 | 形状固定、无动态控制流、只在 prefill 跑一次 | ✅ 适合 |
| MoE 解码器 | 每个 token 动态选 6 个专家，依赖 `.cpu()` 同步 | ❌ 编译收益低、风险高 |

视觉编码在 2048 尺寸下要对 128×128 个 patch 做 36 层前向，是 prefill 阶段的主要开销。

## 安装

```bash
# 必需
pip install onnx onnxruntime-gpu

# 可选：装了 TensorRT 后会自动优先使用（见下文）
```

## 使用

```bash
# 1. 导出 ONNX（尺寸必须是 64 的倍数）
python -m fastpath.export_onnx --size 2048 --device cuda

# 2. 验证数值一致性与速度
python -m fastpath.bench --size 2048 --device cuda

# 3. 在代码里启用
```

```python
from svg_engine import SvgEngine

engine = SvgEngine()
engine.load()
engine.use_fast = True                       # 开启视觉加速
engine.convert("a.png", "out", size=2048)    # 缺少产物时自动回退
```

## 后端选择

`fastpath/ort_backend.py` 按以下顺序自动选择，取第一个可用的：

1. `TensorrtExecutionProvider`
2. `CUDAExecutionProvider`
3. `CPUExecutionProvider`

查看当前生效的后端：`OrtVision(path).describe()`。

### Windows 上安装 TensorRT（可选）

TensorRT 没有可直接 pip 安装的 Windows 包，需要手动获取：

1. 打开 <https://developer.nvidia.com/tensorrt/download>（需登录 NVIDIA 账号）
2. 下载对应 CUDA 12 的 **Windows x86_64 ZIP**
3. 解压后把 `lib` 目录加入 `PATH`
4. 安装 `python` 子目录中的 wheel：
   ```bash
   pip install tensorrt-*.whl
   ```
5. 重新运行 `python -m fastpath.bench`，输出里应显示 `TensorrtExecutionProvider`

> TensorRT 引擎与显卡型号、TensorRT 版本绑定。换卡或升级 TensorRT 后需要重新构建。

## CUDA Graph 解码（主要加速手段）

视觉编码只占总耗时不到 1%，真正的瓶颈是解码：每 token 要发出 **5572 条** GPU 指令，
GPU 利用率只有 **31.8%**，68% 的时间在等 CPU 调度。

`fastpath/decode.py` 把单步 decode 录制成 CUDA Graph，循环回放：

```python
from svg_engine import SvgEngine

engine = SvgEngine()
engine.load()
engine.use_graph = True          # 开启 CUDA Graph 解码
engine.convert("a.png", "out", max_new_tokens=30000)
```

失败会自动回退到原始 `generate`，不影响主流程。

### 实测数据（1024 尺寸，RTX 5060 Ti）

| 方案 | ms/token | 同等内容总耗时 | 加速 |
|---|---|---|---|
| 原始 | 53.4 ~ 68.3 | 44.8 s | 1.0x |
| 仅静态 MoE | 29.5 | — | 1.8x |
| **静态 MoE + StaticCache + CUDA Graph** | **11.1** | **8.2 s** | **5.5x** |

分步拆解（Graph 路径）：

| 环节 | 耗时 | 占比 |
|---|---|---|
| prefill（含视觉编码） | 0.296 s | 一次性 |
| graph replay | 8.22 ms | 79.8% |
| 采样 argmax | 1.58 ms | 15.3% |
| mask / buffer 更新 | 0.50 ms | 4.8% |
| **单步合计** | **10.3 ms** | 100% |

### 实现要点

打通过程需要解决 6 个障碍，全部由 `fastpath/model_patch.py` 自动处理：

| 障碍 | 解法 |
|---|---|
| `UnlimitedSVGModel.forward` 不接受 `cache_position` | 改写签名并透传给父类 |
| `DeepseekV2Model.forward` 不向下传递 | 在 decoder layer 调用处补参数 |
| 4D mask 形状随序列长度变化 | 4D 直接透传，跳过形状校验 |
| prefill mask 与 StaticCache 全量 KV 不匹配 | 构造 `(1,1,L,max_len)` 因果 mask |
| `get_seq_length()` 读 GPU 张量触发同步 | 换成 Python 计数器 |
| 每步新建张量阻塞捕获 | 全部预分配为固定 buffer |

### 限制

- **显存**：静态缓存 8192 位置约 0.5 GB；专家堆叠副本 fp16 约 2.65 GB（bf16 约 5.3 GB），
  峰值实测 fp16 11.19 GB / bf16 13.84 GB
- **视觉编码**：SAM 全局注意力的 `(rel_h + rel_w)` 会被广播成 `[1,12,16384,16384]`（约 6.4 GB），
  分块重写后实测省 5.27 GB、视觉编码快 3.6 倍；数学等价，不改变输出
- **输出不完全一致**：静态 MoE 用 `bmm` 替代 `mm`，累加顺序不同，
  与原始路径共同前缀约 228 字符后分叉。结构量级相当（path 9 vs 12、text 均为 10），
  视觉效果无显著劣化，但**不是逐字相同**
- **精度选择**：堆叠副本用 fp16 而非 bf16。实测以 fp32 计算为真值时，
  11 层平均相对误差 fp16 `1.66e-3`、bf16 `3.71e-3`，fp16 在 11/11 层全部更优；
  权重最大绝对值 0.99、解码中间量峰值 498，距 fp16 上限 65504 有 132 倍余量，无溢出
- **回退与热切换**：生成长度提高会自动重建 CUDA Graph 静态缓存；图路径 OOM 时会释放资源并回退原始解码。视觉 ONNX 加速注入后仍需重启进程才能完全关闭
- **仅 `crop_mode=False`** 的全局推理路径
- **首次调用**有一次性开销（专家堆叠 + 图捕获，约 1~2 秒）

## 实测数据

测试环境：RTX 5060 Ti 16GB + PyTorch 2.8.0+cu128 + Windows 11

| 项目 | 结果 |
|---|---|
| 1024 尺寸导出 | ONNX 1.6 GB，余弦相似度 **1.000011**，最大误差 **0.00056** |
| 1024 视觉编码（GPU, fp32） | PyTorch **212 ms** |
| 2048 视觉编码（GPU, fp32） | 需要额外 12 GiB 显存，单卡 16GB 下 OOM（bf16 下可运行） |
| CPU 推理 | PyTorch 5978 ms / ONNX Runtime 8518 ms（**0.70x，更慢**） |
| CUDA EP | 未启用成功：ORT 1.22 对 cuDNN/CUDA 匹配要求严格，会静默降级到 CPU |

### ⚠️ 关键结论：端到端收益可忽略

以 2048、单张插画为例：

- 视觉编码：约 1~3 秒
- 完整转换：**429 秒**（生成约 9400 个 token，22 tok/s）
- 视觉占比：**不到 1%**

也就是说，即使把视觉编码加速到 0，端到端也只快 0.3%。
**瓶颈在解码器（MoE 自回归），不在视觉编码。**

本项目保留为技术验证与实验性后端，**不建议用于追求速度的场景**。
若目标是压缩总耗时，请优先考虑：降低处理尺寸、分块转换、限制生成长度。

## 目录

```
fastpath/
├── vision_bundle.py   视觉编码器的可导出封装
├── export_onnx.py     导出 + 结构与数值校验
├── ort_backend.py     ONNX Runtime 推理封装
├── patch.py           把加速后端注入模型前向
├── bench.py           速度与一致性对比
└── cache/             导出产物（不提交到仓库）
```

## 已知限制

- `patch.py` 通过改写 `UnlimitedSVGModel.forward` 注入，模型结构大改时可能失效
  （会抛出明确错误并回退到原实现）
- 加速一旦注入无法热回退，需要重启进程
- 仅支持 `crop_mode=False` 的全局推理路径
- ONNX 是 fp32，未做 fp16 量化；如需进一步提速可自行转换

## 许可

与上游 `baidu/Unlimited-SVG` 保持一致（MIT）。
