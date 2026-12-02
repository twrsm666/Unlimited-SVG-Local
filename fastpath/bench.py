"""对比 PyTorch 与 ONNX Runtime 的视觉编码速度与数值差异。

用法：
    python -m fastpath.bench --size 1024 --device cpu
    python -m fastpath.bench --size 2048 --device cuda
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastpath.ort_backend import OrtVision
from fastpath.vision_bundle import VisionBundle
from svg_engine import SvgEngine


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def measure(fn, dummy, device, repeat):
    with torch.inference_mode():
        fn(dummy)
        sync(device)
        started = time.perf_counter()
        for _ in range(repeat):
            out = fn(dummy)
        sync(device)
    return (time.perf_counter() - started) / repeat, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--onnx", default=None)
    args = parser.parse_args()

    cache = Path(__file__).resolve().parent / "cache"
    onnx_path = Path(args.onnx) if args.onnx else cache / f"vision_{args.size}.onnx"
    if not onnx_path.is_file():
        raise SystemExit(f"找不到 ONNX 模型：{onnx_path}\n先运行：python -m fastpath.export_onnx --size {args.size}")

    engine = SvgEngine(log=lambda m: print(m, flush=True))
    engine.load(device=args.device, wrap_generate=False)

    bundle = VisionBundle(engine.model, args.size).to(args.device).float().eval()
    dummy = torch.randn(1, 3, args.size, args.size, device=args.device)

    torch_time, reference = measure(bundle, dummy, args.device, args.repeat)
    print(f"PyTorch   {torch_time * 1000:8.1f} ms / 次")

    backend = OrtVision(onnx_path)
    print(f"后端      {backend.describe()}")
    ort_time, actual = measure(backend, dummy, args.device, args.repeat)
    print(f"ONNX RT   {ort_time * 1000:8.1f} ms / 次")

    ref = reference.float().reshape(-1)
    got = actual.float().reshape(-1)
    similarity = torch.nn.functional.cosine_similarity(ref, got, dim=0).item()
    max_diff = (ref - got).abs().max().item()
    print(f"提速      {torch_time / ort_time:.2f}x（{args.device}）")
    print(f"一致性    余弦 {similarity:.6f} / 最大误差 {max_diff:.5f}")


if __name__ == "__main__":
    main()
