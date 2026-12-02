"""导出 Unlimited-SVG 视觉编码器为 ONNX。

用法：
    python -m fastpath.export_onnx --size 2048
    python -m fastpath.export_onnx --size 1024 --device cuda

产物默认写入 fastpath/cache/vision_{size}.onnx，可被 ONNX Runtime / TensorRT 复用。
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastpath.vision_bundle import VisionBundle
from svg_engine import SvgEngine


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.reshape(-1).float()
    b = b.reshape(-1).float()
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


def main():
    parser = argparse.ArgumentParser(description="导出视觉编码器 ONNX")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--size", type=int, default=2048, help="处理尺寸，必须是 64 的倍数")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--out", default=None)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--skip-check", action="store_true", help="跳过 ONNX Runtime 数值校验")
    args = parser.parse_args()

    if args.size % 64:
        raise SystemExit(f"处理尺寸必须是 64 的倍数，收到 {args.size}")

    cache = Path(__file__).resolve().parent / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else cache / f"vision_{args.size}.onnx"

    engine = SvgEngine(model_dir=args.model_dir, log=lambda m: print(m, flush=True))
    engine.load(device=args.device, wrap_generate=False)

    bundle = VisionBundle(engine.model, args.size).to(args.device).float().eval()
    params = sum(p.numel() for p in bundle.parameters())
    print(f"视觉编码器参数量：{params / 1e6:.1f} M")

    dummy = torch.randn(1, 3, args.size, args.size, device=args.device)
    with torch.inference_mode():
        reference = bundle(dummy)
    print(f"参考输出形状：{tuple(reference.shape)}")

    started = time.time()
    torch.onnx.export(
        bundle, (dummy,), str(out_path),
        input_names=["image"], output_names=["tokens"],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"ONNX 导出完成：{out_path}（{out_path.stat().st_size / 1e6:.1f} MB，{time.time() - started:.1f}s）")

    import onnx
    onnx.checker.check_model(onnx.load(str(out_path)))
    print("ONNX 结构校验通过")

    if not args.skip_check:
        import numpy as np
        import onnxruntime as ort

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.device == "cuda" \
            else ["CPUExecutionProvider"]
        session = ort.InferenceSession(str(out_path), providers=providers)
        actual = session.run(None, {"image": dummy.cpu().numpy()})[0]
        sim = cosine(reference.cpu(), torch.from_numpy(actual))
        diff = float(torch.abs(reference.cpu() - torch.from_numpy(actual)).max())
        print(f"数值校验：余弦相似度 {sim:.6f}，最大绝对误差 {diff:.5f}")

    print("完成。下一步可运行：python -m fastpath.bench")


if __name__ == "__main__":
    main()
