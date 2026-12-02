"""命令行入口（可选，图形界面见 app_gui.py）。

Usage:
    python infer_svg.py image1.png [image2.jpg ...]
    python infer_svg.py images/*.png --max-new-tokens 12000 --temperature 0.6
"""

import argparse
import sys
from pathlib import Path

from svg_engine import SvgEngine, app_root


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    root = app_root()
    parser = argparse.ArgumentParser(description="baidu/Unlimited-SVG 本地推理")
    parser.add_argument("images", nargs="+", help="输入图片路径")
    parser.add_argument("--model-dir", default=str(root / "model"))
    parser.add_argument("--out-dir", default=str(root / "out"))
    parser.add_argument("--max-new-tokens", type=int, default=30000)
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="0 = 贪心解码；二次元插画推荐 0.5-0.6；自然照片可尝试 0.5-0.8")
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--fit", choices=["pad", "crop"], default="pad",
                        help="pad = 完整保留并恢复原图比例；crop = 居中裁方，会永久丢弃边缘")
    parser.add_argument("--graph", action="store_true", help="启用 CUDA Graph 解码（约 5 倍）")
    parser.add_argument("--prompt", default="<image> SVG:")
    args = parser.parse_args()

    engine = SvgEngine(model_dir=args.model_dir, log=lambda msg: print(msg, flush=True))
    engine.load()
    engine.use_graph = args.graph

    for image_path in args.images:
        image_path = Path(image_path)
        if not image_path.is_file():
            print(f"[skip] 找不到文件：{image_path}")
            continue
        print(f"\n=== {image_path.name} ===")
        result = engine.convert(
            image_path, args.out_dir, temperature=args.temperature,
            max_new_tokens=args.max_new_tokens, size=args.size, prompt=args.prompt, fit_mode=args.fit,
            on_progress=lambda n, speed: print(f"\r[gen] {n} tokens | {speed:.1f} tok/s", end="", flush=True),
        )
        print(f"\n[ok] {result['seconds']:.1f}s, {result['chars']} 字符, 峰值显存 {result['vram']:.2f} GB")
        if result["svg"]:
            print(f"[save] {result['svg']}")

    print("\ndone.")


if __name__ == "__main__":
    main()
