"""ONNX Runtime 推理后端，自动在 TensorRT / CUDA / CPU 之间择优。"""

import numpy as np
import torch

PROVIDER_ORDER = [
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]


class OrtVision:
    """把 ONNX 视觉编码器包装成可直接替换 PyTorch 模块的可调用对象。

    输入输出与 VisionBundle 一致：
        image:  [1, 3, S, S] 的 torch.Tensor
        tokens: [g*(g+1)+1, hidden]
    """

    def __init__(self, onnx_path, providers=None, verbose=False):
        import onnxruntime as ort

        available = set(ort.get_available_providers())
        wanted = providers or PROVIDER_ORDER
        self.providers = [p for p in wanted if p in available]
        if not self.providers:
            raise RuntimeError(f"没有可用的 ONNX Runtime 执行器，已安装：{sorted(available)}")

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if verbose:
            options.log_severity_level = 1

        self.session = self._create_session(ort, onnx_path, options)
        self.input_name = self.session.get_inputs()[0].name
        self.shape = tuple(self.session.get_inputs()[0].shape)
        self.provider = self.session.get_providers()[0]
        self.last_seconds = 0.0

    def _create_session(self, ort, onnx_path, options):
        """逐级降级创建 session：TensorRT → CUDA → CPU。

        ONNX Runtime 遇到 TensorRT 库缺失时会连带丢弃 CUDA，这里逐个重试避免误降级。
        """
        errors = []
        for index in range(len(self.providers)):
            try:
                return ort.InferenceSession(
                    str(onnx_path), options, providers=self.providers[index:]
                )
            except Exception as exc:
                errors.append(f"{self.providers[index]}: {exc}")
        raise RuntimeError("所有执行器都不可用：\n" + "\n".join(errors))

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        array = image.detach().float().cpu().numpy()
        import time
        started = time.perf_counter()
        output = self.session.run(None, {self.input_name: array})[0]
        self.last_seconds = time.perf_counter() - started
        return torch.from_numpy(output).to(device=image.device, dtype=torch.bfloat16)

    def describe(self) -> str:
        return f"ONNX Runtime [{self.provider}] 输入 {self.shape}"
