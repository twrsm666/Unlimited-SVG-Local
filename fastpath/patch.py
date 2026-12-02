"""把视觉编码器替换成编译后的后端（ONNX Runtime / TensorRT）。

做法是改写 ``UnlimitedSVGModel.forward`` 中「全局视图」分支的那几行，
其余逻辑（token 拼接、masked_scatter、解码）完全保持原样，风险最小。
"""

import inspect
import sys

_START = "global_features_1 = sam_model(image_ori)"
_END = "global_local_features = torch.cat([global_features, self.view_seperator[None, :]], dim=0)"


def patch_vision(model, fast_vision):
    """让 model 的视觉编码走 fast_vision。

    fast_vision 需要接受 [1,3,S,S] 图像张量，返回 [g*(g+1)+1, hidden] 的 token 序列。
    """
    wrapper = getattr(model, "model", model)
    cls = type(wrapper)

    if getattr(cls, "_fast_vision_patched", False):
        wrapper._fast_vision = fast_vision
        return model

    source = inspect.getsource(cls.forward)
    lines = source.splitlines(keepends=True)

    start = next((i for i, line in enumerate(lines) if _START in line), -1)
    end = next((i for i, line in enumerate(lines) if _END in line), -1)
    if start < 0 or end < 0 or end < start:
        raise RuntimeError("模型前向结构与预期不符，无法注入加速后端（请检查模型版本）")

    indent = lines[start][: len(lines[start]) - len(lines[start].lstrip())]
    replaced = lines[:start] + [f"{indent}global_local_features = self._fast_vision(image_ori)\n"] + lines[end + 1:]

    module = sys.modules[cls.__module__]
    exec(compile("".join(replaced), f"<patched {cls.__name__}.forward>", "exec"), module.__dict__)

    cls.forward = module.__dict__["forward"]
    cls._fast_vision_patched = True
    wrapper._fast_vision = fast_vision
    return model


def unpatch_vision(model):
    """移除注入（仅用于测试对比）。"""
    wrapper = getattr(model, "model", model)
    cls = type(wrapper)
    if hasattr(wrapper, "_fast_vision"):
        delattr(wrapper, "_fast_vision")
    if getattr(cls, "_fast_vision_patched", False):
        raise RuntimeError("当前进程内已改写 forward，无法自动还原；请重启进程")
