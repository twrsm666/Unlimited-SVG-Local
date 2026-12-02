"""为 CUDA Graph 解码准备模型。

三处改造，全部通过改写源码实现，不改动原始权重文件：
1. ``UnlimitedSVGModel.forward`` 增加并透传 ``cache_position``
2. ``DeepseekV2Model.forward`` 把 ``cache_position`` 传给 decoder layer，并透传 4D mask
3. MoE 的 64 专家循环换成批量矩阵乘（decode 阶段形状固定，可被 CUDA Graph 捕获）
"""

from __future__ import annotations

import inspect
import re
import sys
import textwrap

import torch


def _rewrite(cls, transform, marker, tag):
    module = sys.modules[cls.__module__]
    source = textwrap.dedent(inspect.getsource(cls.forward))
    patched = transform(source)
    if marker not in patched:
        raise RuntimeError(f"{cls.__name__}.forward 改写失败：模型结构与预期不符")
    exec(compile(patched, tag, "exec"), module.__dict__)
    cls.forward = module.__dict__["forward"]


def patch_svg_forward(svg_cls):
    """UnlimitedSVGModel.forward：接受 cache_position 并传给父类。"""

    def transform(src):
        src = re.sub(
            r"(return_dict: Optional\[bool\] = None,)(\s*\)\s*->\s*Union\[Tuple, BaseModelOutputWithPast\]:)",
            r"\1\n        cache_position: Optional[torch.LongTensor] = None,\2",
            src, count=1,
        )
        return re.sub(r"(return_dict=return_dict)(\s*\))",
                      r"\1, cache_position=cache_position\2", src, count=1)

    _rewrite(svg_cls, transform, "cache_position=cache_position", "<svg-forward>")


def patch_decoder_forward(model_cls):
    """DeepseekV2Model.forward：向下传递 cache_position，并对 4D mask 直接透传。"""

    def transform(src):
        src = re.sub(r"(use_cache=use_cache,)(\s*\n\s*\))",
                     r"\1\n                    cache_position=cache_position,\2", src, count=1)
        return re.sub(
            r"(\n\s*)attention_mask = _prepare_4d_causal_attention_mask\(",
            r"\1attention_mask = attention_mask if (attention_mask is not None and attention_mask.dim() == 4) "
            r"else _prepare_4d_causal_attention_mask(",
            src, count=1,
        )

    _rewrite(model_cls, transform, "attention_mask.dim() == 4) else", "<decoder-forward>")


def _static_moe(self, x, topk_ids, topk_weight):
    """batch=1 的 MoE：索引 6 个专家权重做批量矩阵乘，避免 64 次分支与 CPU 同步。

    堆叠权重存 fp16（尾数比 bf16 多 3 位，精度更高且显存减半）。
    """
    if x.shape[0] != 1:
        return self._orig_infer(x, topk_ids, topk_weight)

    ids = topk_ids.view(-1)
    weight = topk_weight.view(-1)
    h = x.to(torch.float16).expand(ids.numel(), -1).unsqueeze(-1)
    act = self._act(torch.bmm(torch.index_select(self._gate_stack, 0, ids), h).squeeze(-1))
    up = torch.bmm(torch.index_select(self._up_stack, 0, ids), h).squeeze(-1)
    down = torch.bmm(torch.index_select(self._down_stack, 0, ids), (act * up).unsqueeze(-1)).squeeze(-1)
    return (down * weight.to(down.dtype).unsqueeze(-1)).sum(0, keepdim=True).to(x.dtype)


def patch_static_moe(wrapper, dtype=None):
    """堆叠专家权重并替换 moe_infer。

    返回被改造的层列表；每层额外占用 64×3×intermediate×hidden 的显存。
    """
    layers = []
    for layer in wrapper.layers:
        mlp = getattr(layer, "mlp", None)
        if hasattr(mlp, "experts") and len(getattr(mlp, "experts", [])) > 1 and not hasattr(mlp, "_gate_stack"):
            layers.append(mlp)
    if not layers:
        already = sum(1 for layer in wrapper.layers if hasattr(getattr(layer, "mlp", None), "_gate_stack"))
        if already:
            return already
        raise RuntimeError("未找到可改造的 MoE 层")

    for moe in layers:
        target = dtype or torch.float16
        moe._gate_stack = torch.stack([e.gate_proj.weight for e in moe.experts]).to(target).contiguous()
        moe._up_stack = torch.stack([e.up_proj.weight for e in moe.experts]).to(target).contiguous()
        moe._down_stack = torch.stack([e.down_proj.weight for e in moe.experts]).to(target).contiguous()
        moe._act = moe.experts[0].act_fn
        moe._orig_infer = moe.moe_infer
        moe.moe_infer = _static_moe.__get__(moe, type(moe))
    return len(layers)


def release_static_moe(wrapper):
    """释放堆叠副本，恢复原始 moe_infer。"""
    for layer in wrapper.layers:
        moe = getattr(layer, "mlp", None)
        if moe is None or not hasattr(moe, "_gate_stack"):
            continue
        for name in ("_gate_stack", "_up_stack", "_down_stack"):
            delattr(moe, name)
        if hasattr(moe, "_orig_infer"):
            moe.moe_infer = moe._orig_infer


def prepare_for_graph(model, static_moe=True):
    """完成图解码所需的改造。

    ``static_moe=False`` 只改写 forward，不堆叠专家权重——
    prefill 阶段仍用原始 MoE，避免和视觉编码的临时显存叠加导致 OOM。
    """
    wrapper = getattr(model, "model", model)
    if not getattr(type(wrapper), "_graph_ready", False):
        patch_svg_forward(type(wrapper))
        patch_decoder_forward(type(wrapper).__bases__[0])
        type(wrapper)._graph_ready = True
    if not static_moe:
        return 0
    return patch_static_moe(wrapper)
