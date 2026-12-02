"""SAM 全局注意力的分块计算补丁。

原始实现把分解的相对位置偏置相加成 [B, heads, q, k] 的完整矩阵，
2048 输入时是 [1,12,16384,16384] ≈ 6.4 GB，直接把显存打满。

分块后每块只构造 [1,12,chunk,16384]，峰值随 chunk 线性下降，计算结果不变。
"""

from __future__ import annotations

import inspect
import re
import sys
import textwrap

_PATTERN = re.compile(
    r"attn_bias = \(rel_h \+ rel_w\)\.view\([^\n]*\)\n"
    r"(\s*)x = torch\.nn\.functional\.scaled_dot_product_attention\(q, k, v, attn_mask=attn_bias\)"
)


def patch_sam_attention(sam_model, chunk=1024):
    """把 SAM 的全局注意力改成分块计算，返回是否成功。"""
    try:
        attn = sam_model.blocks[0].attn
    except Exception:
        return False
    cls = type(attn)
    if getattr(cls, "_chunked_attn", False):
        return True

    source = textwrap.dedent(inspect.getsource(cls.forward))
    match = _PATTERN.search(source)
    if not match:
        return False

    indent = match.group(1)
    replacement = (
        f"rel_h = rel_h.view(B, self.num_heads, rel_h.size(1), rel_h.size(2), rel_h.size(3))\n"
        f"{indent}rel_w = rel_w.view(B, self.num_heads, rel_w.size(1), rel_w.size(2), rel_w.size(3))\n"
        f"{indent}_chunk = {int(chunk)}\n"
        f"{indent}_outs = []\n"
        f"{indent}for _i in range(0, q.size(2), _chunk):\n"
        f"{indent}    _rh = rel_h[:, :, _i:_i + _chunk]\n"
        f"{indent}    _rw = rel_w[:, :, _i:_i + _chunk]\n"
        f"{indent}    _bias = (_rh + _rw).view(B, self.num_heads, _rh.size(2), _rh.size(3) * _rw.size(4))\n"
        f"{indent}    _outs.append(torch.nn.functional.scaled_dot_product_attention(\n"
        f"{indent}        q[:, :, _i:_i + _chunk], k, v, attn_mask=_bias))\n"
        f"{indent}x = torch.cat(_outs, dim=2)"
    )

    # 原始实现里 rel_h/rel_w 的 view 在 attn_bias 之前，这里整体替换
    patched = re.sub(
        r"(\s*)rel_h = rel_h\.view\([^\n]*\)\n"
        r"\s*rel_w = rel_w\.view\([^\n]*\)\n"
        r"\s*attn_bias = \(rel_h \+ rel_w\)[^\n]*\n"
        r"\s*x = torch\.nn\.functional\.scaled_dot_product_attention\(q, k, v, attn_mask=attn_bias\)",
        f"\n{indent}{replacement}",
        source, count=1,
    )
    if "attn_mask=_bias" not in patched:
        return False

    module = sys.modules[cls.__module__]
    exec(compile(patched, f"<chunked {cls.__name__}.forward>", "exec"), module.__dict__)
    cls.forward = module.__dict__["forward"]
    cls._chunked_attn = True
    return True
