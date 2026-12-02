"""CUDA Graph 解码器：静态 KV cache + 单步图捕获 + 循环采样。

用法：
    decoder = GraphDecoder(model, tokenizer, max_len=16384)
    output_ids = decoder.run(input_ids, images, images_seq_mask, images_spatial_crop,
                             max_new_tokens=30000, eos_token_id=1)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fastpath.model_patch import prepare_for_graph

NEG = torch.finfo(torch.bfloat16).min


class GraphDecoder:
    """把单步 decode 录制成 CUDA Graph，循环回放并采样。"""

    def __init__(self, model, tokenizer, max_len=16384, log=None):
        self.model = model
        self.wrapper = model.model
        self.tokenizer = tokenizer
        self.max_len = int(max_len)
        self.log = log or (lambda message: None)

        self.cache = None
        self.graph = None
        self._cursor = [0]
        self._captured = False
        self._moe_ready = False

        self.input_buf = None
        self.pos_buf = None
        self.pos_ids_buf = None
        self.mask_buf = None
        self.seq_mask_buf = None
        self.spatial_buf = None
        self.blank = None
        self.out = None
        self.prompt_len = 0

    # ---------- 初始化 ----------
    def prepare(self):
        if self.cache is not None:
            return
        from transformers import StaticCache

        prepare_for_graph(self.model, static_moe=False)
        self.log("CUDA Graph：已改写 forward，专家权重推迟到 prefill 之后堆叠")

        self.cache = StaticCache(
            config=self.model.config, batch_size=1, max_cache_len=self.max_len,
            device="cuda", dtype=torch.bfloat16,
        )
        # StaticCache.get_seq_length 会读 GPU 张量并同步，改用 Python 计数器
        self.cache.get_seq_length = lambda layer_idx=0: self._cursor[0]

        self.input_buf = torch.zeros(1, 1, dtype=torch.long, device="cuda")
        self.pos_buf = torch.zeros(1, dtype=torch.long, device="cuda")
        self.pos_ids_buf = torch.zeros(1, 1, dtype=torch.long, device="cuda")
        self.mask_buf = torch.full((1, 1, 1, self.max_len), NEG, device="cuda", dtype=torch.bfloat16)
        self.seq_mask_buf = torch.zeros(1, 1, dtype=torch.bool, device="cuda")
        self.spatial_buf = torch.tensor([[1, 1]], device="cuda")
        self.blank = torch.zeros(1, 3, 64, 64, device="cuda", dtype=torch.bfloat16)

        self.log(f"静态缓存 {self.max_len} 位置，显存 {torch.cuda.memory_allocated() / 2**30:.2f} GB")

    def _ensure_static_moe(self):
        """prefill 结束后再堆叠专家权重，避免与视觉编码的临时显存叠加。"""
        if self._moe_ready:
            return
        from fastpath.model_patch import patch_static_moe

        torch.cuda.empty_cache()
        layers = patch_static_moe(self.wrapper)
        self.log(f"静态 MoE 就绪：{layers} 层，显存 {torch.cuda.memory_allocated() / 2**30:.2f} GB")
        self._moe_ready = True

    def _release_static_moe(self):
        """释放上一轮的专家堆叠。

        连续转换时，上一轮堆叠的 2.65 GB 会一直驻留，和这一轮视觉编码的
        临时峰值叠加，导致本来能跑通的尺寸反而 OOM。图引用了堆叠的显存地址，
        释放后必须重新捕获。
        """
        if not self._moe_ready:
            return
        import gc

        from fastpath.model_patch import release_static_moe

        release_static_moe(self.wrapper)
        self._moe_ready = False
        self._captured = False
        self.graph = None
        self.out = None
        gc.collect()
        torch.cuda.empty_cache()
        self.log(f"已释放上轮专家堆叠，显存 {torch.cuda.memory_allocated() / 2**30:.2f} GB")

    def _reset_cache(self):
        for tensor in self.cache.key_cache:
            tensor.zero_()
        for tensor in self.cache.value_cache:
            tensor.zero_()

    # ---------- prefill ----------
    def _prefill(self, input_ids, images, images_seq_mask, images_spatial_crop):
        length = input_ids.shape[1]
        self._reset_cache()
        self._cursor[0] = 0
        position = torch.arange(length, device="cuda")
        # StaticCache 的 key 长度恒为 max_len，mask 必须覆盖同样长度
        attention = torch.full((1, 1, length, self.max_len), NEG, device="cuda", dtype=torch.bfloat16)
        tril = torch.tril(torch.ones(length, length, dtype=torch.bool, device="cuda"))
        attention[0, 0, :, :length] = torch.where(tril, torch.zeros((), dtype=torch.bfloat16, device="cuda"),
                                                  torch.full((), NEG, dtype=torch.bfloat16, device="cuda"))
        with torch.inference_mode():
            out = self.wrapper(
                input_ids=input_ids, attention_mask=attention,
                position_ids=position.unsqueeze(0),
                images=images, images_seq_mask=images_seq_mask,
                images_spatial_crop=images_spatial_crop,
                past_key_values=self.cache, cache_position=position, use_cache=True,
            )
        self._cursor[0] = length
        return out

    def _logits(self, hidden):
        """最末位置的词表分布（fp32）。"""
        with torch.inference_mode():
            return self.model.lm_head(hidden[:, -1:]).float()[0, -1]

    # ---------- 图捕获 ----------
    def _capture(self, position):
        self.pos_ids_buf.fill_(position)
        self.pos_buf.fill_(position)
        self.input_buf.zero_()

        def step():
            return self.wrapper(
                input_ids=self.input_buf, attention_mask=self.mask_buf,
                position_ids=self.pos_ids_buf, images=[(self.blank, self.blank)],
                images_seq_mask=self.seq_mask_buf,
                images_spatial_crop=self.spatial_buf,
                past_key_values=self.cache, cache_position=self.pos_buf, use_cache=True,
            )

        with torch.inference_mode():
            for _ in range(3):
                step()
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = step()
        torch.cuda.synchronize()
        self._captured = True
        self.log("CUDA Graph 捕获完成")

    # ---------- 主循环 ----------
    def run(self, input_ids, images, images_seq_mask, images_spatial_crop,
            max_new_tokens=30000, eos_token_id=None, temperature=0.0,
            on_progress=None, progress_every=1):
        self.prepare()
        self._release_static_moe()
        prompt_len = int(input_ids.shape[1])
        if prompt_len + 2 > self.max_len:
            raise ValueError(f"提示词 {prompt_len} 超过静态缓存上限 {self.max_len}")

        budget = min(int(max_new_tokens), self.max_len - prompt_len - 1)
        eos = eos_token_id if eos_token_id is not None else self.tokenizer.eos_token_id
        started = time.time()

        out = self._prefill(input_ids, images, images_seq_mask, images_spatial_crop)
        token = self._sample(self._logits(out.last_hidden_state), temperature)
        generated = [token]

        # 视觉编码的临时显存已释放，此时再堆叠专家权重
        self._ensure_static_moe()

        # decode 阶段：先放行 prefill 区间，再逐位解锁
        self.mask_buf.fill_(NEG)
        self.mask_buf[0, 0, 0, :prompt_len] = 0

        if not self._captured:
            self._capture(prompt_len)

        position = prompt_len
        reason = "budget"
        for _ in range(budget - 1):
            if token == eos:
                reason = "eos"
                break
            self.mask_buf[0, 0, 0, position] = 0
            self.input_buf.fill_(token)
            self.pos_buf.fill_(position)
            self.pos_ids_buf.fill_(position)
            self.graph.replay()
            token = self._sample(self._logits(self.out.last_hidden_state), temperature)
            generated.append(token)
            position += 1
            done = len(generated)
            if on_progress is not None and done % progress_every == 0:
                on_progress(done, done / max(time.time() - started, 1e-6))

        self.last_stats = {
            "tokens": len(generated), "reason": reason, "budget": budget,
            "max_len": self.max_len, "prompt_len": prompt_len,
        }

        tail = torch.tensor([generated], dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, tail], dim=1)

    @staticmethod
    def _sample(logits, temperature):
        if temperature and temperature > 0:
            probs = torch.softmax(logits.float() / temperature, dim=-1)
            return int(torch.multinomial(probs, 1))
        return int(logits.argmax())

    def describe(self):
        return (f"CUDA Graph 解码：静态缓存 {self.max_len}，"
                f"图{'已捕获' if self._captured else '未捕获'}")
