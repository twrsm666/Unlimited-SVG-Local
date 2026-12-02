"""把 Unlimited-SVG 的视觉编码器封装成可独立导出的模块。

原始推理中，视觉部分（SAM + CLIP + 投影层）只在 prefill 阶段运行一次，
输入形状固定、无动态控制流，是最适合编译加速的部分。
"""

import torch
import torch.nn as nn


class VisionBundle(nn.Module):
    """输入 [1, 3, S, S] 图像，输出 [g*(g+1)+1, hidden] 的视觉 token 序列。

    其中 g = S // 64，与模型内部 image token 的排布一致：
    每行 token 末尾追加一个 image_newline，序列最后追加 view_seperator。
    """

    def __init__(self, model, size: int):
        super().__init__()
        if size % 64:
            raise ValueError(f"处理尺寸必须是 64 的倍数，收到 {size}")
        m = getattr(model, "model", model)
        self.sam = m.sam_model
        self.clip = m.vision_model
        self.projector = m.projector
        self.image_newline = m.image_newline
        self.view_seperator = m.view_seperator
        self.grid = size // 64

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        local = self.sam(image)
        clip_out = self.clip(image, local)
        feats = torch.cat((clip_out[:, 1:], local.flatten(2).permute(0, 2, 1)), dim=-1)
        feats = self.projector(feats)

        dim = feats.shape[2]
        grid_feats = feats.view(self.grid, self.grid, dim)
        grid_feats = torch.cat(
            [grid_feats, self.image_newline[None, None, :].expand(self.grid, 1, dim)], dim=1
        )
        grid_feats = grid_feats.reshape(-1, dim)
        return torch.cat([grid_feats, self.view_seperator[None, :]], dim=0)
