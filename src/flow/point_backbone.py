"""Point-conditioned wireframe transformer.

The VecSet encoder already embeds XYZ and wireframe slots have learned positions.
The joint sequence needs no artificial ordering of the point tokens.
"""

import torch
from torch import nn
from torch.nn import functional as F
from timm.layers import SwiGLUPacked
from timm.models.vision_transformer import Attention


class HeadRMSNorm(nn.Module):
    """Per-head Q/K normalization, including on PyTorch versions before nn.RMSNorm."""

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + 1e-6)
        return (y * self.weight).to(x.dtype)


class ModulatedBlock(nn.Module):
    """Parallel attention and SwiGLU with one residual gate per stream."""

    def __init__(self, dim, heads, mlp_ratio):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, num_heads=heads, qkv_bias=True,
                              qk_norm=True, norm_layer=HeadRMSNorm)
        self.ff = SwiGLUPacked(dim, hidden_features=2 * int(dim * mlp_ratio), bias=False)

    def forward(self, streams, modulations):
        # An early block receives one stream. A joint block uses one softmax
        # across all tokens, then updates both streams for the following layer.
        inputs = []
        for x, (shift, scale, _) in zip(streams, modulations, strict=True):
            inputs.append(self.norm(x) * (1 + scale) + shift)
        z = inputs[0] if len(inputs) == 1 else torch.cat(inputs, dim=1)
        update = self.attn(z) + self.ff(z)
        parts = update.split([x.shape[1] for x in streams], dim=1)
        return tuple(x + gate * delta
                     for x, (_, _, gate), delta in zip(streams, modulations, parts, strict=True))


class PointConditionedBackbone(nn.Module):
    """Independent early stacks followed by shared blocks on [points, wireframe]."""

    def __init__(self, dim, heads, mlp_ratio, depth, num_early_layers):
        super().__init__()
        if not 0 < num_early_layers < depth:
            raise ValueError("VecSet requires 0 < num_early_layers < depth")

        def stack(count):
            return nn.ModuleList(ModulatedBlock(dim, heads, mlp_ratio) for _ in range(count))

        self.early_blocks = nn.ModuleDict({
            'points': stack(num_early_layers),
            'wireframe': stack(num_early_layers),
        })
        self.joint_blocks = stack(depth - num_early_layers)
        # Share the modulation across layers within a stage, separately for
        # each modality. The point stream always uses the clean timestep.
        self.early_modulations = nn.ModuleDict({
            name: nn.Linear(dim, 3 * dim, bias=False) for name in self.early_blocks
        })
        self.joint_modulations = nn.ModuleDict({
            name: nn.Linear(dim, 3 * dim, bias=False) for name in self.early_blocks
        })

    def forward(self, points, wireframe, clean_time, wire_time):
        streams, joint_mods = [], []
        for name, x, time in (('points', points, clean_time), ('wireframe', wireframe, wire_time)):
            time = F.silu(time).unsqueeze(1)
            early_mod = self.early_modulations[name](time).chunk(3, dim=-1)
            for block in self.early_blocks[name]:
                x, = block((x,), (early_mod,))
            streams.append(x)
            joint_mods.append(self.joint_modulations[name](time).chunk(3, dim=-1))
        for block in self.joint_blocks:
            streams = block(streams, joint_mods)
        return streams[1]
