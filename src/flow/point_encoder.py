"""VecSet point tokenizer for the independent point stream.

Learned or FPS queries pool Fourier-embedded points by cross-attention.
Wireframe tokens first interact with these tokens in the joint blocks.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange, repeat

from src.vae.modules import AttentionLayerFactory, PointEmbed


@torch.no_grad()
def farthest_point_sample(xyz: torch.Tensor, n_sample: int) -> torch.Tensor:
    """Farthest-point sampling, pure torch so no CUDA extension is required.

    Args:
        xyz: (B, N, 3)
        n_sample: number of points to keep
    Returns:
        (B, n_sample) long indices into N.
    """
    b, n, _ = xyz.shape
    if n_sample >= n:
        # Repeat as many times as necessary to match the CFG null token count.
        return torch.arange(n_sample, device=xyz.device).remainder(n).expand(b, -1)

    idx = torch.zeros(b, n_sample, dtype=torch.long, device=xyz.device)
    dist = torch.full((b, n), float("inf"), device=xyz.device)
    far = torch.randint(0, n, (b,), dtype=torch.long, device=xyz.device)
    batch = torch.arange(b, dtype=torch.long, device=xyz.device)
    for i in range(n_sample):
        idx[:, i] = far
        centroid = xyz[batch, far].unsqueeze(1)          # (B,1,3)
        d = torch.sum((xyz - centroid) ** 2, dim=-1)     # (B,N)
        dist = torch.minimum(dist, d)
        far = torch.max(dist, dim=-1).indices
    return idx


class VecSetPointEncoder(nn.Module):
    """Point cloud (B, N, 3|6) -> latent token set (B, num_latents, out_dim)."""

    def __init__(
        self,
        out_dim: int = 768,
        num_latents: int = 512,
        dim: int = 512,
        heads: int = 8,
        self_depth: int = 6,
        cross_depth: int = 1,
        use_normals: bool = True,
        query_mode: str = "fps",     # 'fps' | 'learned'
        point_embed_dim: int = 48,
    ):
        super().__init__()
        assert query_mode in ("fps", "learned"), query_mode
        self.num_latents = num_latents
        self.use_normals = use_normals
        self.query_mode = query_mode
        self.dim = dim

        other_dim = 3 if use_normals else 0
        # Points and queries get their own embedder: the queries are positions
        # only, while the points may also carry a normal.
        self.point_embed = PointEmbed(hidden_dim=point_embed_dim, dim=dim, other_dim=other_dim)
        if query_mode == "fps":
            self.query_embed = PointEmbed(hidden_dim=point_embed_dim, dim=dim)
        else:
            self.queries = nn.Parameter(torch.randn(num_latents, dim) * 0.02)

        factory = AttentionLayerFactory()
        self.cross_attn = factory.create_x_transformer_cross_attn_layer(
            dim=dim, heads=heads, depth=cross_depth
        )
        self.self_attn = factory.create_x_transformer_self_attn_layer(
            dim=dim, heads=heads, depth=self_depth
        ) if self_depth else nn.Identity()
        self.norm_out = nn.LayerNorm(dim)
        self.proj_out = nn.Linear(dim, out_dim)

    def forward(self, pc: torch.Tensor) -> torch.Tensor:
        """pc: (B, N, 3) or (B, N, 6) with xyz(+normal). Returns (B, M, out_dim)."""
        b, n, c = pc.shape
        xyz = pc[..., :3]
        feat = pc if (self.use_normals and c >= 6) else xyz
        if self.use_normals and c < 6:
            feat = torch.cat([xyz, torch.zeros_like(xyz)], dim=-1)

        tokens = self.point_embed(rearrange(feat, "b n c -> (b n) c"))
        tokens = rearrange(tokens, "(b n) d -> b n d", b=b)

        if self.query_mode == "fps":
            idx = farthest_point_sample(xyz, self.num_latents)
            q_xyz = torch.gather(xyz, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
            queries = self.query_embed(rearrange(q_xyz, "b m c -> (b m) c"))
            queries = rearrange(queries, "(b m) d -> b m d", b=b)
        else:
            queries = repeat(self.queries, "m d -> b m d", b=b)

        h = self.cross_attn(x=queries, context=tokens)
        h = self.self_attn(h)
        return self.proj_out(self.norm_out(h))
