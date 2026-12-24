"""Compute wireframe latents on the fly during flow-matching training.

The released pipeline trains flow matching on latents dumped to disk ahead of
time, which forces a preprocessing pass per augmentation (the original data used
8 of them, named `{uuid}_{aug}`) and freezes the KL sample at dump time.

This module folds both VAE encoders into the training step instead:

    raw curves --CurveVAE.encode--> curve latent mu
    (segments, curve mu) --WireframeVAE.encode--> posterior -> z ~ N(mu, std)

Both encoders are frozen and in eval mode, so this is pure forward compute, and
it buys three things: augmentation becomes unlimited and continuous instead of
8 discrete variants, every epoch draws a fresh KL sample rather than reusing one
frozen draw, and there is no latent cache to rebuild when either VAE changes.

The cost is the extra forward pass per step. With both encoders in no_grad and
under autocast that is small next to the DiT's own backward.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

from src.utils.torch_tools import set_module_requires_grad_
from src.vae.vae_curve import AutoencoderKL1DFastEncode
from src.vae.vae_wireframe import AutoencoderKLWireframeFastEncode


def _load_state(model, path, label):
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "model" in ckpt and not any(
        k.startswith(("encoder", "quant")) for k in ckpt
    ):
        ckpt = ckpt["model"]
    missing, unexpected = model.load_state_dict(ckpt, strict=False)
    enc_missing = [k for k in missing if k.startswith(("encoder", "quant"))]
    if enc_missing:
        raise RuntimeError(
            f"{label}: checkpoint {path} is missing encoder weights: {enc_missing[:8]}"
        )
    print(f"[online_latent] loaded {label} from {path} "
          f"({len(missing)} missing / {len(unexpected)} unexpected, encoder complete)")
    return model


class OnlineWireframeLatent(nn.Module):
    """Frozen CurveVAE + WireframeVAE encoders -> sampled wireframe latent.

    Call with the raw batch the wireframe dataset yields and get back
    (B, latent_num, latent_channels), the tensor the DiT trains on.
    """

    def __init__(self, curve_vae_args, wireframe_vae_args, sample_posterior: bool = True):
        super().__init__()
        self.sample_posterior = sample_posterior

        cm = curve_vae_args.model
        curve = AutoencoderKL1DFastEncode(
            in_channels=cm.in_channels,
            down_block_types=cm.down_block_types,
            block_out_channels=cm.block_out_channels,
            layers_per_block=cm.layers_per_block,
            act_fn=cm.act_fn,
            latent_channels=cm.latent_channels,
            norm_num_groups=cm.norm_num_groups,
            sample_points_num=cm.sample_points_num,
        )
        self.curve_encoder = _load_state(
            curve, f"{cm.checkpoint_folder}/{cm.checkpoint_file_name}", "CurveVAE")

        wm = wireframe_vae_args.model
        wire = AutoencoderKLWireframeFastEncode(
            latent_channels=wm.latent_channels,
            max_col_diff=wm.max_col_diff,
            max_row_diff=wm.max_row_diff,
            attn_encoder_depth=wm.attn_encoder_depth,
            attn_dim=wm.attn_dim,
            num_heads=wm.num_heads,
            max_curves_num=wm.max_curves_num,
            wireframe_latent_num=wm.wireframe_latent_num,
            curve_latent_embed_dim=wm.curve_latent_embed_dim,
        )
        self.wireframe_encoder = _load_state(
            wire, f"{wm.checkpoint_folder}/{wm.checkpoint_file_name}", "WireframeVAE")

        for m in (self.curve_encoder, self.wireframe_encoder):
            m.eval()
            set_module_requires_grad_(m, False)

    def train(self, mode: bool = True):
        """Stay in eval mode: these encoders are frozen teachers, not students."""
        super().train(mode)
        self.curve_encoder.eval()
        self.wireframe_encoder.eval()
        return self

    @torch.no_grad()
    def forward(self, xs: torch.Tensor, flag_diffs: torch.Tensor,
                generator: torch.Generator | None = None) -> torch.Tensor:
        """xs: (B, L, 6 + n_pts*3) raw segments + normalized curve points.

        Returns (B, latent_num, latent_channels).
        """
        n_lines = xs.shape[1]

        # Run the frozen encoders in fp32 even when the trainer is in mixed
        # precision: the latent they emit is the regression target for every
        # step, so a half-precision wobble here is noise injected into the
        # labels, not just the activations.
        with torch.autocast(device_type=xs.device.type, enabled=False):
            return self._encode(xs.float(), flag_diffs, n_lines, generator)

    def _encode(self, xs, flag_diffs, n_lines, generator):
        curves = rearrange(xs[..., 6:], "b l (np c) -> (b l) np c", c=3)
        mu, std = self.curve_encoder(curves, return_std=True)
        # (B*L, c, n) -> (B*L, n, c); the wireframe encoder reads mu only, but
        # the layout must match the cached format: (block=[mu,std], n, c).
        mu = rearrange(mu, "bl c n -> bl n c")
        std = rearrange(std, "bl c n -> bl n c")
        curve_latent = rearrange(
            torch.stack([mu, std], dim=1), "(b l) k n c -> b l (k n c)", l=n_lines
        )

        xs_latent = torch.cat([xs[..., :6], curve_latent], dim=-1)

        posterior: DiagonalGaussianDistribution = self.wireframe_encoder.encode(
            xs=xs_latent[..., :18], flag_diffs=flag_diffs
        ).latent_dist

        z = posterior.sample(generator=generator) if self.sample_posterior else posterior.mode()
        # encoder emits (B, C, N); the DiT wants tokens-last
        return rearrange(z, "b c n -> b n c")
