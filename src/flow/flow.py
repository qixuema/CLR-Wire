import torch
import torch.nn as nn
from torch.nn import Module
import math
from timm.models.vision_transformer import Mlp, Attention

from src.flow.point_backbone import PointConditionedBackbone


def set_module_requires_grad_(
    module: Module,
    requires_grad: bool
):
    for param in module.parameters():
        param.requires_grad = requires_grad

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

#################################################################################
#               Embedding Layers for Timesteps and condition                    #
#################################################################################

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, output_size=None, frequency_embedding_size=256, time_scale=1.0):
        super().__init__()
        if not math.isfinite(time_scale) or time_scale <= 0:
            raise ValueError('Time embedding scale must be finite and positive')
        self.time_scale = time_scale
        if output_size is None:
            output_size = hidden_size
        
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, output_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000, time_scale=1.0):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        if time_scale == 1.0:
            # Preserve the original frequency calculation for existing checkpoints.
            freqs = torch.exp(
                -math.log(max_period) * torch.arange(half, dtype=torch.float32) / half
            ).to(device=t.device)
        else:
            freqs = float(max_period) ** (
                -torch.arange(half, device=t.device, dtype=torch.float32) / half
            )
        args = time_scale * t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size, time_scale=self.time_scale)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size, dropout_prob):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + use_cfg_embedding, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        embeddings = self.embedding_table(labels)
        return embeddings


#################################################################################
#                                 Core Block                                    #
#################################################################################

class Block(nn.Module):
    """Original SiT block for unconditional and global-vector conditioning."""

    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)

        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    """
    The final layer of SiT.
    """
    def __init__(self, hidden_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class DiT(nn.Module):
    """
    Diffusion model with a Transformer backbone.
    """
    def __init__(
        self,
        in_channels=16,
        hidden_size=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        learn_sigma=False,
        latent_num = 128,
        condition_on_points = False,
        use_pointnet = True,
        condition_on_img = False,
        use_dinov2 = False,
        point_encoder_type = 'pointnet',   # 'pointnet' | 'vecset'
        point_encoder_kwargs: dict = None,
        cond_drop_prob = 0.1,
        num_early_layers = None,
        time_embedding_scale = 1.0,
        **kwargs,
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.latent_num = latent_num
        self.cond_feature_dim = hidden_size
        self.x_embedder = nn.Linear(in_channels, hidden_size)
        

        self.t_embedder = TimestepEmbedder(hidden_size, output_size=hidden_size,
                                           time_scale=time_embedding_scale)
      
        self.pos_embed = nn.Parameter(torch.randn(latent_num, hidden_size))

        self.condition_on_img = condition_on_img
        self.condition_on_points = condition_on_points
        self.point_encoder_type = point_encoder_type
        self.cond_drop_prob = cond_drop_prob
        self.use_vecset = bool(condition_on_points and point_encoder_type == 'vecset')
        if self.use_vecset:
            if num_early_layers is None:
                num_early_layers = min(2, depth - 1)
            self.backbone = PointConditionedBackbone(hidden_size, num_heads, mlp_ratio, depth, num_early_layers)
        else:
            self.blocks = nn.ModuleList([
                Block(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
            ])

        self.final_layer = FinalLayer(hidden_size, self.out_channels)

        if self.use_vecset:
            from src.flow.point_encoder import VecSetPointEncoder
            pe_kwargs = dict(point_encoder_kwargs or {})
            pe_kwargs.setdefault('out_dim', hidden_size)
            if pe_kwargs['out_dim'] != hidden_size:
                raise ValueError('VecSet out_dim must equal the joint attention hidden_size')
            self.process_shape_latent = VecSetPointEncoder(**pe_kwargs)
            # Learned "no condition" token set, so classifier-free guidance has a
            # real unconditional branch rather than a cloud of zeros.
            self.null_context = nn.Parameter(
                torch.randn(1, self.process_shape_latent.num_latents, hidden_size) * 0.02
            )
        elif condition_on_img:
            self.use_dinov2 = use_dinov2
            if use_dinov2:
                img_latent_channels = 1024
                self.process_img_latent = Mlp(
                    in_features=img_latent_channels, 
                    hidden_features=1024,
                    out_features=self.cond_feature_dim,
                    act_layer=nn.SiLU, 
                    norm_layer=nn.LayerNorm,
                    drop=0.1
                )
            else:
                raise ValueError("Invalid condition_on_img mode")
            
        elif condition_on_points:
            self.use_pointnet = use_pointnet
            
            if use_pointnet:
                from src.pointnet2.pointnet2.models.pointnet2_msg_cls import PointNet2ClassificationMSG_WOPL
                args = {
                    "model.use_xyz": True,
                }
                self.process_shape_latent = PointNet2ClassificationMSG_WOPL(args)
            else:
                raise ValueError("Invalid condition_on_points mode")

        self.initialize_weights()

    @classmethod
    def from_config(cls, model):
        """Construct the same flow network for training and checkpoint inference."""
        point_type = getattr(model, 'point_encoder_type', 'pointnet')
        pe = getattr(model, 'point_encoder', None)
        # The released SiT has a 16-channel head despite its legacy YAML.
        vecset = model.condition_on_points and point_type == 'vecset'
        return cls(
            in_channels=model.in_channels, latent_num=model.latent_num,
            hidden_size=model.hidden_size, num_heads=model.num_heads,
            depth=model.depth, mlp_ratio=model.mlp_ratio,
            learn_sigma=vecset and getattr(model, 'learn_sigma', False),
            condition_on_points=model.condition_on_points,
            condition_on_img=getattr(model, 'condition_on_img', False),
            point_encoder_type=point_type,
            point_encoder_kwargs=vars(pe) if pe is not None else {},
            cond_drop_prob=getattr(model, 'cond_drop_prob', 0.1),
            num_early_layers=getattr(model, 'num_early_layers', None),
            time_embedding_scale=getattr(model, 'time_embedding_scale', 1.0),
        )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Older point checkpoints used a different module name. Match the
        # complete subtree, including when this model is nested inside an EMA.
        target = prefix + 'backbone.'
        if self.use_vecset and not any(k.startswith(target) for k in state_dict):
            roots = {k.partition('.early_blocks.')[0] for k in state_dict
                     if k.startswith(prefix) and '.early_blocks.' in k}
            if len(roots) == 1:
                source = roots.pop() + '.'
                names = self.backbone.state_dict().keys()
                if all(source + name in state_dict for name in names):
                    for name in names:
                        state_dict[target + name] = state_dict.pop(source + name)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def load_initial_weights(self, state):
        """Load a native state strictly or transfer compatible weights from unconditional SiT."""
        if not self.use_vecset or 'blocks.0.attn.qkv.weight' not in state:
            self.load_state_dict(state)
            return len(state)

        # Transfer only the input embeddings and projections. The serial SiT
        # MLPs, per-layer adaLN and velocity head are specific to the old
        # residual stream. Keep the new velocity head zero-initialized.
        early = len(self.backbone.early_blocks['wireframe'])
        depth = early + len(self.backbone.joint_blocks)
        source_blocks = {int(k.split('.')[1]) for k in state if k.startswith('blocks.')}
        if source_blocks != set(range(depth)) or 'null_context' in state:
            raise ValueError('Expected a matching-depth unconditional SiT checkpoint')
        transfer = {k: state[k] for k in self.state_dict()
                    if k.startswith(('x_embedder.', 't_embedder.', 'pos_embed'))}
        for i in range(depth):
            target = (f'backbone.early_blocks.wireframe.{i}' if i < early
                      else f'backbone.joint_blocks.{i - early}')
            for name in ('qkv.weight', 'qkv.bias', 'proj.weight', 'proj.bias'):
                transfer[f'{target}.attn.{name}'] = state[f'blocks.{i}.attn.{name}']
        self.load_state_dict(transfer, strict=False)
        return len(transfer)

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.bias, 0)    

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        if not self.use_vecset:
            for block in self.blocks:
                nn.init.zeros_(block.adaLN_modulation[-1].weight)
                nn.init.zeros_(block.adaLN_modulation[-1].bias)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def forward(self, x, t, context=None, context_tokens=None):
        """Predict wireframe velocity from [B, L, C] latents and optional cloud/tokens."""
        x = self.x_embedder(x) + self.pos_embed
        c = self.t_embedder(t)

        if self.use_vecset:
            if context_tokens is not None:
                points = context_tokens
            elif context is None:
                points = self.null_context.expand(x.shape[0], -1, -1)
            else:
                points = self.process_shape_latent(context)
                if self.training and self.cond_drop_prob > 0:
                    drop = torch.rand(x.shape[0], device=x.device) < self.cond_drop_prob
                    points = torch.where(drop[:, None, None], self.null_context.to(points.dtype), points)
            # In CLR-Wire's transport x(0) is noise and x(1) is clean data.
            clean_time = self.t_embedder(t.new_ones(1))
            x = self.backbone(points, x, clean_time, c)
        else:
            if self.condition_on_points:
                c = c + self.process_shape_latent(context)
            elif self.condition_on_img:
                c = c + self.process_img_latent(context)
            for block in self.blocks:
                x = block(x, c)

        x = self.final_layer(x, c)
        if self.learn_sigma:
            x, _ = x.chunk(2, dim=-1)

        return x

    def point_velocity(self, x, t, *, context_tokens, cfg_scale):
        """Use one fixed VecSet encoding throughout the entire sampling trajectory."""
        if cfg_scale == 1:
            return self(x, t, context_tokens=context_tokens)
        null = self.null_context.expand_as(context_tokens).to(context_tokens.dtype)
        cond, uncond = self(
            torch.cat([x, x]), torch.cat([t, t]),
            context_tokens=torch.cat([context_tokens, null]),
        ).chunk(2)
        return uncond + cfg_scale * (cond - uncond)

    def forward_with_cfg(self, x, t, context, cfg_scale):

        half = x[: len(x) // 2]

        if self.use_vecset:
            # Build an honest unconditional half: encode the cloud once, then
            # pair it with the learned null set. Passing the same context to
            # both halves would make cond_eps == uncond_eps and cfg a no-op.
            if context is not None:
                ctx = context[: len(context) // 2] if len(context) == len(x) else context
                cond_tokens = self.process_shape_latent(ctx)
            else:
                cond_tokens = self.null_context.expand(len(half), -1, -1)
            return self.point_velocity(half, t[:len(half)], context_tokens=cond_tokens,
                                       cfg_scale=cfg_scale)

        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, context)
        # For exact reproducibility reasons, we apply classifier-free guidance on only
        # three channels by default. The standard approach to cfg applies it to all channels.
        # This can be done by uncommenting the following line and commenting-out the line following that.
        # eps, rest = model_out[..., :self.in_channels], model_out[..., self.in_channels:]
        eps = model_out
        # eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        # eps = torch.cat([half_eps, half_eps], dim=0)
        # return torch.cat([eps, rest], dim=-1)
        return half_eps
