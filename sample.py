import os
import argparse
import logging
import math
from datetime import datetime

import torch
import numpy as np
from einops import rearrange

from src.dataset.mesh import sample_mesh
from src.flow.utils import parse_ode_args, parse_sde_args, parse_transport_args
from src.transport import create_transport
from src.transport.transport import Sampler
from src.utils.config import NestedDictToClass, load_config
from src.utils.helpers import setup_logging, generate_random_string
from sample.model_loader import load_flow, load_wireframe_vae, load_curve_vae
from sample.reconstruction import recon_and_save_wireframe_from_logits


logger = logging.getLogger(__name__)
setup_logging()


def point_input(args, point_num, device):
    if args.mesh:
        points = sample_mesh(args.mesh, point_num)
    else:
        points = np.load(args.point_cloud, allow_pickle=False)
    if (points.ndim != 2 or not len(points) or points.shape[1] not in (3, 6)
            or not np.isfinite(points).all()):
        raise ValueError("Expected a finite, nonempty [N, 3] or [N, 6] point cloud")
    return torch.as_tensor(points, dtype=torch.float32, device=device).unsqueeze(0)


def decode_and_save(zs, wireframe_model, curve_model, filenames, tgt_dir_path):
    if not torch.isfinite(zs).all():
        raise ValueError("Non-finite Flow sample")
    preds = wireframe_model(zs=zs)
    pred_curve_latent = preds['curve_latent']
    assert pred_curve_latent.shape[-1] == 12
    latent = rearrange(pred_curve_latent, "b n (d c) -> (b n) c d", d=4)
    curves = curve_model(z=latent).sample.detach().cpu().numpy()
    curves[:, :, 0] = [-1, 0, 0]
    curves[:, :, -1] = [1, 0, 0]
    return recon_and_save_wireframe_from_logits(
        recon_curve=True,
        pred_logits=preds,
        filenames=filenames,
        tgt_dir_path=tgt_dir_path,
        dec_curves=rearrange(curves, "(b n) c d -> b n d c", b=len(filenames)),
        check_valid=True,
        logger=logger,
        threshold=1e-3,
    )


@torch.no_grad()
def main(flow_args, wireframe_vae_args, curve_vae_args, mode_args):
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(mode_args.seed)
    np.random.seed(mode_args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cloud = None
    if flow_args.model.condition_on_points:
        cloud = point_input(mode_args, flow_args.data.point_num, device)

    root = mode_args.output_dir or flow_args.data.gen_path
    tgt_dir_path = os.path.join(root, datetime.now().strftime("%Y_%m%d_%H%M_%S_%f"))
    os.makedirs(tgt_dir_path)
    logger.info("Sampling %s %s, %d steps, shift %s, output %s", flow_args.sampling.mode,
                mode_args.sampling_method, mode_args.num_sampling_steps,
                getattr(mode_args, 'time_shift', 1.0), tgt_dir_path)
    flow_model = load_flow(flow_args, device, mode_args.flow_checkpoint)
    wireframe_model = load_wireframe_vae(wireframe_vae_args, model_type='de', device=device)
    curve_model = load_curve_vae(curve_vae_args, model_type='de', device=device)
    
    transport = create_transport(
        mode_args.path_type,
        mode_args.prediction,
        mode_args.loss_weight,
        mode_args.train_eps,
        mode_args.sample_eps
    )
    
    sampler = Sampler(transport)
    if flow_args.sampling.mode == "ODE":
        if mode_args.likelihood:
            assert mode_args.cfg_scale == 1, "Likelihood is incompatible with guidance"
            sample_fn = sampler.sample_ode_likelihood(
                sampling_method=mode_args.sampling_method,
                num_steps=mode_args.num_sampling_steps,
                atol=mode_args.atol,
                rtol=mode_args.rtol,
            )
        else:
            sample_fn = sampler.sample_ode(
                sampling_method=mode_args.sampling_method,
                num_steps=mode_args.num_sampling_steps,
                atol=mode_args.atol,
                rtol=mode_args.rtol,
                reverse=mode_args.reverse,
                shift=mode_args.time_shift,
            )
            
    elif flow_args.sampling.mode == "SDE":
        sample_fn = sampler.sample_sde(
            sampling_method=mode_args.sampling_method,
            diffusion_form=mode_args.diffusion_form,
            diffusion_norm=mode_args.diffusion_norm,
            last_step=mode_args.last_step,
            last_step_size=mode_args.last_step_size,
            num_steps=mode_args.num_sampling_steps,
        )

    bs = flow_args.sampling.batch_size
    velocity = flow_model.forward
    tokens = None
    if cloud is not None:
        # FPS starts at a random point. Reuse the same condition for every attempt.
        tokens = flow_model.process_shape_latent(cloud)
        velocity = flow_model.point_velocity
        np.save(os.path.join(tgt_dir_path, "condition.npy"), cloud[0].cpu().numpy())

    # Retries must not change the first noise draw of subsequent batches.
    retry_rng = None
    if mode_args.max_retries:
        retry_rng = torch.Generator(device=device).manual_seed(mode_args.seed + 1)

    for i in range(flow_args.sampling.iter_num):
        pending = generate_random_string(15, bs)
        for attempt in range(mode_args.max_retries + 1):
            n = len(pending)
            model_kwargs = dict(context=None)
            if tokens is not None:
                model_kwargs = dict(context_tokens=tokens.expand(n, -1, -1), cfg_scale=mode_args.cfg_scale)
            noise = torch.randn(n, flow_args.model.latent_num, flow_args.model.in_channels,
                                device=device, generator=retry_rng if attempt else None)
            zs = sample_fn(noise, velocity, **model_kwargs)[-1]
            saved = decode_and_save(zs, wireframe_model, curve_model, pending, tgt_dir_path)
            pending = [name for name in pending if not saved.get(name)]
            logger.info("Batch %d attempt %d saved %d/%d, total %d/%d",
                        i, attempt + 1, n - len(pending), n, bs - len(pending), bs)
            if not pending:
                break
        if pending:
            logger.warning("Batch %d skipped %d samples after %d attempts",
                           i, len(pending), mode_args.max_retries + 1)


def parse_args(argv=None):
    # Read the chosen config before registering solver-specific options.
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument('--flow_config', default="src/configs/train_flow_matching.yaml")
    config = config_parser.parse_known_args(argv)[0]
    flow = NestedDictToClass(load_config(config.flow_config))
    sampling = flow.sampling
    parser = argparse.ArgumentParser(description="Sample CLR-Wire latents and decode wireframes.",
                                     parents=[config_parser])
    parser.add_argument('--flow-checkpoint', help="Flow weights or a training checkpoint with EMA weights")
    parser.add_argument('--output-dir', help="Parent directory for this sampling run")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--point-cloud', help="Normalized [N, 6] XYZ + normals or [N, 3] XYZ .npy")
    inputs.add_argument('--mesh', help="Aligned mesh .npz for online point sampling")

    parser.add_argument('--curve_vae_config',
                        default=getattr(flow, 'curve_vae_config', 'src/configs/train_curve_vae.yaml'))
    parser.add_argument('--wireframe_vae_config',
                        default=getattr(flow, 'wireframe_vae_config', 'src/configs/train_wireframe_vae.yaml'))
    parser.add_argument('--cfg-scale', type=float, default=getattr(sampling, 'cfg_scale', 4.0))
    parser.add_argument('--num-sampling-steps', type=int, default=getattr(sampling, 'num_sampling_steps', 512))
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--max-retries', type=int,
                        default=getattr(sampling, 'max_retries', 3) if flow.model.condition_on_points else 0,
                        help="Extra noise draws per failed point-conditioned sample (default 3, 0 disables)")
    parse_transport_args(parser)
    if sampling.mode == 'ODE':
        parse_ode_args(parser)
        parser.add_argument('--time-shift', type=float, default=getattr(sampling, 'shift', 1.0),
                            help='Shift the ODE grid towards noise (>1) or data (<1). Use 1 for uniform steps.')
    elif sampling.mode == 'SDE':
        parse_sde_args(parser)
    else:
        parser.error(f"Unknown sampling mode {sampling.mode}")
    if hasattr(sampling, 'sampling_method'):
        parser.set_defaults(sampling_method=sampling.sampling_method)
    args = parser.parse_args(argv)
    if args.max_retries < 0:
        parser.error("--max-retries must be nonnegative")
    if args.max_retries and not flow.model.condition_on_points:
        parser.error("--max-retries requires a point-conditioned model")
    if args.num_sampling_steps < 1:
        parser.error("--num-sampling-steps must be positive")
    if sampling.mode == 'ODE' and (not math.isfinite(args.time_shift) or args.time_shift <= 0):
        parser.error("--time-shift must be finite and positive")
    if flow.model.condition_on_points and not (args.point_cloud or args.mesh):
        parser.error("The point-conditioned model requires --point-cloud or --mesh")
    if not flow.model.condition_on_points and (args.point_cloud or args.mesh):
        parser.error("Select a point-conditioned model with --flow_config")
    return flow, args


if __name__ == "__main__":
    flow, args = parse_args()
    main(flow, NestedDictToClass(load_config(args.wireframe_vae_config)),
         NestedDictToClass(load_config(args.curve_vae_config)), args)
