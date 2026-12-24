"""Full-split, repeatable velocity loss on clean paired point conditions."""
from contextlib import contextmanager

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset.dataset import WireframePCDataset


def validation_dataset(data, max_num_lines=128):
    return WireframePCDataset(
        file_list=getattr(data, 'val_file_list', None),
        wireframe_dir=getattr(data, 'val_wireframe_dir', None),
        mesh_dir=getattr(data, 'val_mesh_dir', None),
        mesh_relative_to=getattr(data, 'val_mesh_relative_to', None),
        pc_dir=getattr(data, 'val_pc_dir', None),
        max_num_lines=max_num_lines, is_train=False, augment=False,
        point_num=data.point_num, use_partial_pc=getattr(data, 'use_partial_pc', False),
    )


@contextmanager
def fixed_draws(seed, device):
    """Do not advance the training RNG when only rank zero runs validation."""
    state = np.random.get_state()
    devices = [device] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        try:
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            yield
        finally:
            np.random.set_state(state)


class FlowValidation:
    """Cache only validation inputs in host RAM. The VAE stays frozen."""
    def __init__(self, dataset, batch_size, seed):
        self.loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                 num_workers=0, drop_last=False)
        self.seed = seed
        self.batches = None

    def __call__(self, trainer):
        if self.batches is None:
            self.prepare(trainer.latent_encoder, trainer.device)
        return self.evaluate(trainer.ema.ema_model, trainer.transport, trainer.device)

    @torch.inference_mode()
    def prepare(self, encoder, device):
        batches = []
        with fixed_draws(self.seed, device):
            for batch in self.loader:
                z = encoder(batch['xs'].to(device), batch['flag_diffs'].to(device))
                batches.append((z.cpu(), batch['context']))
        self.batches = batches

    @torch.inference_mode()
    def evaluate(self, model, transport, device):
        if self.batches is None:
            raise RuntimeError('Validation inputs have not been encoded')
        losses = []
        model.eval()
        with fixed_draws(self.seed + 1, device):
            for z, points in self.batches:
                result = transport.training_losses(model, z.to(device), {'context': points.to(device)})
                losses.append(result['loss'].reshape(-1))
        values = torch.cat(losses)
        if len(values) != len(self.loader.dataset) or not torch.isfinite(values).all():
            raise ValueError('Incomplete or non-finite validation loss')
        return values.double().mean().item()
