"""Evaluate completed EMA checkpoints of an existing run without touching training."""
import argparse
import json
from pathlib import Path
import time

import torch

from src.flow.flow import DiT
from src.flow.online_latent import OnlineWireframeLatent
from src.flow.validation import FlowValidation, validation_dataset
from src.transport import create_transport
from src.utils.config import NestedDictToClass, load_config


def load_ema(net, path, expected_step):
    # Read just the EMA parameter pages from the large optimizer checkpoint.
    ckpt = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if int(ckpt['step']) != expected_step or int(ckpt['ema']['step']) != expected_step:
        raise ValueError(f'Unexpected training or EMA step: {path}')
    net.load_state_dict({k.removeprefix('ema_model.'): v for k, v in ckpt['ema'].items()
                         if k.startswith('ema_model.')}, strict=True)


def evaluate(args):
    folder = args.run_dir.resolve()
    train = load_config(folder / 'train.yaml')
    val = load_config(args.config)['DATA']
    if train['DATA']['train_file_list'] != val['train_file_list']:
        raise ValueError('The validation split belongs to another training list')
    cfg = NestedDictToClass(train)
    data = NestedDictToClass(val)
    split = validation_dataset(data, getattr(cfg.model, 'max_curves_num', 128))
    if cfg.data.point_num != data.point_num or cfg.data.use_partial_pc != data.use_partial_pc:
        raise ValueError('Point sampling differs from the training run')
    evaluator = FlowValidation(split, data.val_batch_size, data.val_seed)
    n_train = len(json.loads(Path(cfg.data.train_file_list).read_text()))
    epoch_steps = max(1, n_train * cfg.data.replication // (cfg.batch_size * cfg.num_gpus))
    if cfg.val_every_epoch % cfg.save_every_epoch:
        raise ValueError('The validation interval must span complete saved checkpoints')
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.12, device)
    transport = create_transport(time_sampling=getattr(cfg, 'time_sampling', 'uniform'))
    encoder = OnlineWireframeLatent(NestedDictToClass(load_config(cfg.curve_vae_config)),
                                    NestedDictToClass(load_config(cfg.wireframe_vae_config))).eval().to(device)
    evaluator.prepare(encoder, device)
    del encoder
    net = DiT.from_config(cfg.model).eval().requires_grad_(False).to(device)
    print(f'Prepared {len(split)} validation samples, {epoch_steps} updates/epoch', flush=True)

    tracker = None
    if args.wandb_id:
        import wandb
        tracker = wandb.init(project=cfg.wandb_project_name, id=args.wandb_id, resume='allow',
                             name=cfg.wandb_run_name + '_val', job_type='validation',
                             config=dict(training_run=cfg.wandb_run_name, weights='EMA',
                                         val_size=len(split), val_seed=data.val_seed,
                                         val_batch_size=data.val_batch_size, epoch_steps=epoch_steps,
                                         val_every_epoch=cfg.val_every_epoch))
    results = folder / 'val.jsonl'
    completed = {}
    if results.exists():
        for line in results.read_text().splitlines():
            item = json.loads(line)
            completed[item['step']] = item
    for epoch in range(cfg.val_every_epoch, cfg.epochs + 1, cfg.val_every_epoch):
        step = epoch * epoch_steps
        path = Path(cfg.model.checkpoint_folder) / f'model-{epoch // cfg.save_every_epoch:02d}.pt'
        if step not in completed:
            # The trainer writes this line only after torch.save has returned.
            marker = f'checkpoint saved at {path}\n'
            while marker not in (folder / 'train.log').read_text():
                if not args.follow or (folder / 'train.exit').exists():
                    return
                time.sleep(20)
            load_ema(net, path, step)
            loss = evaluator.evaluate(net, transport, device)
            item = dict(epoch=epoch, step=step, val_loss=loss, val_samples=len(split))
            with results.open('a') as stream:
                stream.write(json.dumps(item, allow_nan=False) + '\n')
            print(time.strftime('%F %T'), item, flush=True)
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        else:
            item = completed[step]
        if tracker is not None and tracker.step <= step:
            # Explicit steps otherwise stay buffered until the next checkpoint.
            tracker.log(item, step=step, commit=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--follow', action='store_true')
    parser.add_argument('--wandb-id', help='Dedicated validation run ID, separate from the live trainer')
    evaluate(parser.parse_args())
