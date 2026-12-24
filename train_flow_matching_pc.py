"""Train point-conditioned flow matching with frozen VAE encoders.

VecSet point tokens and noisy wireframe tokens first use separate early
blocks. Shared joint attention updates both sets before predicting velocity
on the wireframe slots.
"""
import sys
from argparse import ArgumentParser
from math import ceil, isclose

import torch

from src.flow.flow import DiT
from src.flow.online_latent import OnlineWireframeLatent
from src.flow.validation import FlowValidation, validation_dataset
from src.dataset.dataset import WireframePCDataset
from src.trainer.trainer_flow import Trainer as MyTrainer
from src.utils.config import NestedDictToClass, load_config


def get(obj, name, default=None):
    return getattr(obj, name, default)


parser = ArgumentParser(description='Train point-conditioned flow matching (vecset + online latents).')
parser.add_argument('--config', type=str, default='src/configs/train_flow_matching_pc.yaml')
parser.add_argument('--resume-from', help='Full checkpoint path, overriding the configured resume input.')
program_args = parser.parse_args()

cfg = load_config(program_args.config)
if program_args.resume_from:
    cfg.update(resume_training=True, from_start=False)
    cfg['MODEL']['checkpoint_file_name'] = program_args.resume_from
args = NestedDictToClass(cfg)

isDebug = True if sys.gettrace() else False
if isDebug:
    args.use_wandb_tracking = False
    args.data.replication = 1
    args.batch_size = 2
    args.num_workers = 0
    args.num_gpus = 1

# ---------------------------------------------------------------- data
train_dataset = WireframePCDataset(
    wireframe_dir=get(args.data, 'train_wireframe_dir'),
    mesh_dir=get(args.data, 'train_mesh_dir'),
    mesh_relative_to=get(args.data, 'train_mesh_relative_to'),
    pc_dir=get(args.data, 'train_pc_dir'),
    file_list=get(args.data, 'train_file_list'),
    is_train=True,
    replication=args.data.replication,
    max_num_lines=get(args.model, 'max_curves_num', 128),
    point_num=args.data.point_num,
    augment=get(args.data, 'augment', True),
    use_partial_pc=get(args.data, 'use_partial_pc', False),
    pc_noise_level=get(args.data, 'pc_noise_level', 0.01),
)

validation = None
if get(args.data, 'val_file_list') or get(args.data, 'val_wireframe_dir'):
    validation = FlowValidation(
        validation_dataset(args.data, get(args.model, 'max_curves_num', 128)),
        batch_size=get(args.data, 'val_batch_size', args.batch_size),
        seed=get(args.data, 'val_seed', 42),
    )

# ---------------------------------------------------------------- model
model = DiT.from_config(args.model)

init_from = get(args.model, 'init_from', '')
if init_from and not args.resume_training:
    ckpt = torch.load(init_from, map_location='cpu')
    state = ckpt.get('model', ckpt)
    loaded = model.load_initial_weights(state)
    print(f'[init] reused {loaded}/{len(state)} tensors from {init_from}')
    del ckpt, state

# ---------------------------------------------------------------- frozen encoders
curve_vae_args = NestedDictToClass(load_config(args.curve_vae_config))
wireframe_vae_args = NestedDictToClass(load_config(args.wireframe_vae_config))
latent_encoder = OnlineWireframeLatent(curve_vae_args, wireframe_vae_args, sample_posterior=True)

# ---------------------------------------------------------------- train
batch_size = args.batch_size
num_gpus = args.num_gpus
num_step_per_epoch = max(1, int(len(train_dataset) / (batch_size * num_gpus)))
num_train_steps = get(args, 'max_steps')
if num_train_steps is None:
    num_train_steps = args.epochs * num_step_per_epoch
elif not isinstance(num_train_steps, int) or num_train_steps < 1:
    parser.error('max_steps must be a positive absolute optimizer step')
cfg['epochs'] = ceil(num_train_steps / num_step_per_epoch)
schedule = cfg.get('SCHEDULE', {})
if schedule.get('start_step', 0) and (not args.resume_training or args.from_start):
    parser.error('A nonzero schedule start requires resuming the optimizer')

save_steps = get(args, 'save_every_step')
if save_steps is not None and (type(save_steps) is not int or save_steps <= 0):
    parser.error('save_every_step must be a positive number of optimizer steps')
save_epochs = get(args, 'save_every_epoch')
if save_steps is None and (not save_epochs or int(save_epochs * num_step_per_epoch) < 1):
    parser.error('Set a positive save_every_step or save_every_epoch')

trainer = MyTrainer(
    model,
    dataset=train_dataset,
    validation_fn=validation,
    validate_boundaries=get(args, 'validate_boundaries', False),
    num_train_steps=num_train_steps,
    scheduler_kwargs=dict(num_train_steps=num_train_steps, **schedule),
    batch_size=batch_size,
    num_workers=args.num_workers,
    num_step_per_epoch=num_step_per_epoch,
    grad_accum_every=args.grad_accum_every,
    learning_rate=args.lr,
    max_grad_norm=args.max_grad_norm,
    accelerator_kwargs=dict(cpu=False, step_scheduler_with_optimizer=False),
    log_every_step=args.log_every_step,
    use_wandb_tracking=args.use_wandb_tracking,
    checkpoint_folder=args.model.checkpoint_folder,
    checkpoint_every_step=save_steps or int(save_epochs * num_step_per_epoch),
    checkpoint_by_step=save_steps is not None,
    checkpoint_unit_steps=num_step_per_epoch if save_steps is None and
        float(save_epochs).is_integer() else None,
    resume_training=args.resume_training,
    checkpoint_file_name=args.model.checkpoint_file_name,
    from_start=args.from_start,
    val_every_step=int(args.val_every_epoch * num_step_per_epoch),
    time_sampling=get(args, 'time_sampling', 'uniform'),
    latent_encoder=latent_encoder,
)

step = trainer.step.item()
if not schedule.get('start_step', 0) <= step < num_train_steps:
    raise ValueError(f'Checkpoint step {step} is outside the requested schedule')
if schedule:
    lr_scheduler = trainer.optimizer.scheduler.scheduler
    if lr_scheduler.last_epoch != step or any(
        not isclose(group['lr'], base * lr_fn(step), rel_tol=1e-7)
        for group, base, lr_fn in zip(trainer.optimizer.optimizer.param_groups,
                                      lr_scheduler.base_lrs, lr_scheduler.lr_lambdas, strict=True)
    ):
        raise ValueError('Restored learning rate or step disagrees with the schedule')
trainer.print(f'Flow training from step {step} to {num_train_steps}, '
              f'{num_step_per_epoch} steps/epoch, validation={validation is not None}, '
              f'saving every {trainer.checkpoint_every_step} steps')
trainer.print(f'Flow time sampling={trainer.transport.time_sampling}, '
              f'embedding scale={model.t_embedder.time_scale}')
trainer(project=args.wandb_project_name, run=args.wandb_run_name, hps=cfg)
