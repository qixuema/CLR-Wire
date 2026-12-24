import os
import sys
from argparse import ArgumentParser
from math import ceil, isclose

import torch

# Import custom modules: model, dataset, trainer, and config utils
from src.vae.vae_wireframe import AutoencoderKLWireframe as MyModel
from src.dataset.dataset import WireframeDataset as MyDataset
from src.trainer.trainer_vae import Trainer as MyTrainer
from src.utils.config import NestedDictToClass, load_config

# Arguments
# Parse command-line arguments
parser = ArgumentParser(description='Train wireframe vae model.')
parser.add_argument('--config', type=str, 
                    default='src/configs/train_wireframe_vae.yaml', help='Path to config file.')
parser.add_argument('--curve_vae_config', required=False, type=str, 
                    default='src/configs/train_curve_vae.yaml', help='Path to config file.')
parser.add_argument('--max-steps', type=int, help='Stop at this absolute optimizer step, including resumed steps.')
parser.add_argument('--resume-from', help='Trainer checkpoint, absolute or relative to the checkpoint directory.')
parser.add_argument('--checkpoint-dir', help='Override the checkpoint output directory.')
program_args = parser.parse_args()

# Load and wrap config as attribute-accessible object
cfg = load_config(program_args.config)
if program_args.resume_from:
    cfg['resume_training'] = True
    cfg['from_start'] = False
    cfg['MODEL']['checkpoint_file_name'] = program_args.resume_from
if program_args.checkpoint_dir:
    cfg['MODEL']['checkpoint_folder'] = program_args.checkpoint_dir
if program_args.max_steps is not None:
    cfg['max_steps'] = program_args.max_steps
args = NestedDictToClass(cfg)

isDebug = True if sys.gettrace() else False

if isDebug:
    args.use_wandb_tracking = False
    args.batch_size = 1
    args.num_workers = 1

curve_vae_args = None
if args.data.dataset_type == 'curve':
    curve_vae_cfg = load_config(program_args.curve_vae_config)
    curve_vae_args = NestedDictToClass(curve_vae_cfg)

is_curve_latent = True if args.data.dataset_type == 'latent' else False

train_dataset = MyDataset(
    dataset_file_path = args.data.train_set_file_path,
    replication=args.data.replication,
    max_num_lines=args.model.max_curves_num,
    is_train=True,
    is_curve_latent=is_curve_latent,
    flow_augmentation=getattr(args.data, 'flow_augmentation', False),
)

val_dataset = None
if getattr(args.data, 'val_set_file_path', None):
    val_dataset = MyDataset(
        dataset_file_path=args.data.val_set_file_path,
        max_num_lines=args.model.max_curves_num,
        is_train=False,
        is_curve_latent=is_curve_latent
    )

model = MyModel(
    latent_channels=args.model.latent_channels,
    attn_encoder_depth=args.model.attn_encoder_depth,
    attn_decoder_self_depth=args.model.attn_decoder_self_depth,
    attn_decoder_cross_depth=args.model.attn_decoder_cross_depth,
    attn_dim=args.model.attn_dim,
    num_heads=args.model.num_heads,
    max_row_diff=args.model.max_row_diff,
    max_col_diff=args.model.max_col_diff,
    max_curves_num=args.model.max_curves_num,
    wireframe_latent_num=args.model.wireframe_latent_num,
    label_smoothing=args.label_smoothing,
    cls_loss_weight=args.model.cls_loss_weight,
    segment_loss_weight=args.model.segment_loss_weight,
    col_diff_loss_weight=args.model.col_diff_loss_weight,
    row_diff_loss_weight=args.model.row_diff_loss_weight,
    curve_latent_loss_weight=args.model.curve_latent_loss_weight,
    kl_loss_weight=args.model.kl_loss_weight,
    curve_latent_embed_dim=args.model.curve_latent_embed_dim,
    use_mlp_predict=args.model.use_mlp_predict,
    use_latent_pos_emb=args.model.use_latent_pos_emb,
    input_is_curve_latent=is_curve_latent,
    curve_vae_args=curve_vae_args,
)


init_from = getattr(args.model, 'init_from', None)
if init_from and not args.resume_training:
    # Released WireframeVAE weights omit the separately loaded frozen CurveVAE.
    weights = torch.load(init_from, map_location='cpu', weights_only=True)
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if unexpected or any(not name.startswith('curve_vae_encoder.') for name in missing):
        raise ValueError(f'Incompatible WireframeVAE weights: missing={missing}, unexpected={unexpected}')
    print(f'Initialized WireframeVAE from {init_from} ({len(weights)} tensors)')
    del weights

epochs = args.epochs
batch_size = args.batch_size
world_size = int(os.environ.get('WORLD_SIZE', '1'))
effective_batch = batch_size * world_size * args.grad_accum_every
num_step_per_epoch = ceil(len(train_dataset) / effective_batch)
schedule_steps = epochs * num_step_per_epoch
num_train_steps = min(schedule_steps, getattr(args, 'max_steps', schedule_steps))
if num_train_steps < 1:
    parser.error('Training requires at least one optimizer step')
schedule = cfg.get('SCHEDULE', {})
if schedule.get('start_step', 0) and (not args.resume_training or args.from_start):
    parser.error('A nonzero schedule start requires resuming the optimizer')
print(f'Effective batch {effective_batch}, steps per epoch {num_step_per_epoch}, '
      f'stop at step {num_train_steps}, validation={val_dataset is not None}')

trainer = MyTrainer(
    model,
    dataset = train_dataset,
    val_dataset = val_dataset,
    num_train_steps = num_train_steps,
    scheduler_kwargs = dict(num_train_steps=schedule_steps, **schedule),
    batch_size = batch_size,
    num_workers = args.num_workers,
    num_step_per_epoch = num_step_per_epoch,
    grad_accum_every = args.grad_accum_every,
    learning_rate = args.lr,
    max_grad_norm = args.max_grad_norm,
    accelerator_kwargs = dict(
        cpu = False,
        step_scheduler_with_optimizer=False
    ),
    log_every_step = args.log_every_step,
    use_wandb_tracking = args.use_wandb_tracking,
    checkpoint_folder = args.model.checkpoint_folder,
    checkpoint_every_step = max(1, int(args.save_every_epoch * num_step_per_epoch)),
    resume_training=args.resume_training,
    checkpoint_file_name=args.model.checkpoint_file_name,
    from_start=args.from_start,
    val_every_step=max(1, int(args.val_every_epoch * num_step_per_epoch)) if val_dataset is not None else 0,
)

if schedule:
    # LambdaLR restores the step and optimizer LR, but uses the new schedule
    # function. Check the first update for a discontinuity before training.
    step = trainer.step.item()
    if not schedule.get('start_step', 0) <= step < num_train_steps:
        raise ValueError(f'Checkpoint step {step} is outside the requested schedule')
    lr_scheduler = trainer.optimizer.scheduler.scheduler
    if lr_scheduler.last_epoch != step or any(
        not isclose(group['lr'], base * lr_fn(step), rel_tol=1e-7)
        for group, base, lr_fn in zip(trainer.optimizer.optimizer.param_groups,
                                      lr_scheduler.base_lrs, lr_scheduler.lr_lambdas, strict=True)
    ):
        raise ValueError('Restored learning rate or step disagrees with the schedule')
    trainer.print(f'WireframeVAE training from step {step} to {num_train_steps}, schedule={schedule}')

trainer(project=args.wandb_project_name, run=args.wandb_run_name, hps=cfg)
