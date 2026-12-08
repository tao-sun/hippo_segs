"""One nnU-Net training worker per GPU, launched exclusively by Accelerate.

Preparation and final custom validation live in the parent CLI. Workers reuse
nnU-Net's DDP pipeline without calling its multiprocessing launcher again.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import timedelta
import os
from pathlib import Path
import traceback


def _run_training(argv=None):
    import torch
    import torch.distributed as dist

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-id', required=True)
    parser.add_argument('--fold', type=int, required=True)
    parser.add_argument('--continue-training', action='store_true')
    parser.add_argument('--save-probabilities', action='store_true')
    parser.add_argument('--skip-final-validation', action='store_true')
    args = parser.parse_args(argv)

    from snn_nnunet.cli import configure_runtime
    configure_runtime()
    from nnunetv2.run.run_training import get_trainer_from_args, maybe_load_checkpoint
    from snn_nnunet.cli import CONFIGURATION, PLANS, TRAINER

    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        # Full-fold validation can take hours while the other ranks wait.
        dist.init_process_group('nccl', timeout=timedelta(hours=48))
    try:
        trainer = get_trainer_from_args(
            args.dataset_id, CONFIGURATION, args.fold, TRAINER, PLANS,
            args.continue_training, device=torch.device('cuda', local_rank),
        )
        maybe_load_checkpoint(trainer, args.continue_training, False)
        trainer.run_training()
        if not args.skip_final_validation:
            trainer.perform_actual_validation(args.save_probabilities)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main(argv=None):
    # Redirect before importing the trainer: nnU-Net prints epoch summaries on
    # every rank even though only rank zero writes its persistent training log.
    rank = int(os.environ.get('RANK', os.environ.get('LOCAL_RANK', '0')))
    if rank == 0 or int(os.environ.get('WORLD_SIZE', '1')) == 1:
        return _run_training(argv)

    folder = Path(os.environ.get('nnUNet_results', 'logs24')) / 'worker_logs'
    folder.mkdir(parents=True, exist_ok=True)
    job = os.environ.get('SLURM_JOB_ID', str(os.getpid()))
    prefix = folder / f'job_{job}_rank{rank}'
    with (Path(str(prefix) + '.out').open('a', buffering=1) as stdout,
          Path(str(prefix) + '.err').open('a', buffering=1) as stderr,
          redirect_stdout(stdout), redirect_stderr(stderr)):
        try:
            return _run_training(argv)
        except Exception:
            # Print here, before streams are restored, and keep a failing exit
            # code so Accelerate still detects and terminates a failed worker.
            traceback.print_exc()
            raise SystemExit(1)


if __name__ == '__main__':
    main()
