"""Find completed predictions of the requested best checkpoint for the tuning job."""

import argparse
import json
import sys
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import torch

from snn_nnunet.custom_full_validation import require_completed_training


def load_json(path):
    return json.loads(path.read_text())


def candidates(run, fold, subset):
    # Each tuning job retains the immutable checkpoint shared by its val and test.
    for parent in (fold / 'best_postprocessing', run / 'best_postprocessing'):
        for job in sorted(parent.glob('*'), reverse=True):
            yield job / subset, job / 'checkpoint_best.pth'
    folder = 'testing_periodic_best_patch' if subset == 'test' else 'validation_periodic_best_patch'
    for epoch in sorted((fold / folder).glob('epoch_*'), reverse=True):
        yield epoch, epoch / 'checkpoint_best_patch.pth'


def find_predictions(run, fold, checkpoint, subset):
    plans = load_json(fold.parent / 'plans.json')
    if subset == 'test':
        require_completed_training(fold, plans, True)
    fold_index = int(fold.name.removeprefix('fold_'))
    expected = set(load_json(run / 'data_partition.json')['partition']['folds'][fold_index][subset])
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    weights = state['network_weights']
    settings = {
        'subset': subset, 'precision': 'float32', 'tile_step_size': 0.5,
        'patch_size': plans['snn_config'].get('validation_patch_size', [128, 128, 128]),
        'gaussian_blending': True, 'mirroring': True,
        'mirroring_axes': list(state['inference_allowed_mirroring_axes']),
        'probability_threshold': 0.5, 'min_component_sizes_et_tc_wt': [161, 166, 50],
        'closing_radius': 1,
    }
    for directory, snapshot in candidates(run, fold, subset):
        summary = directory / 'summary.json'
        if not summary.is_file() or not snapshot.is_file():
            continue
        try:
            saved = load_json(summary)
            if saved['settings'] != settings:
                continue
            cases = [case['case'] for case in saved['cases']]
            if len(cases) != len(expected) or set(cases) != expected:
                continue
            other = torch.load(snapshot, map_location='cpu', weights_only=False)
            if other['current_epoch'] != state['current_epoch']:
                continue
            other_weights = other['network_weights']
            if weights.keys() != other_weights.keys() or not all(
                torch.equal(value, other_weights[name]) for name, value in weights.items()
            ):
                continue
            for case in cases:
                with ZipFile(directory / 'regions/raw' / f'{case}.npz') as archive:
                    if archive.getinfo('regions.npy').file_size == 0:
                        raise ValueError(f'Empty prediction for {case}')
        except (OSError, KeyError, ValueError, EOFError, BadZipFile) as error:
            print(f'Ignoring incomplete predictions in {directory}: {error}', file=sys.stderr)
            continue
        return directory
    return None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('subset', choices=('val', 'test'))
    args = parser.parse_args()
    directory = find_predictions(args.run, args.checkpoint.parent, args.checkpoint, args.subset)
    if directory is not None:
        print(directory.resolve())
