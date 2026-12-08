"""Start an isolated SNN or stock nnU-Net training run from YAML."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
from typing import Any

import yaml


NATIVE_CONFIGURATIONS = {
    "unet2d": "2d",
    "unet3d": "3d_fullres",
}


def _integer(config: dict[str, Any], name: str, minimum: int, maximum: int) -> int:
    value = config.get(name)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer between {minimum} and {maximum}")
    return value


def _resolve_dataset_paths(config: dict[str, Any]) -> dict[str, Any]:
    if "dataset_paths" not in config:
        return config

    dataset_id = _integer(config, "dataset_id", 0, 999)
    profiles = config.pop("dataset_paths")
    if not isinstance(profiles, dict) or not profiles or any(type(key) is not int for key in profiles):
        raise ValueError("dataset_paths must be a nonempty mapping keyed by integer dataset IDs")
    if dataset_id not in profiles:
        raise ValueError(f"Unknown dataset_id {dataset_id} in dataset_paths; available IDs: {sorted(profiles)}")

    fields = {"data_partition", "run_dir"}
    selected = profiles[dataset_id]
    if not isinstance(selected, dict) or selected.keys() != fields or any(
            not isinstance(value, str) or not value.strip() for value in selected.values()):
        raise ValueError(f"dataset_paths.{dataset_id} must define nonempty data_partition and run_dir paths")
    if fields & config.keys():
        raise ValueError("Define data_partition and run_dir under dataset_paths when using dataset selection")

    config.update(selected)
    if '{convlstm_suffix}' in config['run_dir']:
        options = config['snn']['spiking_unet'].get('convlstm', {})
        suffix = '_convlstm' if options.get('enabled', False) else ''
        config['run_dir'] = config['run_dir'].replace('{convlstm_suffix}', suffix)
    return config


def _read_experiment(path: Path) -> dict[str, Any]:
    """Read YAML and resolve any mode or dataset-specific paths."""
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("The experiment file must contain a YAML mapping")
    if 'mode' not in config and 'modes' not in config:
        return _resolve_dataset_paths(config)
    if 'mode' not in config or 'modes' not in config:
        raise ValueError('Selectable configs require both mode and modes')
    mode, modes = config['mode'], config['modes']
    if not isinstance(mode, str) or not mode:
        raise ValueError('mode must be a nonempty string')
    if not isinstance(modes, dict) or not modes:
        raise ValueError('modes must be a nonempty mapping')
    if mode not in modes:
        raise ValueError(f'Unknown mode {mode!r}; available modes: {list(modes)}')
    selected = modes[mode]
    if not isinstance(selected, dict):
        raise ValueError(f'modes.{mode} must be a mapping')
    if {'mode', 'modes'} & selected.keys():
        raise ValueError(f'modes.{mode} cannot redefine mode or modes')

    def merge(common, overrides):
        result = deepcopy(common)
        for key, value in overrides.items():
            result[key] = (merge(result[key], value)
                           if key in result and isinstance(result[key], dict) and isinstance(value, dict)
                           else deepcopy(value))
        return result

    common = {key: value for key, value in config.items() if key not in ('mode', 'modes')}
    return _resolve_dataset_paths(merge(common, selected))


def _config(path: Path) -> dict[str, Any]:
    return _validate_experiment(_read_experiment(path))


def _validate_experiment(config: dict[str, Any]) -> dict[str, Any]:
    if config.get("family") not in {"unet2d", "unet3d", "snn"}:
        raise ValueError("family must be unet2d, unet3d, or snn")
    _integer(config, "dataset_id", 0, 999)
    _integer(config, "fold", 0, 4)
    _integer(config, "gpus", 1, 64)
    if os.environ.get("SLURM_JOB_ID"):
        import torch

        allocated = torch.cuda.device_count()
        if allocated < 1:
            raise ValueError("CUDA non disponibile nel job SLURM")
        config["gpus"] = allocated
    if not isinstance(config.get("run_dir"), str) or not config["run_dir"].strip():
        raise ValueError("run_dir must be a nonempty path")
    if 'data_partition' in config and (
            not isinstance(config['data_partition'], str) or not config['data_partition'].strip()):
        raise ValueError('data_partition must be a nonempty path to a patient partition')
    if config["family"] == "snn":
        snn = config.get("snn")
        if not isinstance(snn, dict):
            raise ValueError("snn settings must be a YAML mapping")
        for variant in ('arch2', 'spiking_unet'):
            if variant in snn and variant != snn.get('variant'):
                raise ValueError(f'snn.{variant} requires snn.variant: {variant}')
        if snn.get("variant") == "paper_unet" and config.keys() - {"family", "dataset_id", "fold", "gpus", "run_dir", "snn", "data_partition"}:
            raise ValueError("paper_unet: unknown top-level experiment options")
        if snn.get("variant") != "paper_unet" and "paper_unet" in snn:
            raise ValueError("snn.paper_unet requires snn.variant: paper_unet")
        if snn.get('bidirectional', False) and snn.get('variant') != 'paper_unet':
            raise ValueError('bidirectional requires snn.variant: paper_unet')
        from snn_nnunet.config_layout import normalize_snn_layout
        snn = config["snn"] = (dict(snn) if snn.get("variant") in {"paper_unet", "arch2", "spiking_unet"}
                                else normalize_snn_layout(snn))
        from snn_nnunet.reproducibility import validate_policy
        snn.setdefault('seed', 42)
        snn.setdefault('deterministic', True)
        snn.setdefault('augmentation_workers', 8)
        validate_policy(snn['seed'], snn['deterministic'], snn['augmentation_workers'])
        if snn.get("variant") not in {"orig", "shallow", "medium", "deep", "paper_unet", "arch2", "spiking_unet"}:
            raise ValueError("snn.variant must be orig, shallow, medium, deep, paper_unet, arch2, or spiking_unet")
        _integer(snn, "temporal_axis", 0, 2)
        _integer(snn, "k", 1, 4096)
        snn.setdefault("lr", 0.01)
        if type(snn["lr"]) not in (int, float) or not math.isfinite(snn["lr"]) or snn["lr"] <= 0:
            raise ValueError("snn.lr must be a positive finite number")
        snn["lr"] = float(snn["lr"])
        snn.setdefault("epochs", 300)
        if type(snn["epochs"]) is not int or snn["epochs"] <= 0:
            raise ValueError("snn.epochs must be a positive integer")
        for name, default in (("train_batches_per_epoch", 250), ("val_batches_per_epoch", 50)):
            snn.setdefault(name, default)
            if type(snn[name]) is not int or snn[name] <= 0:
                raise ValueError(f"snn.{name} must be a positive integer")
        if 'batch_size' in snn and (type(snn['batch_size']) is not int or snn['batch_size'] <= 0):
            raise ValueError('snn.batch_size must be a positive integer')
        snn.setdefault("overfit_num_volumes", 0)
        if type(snn["overfit_num_volumes"]) is not int or snn["overfit_num_volumes"] < 0:
            raise ValueError("snn.overfit_num_volumes must be a nonnegative integer")
        if config.get('data_partition') and snn['overfit_num_volumes']:
            raise ValueError('data_partition is incompatible with the overfit diagnostic')
        snn.setdefault("skip_final_validation", False)
        if type(snn["skip_final_validation"]) is not bool:
            raise ValueError("snn.skip_final_validation must be true or false")
        training_patch = snn.get("training_patch_size")
        if training_patch is not None and (
                not isinstance(training_patch, list) or len(training_patch) != 3
                or any(type(value) is not int or value <= 0 for value in training_patch)):
            raise ValueError("snn.training_patch_size must contain three positive integers")
        snn.setdefault("validation_every", 0)
        if type(snn["validation_every"]) is not int or snn["validation_every"] < 0:
            raise ValueError("snn.validation_every must be a nonnegative integer")
        snn.setdefault("validation_patch_size", [128, 128, 128])
        patch = snn["validation_patch_size"]
        if (not isinstance(patch, list) or len(patch) != 3
                or any(type(value) is not int or value <= 0 for value in patch)):
            raise ValueError("snn.validation_patch_size must contain three positive integers")
        if type(snn.get("use_fptt")) is not bool:
            raise ValueError("snn.use_fptt must be true or false")
        if snn['variant'] in {'arch2', 'spiking_unet'}:
            variant = snn['variant']
            from snn_nnunet.network_adapter import SNNConfig
            from snn_nnunet.prepare_plans import DEFAULT_SNN_CONFIG
            allowed = {'variant', variant, 'temporal_axis', 'k', 'use_fptt', 'epochs', 'lr',
                       'overfit_num_volumes', 'skip_final_validation', 'train_batches_per_epoch',
                       'val_batches_per_epoch', 'batch_size', 'training_patch_size',
                       'validation_every', 'validation_patch_size', 'seed', 'deterministic',
                       'augmentation_workers', 'fptt_alpha', 'fptt_beta', 'fptt_rho', 'fptt_lambda'}
            if snn.keys() - allowed:
                raise ValueError(f'{variant}: incompatible/unknown snn options {sorted(snn.keys() - allowed)}')
            if config.keys() - {'family', 'dataset_id', 'fold', 'gpus', 'run_dir', 'snn', 'data_partition'}:
                raise ValueError(f'{variant}: unknown top-level experiment options')
            effective = deepcopy(DEFAULT_SNN_CONFIG)
            for key in ('fptt_alpha', 'fptt_beta', 'fptt_rho', 'fptt_lambda'):
                snn.setdefault(key, effective[key])
                effective[key] = snn[key]
            effective.update(model_name=variant, model_kwargs=snn.get(variant, {}),
                             temporal_axis=snn['temporal_axis'], k=snn['k'], use_fptt=snn['use_fptt'],
                             num_epochs=snn['epochs'], initial_lr=snn['lr'])
            if variant == 'spiking_unet':
                from snn_nnunet.spiking_unet import spiking_unet_options
                effective['model_kwargs'] = spiking_unet_options(effective['model_kwargs'])
            effective.update({key: snn[key] for key in (
                'overfit_num_volumes', 'train_batches_per_epoch', 'val_batches_per_epoch',
                'validation_every', 'validation_patch_size', 'seed', 'deterministic', 'augmentation_workers')})
            snn[variant] = dict(SNNConfig.from_plans({'snn_config': effective}).model_kwargs)
            return config
        if snn["variant"] == "paper_unet":
            from snn_nnunet.paper_config import paper_options
            from snn_nnunet.network_adapter import SNNConfig
            from snn_nnunet.prepare_plans import DEFAULT_SNN_CONFIG
            allowed = {"overfit_num_volumes", "skip_final_validation", "train_batches_per_epoch", "val_batches_per_epoch", "batch_size", "variant", "epochs", "lr", "training_patch_size", "validation_every",
                       "validation_patch_size", "temporal_axis", "k", "use_fptt", "paper_unet",
                       "fptt_alpha", "fptt_beta", "fptt_rho", "fptt_lambda",
                       "seed", "deterministic", "augmentation_workers", "bidirectional", "bidirectional_fusion"}
            if snn.keys() - allowed:
                raise ValueError(f"paper_unet: incompatible/unknown snn options {sorted(snn.keys() - allowed)}")
            effective = dict(DEFAULT_SNN_CONFIG)
            for key in ("fptt_alpha", "fptt_beta", "fptt_rho", "fptt_lambda"):
                snn.setdefault(key, effective[key])
                effective[key] = snn[key]
            effective.update(model_name="paper_unet", model_kwargs=paper_options(snn.get("paper_unet", {})),
                             use_fptt=snn["use_fptt"], temporal_axis=snn["temporal_axis"], k=snn["k"],
                             num_epochs=snn["epochs"], initial_lr=snn["lr"],
                             overfit_num_volumes=snn["overfit_num_volumes"],
                             train_batches_per_epoch=snn["train_batches_per_epoch"],
                             val_batches_per_epoch=snn["val_batches_per_epoch"],
                             validation_every=snn["validation_every"], validation_patch_size=snn["validation_patch_size"])
            effective.update({key: snn[key] for key in ('seed', 'deterministic', 'augmentation_workers')})
            effective['bidirectional'] = snn.setdefault('bidirectional', False)
            effective['bidirectional_fusion'] = snn.get('bidirectional_fusion', 'conv_plif')
            if effective['bidirectional'] and training_patch is None:
                raise ValueError('bidirectional YAML runs require snn.training_patch_size to resolve the Z horizon')
            geometry = {'configurations': {'3d_fullres': {'patch_size': training_patch}}} if training_patch else {}
            resolved = SNNConfig.from_plans({"snn_config": effective, **geometry})
            snn['k'], snn['use_fptt'] = resolved.k, resolved.use_fptt
            snn['bidirectional_fusion'] = resolved.bidirectional_fusion
            snn["paper_unet"] = dict(resolved.model_kwargs)
            return config
        from snn_nnunet.model import output_spiking_option
        snn["output_spiking"] = output_spiking_option(snn)
        snn.pop("vss_output_spiking", None)
        spatial = snn.get("spatial_mamba", {})
        if not isinstance(spatial, dict):
            raise ValueError("snn.spatial_mamba must be a YAML mapping")
        spatial_defaults = {
            "patch_embedding_spiking": True,
            "dwconv2d_spiking": True,
            "output_spiking": False,  # Legacy compatibility; SS2D output has no activation.
        }
        from snn_nnunet.model import ARCHITECTURE_DEFAULTS, architecture_options
        from snn_nnunet.config_aliases import normalize_spiking_options
        spatial = normalize_spiking_options(spatial)
        if spatial.keys() - (spatial_defaults.keys() | ARCHITECTURE_DEFAULTS.keys()):
            raise ValueError("snn.spatial_mamba has unknown options")
        for key in spatial_defaults:
            if key in spatial:
                spatial_defaults[key] = spatial[key]
        for key, value in spatial_defaults.items():
            if type(value) is not bool:
                raise ValueError(f"snn.spatial_mamba.{key} must be true or false")
        spatial_defaults.update(architecture_options(spatial))
        if spatial_defaults["decoder_block"] == "resdecoder" and snn["variant"] != "orig":
            raise ValueError("decoder_block=resdecoder requires snn.variant: orig")
        if any(spatial_defaults[key] for key in ("fue_skip1", "fue_skip2")) and snn["variant"] != "orig":
            raise ValueError("FUE skips require snn.variant: orig")
        if snn["variant"] != "orig" and any(
                spatial_defaults[key] is not None
                for key in ("encoder_output_spiking", "decoder_conv_spiking")):
            raise ValueError("Stage spiking controls require snn.variant: orig")
        if spatial_defaults["recurrent_neuron"] is not None and snn["variant"] != "orig":
            raise ValueError("recurrent_neuron requires snn.variant: orig")
        snn["spatial_mamba"] = spatial_defaults
        temporal = snn.get("temporal_mamba", {})
        if not isinstance(temporal, dict):
            raise ValueError("snn.temporal_mamba must be a YAML mapping")
        defaults = {
            "enabled": False, "kernel_size": 3, "d_state": 16,
            "dt_rank": "auto", "debug_shapes": False,
            "norm_spiking": True, "dwconv1D_spiking": True,
        }
        if temporal.keys() - (defaults.keys() | {"plif_enabled"}):
            raise ValueError("snn.temporal_mamba has unknown options")
        legacy_plif = temporal.pop("plif_enabled", None)
        if legacy_plif is not None:
            if type(legacy_plif) is not bool:
                raise ValueError("snn.temporal_mamba.plif_enabled must be true or false")
            defaults["norm_spiking"] = legacy_plif
            defaults["dwconv1D_spiking"] = legacy_plif
        defaults.update(temporal)
        if type(defaults["enabled"]) is not bool:
            raise ValueError("snn.temporal_mamba.enabled must be true or false")
        for key in ("debug_shapes", "norm_spiking", "dwconv1D_spiking"):
            if type(defaults[key]) is not bool:
                raise ValueError(f"snn.temporal_mamba.{key} must be true or false")
        for key in ("kernel_size", "d_state"):
            if type(defaults[key]) is not int or defaults[key] <= 0:
                raise ValueError(f"snn.temporal_mamba.{key} must be a positive integer")
        rank = defaults["dt_rank"]
        if rank != "auto" and (type(rank) is not int or rank <= 0):
            raise ValueError("snn.temporal_mamba.dt_rank must be 'auto' or a positive integer")
        if defaults["enabled"] and snn["variant"] != "orig":
            raise ValueError("snn.temporal_mamba.enabled=true requires snn.variant: orig")
        snn["temporal_mamba"] = defaults
    return config


def _dataset_folder(preprocessed: Path, dataset_id: int) -> Path:
    matches = sorted(preprocessed.glob(f"Dataset{dataset_id:03d}_*"))
    if len(matches) != 1 or not matches[0].is_dir():
        raise ValueError(
            f"Expected one preprocessed Dataset{dataset_id:03d}_* folder in {preprocessed}"
        )
    return matches[0]


def _require_preprocessed_configuration(
    dataset_folder: Path, plans: str, configuration: str
) -> None:
    plans_path = dataset_folder / f"{plans}.json"
    if not plans_path.is_file():
        raise ValueError(f"Missing plans: {plans_path}")
    with plans_path.open(encoding="utf-8") as stream:
        plans_data = json.load(stream)
    configuration_data = plans_data.get("configurations", {}).get(configuration)
    if not isinstance(configuration_data, dict):
        raise ValueError(
            f"Configuration '{configuration}' is missing from plans: {plans_path}"
        )
    data_identifier = configuration_data.get("data_identifier")
    if not isinstance(data_identifier, str) or not data_identifier:
        raise ValueError(
            f"Configuration '{configuration}' has no data_identifier in {plans_path}"
        )
    data_folder = dataset_folder / data_identifier
    if not data_folder.is_dir():
        raise ValueError(
            f"Missing preprocessed data for configuration '{configuration}': "
            f"{data_folder}. Run nnUNetv2_preprocess with -c {configuration}."
        )


def _dedicated_training_args(config):
    """Use native training with one self-contained architecture mapping."""
    snn = config["snn"]
    variant = snn['variant']
    args = ["train", "--dataset-id", str(config["dataset_id"]), "--fold", str(config["fold"]),
            "--run-dir", str(config["run_dir"]), "--gpus", str(config["gpus"]),
            "--model", variant, "--" + variant.replace('_', '-'), json.dumps(snn[variant]),
            "--temporal-axis", str(snn["temporal_axis"]), "--k", str(snn["k"]),
            "--epochs", str(snn["epochs"]), "--lr", str(snn["lr"]),
            "--overfit-num-volumes", str(snn["overfit_num_volumes"]),
            "--train-batches-per-epoch", str(snn["train_batches_per_epoch"]),
            "--val-batches-per-epoch", str(snn["val_batches_per_epoch"]),
            "--seed", str(snn['seed']), "--augmentation-workers", str(snn['augmentation_workers']),
            "--deterministic" if snn['deterministic'] else "--no-deterministic",
            "--validation-every", str(snn["validation_every"]),
            "--validation-patch-size", *map(str, snn["validation_patch_size"]),
            "--fptt" if snn["use_fptt"] else "--no-fptt"]
    if variant == 'paper_unet':
        args.append('--bidirectional' if snn['bidirectional'] else '--no-bidirectional')
        args.extend(['--bidirectional-fusion', snn['bidirectional_fusion']])
    for key in ("fptt_alpha", "fptt_beta", "fptt_rho", "fptt_lambda"):
        args.extend(["--" + key.replace("_", "-"), str(snn[key])])
    if snn.get("training_patch_size") is not None:
        args.extend(["--training-patch-size", *map(str, snn["training_patch_size"])])
    if 'batch_size' in snn:
        args.extend(['--batch-size', str(snn['batch_size'])])
    if snn["skip_final_validation"]:
        args.append("--skip-final-validation")
    return args


def _paper_training_args(config):
    """Compatibility wrapper for callers of the paper-specific launcher."""
    return _dedicated_training_args(config)


def run(config_path: Path) -> None:
    config_path = config_path.expanduser().resolve()
    source_config = _read_experiment(config_path)
    config = _validate_experiment(deepcopy(source_config))
    family = config["family"]
    dataset_id = config["dataset_id"]
    fold = config["fold"]
    gpus = config["gpus"]
    run_dir = Path(config["run_dir"]).expanduser().resolve()

    missing = [name for name in ("nnUNet_raw", "nnUNet_preprocessed") if not os.environ.get(name)]
    if missing:
        raise ValueError("Set these nnU-Net paths before training: " + ", ".join(missing))
    preprocessed = Path(os.environ["nnUNet_preprocessed"]).expanduser().resolve()
    dataset_folder = _dataset_folder(preprocessed, dataset_id)
    plans = "SNNPlans" if family == "snn" else "nnUNetPlans"
    configuration = "3d_fullres" if family == "snn" else NATIVE_CONFIGURATIONS[family]
    _require_preprocessed_configuration(dataset_folder, plans, configuration)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError(f"Run directory already contains files: {run_dir}. Choose a new run_dir.")

    run_dir.mkdir(parents=True, exist_ok=True)
    if config.get('data_partition'):
        from snn_nnunet.partition_runtime import stage_run_partition, restore_run_partition
        partition = Path(config['data_partition']).expanduser()
        if not partition.is_absolute():
            partition = config_path.parent / partition
        partition = partition.resolve()
        plan_data = json.loads((dataset_folder / f'{plans}.json').read_text())
        identifier = plan_data['configurations'][configuration]['data_identifier']
        stage_run_partition(dataset_folder, run_dir, partition, identifier)
        snapshot = restore_run_partition(run_dir)
        source_config['data_partition'] = str(partition)
        counts = snapshot['partition']['counts'][fold]
        print(f'Patient partition (outer fold {fold}): {counts}', flush=True)
    saved_config = source_config
    saved_config["gpus"] = gpus
    if family == 'snn':
        saved_config['snn'].update({key: config['snn'][key]
                                    for key in ('seed', 'deterministic', 'augmentation_workers')})
        if config['snn']['variant'] == 'paper_unet':
            saved_config['snn'].update({key: config['snn'][key]
                                       for key in ('bidirectional', 'bidirectional_fusion', 'k', 'use_fptt')})
    (run_dir / "experiment.yaml").write_text(yaml.safe_dump(saved_config, sort_keys=False))
    os.environ["nnUNet_results"] = str(run_dir)
    print(
        f"Model family: {family}; configuration: {configuration}; "
        f"dataset: {dataset_id}; fold: {fold}; GPUs: {gpus}",
        flush=True,
    )
    print(f"Run directory: {run_dir}", flush=True)

    if family == "snn":
        from snn_nnunet import cli

        snn = config["snn"]
        if snn["variant"] in {"paper_unet", "arch2", "spiking_unet"}:
            cli.main(_dedicated_training_args(config))
            return
        architecture_args = (["--skip-final-validation"] if snn["skip_final_validation"] else [])
        architecture_args.extend(["--recurrent-neuron", json.dumps(snn["spatial_mamba"]["recurrent_neuron"])])
        architecture_args.extend([
            '--seed', str(snn['seed']), '--augmentation-workers', str(snn['augmentation_workers']),
            '--deterministic' if snn['deterministic'] else '--no-deterministic'])
        if snn.get("training_patch_size") is not None:
            architecture_args.extend(["--training-patch-size", *map(str, snn["training_patch_size"])])
        if 'batch_size' in snn:
            architecture_args.extend(['--batch-size', str(snn['batch_size'])])
        for key in ("stem_depth", "stem_channels", "downsample_kernel_size", "dwconv2d_kernel_size",
                    "final_skip_fusion", "decoder_block", "neuron_model"):
            architecture_args.extend(["--" + key.replace("_", "-"), str(snn["spatial_mamba"][key])])
        for key in ("encoder_channels", "vss_depths", "downsample_strides"):
            architecture_args.extend(["--" + key.replace("_", "-"),
                                      *map(str, snn["spatial_mamba"][key])])
        for key in ("hierarchical_encoder", "full_resolution_skip", "stem_spiking", "downsampling_spiking",
                    "resdecoder_spiking1", "resdecoder_spiking2", "fue_skip1", "fue_skip2"):
            architecture_args.append(("--" if snn["spatial_mamba"][key] else "--no-") + key.replace("_", "-"))
        if snn["variant"] == "orig":
            for key in ("encoder_output_spiking", "decoder_conv_spiking"):
                enabled = snn["spatial_mamba"][key]
                if enabled is None:
                    enabled = snn["output_spiking"]
                architecture_args.append(("--" if enabled else "--no-") + key.replace("_", "-"))
        cli.main([
            "train", "--dataset-id", str(dataset_id), "--fold", str(fold),
            "--run-dir", str(run_dir), "--gpus", str(gpus),
            "--model", snn["variant"],
            "--temporal-axis", str(snn["temporal_axis"]),
            "--k", str(snn["k"]),
            "--epochs", str(snn["epochs"]),
            "--overfit-num-volumes", str(snn["overfit_num_volumes"]),
            "--train-batches-per-epoch", str(snn["train_batches_per_epoch"]),
            "--val-batches-per-epoch", str(snn["val_batches_per_epoch"]),
            "--lr", str(snn["lr"]),
            "--validation-every", str(snn["validation_every"]),
            "--validation-patch-size", *map(str, snn["validation_patch_size"]),
            "--fptt" if snn["use_fptt"] else "--no-fptt",
            "--output-spiking" if snn["output_spiking"]
            else "--no-output-spiking",
            "--temporal-mamba" if snn["temporal_mamba"]["enabled"] else "--no-temporal-mamba",
            "--temporal-mamba-kernel-size", str(snn["temporal_mamba"]["kernel_size"]),
            "--temporal-mamba-d-state", str(snn["temporal_mamba"]["d_state"]),
            "--temporal-mamba-dt-rank", str(snn["temporal_mamba"]["dt_rank"]),
            "--temporal-mamba-norm-spiking" if snn["temporal_mamba"]["norm_spiking"]
            else "--no-temporal-mamba-norm-spiking",
            "--temporal-mamba-dwconv1d-spiking" if snn["temporal_mamba"]["dwconv1D_spiking"]
            else "--no-temporal-mamba-dwconv1d-spiking",
            "--temporal-mamba-debug-shapes" if snn["temporal_mamba"]["debug_shapes"]
            else "--no-temporal-mamba-debug-shapes",
            "--spatial-patch-embedding-spiking" if snn["spatial_mamba"]["patch_embedding_spiking"]
            else "--no-spatial-patch-embedding-spiking",
            "--spatial-dwconv2d-spiking" if snn["spatial_mamba"]["dwconv2d_spiking"]
            else "--no-spatial-dwconv2d-spiking",
            "--spatial-output-spiking" if snn["spatial_mamba"]["output_spiking"]
            else "--no-spatial-output-spiking",
            *architecture_args,
        ])
    else:
        from nnunetv2.run.run_training import run_training
        from nnunetv2.utilities.file_path_utilities import get_output_folder
        from snn_nnunet.empty_dice_evaluation import finalize_fold_summary, native_empty_dice_evaluation

        with native_empty_dice_evaluation():
            run_training(
                dataset_name_or_id=str(dataset_id),
                configuration=configuration,
                fold=fold,
                trainer_class_name="nnUNetTrainer",
                plans_identifier="nnUNetPlans",
                num_gpus=gpus,
            )
        model_folder = Path(get_output_folder(
            dataset_id, "nnUNetTrainer", "nnUNetPlans", configuration
        ))
        summary_path = model_folder / f"fold_{fold}" / "validation" / "summary.json"
        if summary_path.is_file():
            metrics = finalize_fold_summary(model_folder, fold)
            print(
                "Mean Validation Dice (empty-empty=1): "
                f"{metrics['foreground_mean']['Dice']}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="YAML experiment file")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
