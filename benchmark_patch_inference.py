"""Time a single preloaded patch through a trained nnU-Net SNN."""

import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch

from snn_nnunet.network_adapter import SNNConfig, SNNnnUNetAdapter


@torch.inference_mode()
def benchmark_patch(network, side, device, warmup, repeats):
    on_cuda = device.type == "cuda"
    network.core.reset_states()
    if on_cuda:
        torch.cuda.empty_cache()
    patch = torch.randn(
        (1, network.config.num_input_channels, side, side, side),
        generator=torch.Generator().manual_seed(42),
        dtype=torch.float32,
    ).to(device)
    for _ in range(warmup):
        network(patch)
    network.core.reset_states()

    memory = {}
    if on_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        memory["model_and_input_allocated_gb"] = torch.cuda.memory_allocated(device) / 1e9
    timings_ms = []
    for _ in range(repeats):
        start = perf_counter()
        logits = network(patch)
        if on_cuda:
            torch.cuda.synchronize(device)
        timings_ms.append((perf_counter() - start) * 1e3)
        del logits
    if on_cuda:
        memory["peak_allocated_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
        memory["peak_reserved_gb"] = torch.cuda.max_memory_reserved(device) / 1e9
    network.core.reset_states()

    return {
        "input_shape_ncdhw": list(patch.shape),
        "mean_ms_per_patch": mean(timings_ms),
        "median_ms_per_patch": median(timings_ms),
        **memory,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Trusted local SNN checkpoint")
    parser.add_argument("--patch-sizes", type=int, nargs="+", default=[96, 128])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if min(*args.patch_sizes, args.warmup, args.repeats) < 1:
        parser.error("Patch sizes, warmup, and repeats must be positive")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("Choose cpu or cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use a GPU node or specify --device cpu for a smoke test.")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = SNNConfig.from_plans(checkpoint)
    network = SNNnnUNetAdapter(config)
    network.load_state_dict(checkpoint["network_weights"])
    network.to(device).eval()
    report = {
        "checkpoint": str(args.checkpoint),
        "epoch": checkpoint.get("current_epoch"),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "dtype": "float32",
        "warmup": args.warmup,
        "repeats": args.repeats,
        "scope": "single forward, synthetic patch preloaded on device",
        "patches": [
            benchmark_patch(network, side, device, args.warmup, args.repeats)
            for side in args.patch_sizes
        ],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
