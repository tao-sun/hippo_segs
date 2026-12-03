"""Tune component filtering on saved validation masks and apply the winner to test."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import blosc2
import numpy as np
from scipy import ndimage

from postprocessing import morphological_closing_3d
from snn_nnunet.custom_full_validation import REGION_ORDER, dice_metrics, labelmap_to_regions
from snn_nnunet.patient_partition import patient_id


def candidates():
    # Parameters are in ET, TC, WT order. Closing is measured in voxels.
    yield ("raw", (0, 0, 0), 0)
    pairs = [(0, 0), (25, 25), (50, 50), (75, 75), (100, 100), (125, 125),
             (161, 166), (200, 200), (250, 250), (400, 400), (600, 600),
             (100, 250), (250, 100)]
    for (et, tc), radius in product(pairs, (0, 1, 2)):
        yield ("minimum_volume", (et, tc, 50), radius)
    for (et, tc), wt, radius in product(((0, 0), (100, 100), (161, 166), (250, 250)),
                                        (0, 150, 250), (0, 1)):
        if (et, tc, wt, radius) != (0, 0, 0, 0):
            yield ("minimum_volume", (et, tc, wt), radius)
    # A one means keep the largest component for that region.
    for flags, radius in product(product((0, 1), repeat=3), (0, 1, 2)):
        if any(flags):
            yield ("largest_component", flags, radius)


def evaluate_case(case, inference, references, configs, priority, output):
    identifier = case["case"]
    with np.load(inference / "regions/raw" / f"{identifier}.npz") as saved:
        raw = saved["regions"]
    gt = labelmap_to_regions(blosc2.open(
        str(references / f"{identifier}_seg.b2nd"), mode="r"
    )[0])
    if dice_metrics(gt, raw) != case["raw"]:
        raise ValueError(f"Saved raw Dice does not match recalculation for {identifier}")

    @lru_cache(maxsize=3)
    def components(region):
        labels, _ = ndimage.label(raw[region], structure=np.ones((3, 3, 3), dtype=bool))
        return labels, np.bincount(labels.ravel())

    @lru_cache(maxsize=12)
    def filter_region(region, minimum, largest, radius):
        mask = raw[region]
        if minimum or largest:
            labels, sizes = components(region)
            keep = sizes >= minimum
            keep[0] = False
            if largest:
                keep[:] = False
                if len(sizes) > 1:
                    keep[1 + sizes[1:].argmax()] = True
            mask = keep[labels]
        return morphological_closing_3d(mask, radius) if radius else mask

    results = []
    for algorithm, parameters, radius in configs:
        if algorithm == "raw":
            masks = raw
        else:
            labelmap = np.zeros(raw.shape[1:], dtype=np.uint8)
            for region, (label, value) in enumerate(zip(priority, reversed(parameters))):
                largest = algorithm == "largest_component"
                mask = filter_region(region, 0 if largest else value, largest and value, radius)
                labelmap[mask.astype(bool, copy=False)] = label
            masks = labelmap_to_regions(labelmap)

        scores = dice_metrics(gt, masks)
        if (algorithm, parameters, radius) == ("minimum_volume", (161, 166, 50), 1):
            if scores != case["postprocessed"]:
                raise ValueError(f"Original post-processing differs for {identifier}")
        results.append([scores[region]["dice"] for region in REGION_ORDER])
        if output is not None and len(results) == len(configs):
            np.savez_compressed(output / f"{identifier}.npz", regions=masks)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("val", "test"))
    parser.add_argument("--inference", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--dataset-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    summary = json.loads((args.inference / "summary.json").read_text())
    if summary["settings"]["subset"] != args.stage:
        raise ValueError("Inference subset does not match requested stage")
    priority = json.loads(args.dataset_json.read_text())["regions_class_order"]
    if priority != [2, 1, 3]:
        raise ValueError(f"Expected BraTS label priority [2, 1, 3], got {priority}")
    configs = list(candidates())
    output_masks = None
    if args.stage == "test":
        chosen = json.loads((args.output / "selected.json").read_text())
        baseline = ("minimum_volume", (161, 166, 50), 1)
        winner = (chosen["algorithm"], tuple(chosen["et_tc_wt"]), chosen["closing_radius"])
        if winner not in configs:
            raise ValueError("Selected configuration does not belong to the validation grid")
        configs = [configs[0], baseline, winner]
        output_masks = args.output / "test_selected_regions"
        output_masks.mkdir()

    patients = {}
    cases = summary["cases"]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(
            lambda case: evaluate_case(case, args.inference, args.references, configs,
                                       priority, output_masks),
            cases,
        )
        for case, result in zip(cases, results):
            patients.setdefault(patient_id(case["case"]), []).append(result)

    per_patient = np.mean([np.mean(rows, axis=0) for rows in patients.values()], axis=0)
    per_volume = np.mean([row for rows in patients.values() for row in rows], axis=0)
    records = []
    for index, (algorithm, parameters, radius) in enumerate(configs):
        records.append({
            "algorithm": algorithm, "et_tc_wt": parameters, "closing_radius": radius,
            "dice_per_patient": float(per_patient[index].mean()),
            "dice_per_volume": float(per_volume[index].mean()),
            **{region: float(value) for region, value in zip(REGION_ORDER, per_volume[index])},
        })
    if args.stage == "val":
        records.sort(key=lambda row: row["dice_per_volume"], reverse=True)
        (args.output / "selected.json").write_text(json.dumps(records[0], indent=2) + "\n")
    with (args.output / f"{args.stage}_postprocessing.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"{args.stage}: {len(cases)} volumes, {len(patients)} patients, {len(configs)} configurations")
    print(json.dumps(records[:3], indent=2))


if __name__ == "__main__":
    main()
