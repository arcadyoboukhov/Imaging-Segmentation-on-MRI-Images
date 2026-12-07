"""Compare full-volume and CT-guided inference using the same Lung weights."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage

from mri_data import VolumePlan, prepare_volume, read_case, resample_voxels
from mri_evaluation import predict_volume, score_volume
from mri_pipeline import DEFAULT_DATA_ROOT, discover_tasks, make_device
from mri_run import write_json
from nnunet_benchmark import load_split
from train_foundation import _make_model


def lung_region(image, affine):
    """Find intrathoracic low-density regions on a coarse grid and add a safety margin."""
    spacing = nib.affines.voxel_sizes(affine)
    stride = np.maximum(1, np.rint(3 / spacing)).astype(int)
    sx, sy, sz = stride
    coarse = image[::sx, ::sy, ::sz, 0]
    coarse_affine = affine.copy()
    coarse_affine[:3, :3] *= stride
    coarse_spacing = spacing * stride
    air = np.zeros(coarse.shape, dtype=bool)
    for index in range(coarse.shape[2]):
        section = coarse[:, :, index]
        tissue = section > -450
        body = ndimage.binary_fill_holes(ndimage.binary_closing(tissue, iterations=2))
        air[:, :, index] = body & (section < -480)
    regions, _ = ndimage.label(air)
    sizes = np.bincount(regions.ravel())
    sizes[0] = 0
    minimum = 20_000 / np.prod(coarse_spacing)
    components = np.argsort(sizes)[-3:]
    components = components[sizes[components] >= minimum]
    if not len(components):
        return None, coarse_affine
    lung = np.isin(regions, components)
    for index in range(lung.shape[2]):
        lung[:, :, index] = ndimage.binary_fill_holes(lung[:, :, index])
    region = ndimage.distance_transform_edt(~lung, sampling=coarse_spacing) <= 25
    return region, coarse_affine


def compare(checkpoint_path, manifest, data_root, output, device, all_validation=False, case_id=None):
    task, (_, validation), experiment = load_split(data_root, manifest, "Lung")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["experiment"]["dataset_fingerprint"] != experiment["dataset_fingerprint"]:
        raise ValueError("Checkpoint and benchmark splits differ")
    if not all_validation:
        ids = set(experiment["validation"][str(task.task_id)])
        validation = [case for case in validation if case.case_id in ids]
    if case_id:
        validation = [case for case in validation if case.case_id == case_id]
        if not validation:
            raise ValueError(f"{case_id} is outside the selected validation split")
    tasks = discover_tasks(data_root)
    settings = checkpoint["experiment"]["settings"]
    model = _make_model(tasks, settings, device, standardized=True)
    model.load_state_dict(checkpoint["model_state"])
    plan = VolumePlan.from_dict(checkpoint["plans"][task.task_id])
    patch_size = settings["patch_size"]
    rows = {}
    for index, case in enumerate(validation):
        image, reference, affine = read_case(case, task)
        start = time.perf_counter()
        coarse, coarse_affine = lung_region(image, affine)
        roi_seconds = time.perf_counter() - start
        image, _, model_affine = prepare_volume(image, reference, affine, plan, resample_label=False)
        start = time.perf_counter()
        region = None
        if coarse is not None:
            region = resample_voxels(coarse, coarse_affine, image.shape[:3], model_affine, order=0)
            if not region.any():
                region = None
        roi_seconds += time.perf_counter() - start
        result = {"fallback": region is None, "region_seconds": roi_seconds}
        variants = [("dense", None), ("ct_region", region)]
        if index % 2:
            variants.reverse()
        for name, mask in variants:
            stats = {}
            start = time.perf_counter()
            prediction = predict_volume(model, image, task, patch_size, device, roi=mask, statistics=stats)
            prediction = resample_voxels(prediction, model_affine, reference.shape, affine, order=0)
            elapsed = time.perf_counter() - start
            result[name] = {**stats, "seconds": elapsed + (roi_seconds if name == "ct_region" else 0),
                            **score_volume(prediction, reference, task.num_classes)[0]}
        if coarse is not None:
            native_region = resample_voxels(coarse, coarse_affine, reference.shape, affine, order=0)
            count = np.count_nonzero(reference)
            result["annotation_coverage"] = float(np.count_nonzero(native_region & (reference > 0)) / count) if count else None
        rows[case.case_id] = result
        print(case.case_id, result, flush=True)
    summary = {}
    for name in ("dense", "ct_region"):
        valid_dice = [row[name]["dice"] for row in rows.values() if row[name]["dice"] is not None]
        summary[name] = {
            "mean_dice": float(np.mean(valid_dice)) if valid_dice else None,
            "total_seconds": sum(row[name]["seconds"] for row in rows.values()),
            "windows": sum(row[name]["windows"] for row in rows.values()),
        }
    report = {"checkpoint_epoch": checkpoint["epoch"], "summary": summary, "cases": rows}
    write_json(output, report)
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/ten-task-training/best.pt"))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/ten-task-training/manifest.json"))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=Path("outputs/nnunet-benchmark/lung-roi-pilot.json"))
    parser.add_argument("--all-validation", action="store_true")
    parser.add_argument("--case", help="Compare one case in the selected validation split")
    args = parser.parse_args()
    compare(args.checkpoint, args.manifest, args.data_root, args.output, make_device(require_gpu=True),
            args.all_validation, args.case)


if __name__ == "__main__":
    main()
