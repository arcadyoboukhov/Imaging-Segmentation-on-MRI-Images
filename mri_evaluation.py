"""Sliding-window prediction and foreground overlap on native scan grids."""

from __future__ import annotations

from itertools import islice, product

import numpy as np
import torch

from mri_data import prepare_volume, read_case, resample_voxels
from mri_pipeline import normalize_patch


def _window_starts(size, patch):
    count = int(np.ceil((size - patch) / max(1, patch // 2))) + 1
    return np.linspace(0, size - patch, count).round().astype(int)


def _tile_slice(start, width, before):
    return slice(max(0, start - before), max(0, start + width - before))


@torch.inference_mode()
def predict_volume(model, image, task, patch_size, device, *, legacy=False, roi=None, statistics=None):
    """Predict an XYZ mask from an XYZC scan using Gaussian-weighted overlaps."""
    model.eval()
    shape = image.shape[:3]
    if roi is not None and (roi.shape != shape or roi.dtype != np.bool_ or not roi.any()):
        raise ValueError("The inference region must be a nonempty boolean mask on the image grid")
    pad = []
    for size, patch in zip(shape, patch_size):
        extra = max(0, patch - size)
        pad.append((extra // 2, extra - extra // 2))
    if any(before or after for before, after in pad):
        image = np.pad(image, [*pad, (0, 0)])

    weight = np.ones(patch_size, dtype=np.float32)
    for axis, patch in enumerate(patch_size):
        x = (np.arange(patch) - (patch - 1) / 2) / (patch / 8)
        broadcast = [1, 1, 1]
        broadcast[axis] = patch
        weight *= np.exp(-0.5 * x**2).reshape(broadcast)
    np.maximum(weight, 1e-4, out=weight)
    axes = [_window_starts(size, patch) for size, patch in zip(image.shape[:3], patch_size)]
    active = axes
    if roi is not None:
        active = []
        for axis, (starts, patch) in enumerate(zip(axes, patch_size)):
            occupied = np.flatnonzero(roi.any(axis=tuple(i for i in range(3) if i != axis)))
            first, last = occupied[[0, -1]] + pad[axis][0]
            active.append(starts[(starts <= last) & (starts + patch > first)])
    gpu = device.type == "cuda"
    batch_size = 2 if gpu else 1
    task_ids = torch.full((batch_size,), task.task_id, device=device)
    width, height, depth = patch_size
    # Release each slab as soon as all its overlapping tiles have been scored.
    aggregate = np.zeros((task.num_classes, width, *image.shape[1:3]), dtype=np.float32)
    crop = tuple(slice(before, before + size) for (before, _), size in zip(pad, shape))
    prediction = np.empty(shape, dtype=np.min_scalar_type(task.num_classes - 1))
    active_x = set(active[0])
    windows = 0
    for x, next_x in zip(axes[0], [*axes[0][1:], image.shape[0]]):
        tiles = product(*active[1:]) if x in active_x else iter(())
        if roi is not None and x in active_x:
            occupied = roi[_tile_slice(x, width, pad[0][0])].any(axis=0)
            tiles = ((y, z) for y, z in tiles
                     if occupied[_tile_slice(y, height, pad[1][0]), _tile_slice(z, depth, pad[2][0])].any())
        while starts := list(islice(tiles, batch_size)):
            windows += len(starts)
            tensor = np.zeros((len(starts), model.max_input_channels, depth, width, height), dtype=np.float32)
            for index, (y, z) in enumerate(starts):
                patch = image[x:x + width, y:y + height, z:z + depth]
                if legacy:
                    patch = normalize_patch(patch, task)
                tensor[index, :patch.shape[-1]] = patch.transpose(3, 2, 0, 1)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=gpu):
                logits = model(torch.from_numpy(tensor).to(device), task_ids[:len(starts)])
            probabilities = logits[:, :task.num_classes].float().softmax(1).cpu().numpy()
            for tile, (y, z) in zip(probabilities, starts):
                aggregate[:, :, y:y + height, z:z + depth] += tile.transpose(0, 2, 3, 1) * weight

        start, end = max(x, crop[0].start), min(next_x, crop[0].stop)
        if start < end:
            block = aggregate[:, start - x:end - x, crop[1], crop[2]]
            # The total weight is shared by all classes at a voxel.
            section = slice(start - crop[0].start, end - crop[0].start)
            prediction[section] = block.argmax(axis=0)
            if roi is not None:
                prediction[section][~roi[section]] = 0
        step = next_x - x
        if step < width:
            aggregate[:, :width - step] = aggregate[:, step:].copy()
        aggregate[:, width - step:].fill(0)
    if statistics is not None:
        statistics["windows"] = windows
    return prediction


def score_volume(prediction, reference, classes):
    scores = []
    for class_id in range(1, classes):
        expected = reference == class_id
        predicted = prediction == class_id
        expected_count = int(np.count_nonzero(expected))
        predicted_count = int(np.count_nonzero(predicted))
        total = expected_count + predicted_count
        dice = 2 * int(np.count_nonzero(expected & predicted)) / total if total else None
        scores.append({"dice": dice, "reference_voxels": expected_count, "predicted_voxels": predicted_count})
    return scores


def evaluate_volumes(model, tasks, cases, plans, patch_size, device, *, progress=None, completed=None):
    report = {}
    for task in tasks:
        if task.task_id not in cases:
            continue
        rows = {}
        plan = plans.get(task.task_id)
        for case in cases[task.task_id]:
            if completed is not None and case.case_id in completed.get(task.name, {}):
                rows[case.case_id] = completed[task.name][case.case_id]
                continue
            image, reference, affine = read_case(case, task, canonical=plan is not None)
            if plan is not None:
                image, _, model_affine = prepare_volume(image, reference, affine, plan, resample_label=False)
            prediction = predict_volume(model, image, task, patch_size, device, legacy=plan is None)
            del image
            if plan is not None:
                prediction = resample_voxels(prediction, model_affine, reference.shape, affine, order=0)
            rows[case.case_id] = score_volume(prediction, reference, task.num_classes)
            if progress is not None:
                progress(task.name, case.case_id, rows[case.case_id])
        classes = {}
        for index in range(1, task.num_classes):
            values = [row[index - 1] for row in rows.values()]
            scores = [value["dice"] for value in values if value["dice"] is not None]
            classes[task.labels[index]] = {
                "dice": float(np.mean(scores)) if scores else None,
                "scored_cases": len(scores),
                "reference_present": sum(value["reference_voxels"] > 0 for value in values),
            }
        scores = [value["dice"] for value in classes.values() if value["dice"] is not None]
        report[task.name] = {"dice": float(np.mean(scores)) if scores else None,
                             "classes": classes, "cases": rows}
    scores = [entry["dice"] for entry in report.values() if entry["dice"] is not None]
    return {"mean_foreground_dice": float(np.mean(scores)) if scores else None, "tasks": report}
