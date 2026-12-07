"""Export a standardized checkpoint and segment an unlabeled NIfTI scan."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from mri_data import VolumePlan, _affine_mm, prepare_volume, resample_voxels
from mri_evaluation import predict_volume
from mri_pipeline import FoundationUNet3D, TaskSpec, make_device
from mri_run import atomic_file, save_checkpoint

PACKAGE_VERSION = 1


def _digest(stream):
    stream.seek(0)
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _require_output(output, inputs, overwrite):
    if any(output.resolve() == path.resolve() for path in inputs):
        raise ValueError("The output must differ from the input paths")
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} already exists. Pass --overwrite to replace it.")


def _package(checkpoint, source_digest):
    if "experiment" not in checkpoint:
        raise ValueError("Export requires a checkpoint from the standardized trainer")
    if checkpoint.get("pending_validation") or checkpoint.get("batch", 0):
        raise ValueError("Export requires a completed epoch. Use best.pt or a completed last.pt.")
    experiment = checkpoint["experiment"]
    config = experiment["settings"]
    return {
        "inference_package": PACKAGE_VERSION,
        "tasks": experiment["tasks"],
        "plans": checkpoint["plans"],
        "model": {key: config[key] for key in ("base_channels", "patch_size")},
        "model_state": checkpoint["model_state"],
        "provenance": {
            "epoch": checkpoint["epoch"],
            "dataset_fingerprint": experiment.get("dataset_fingerprint"),
            "checkpoint_sha256": source_digest,
        },
    }


def export(checkpoint, output, overwrite=False):
    _require_output(output, (checkpoint,), overwrite)
    with checkpoint.open("rb") as stream:
        state = torch.load(stream, map_location="cpu", weights_only=True)
        payload = _package(state, _digest(stream))
    save_checkpoint(output, payload, overwrite=overwrite)
    with output.open("rb") as stream:
        return {"package": str(output), "sha256": _digest(stream)}


def _load_model(package, name, device):
    with package.open("rb") as stream:
        state = torch.load(stream, map_location="cpu", weights_only=True)
        package_digest = _digest(stream)
    if state.get("inference_package") != PACKAGE_VERSION:
        raise ValueError("Unsupported inference package. Export a standardized checkpoint first.")
    tasks = [TaskSpec(key, task["name"], Path(), task["modalities"], task["labels"])
             for key, task in enumerate(state["tasks"])]
    task = next((task for task in tasks if task.name.casefold() == name.casefold()), None)
    if task is None or task.task_id not in state["plans"]:
        supported = ", ".join(task.name for task in tasks if task.task_id in state["plans"])
        raise ValueError(f"No trained task named {name}. Available tasks: {supported}")
    config = state["model"]
    model = FoundationUNet3D(max(task.num_channels for task in tasks),
                             [task.num_classes for task in tasks], config["base_channels"],
                             residual=True, deep_supervision=True).to(device)
    model.load_state_dict(state["model_state"])
    plan = VolumePlan.from_dict(state["plans"][task.task_id])
    return model, task, plan, config["patch_size"], package_digest


def segment(package, name, scan, output, device, overwrite=False):
    _require_output(output, (package, scan), overwrite)
    suffix = ".nii.gz" if output.name.endswith(".nii.gz") else output.suffix
    if suffix not in (".nii", ".nii.gz"):
        raise ValueError("Output must end with .nii or .nii.gz")
    model, task, plan, patch_size, package_digest = _load_model(package, name, device)
    source = nib.load(scan)
    if not isinstance(source, (nib.Nifti1Image, nib.Nifti2Image)):
        raise ValueError("Expected a single-file NIfTI scan")
    native_affine = _affine_mm(source)
    if len(source.shape) == 3:
        channels = 1
    elif len(source.shape) == 4:
        channels = source.shape[3]
    else:
        raise ValueError("Expected a 3D or channel-last 4D NIfTI scan")
    if channels != task.num_channels:
        modalities = ", ".join(task.modalities[index] for index in range(task.num_channels))
        raise ValueError(f"{task.name} expects {task.num_channels} channels in this order: {modalities}")
    canonical = nib.as_closest_canonical(source)
    image = canonical.get_fdata(dtype=np.float32, caching="unchanged")
    if image.ndim == 3:
        image = image[..., None]
    for index in range(channels):
        channel = image[..., index]
        if not np.isfinite(channel).all() or not np.any(channel):
            raise ValueError(f"Channel {index + 1} contains non-finite values or is entirely zero")
    image, _, model_affine = prepare_volume(image, None, _affine_mm(canonical), plan)
    del canonical
    mask = predict_volume(model, image, task, patch_size, device)
    mask = resample_voxels(mask, model_affine, source.shape[:3], native_affine, order=0)
    volume = type(source)(mask, source.affine)
    volume.header.set_xyzt_units(xyz=source.header.get_xyzt_units()[0])
    qform, qcode = source.get_qform(coded=True)
    sform, scode = source.get_sform(coded=True)
    if qcode or scode:
        volume.set_qform(qform, int(qcode))
        volume.set_sform(sform, int(scode))
    else:
        volume.set_sform(source.affine, code=2)
    with atomic_file(output, suffix=suffix, overwrite=overwrite) as temporary:
        nib.save(volume, temporary)
    counts = np.zeros(task.num_classes, dtype=np.int64)
    for start in range(0, mask.shape[0], 16):
        counts += np.bincount(mask[start:start + 16].ravel(), minlength=task.num_classes)
    return {
        "task": task.name,
        "mask": str(output),
        "package_sha256": package_digest,
        "voxels": {label: int(counts[key]) for key, label in task.labels.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    exporter = commands.add_parser("export")
    exporter.add_argument("checkpoint", type=Path)
    exporter.add_argument("output", type=Path)
    predictor = commands.add_parser("predict")
    predictor.add_argument("package", type=Path)
    predictor.add_argument("--task", required=True)
    predictor.add_argument("--image", required=True, type=Path)
    predictor.add_argument("--output", required=True, type=Path)
    predictor.add_argument("--cpu", action="store_true")
    for command in (exporter, predictor):
        command.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.command == "export":
        result = export(args.checkpoint, args.output, args.overwrite)
    else:
        device = torch.device("cpu") if args.cpu else make_device(require_gpu=True)
        result = segment(args.package, args.task, args.image, args.output, device, args.overwrite)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
