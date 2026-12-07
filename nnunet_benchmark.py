"""Prepare a Decathlon task for nnU-Net and score its held-out NIfTI masks."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import shutil
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from mri_data import _affine_mm, open_archive_member
from mri_evaluation import score_volume
from mri_pipeline import DEFAULT_DATA_ROOT, discover_tasks, load_all_cases, make_device
from mri_run import atomic_file, dataset_fingerprint, run_lock, write_json


def load_split(data_root, manifest, task_name):
    experiment = json.loads(manifest.read_text(encoding="utf-8"))["experiment"]
    tasks = discover_tasks(data_root)
    task = next((task for task in tasks if task.name.casefold() == task_name.casefold()), None)
    if task is None:
        raise ValueError(f"Unknown task {task_name}")
    signatures = [{"name": task.name, "labels": {str(k): v for k, v in task.labels.items()},
                   "modalities": {str(k): v for k, v in task.modalities.items()}} for task in tasks]
    if signatures != experiment["tasks"]:
        raise ValueError("Dataset definitions differ from the saved experiment")
    catalog = {key: {case.case_id: case for case in cases} for key, cases in load_all_cases(tasks).items()}
    splits = {}
    for name, key in (("training", "training"), ("validation", "validation_all"), ("test", "test")):
        splits[name] = {int(task_id): [catalog[int(task_id)][case_id] for case_id in case_ids]
                        for task_id, case_ids in experiment[key].items()}
    if dataset_fingerprint(data_root, splits) != experiment["dataset_fingerprint"]:
        raise ValueError("Data files or case membership differ from the saved experiment")
    return task, [splits[name][task.task_id] for name in ("training", "validation")], experiment


def _write_nifti(path, source, archive):
    if path.exists():
        return
    reader = open_archive_member(archive, source.as_posix()) if archive else source.open("rb")
    with reader as stream, atomic_file(path) as temporary, temporary.open("wb") as output:
        if source.name.endswith(".nii.gz"):
            shutil.copyfileobj(stream, output, length=1024 * 1024)
        else:
            with gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as compressed:
                shutil.copyfileobj(stream, compressed, length=1024 * 1024)


def prepare(root, task, splits, experiment):
    if task.num_channels != 1:
        raise ValueError("The benchmark exporter currently handles single-channel scans")
    training, validation = splits
    name = f"Dataset{task.task_id + 1:03d}_{task.name}"
    raw = root / "raw" / name
    held_out = root / "held_out" / name
    record = {
        "dataset": name, "source_fingerprint": experiment["dataset_fingerprint"],
        "training": [case.case_id for case in training],
        "validation": [case.case_id for case in validation],
    }
    with run_lock(root / "exports" / name):
        manifest = root / "exports" / name / "split.json"
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != record:
            raise ValueError("Use a separate output directory for a different data split")
        write_json(manifest, record)
        for cases, first, second in (
            (training, raw / "imagesTr", raw / "labelsTr"),
            (validation, held_out / "images", held_out / "labels"),
        ):
            for case in cases:
                _write_nifti(first / f"{case.case_id}_0000.nii.gz", case.image, case.archive)
                _write_nifti(second / f"{case.case_id}.nii.gz", case.label, case.archive)
        write_json(raw / "dataset.json", {
            "name": task.name,
            "channel_names": task.modalities,
            "labels": {label: key for key, label in task.labels.items()},
            "numTraining": len(training), "file_ending": ".nii.gz",
        })
    print(f"{name} | {len(training)} training scans | {len(validation)} external validation scans", flush=True)


def score(task, validation, labels, predictions):
    scores = {}
    for case in validation:
        filename = f"{case.case_id}.nii.gz"
        reference, prediction = (nib.load(path) for path in (labels / filename, predictions / filename))
        if prediction.shape != reference.shape or not np.allclose(
            _affine_mm(reference), _affine_mm(prediction), rtol=0, atol=1e-4
        ):
            raise ValueError(f"Prediction grid differs from reference for {case.case_id}")
        mask = np.asanyarray(prediction.dataobj)
        if not np.issubdtype(mask.dtype, np.integer) or mask.min() < 0 or mask.max() >= task.num_classes:
            raise ValueError(f"Invalid output labels for {case.case_id}")
        scores[case.case_id] = score_volume(mask, np.asanyarray(reference.dataobj), task.num_classes)
    classes = {}
    for key in range(1, task.num_classes):
        values = [value[key - 1]["dice"] for value in scores.values() if value[key - 1]["dice"] is not None]
        classes[task.labels[key]] = float(np.mean(values)) if values else None
    values = [score for score in classes.values() if score is not None]
    return {"task": task.name, "dice": float(np.mean(values)) if values else None,
            "class_dice": classes, "cases": scores}


def _configure_nnunet(root):
    for variable, folder in (("nnUNet_raw", "raw"), ("nnUNet_preprocessed", "preprocessed"),
                             ("nnUNet_results", "results")):
        os.environ[variable] = str((root / folder).resolve())
    os.environ.setdefault("nnUNet_compile", "false")
    os.environ.setdefault("nnUNet_n_proc_DA", "2")


class ForegroundBalancedCrossEntropy(torch.nn.Module):
    """Give foreground a fixed share of cross-entropy when both classes occur."""

    def __init__(self, foreground_share):
        super().__init__()
        if not 0 < foreground_share < 1:
            raise ValueError("Foreground share must be strictly between zero and one")
        self.foreground_share = foreground_share

    def forward(self, logits, target):
        labels = target.long()
        losses = F.cross_entropy(logits, labels, reduction="none").float()
        foreground = labels == 1
        foreground_count = foreground.sum()
        background_count = foreground.numel() - foreground_count
        foreground_mean = (losses * foreground).sum() / foreground_count.clamp_min(1)
        background_mean = (losses * ~foreground).sum() / background_count.clamp_min(1)
        foreground_weight = self.foreground_share * (foreground_count > 0)
        background_weight = (1 - self.foreground_share) * (background_count > 0)
        return ((foreground_weight * foreground_mean + background_weight * background_mean)
                / (foreground_weight + background_weight))


def first_epoch(root, task, splits, experiment, foreground_share, seed):
    """Fit a binary nnU-Net for one epoch with the standard Dice term retained."""
    if task.num_classes != 2:
        raise ValueError("The foreground-balanced trial uses binary labels")
    objective = ForegroundBalancedCrossEntropy(foreground_share)
    run = root / "first-epoch-balanced"
    _configure_nnunet(root)
    os.environ["nnUNet_results"] = str((run / "models").resolve())
    from nnunetv2.run.run_training import get_trainer_from_args

    device = make_device(require_gpu=True)
    settings = {"task": task.name, "dataset": experiment["dataset_fingerprint"],
                "configuration": "3d_lowres", "foreground_share": foreground_share,
                "seed": seed, "epochs": 1}
    with run_lock(run):
        manifest = run / "experiment.json"
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != settings:
            raise ValueError("Use a separate work directory for a different first-epoch experiment")
        write_json(manifest, settings)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.backends.cudnn.benchmark = False
        name = f"Dataset{task.task_id + 1:03d}_{task.name}"
        trainer = get_trainer_from_args(name, "3d_lowres", "all", "nnUNetTrainer_1epoch", device=device)
        final = Path(trainer.output_folder) / "checkpoint_final.pth"
        model_dir = trainer.output_folder_base
        training_seconds = None
        if not final.exists():
            trainer.initialize()
            # Keep nnU-Net's foreground Dice and deep supervision. Only replace CE.
            trainer.loss.loss.ce = objective
            start = time.perf_counter()
            trainer.run_training()
            training_seconds = time.perf_counter() - start
        if not final.is_file():
            raise RuntimeError("nnU-Net did not write the first-epoch checkpoint")
        del trainer
        torch.cuda.empty_cache()
        report = evaluate_checkpoint(root, task, splits[1], model_dir, final.name, run / "predictions", device)
        report.update(settings, training_seconds_this_session=training_seconds)
        write_json(run / "validation.json", report)
        print(f"{task.name} | {len(splits[1])} validation scans | Dice {report['dice']}", flush=True)


def evaluate_checkpoint(root, task, validation, model_dir, checkpoint_name, predictions, device):
    _configure_nnunet(root)
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    name = f"Dataset{task.task_id + 1:03d}_{task.name}"
    held_out = root / "held_out" / name
    predictions.mkdir(parents=True, exist_ok=True)
    predictor = nnUNetPredictor(use_mirroring=False, perform_everything_on_device=False, device=device)
    predictor.initialize_from_trained_model_folder(str(model_dir), ("all",), checkpoint_name=checkpoint_name)
    start = time.perf_counter()
    predictor.predict_from_files(str(held_out / "images"), str(predictions), overwrite=True,
                                 num_processes_preprocessing=1, num_processes_segmentation_export=1)
    elapsed = time.perf_counter() - start
    report = score(task, validation, held_out / "labels", predictions)
    report["prediction_session_seconds"] = elapsed
    report["checkpoint"] = checkpoint_name
    return report


def _refine_prediction(image, properties, coarse, predict):
    if coarse.shape != image.shape[1:]:
        raise ValueError("Coarse prediction has a different shape from the input scan")
    if not coarse.any():
        return predict(image, properties), {"reason": "no_coarse_foreground", "refined_fraction": 1.0}

    margin = np.ceil(24 / np.asarray(properties["spacing"])).astype(int)
    bounds = []
    for axis, size in enumerate(coarse.shape):
        occupied = np.flatnonzero(coarse.any(axis=tuple(i for i in range(3) if i != axis)))
        bounds.append(slice(max(0, occupied[0] - margin[axis]),
                            min(size, occupied[-1] + margin[axis] + 1)))
    bounds = tuple(bounds)
    fraction = float(np.prod([part.stop - part.start for part in bounds]) / coarse.size)
    if fraction >= 0.75:
        return predict(image, properties), {"reason": "large_crop", "refined_fraction": 1.0}

    # nnU-Net returns an in-memory mask on the supplied crop grid. Stitch it into the
    # original voxel array before scoring, with no additional interpolation.
    result = np.zeros_like(coarse)
    crop = image[(slice(None), *bounds)].copy()
    refined = predict(crop, properties)
    if refined.shape != crop.shape[1:]:
        raise ValueError("Refined prediction has a different shape from the input crop")
    result[bounds] = refined
    return result, {"reason": "coarse_crop", "refined_fraction": fraction}


def compare_refinement(root, task, validation, trainer_name):
    import torch

    _configure_nnunet(root)
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    device = make_device(require_gpu=True)
    name = f"Dataset{task.task_id + 1:03d}_{task.name}"
    held_out = root / "held_out" / name
    directory = root / "trials" / name / trainer_name
    predictors = {}
    for config in ("3d_lowres", "3d_fullres"):
        folder = root / "results" / name / f"{trainer_name}__nnUNetPlans__{config}"
        predictor = nnUNetPredictor(use_mirroring=False, perform_everything_on_device=False,
                                    allow_tqdm=False, device=device)
        predictor.initialize_from_trained_model_folder(str(folder), ("all",))
        predictors[config] = predictor

    coarse_predictor, fine_predictor = predictors["3d_lowres"], predictors["3d_fullres"]
    reader = fine_predictor.plans_manager.image_reader_writer_class()
    if type(reader) is not coarse_predictor.plans_manager.image_reader_writer_class:
        raise ValueError("Coarse and full-resolution predictors must use the same image reader")
    path = directory / "coarse-fine-validation.json"
    with run_lock(directory / "coarse-fine"):
        if path.exists():
            print(f"Refinement comparison already saved in {path}", flush=True)
            return
        journal = path.with_suffix(".partial.json")
        rows = json.loads(journal.read_text(encoding="utf-8")) if journal.exists() else {}
        for index, case in enumerate(validation):
            if case.case_id in rows:
                continue
            scan = held_out / "images" / f"{case.case_id}_0000.nii.gz"
            label = held_out / "labels" / f"{case.case_id}.nii.gz"
            image, props = reader.read_images([str(scan)])
            reference, _ = reader.read_seg(str(label))
            reference = reference[0]
            if reference.shape != image.shape[1:]:
                raise ValueError(f"Input and label shapes differ for {case.case_id}")

            def timed(predictor):
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                mask = predictor.predict_single_npy_array(image, {"spacing": props["spacing"]})
                torch.cuda.synchronize(device)
                return mask, time.perf_counter() - start

            row = {}
            if index % 2 == 0:
                dense, seconds = timed(fine_predictor)
                row["fullres"] = {"seconds": seconds, "classes": score_volume(dense, reference, task.num_classes)}
                del dense

            coarse, seconds = timed(coarse_predictor)
            row["lowres"] = {"seconds": seconds, "classes": score_volume(coarse, reference, task.num_classes)}
            start = time.perf_counter()
            refined, details = _refine_prediction(image, {"spacing": props["spacing"]}, coarse,
                                                  fine_predictor.predict_single_npy_array)
            torch.cuda.synchronize(device)
            row["coarse_fine"] = {
                "seconds": seconds + time.perf_counter() - start, **details,
                "classes": score_volume(refined, reference, task.num_classes),
            }
            del coarse, refined

            if index % 2:
                dense, seconds = timed(fine_predictor)
                row["fullres"] = {"seconds": seconds, "classes": score_volume(dense, reference, task.num_classes)}
                del dense
            rows[case.case_id] = row
            write_json(journal, rows)
            print(f"Compared {case.case_id}: {row}", flush=True)

        summary = {}
        for method in ("lowres", "fullres", "coarse_fine"):
            class_dice = {}
            for key in range(1, task.num_classes):
                values = [row[method]["classes"][key - 1]["dice"] for row in rows.values()]
                available = [number for number in values if number is not None]
                class_dice[task.labels[key]] = float(np.mean(available)) if available else None
            available = [number for number in class_dice.values() if number is not None]
            summary[method] = {
                "dice": float(np.mean(available)) if available else None,
                "class_dice": class_dice,
                "total_seconds": sum(row[method]["seconds"] for row in rows.values()),
            }
        write_json(path, {"task": task.name, "trainer": trainer_name, "summary": summary, "cases": rows})
        journal.unlink(missing_ok=True)
        print(summary, flush=True)


def trial(root, task, splits, trainer_name, configuration):
    import torch

    _configure_nnunet(root)
    name = f"Dataset{task.task_id + 1:03d}_{task.name}"
    from nnunetv2.run.run_training import get_trainer_from_args

    device = make_device(require_gpu=True)
    torch.backends.cudnn.benchmark = False
    trial_dir = root / "trials" / name / trainer_name / configuration
    with run_lock(trial_dir):
        trainer = get_trainer_from_args(name, configuration, "all", trainer_name, device=device)
        trainer.save_every = 1
        final = Path(trainer.output_folder) / "checkpoint_final.pth"
        latest = final.with_name("checkpoint_latest.pth")
        training_seconds = None
        resumed = False
        if not final.exists():
            if latest.exists():
                trainer.load_checkpoint(str(latest))
                resumed = True
            # "all" trains on the exported training cases. Score the external split below.
            start = time.perf_counter()
            trainer.run_training()
            training_seconds = time.perf_counter() - start
        report = evaluate_checkpoint(root, task, splits[1], trainer.output_folder_base, final.name,
                                     trial_dir / "validation_predictions", device)
        report.update(configuration=configuration, trainer=trainer_name, epochs=trainer.num_epochs,
                      patch_size=[int(size) for size in trainer.configuration_manager.patch_size],
                      training_seconds_this_session=training_seconds, resumed_training=resumed)
        write_json(trial_dir / "validation.json", report)
        print(f"{task.name} | {len(splits[1])} validation scans | Dice {report['dice']}", flush=True)
    del trainer
    torch.cuda.empty_cache()
    if configuration == "3d_fullres" and (trial_dir.parent / "3d_lowres" / "validation.json").is_file():
        compare_refinement(root, task, splits[1], trainer_name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "score", "trial", "refine", "evaluate", "first-epoch"))
    parser.add_argument("--task", default="Lung")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--manifest", type=Path, default=Path("outputs/ten-task-training/manifest.json"))
    parser.add_argument("--work-dir", type=Path, default=Path("outputs/nnunet-benchmark"))
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trainer", default="nnUNetTrainer_20epochs")
    parser.add_argument("--configuration", choices=("3d_fullres", "3d_lowres"), default="3d_fullres")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--checkpoint", default="checkpoint_final.pth")
    parser.add_argument("--foreground-share", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    task, splits, experiment = load_split(args.data_root, args.manifest, args.task)
    if args.command == "prepare":
        prepare(args.work_dir, task, splits, experiment)
    elif args.command == "trial":
        trial(args.work_dir, task, splits, args.trainer, args.configuration)
    elif args.command == "refine":
        compare_refinement(args.work_dir, task, splits[1], args.trainer)
    elif args.command == "first-epoch":
        first_epoch(args.work_dir, task, splits, experiment, args.foreground_share, args.seed)
    elif args.command == "evaluate":
        if args.model_dir is None or args.predictions is None or args.output is None:
            parser.error("evaluate requires --model-dir, --predictions and --output")
        with run_lock(args.predictions):
            report = evaluate_checkpoint(args.work_dir, task, splits[1], args.model_dir, args.checkpoint,
                                         args.predictions, make_device(require_gpu=True))
            write_json(args.output, report)
        print(f"{task.name} | {len(splits[1])} validation scans | Dice {report['dice']}", flush=True)
    else:
        if args.predictions is None or args.output is None:
            parser.error("score requires --predictions and --output")
        name = f"Dataset{task.task_id + 1:03d}_{task.name}"
        labels = args.work_dir / "held_out" / name / "labels"
        report = score(task, splits[1], labels, args.predictions)
        write_json(args.output, report)
        print(f"{task.name} | {len(splits[1])} validation scans | Dice {report['dice']}")


if __name__ == "__main__":
    main()
