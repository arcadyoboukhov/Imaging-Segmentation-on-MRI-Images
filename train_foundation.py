"""Train and evaluate the standardized multi-task 3D segmentation model."""

from __future__ import annotations

import argparse
import json
import math
import platform
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from mri_data import VolumePlan, fit_volume_plan, training_volume
from mri_evaluation import evaluate_volumes
from mri_pipeline import (
    DEFAULT_DATA_ROOT, FoundationUNet3D, MultiTaskDiceCrossEntropyLoss, discover_tasks,
    load_all_cases, make_device, sample_patch, seed_everything, split_all_cases,
    train_one_epoch, validate_files,
)
from mri_run import dataset_fingerprint, run_lock, save_checkpoint, write_json


class StandardPatchDataset(torch.utils.data.Dataset):
    def __init__(self, tasks, cases, plans, settings, cache_dir, cache_limit_bytes=None):
        self.tasks = tasks
        self.settings = settings
        self.plans = plans
        self.cache_dir = cache_dir
        self.cache_limit_bytes = cache_limit_bytes
        self.max_channels = max(task.num_channels for task in tasks)
        self.task_ids = sorted(cases)
        self.epoch = 0
        rng = np.random.default_rng(settings["seed"])
        self.cases = {key: [rows[i] for i in rng.permutation(len(rows))] for key, rows in cases.items()}

    def __len__(self):
        return self.settings["patches"]

    @lru_cache(maxsize=1)
    def _load(self, case):
        task = self.tasks[case.task_id]
        image, label = training_volume(case, task, self.plans[case.task_id], self.cache_dir, self.cache_limit_bytes)
        points = []
        rng = np.random.default_rng(self.settings["seed"])
        for class_id in range(1, task.num_classes):
            flat = np.flatnonzero(label == class_id)
            if flat.size:
                points.append(rng.choice(flat, 8192, replace=False) if flat.size > 8192 else flat)
        return image, label, points

    def __getitem__(self, index):
        per_case = self.settings["patches_per_case"]
        groups = math.ceil(len(self) / per_case)
        group = self.epoch * groups + index // per_case
        cycle, task_index = divmod(group, len(self.task_ids))
        task_id = self.task_ids[task_index]
        cases = self.cases[task_id]
        case = cases[cycle % len(cases)]
        rng = np.random.default_rng(self.settings["seed"] + self.epoch * len(self) + index)
        image, label, points = self._load(case)
        patch, target = sample_patch(
            image, label, self.settings["patch_size"], rng,
            foreground_probability=0.5, augment=False,
            max_channels=self.max_channels, foreground_points=points,
        )
        if rng.random() < 0.5:
            patch, target = patch[:, :, ::-1, :].copy(), target[:, ::-1, :].copy()
        for channel in patch[:self.tasks[task_id].num_channels]:
            if rng.random() < 0.5:
                valid = channel != 0
                channel[valid] = channel[valid] * rng.uniform(0.9, 1.1) + rng.uniform(-0.1, 0.1)
        return torch.from_numpy(patch), torch.from_numpy(target), torch.tensor(task_id)


def _select_tasks(tasks, names):
    if not names:
        return [task.task_id for task in tasks]
    ids = {task.name.casefold(): task.task_id for task in tasks}
    missing = [name for name in names if name.casefold() not in ids]
    if missing:
        raise ValueError(f"Unknown tasks {missing}. Available tasks: {', '.join(ids)}")
    return sorted({ids[name.casefold()] for name in names})


def _select_validation(cases, task_ids, seed, limit):
    selected = {}
    for key in task_ids:
        order = np.random.default_rng(seed + key).permutation(len(cases[key]))
        selected[key] = [cases[key][i] for i in order[:limit]]
    return selected


def _split_names(cases):
    return {key: [case.case_id for case in rows] for key, rows in cases.items()}


def _prepare_splits(tasks, fraction, seed, test_fraction=0):
    cases = load_all_cases(tasks)
    errors = validate_files(tasks, cases)
    if errors:
        raise FileNotFoundError("Dataset validation failed:\n" + "\n".join(errors[:20]))
    for task in tasks:
        rows = cases[task.task_id]
        if len({case.case_id for case in rows}) != len(rows):
            raise ValueError(f"Duplicate case IDs in {task.name}")
    training, validation = split_all_cases(cases, fraction, seed)
    test = {}
    if test_fraction:
        training, test = split_all_cases(training, test_fraction, seed + 1_000_000)
    return training, validation, test


def _summary(report):
    for name, task in report["tasks"].items():
        classes = ", ".join(f"{label}={value['dice']}" if value["dice"] is None
                            else f"{label}={value['dice']:.3f}" for label, value in task["classes"].items())
        score = f"{task['dice']:.4f}" if task["dice"] is not None else "n/a"
        print(f"{name}: Dice {score} on {len(task['cases'])} scans ({classes})", flush=True)
    print(f"Macro foreground Dice: {report['mean_foreground_dice']}", flush=True)


def _progress(task, case, scores):
    dice = ", ".join("n/a" if score["dice"] is None else f"{score['dice']:.3f}" for score in scores)
    print(f"Scored {task}/{case}: [{dice}]", flush=True)


def _make_model(tasks, config, device, *, standardized):
    return FoundationUNet3D(
        max(task.num_channels for task in tasks), [task.num_classes for task in tasks],
        config["base_channels"], config.get("task_embedding_channels", 8),
        residual=standardized, deep_supervision=standardized,
    ).to(device)


def _validate_resumable(path, model, tasks, cases, plans, patch_size, device):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    journal = path.with_suffix(".partial.json")
    completed = json.loads(journal.read_text(encoding="utf-8")) if journal.exists() else {}
    print(f"Validating {sum(map(len, cases.values()))} whole scans across {len(cases)} tasks"
          f" ({sum(map(len, completed.values()))} already scored)", flush=True)

    def record(task, case, scores):
        completed.setdefault(task, {})[case] = scores
        write_json(journal, completed)
        _progress(task, case, scores)

    report = evaluate_volumes(model, tasks, cases, plans, patch_size, device, progress=record, completed=completed)
    write_json(path, report)
    journal.unlink(missing_ok=True)
    _summary(report)
    return report


def _compatible_experiment(expected, current):
    if "dataset_fingerprint" in expected:
        return expected == current
    return (not current["test"] and all(
        expected[key] == current[key] for key in ("tasks", "training", "validation"))
        and all(current["settings"].get(key) == value for key, value in expected["settings"].items()))


def _train_locked(args, tasks, device):
    if any(value <= 0 or value % 8 for value in args.patch_size):
        raise ValueError("Patch dimensions must be positive multiples of 8")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("Learning rate must be positive and finite")
    if not 0 <= args.test_fraction < 1:
        raise ValueError("Test fraction must be between zero and one")
    if args.cache_gib and args.cache_dir is None:
        raise ValueError("--cache-gib requires --cache-dir")
    settings = {key: getattr(args, key) for key in (
        "seed", "validation_fraction", "patch_size", "base_channels", "patches", "patches_per_case",
        "batch_size", "accumulation", "learning_rate", "epochs", "validate_every", "val_cases", "test_fraction",
    )}
    task_ids = _select_tasks(tasks, args.tasks)
    train_cases, held_out, test = _prepare_splits(tasks, args.validation_fraction, args.seed, args.test_fraction)
    train_cases = {key: train_cases[key] for key in task_ids}
    test = {key: test[key] for key in task_ids if key in test}
    full_validation = _select_validation(held_out, task_ids, args.seed, None)
    validation = _select_validation(held_out, task_ids, args.seed, args.val_cases)
    sources = {"training": train_cases, "validation": full_validation, "test": test}
    experiment = {
        "settings": settings, "training": _split_names(train_cases), "validation": _split_names(validation),
        "validation_all": _split_names(full_validation), "test": _split_names(test),
        "dataset_fingerprint": dataset_fingerprint(args.data_root, sources),
        "tasks": [{"name": task.name, "labels": task.labels, "modalities": task.modalities} for task in tasks],
    }
    manifest = args.run_dir / "manifest.json"
    plan_path = args.run_dir / "preprocessing.json"
    last_path = args.run_dir / "last.pt"
    best_path = args.run_dir / "best.pt"
    state = None
    if args.resume:
        if last_path.exists():
            state = torch.load(last_path, map_location="cpu", weights_only=True)
            expected = state["experiment"]
        elif manifest.exists():
            recorded = json.loads(manifest.read_text(encoding="utf-8"))["experiment"]
            # JSON object keys for task and label IDs are strings.
            if recorded != json.loads(json.dumps(experiment)):
                raise ValueError("Resume requires the original training arguments and dataset split")
            expected = experiment
        else:
            raise FileNotFoundError("This run has no manifest or checkpoint to resume")
        if not _compatible_experiment(expected, experiment):
            raise ValueError("Resume requires the original training arguments and dataset split")
    else:
        if manifest.exists() or last_path.exists() or best_path.exists():
            raise FileExistsError(f"{args.run_dir} already contains a run. Use --resume or a new directory.")
    if not manifest.exists():
        write_json(manifest, {
            "schema_version": 1, "experiment": experiment, "python": platform.python_version(),
            "torch": str(torch.__version__), "numpy": np.__version__, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        })
    print(f"Dataset {experiment['dataset_fingerprint']} | "
          + " | ".join(f"{name} {sum(map(len, groups.values()))}" for name, groups in sources.items()), flush=True)
    if state is not None:
        plans = {key: VolumePlan.from_dict(value) for key, value in state["plans"].items()}
    else:
        prepared = json.loads(plan_path.read_text(encoding="utf-8")) if args.resume and plan_path.exists() else {}
        for key, cases in train_cases.items():
            if tasks[key].name in prepared:
                continue
            print(f"Fitting {tasks[key].name} preprocessing on {len(cases)} training scans", flush=True)
            prepared[tasks[key].name] = asdict(fit_volume_plan(tasks[key], cases, args.seed + key))
            write_json(plan_path, prepared)
        plans = {key: VolumePlan.from_dict(prepared[tasks[key].name]) for key in task_ids}

    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = False
    cache_limit = args.cache_gib * 2**30 if args.cache_gib else None
    dataset = StandardPatchDataset(tasks, train_cases, plans, settings, args.cache_dir, cache_limit)
    model = _make_model(tasks, settings, device, standardized=True)
    criterion = MultiTaskDiceCrossEntropyLoss(model.class_counts, present_only=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch, best, history = 0, -1.0, []
    resume_batch, resume_loss, pending_validation = 0, 0.0, False
    if state is not None:
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        if state["scaler_state"] and scaler.is_enabled():
            scaler.load_state_dict(state["scaler_state"])
        start_epoch, best, history = state["epoch"], state["best_dice"], state["history"]
        resume_batch = state.get("batch", 0)
        resume_loss = state.get("loss_sum", 0.0)
        pending_validation = state.get("pending_validation", False)
        del state

    def checkpoint(epoch, batch=0, loss_sum=0.0, pending=False):
        return {
            "epoch": epoch, "batch": batch, "loss_sum": loss_sum, "pending_validation": pending,
            "best_dice": best, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(), "plans": {key: asdict(plan) for key, plan in plans.items()},
            "experiment": experiment, "history": history,
        }

    def finish_validation(epoch):
        nonlocal best
        report = _validate_resumable(args.run_dir / f"validation-{epoch:04d}.json",
                                     model, tasks, validation, plans, args.patch_size, device)
        score = report["mean_foreground_dice"]
        history[-1]["foreground_dice"] = score
        if score is not None and score > best:
            best = score
            save_checkpoint(best_path, checkpoint(epoch))
        save_checkpoint(last_path, checkpoint(epoch))
        write_json(args.run_dir / "history.json", history)

    if pending_validation:
        finish_validation(start_epoch)
    elif history:
        write_json(args.run_dir / "history.json", history)
    batches_per_epoch = math.ceil(len(dataset) / args.batch_size)
    for epoch in range(start_epoch, args.epochs):
        dataset.epoch = epoch
        learning_rate = args.learning_rate * (0.05 + 0.95 * (1 + math.cos(math.pi * epoch / args.epochs)) / 2)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        loader = DataLoader(dataset, batch_size=args.batch_size, pin_memory=device.type == "cuda",
                            sampler=range(resume_batch * args.batch_size, len(dataset)))
        print(f"Epoch {epoch + 1}/{args.epochs} | {batches_per_epoch} batches | resuming at {resume_batch}", flush=True)

        def on_step(batches, loss_sum):
            batch = resume_batch + batches
            step = math.ceil(batch / args.accumulation)
            if step == 1 or step % args.checkpoint_every == 0 or batch == batches_per_epoch:
                total = resume_loss + loss_sum
                save_checkpoint(last_path, checkpoint(epoch, batch, total))
                print(f"Epoch {epoch + 1} batch {batch}/{batches_per_epoch} | loss {total / batch:.4f}", flush=True)

        remaining = len(loader)
        if remaining:
            mean = train_one_epoch(model, loader, optimizer, criterion, device, scaler, args.accumulation,
                                   on_step=on_step)
            loss = (resume_loss + mean * remaining) / batches_per_epoch
        else:
            loss = resume_loss / batches_per_epoch
        resume_batch, resume_loss = 0, 0.0
        print(f"Epoch {epoch + 1}/{args.epochs}: train loss {loss:.4f}", flush=True)
        history.append({"epoch": epoch + 1, "train_loss": loss})
        due = (epoch + 1) % args.validate_every == 0 or epoch + 1 == args.epochs
        save_checkpoint(last_path, checkpoint(epoch + 1, pending=due))
        if due:
            finish_validation(epoch + 1)
        else:
            write_json(args.run_dir / "history.json", history)
    print("Training complete", flush=True)
    if test:
        if not best_path.exists():
            raise RuntimeError("Validation produced no scorable foreground, so no checkpoint was selected")
        selected = torch.load(best_path, map_location="cpu", weights_only=True)
        model.load_state_dict(selected["model_state"])
        print(f"Scoring selected checkpoint from epoch {selected['epoch']}", flush=True)
        if args.val_cases:
            _validate_resumable(args.run_dir / "final-validation.json", model, tasks,
                                full_validation, plans, args.patch_size, device)
        _validate_resumable(args.run_dir / "final-test.json", model, tasks, test, plans, args.patch_size, device)


def train(args, tasks, device):
    with run_lock(args.run_dir):
        _train_locked(args, tasks, device)


def evaluate(args, tasks, device):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    standardized = "experiment" in checkpoint
    if standardized:
        config = checkpoint["experiment"]["settings"]
        signatures = checkpoint["experiment"]["tasks"]
        plans = {key: VolumePlan.from_dict(value) for key, value in checkpoint["plans"].items()}
    else:
        config = checkpoint["config"]
        signatures = checkpoint["tasks"]
        plans = {}
    current = [(task.name, task.labels, task.modalities) for task in tasks]
    expected = [(task["name"], task["labels"], task["modalities"]) for task in signatures]
    if current != expected:
        raise ValueError("Dataset tasks, modalities or label definitions differ from the checkpoint")
    ids = _select_tasks(tasks, args.tasks) if args.tasks or not standardized else sorted(plans)
    if standardized and any(key not in plans for key in ids):
        raise ValueError("The checkpoint was not trained on every requested task")
    training, held_out, test = _prepare_splits(tasks, config["validation_fraction"], config["seed"],
                                               config.get("test_fraction", 0))
    if standardized:
        training_ids = _split_names(training)
        if any(training_ids[key] != checkpoint["experiment"]["training"][key] for key in ids):
            raise ValueError("Training split differs from the checkpoint")
        experiment = checkpoint["experiment"]
        if "dataset_fingerprint" in experiment:
            keys = sorted(plans)
            sources = {"training": {key: training[key] for key in keys},
                       "validation": _select_validation(held_out, keys, config["seed"], None),
                       "test": {key: test[key] for key in keys if key in test}}
            if dataset_fingerprint(args.data_root, sources) != experiment["dataset_fingerprint"]:
                raise ValueError("Dataset fingerprint differs from the checkpoint")
    if args.split == "test" and not test:
        raise ValueError("This run did not reserve a test split")
    cases = _select_validation(test if args.split == "test" else held_out, ids, config["seed"], args.val_cases)
    model = _make_model(tasks, config, device, standardized=standardized)
    model.load_state_dict(checkpoint["model_state"])
    report = evaluate_volumes(model, tasks, cases, plans, config["patch_size"], device, progress=_progress)
    _summary(report)
    write_json(args.output, report)


def _positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train")
    evaluator = commands.add_parser("evaluate")
    for command in (trainer, evaluator):
        command.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
        command.add_argument("--tasks", nargs="+", help="Task names for a focused experiment")
        command.add_argument("--val-cases", type=_positive, help="Limit held-out cases per task for a pilot")
        command.add_argument("--cpu", action="store_true")
    trainer.add_argument("--run-dir", type=Path, default=Path("outputs/standardized"))
    trainer.add_argument("--cache-dir", type=Path, help="Optional uncompressed cache for standardized training volumes")
    trainer.add_argument("--cache-gib", type=_positive, help="Limit new standardized volume cache writes")
    trainer.add_argument("--resume", action="store_true")
    trainer.add_argument("--seed", type=int, default=42)
    trainer.add_argument("--validation-fraction", type=float, default=0.15)
    trainer.add_argument("--test-fraction", type=float, default=0, help="Reserve this fraction of remaining cases for final testing")
    trainer.add_argument("--patch-size", type=_positive, nargs=3, default=[96, 96, 64], metavar=("X", "Y", "Z"))
    trainer.add_argument("--base-channels", type=_positive, default=24)
    trainer.add_argument("--patches", type=_positive, default=1000)
    trainer.add_argument("--patches-per-case", type=_positive, default=2)
    trainer.add_argument("--batch-size", type=_positive, default=1)
    trainer.add_argument("--accumulation", type=_positive, default=2)
    trainer.add_argument("--learning-rate", type=float, default=3e-4)
    trainer.add_argument("--epochs", type=_positive, default=100)
    trainer.add_argument("--validate-every", type=_positive, default=10)
    trainer.add_argument("--checkpoint-every", type=_positive, default=25, help="Optimizer updates between durable checkpoints")
    evaluator.add_argument("checkpoint", type=Path)
    evaluator.add_argument("--output", type=Path, default=Path("outputs/volume-evaluation.json"))
    evaluator.add_argument("--split", choices=("validation", "test"), default="validation")
    args = parser.parse_args()
    tasks = discover_tasks(args.data_root)
    device = torch.device("cpu") if args.cpu else make_device(require_gpu=True)
    if args.command == "train":
        train(args, tasks, device)
    else:
        evaluate(args, tasks, device)


if __name__ == "__main__":
    main()
