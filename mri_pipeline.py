"""Memory-safe, GPU-first multi-dataset 3D segmentation training.

The local DATA directory contains the ten Medical Segmentation Decathlon
tasks. Every task shares one task-conditioned 3D U-Net backbone while keeping
a lightweight output head with the correct number of task labels.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from visualize_mri import load_nifti


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PROJECT_DIR / "DATA"
DEFAULT_DATASET_JSON = DEFAULT_DATA_ROOT / "Task01_BrainTumour-006" / "Task01_BrainTumour" / "dataset.json"


@dataclass(frozen=True)
class TaskSpec:
    task_id: int
    name: str
    dataset_json: Path
    modalities: dict[int, str]
    labels: dict[int, str]
    archive: Path | None = None

    @property
    def num_channels(self) -> int:
        return len(self.modalities)

    @property
    def num_classes(self) -> int:
        return max(self.labels) + 1

    @property
    def is_ct(self) -> bool:
        return any(value.upper() == "CT" for value in self.modalities.values())


@dataclass(frozen=True)
class Case:
    image: Path
    label: Path | None
    case_id: str
    task_id: int = 0
    archive: Path | None = None


@dataclass
class FoundationConfig:
    data_root: str = str(DEFAULT_DATA_ROOT)
    patch_size: tuple[int, int, int] = (64, 64, 32)
    validation_fraction: float = 0.15
    seed: int = 42
    batch_size: int = 1
    train_patches_per_epoch: int = 400
    validation_patches: int = 80
    epochs: int = 50
    learning_rate: float = 2e-4
    weight_decay: float = 1e-5
    base_channels: int = 16
    task_embedding_channels: int = 8
    foreground_probability: float = 0.75
    patches_per_case: int = 2
    num_workers: int = 0
    gradient_accumulation_steps: int = 1
    require_gpu: bool = True
    checkpoint_path: str = "outputs/decathlon_foundation_best.pt"
    last_checkpoint_path: str = "outputs/decathlon_foundation_last.pt"

    def to_dict(self) -> dict:
        value = asdict(self)
        value["patch_size"] = list(self.patch_size)
        return value


TrainConfig = FoundationConfig


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def read_metadata(dataset_json: str | Path, archive: Path | None = None) -> dict:
    if archive is not None:
        from mri_data import open_archive_member

        with open_archive_member(archive, Path(dataset_json).as_posix()) as stream:
            return json.loads(stream.read().decode("utf-8-sig"))
    path = Path(dataset_json).expanduser().resolve()
    with path.open("r", encoding="utf-8-sig") as stream:
        return json.load(stream)


def class_names(metadata: dict) -> dict[int, str]:
    return {int(key): str(value) for key, value in metadata.get("labels", {}).items()}


def modality_names(metadata: dict) -> dict[int, str]:
    return {int(key): str(value) for key, value in metadata.get("modality", {}).items()}


def discover_tasks(data_root: str | Path = DEFAULT_DATA_ROOT) -> list[TaskSpec]:
    root = Path(data_root).expanduser().resolve()
    sources = [(path, None) for path in sorted(root.rglob("dataset.json"))]
    names = {read_metadata(path).get("name", path.parent.name) for path, _ in sources}
    archives = sorted(root.glob("Task*.tar"))
    if archives:
        from mri_data import archive_index

        for archive in archives:
            paths = [Path(name) for name in archive_index(archive) if Path(name).name == "dataset.json"]
            if len(paths) != 1:
                raise ValueError(f"Expected one dataset.json in {archive}")
            path = paths[0]
            name = read_metadata(path, archive).get("name", path.parent.name)
            if name not in names:
                sources.append((path, archive))
                names.add(name)
    if not sources:
        raise FileNotFoundError(f"No datasets or Decathlon .tar archives found below {root}")
    tasks = []
    for task_id, (path, archive) in enumerate(sorted(sources, key=lambda item: item[0].parent.name)):
        metadata = read_metadata(path, archive)
        labels, modalities = class_names(metadata), modality_names(metadata)
        if not labels or set(labels) != set(range(max(labels) + 1)):
            raise ValueError(f"{path} must use contiguous labels beginning at 0")
        if not modalities or set(modalities) != set(range(len(modalities))):
            raise ValueError(f"{path} must use contiguous modality indices beginning at 0")
        tasks.append(TaskSpec(task_id, str(metadata.get("name", path.parent.name)), path, modalities, labels, archive))
    return tasks


def _resolve_decathlon_path(root: Path, relative_path: str) -> Path:
    return root.joinpath(*relative_path.removeprefix("./").split("/"))


def load_cases(dataset_json: str | Path, split: str = "training", task_id: int = 0,
               archive: Path | None = None) -> list[Case]:
    path = Path(dataset_json) if archive else Path(dataset_json).expanduser().resolve()
    cases = []
    for entry in read_metadata(path, archive).get(split, []):
        if isinstance(entry, dict):
            image = _resolve_decathlon_path(path.parent, entry["image"])
            label = _resolve_decathlon_path(path.parent, entry["label"]) if entry.get("label") else None
        else:
            image, label = _resolve_decathlon_path(path.parent, str(entry)), None
        cases.append(Case(image, label, image.name.replace(".nii.gz", ""), task_id, archive))
    return cases


def load_all_cases(tasks: Sequence[TaskSpec], split: str = "training") -> dict[int, list[Case]]:
    return {task.task_id: load_cases(task.dataset_json, split, task.task_id, task.archive) for task in tasks}


def split_cases(cases: Sequence[Case], validation_fraction: float = 0.15, seed: int = 42):
    if len(cases) < 2:
        raise ValueError("At least two labeled cases are required")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    indices = np.arange(len(cases))
    np.random.default_rng(seed).shuffle(indices)
    count = min(len(cases) - 1, max(1, int(round(len(cases) * validation_fraction))))
    validation_indices = set(indices[:count].tolist())
    return (
        [case for index, case in enumerate(cases) if index not in validation_indices],
        [case for index, case in enumerate(cases) if index in validation_indices],
    )


def split_all_cases(cases_by_task, validation_fraction: float, seed: int):
    train, validation = {}, {}
    for task_id, cases in cases_by_task.items():
        train[task_id], validation[task_id] = split_cases(cases, validation_fraction, seed + task_id)
    return train, validation


def validate_files(tasks: Sequence[TaskSpec], cases_by_task: dict[int, list[Case]]) -> list[str]:
    errors = []
    for task in tasks:
        cases = cases_by_task.get(task.task_id, [])
        if not cases:
            errors.append(f"{task.name}: no training cases")
        for case in cases:
            if case.archive:
                from mri_data import archive_index

                members = archive_index(case.archive)
                image_exists = case.image.as_posix() in members
                label_exists = case.label is not None and case.label.as_posix() in members
            else:
                image_exists = case.image.is_file()
                label_exists = case.label is not None and case.label.is_file()
            if not image_exists:
                errors.append(f"missing image: {case.image}")
            if not label_exists:
                errors.append(f"missing label: {case.label}")
    return errors


@lru_cache(maxsize=1)
def _cached_raw_case(image_path: str, label_path: str) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(load_nifti(Path(image_path)).data)
    if image.ndim == 3:
        image = image[..., None]
    if image.ndim != 4:
        raise ValueError(f"Expected 3D/4D image, got {image.shape} from {image_path}")
    label = np.asarray(load_nifti(Path(label_path)).data)
    if label.ndim == 4 and label.shape[-1] == 1:
        label = label[..., 0]
    if label.shape != image.shape[:3]:
        raise ValueError(f"Image {image.shape[:3]} and label {label.shape} differ for {image_path}")
    return image, label


def load_case(case: Case) -> tuple[np.ndarray, np.ndarray | None]:
    if case.archive:
        from mri_data import open_nifti

        with open_nifti(case.image, case.archive) as volume:
            image = volume.get_fdata(dtype=np.float32, caching="unchanged")
        if case.label is None:
            return (image[..., None] if image.ndim == 3 else image), None
        with open_nifti(case.label, case.archive) as volume:
            label = np.asanyarray(volume.dataobj)
        if label.ndim == 4 and label.shape[-1] == 1:
            label = label[..., 0]
        return (image[..., None] if image.ndim == 3 else image), label
    if case.label is None:
        image = np.asarray(load_nifti(case.image).data)
        return (image[..., None] if image.ndim == 3 else image), None
    return _cached_raw_case(str(case.image), str(case.label))


def normalize_patch(image: np.ndarray, task: TaskSpec) -> np.ndarray:
    """Normalize after patch extraction to avoid copies of entire CT scans."""
    output = image.astype(np.float32, copy=True)
    for channel in range(output.shape[-1]):
        volume = output[..., channel]
        finite = np.isfinite(volume)
        if not finite.any():
            volume.fill(0)
        elif task.is_ct:
            np.nan_to_num(volume, copy=False, nan=-1000.0, posinf=1500.0, neginf=-1000.0)
            np.clip(volume, -1000.0, 1500.0, out=volume)
            volume += 1000.0
            volume /= 1250.0
            volume -= 1.0
        else:
            mask = finite & (volume != 0)
            if not mask.any():
                volume.fill(0)
                continue
            low, high = np.percentile(volume[mask], (0.5, 99.5))
            np.clip(volume, low, high, out=volume)
            mean, std = float(volume[mask].mean()), float(volume[mask].std())
            volume -= mean
            volume /= max(std, 1e-6)
            volume[~mask] = 0
    return output


def normalize_modalities(image: np.ndarray) -> np.ndarray:
    dummy = TaskSpec(0, "MRI", Path("dataset.json"), {0: "MRI"}, {0: "background"})
    return normalize_patch(image, dummy)


def _pad_to_patch(image: np.ndarray, label: np.ndarray, patch_size: Sequence[int]):
    padding = []
    for size, target in zip(image.shape[:3], patch_size):
        total = max(0, int(target) - int(size))
        padding.append((total // 2, total - total // 2))
    if any(before or after for before, after in padding):
        image = np.pad(image, [*padding, (0, 0)], mode="constant")
        label = np.pad(label, padding, mode="constant")
    return image, label


def _foreground_center(label: np.ndarray, rng: np.random.Generator):
    positive_slices = np.flatnonzero(np.any(label > 0, axis=(0, 1)))
    if not len(positive_slices):
        return None
    z = int(positive_slices[rng.integers(len(positive_slices))])
    coordinates = np.argwhere(label[:, :, z] > 0)
    xy = coordinates[rng.integers(len(coordinates))]
    return np.asarray((int(xy[0]), int(xy[1]), z))


def sample_patch(image, label, patch_size, rng, foreground_probability=0.75,
                 augment=True, task: TaskSpec | None = None, max_channels: int | None = None,
                 foreground_points=None):
    native_shape = np.asarray(label.shape)
    image, label = _pad_to_patch(image, label, patch_size)
    shape, patch = np.asarray(label.shape), np.asarray(patch_size)
    max_start = shape - patch
    center = None
    if rng.random() < foreground_probability:
        if foreground_points is None:
            center = _foreground_center(label, rng)
        elif foreground_points:
            points = foreground_points[rng.integers(len(foreground_points))]
            voxel = np.unravel_index(points[rng.integers(len(points))], native_shape)
            center = np.asarray(voxel) + (shape - native_shape) // 2
    if center is None:
        start = np.asarray([rng.integers(0, value + 1) for value in max_start])
    else:
        jitter = np.asarray([rng.integers(-max(1, p // 4), max(2, p // 4 + 1)) for p in patch])
        start = np.clip(center - patch // 2 + jitter, 0, max_start)
    x, y, z = (int(value) for value in start)
    dx, dy, dz = (int(value) for value in patch)
    image_patch = image[x:x + dx, y:y + dy, z:z + dz, :]
    label_patch = label[x:x + dx, y:y + dy, z:z + dz]
    image_patch = normalize_patch(image_patch, task) if task else image_patch.astype(np.float32, copy=True)
    if max_channels is not None and image_patch.shape[-1] < max_channels:
        image_patch = np.pad(image_patch, ((0, 0), (0, 0), (0, 0), (0, max_channels - image_patch.shape[-1])))
    if augment:
        for axis in (0, 1, 2):
            if rng.random() < 0.5:
                image_patch, label_patch = np.flip(image_patch, axis), np.flip(label_patch, axis)
    return (
        np.transpose(image_patch, (3, 2, 0, 1)).astype(np.float32, order="C"),
        np.transpose(label_patch, (2, 0, 1)).astype(np.int64, order="C"),
    )


class MultiTaskPatchDataset(Dataset):
    def __init__(self, tasks, cases_by_task, patch_size, samples_per_epoch,
                 foreground_probability=0.75, augment=True, seed=42, patches_per_case=2):
        self.tasks = list(tasks)
        self.task_by_id = {task.task_id: task for task in tasks}
        self.task_ids = [task.task_id for task in tasks]
        self.cases_by_task = {key: [c for c in value if c.label] for key, value in cases_by_task.items()}
        if any(not self.cases_by_task.get(task_id) for task_id in self.task_ids):
            raise ValueError("Every task must contain at least one labeled case")
        self.max_channels = max(task.num_channels for task in tasks)
        self.patch_size = tuple(int(value) for value in patch_size)
        if any(value % 8 for value in self.patch_size):
            raise ValueError("Every patch dimension must be divisible by 8")
        self.samples_per_epoch = int(samples_per_epoch)
        self.foreground_probability = float(foreground_probability)
        self.augment, self.seed = bool(augment), int(seed)
        self.patches_per_case = max(1, int(patches_per_case))
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, index: int):
        group = index // self.patches_per_case
        task_id = self.task_ids[group % len(self.task_ids)]
        cases = self.cases_by_task[task_id]
        cycle = group // len(self.task_ids)
        order = np.random.default_rng(self.seed + self.epoch * 1009 + task_id).permutation(len(cases))
        case = cases[int(order[cycle % len(cases)])]
        rng = np.random.default_rng(self.seed + self.epoch * self.samples_per_epoch + index)
        image, label = load_case(case)
        task = self.task_by_id[task_id]
        if label is None or image.shape[-1] != task.num_channels:
            raise ValueError(f"Invalid image/label metadata for {case.case_id}")
        image_patch, label_patch = sample_patch(
            image, label, self.patch_size, rng, self.foreground_probability,
            self.augment, task, self.max_channels
        )
        if label_patch.min() < 0 or label_patch.max() >= task.num_classes:
            raise ValueError(f"Unexpected labels in {case.label}")
        return torch.from_numpy(image_patch), torch.from_numpy(label_patch), torch.tensor(task_id)


class MRIPatchDataset(Dataset):
    def __init__(self, cases, patch_size, samples_per_epoch, foreground_probability=0.75,
                 augment=True, seed=42, patches_per_case=2):
        metadata = read_metadata(DEFAULT_DATASET_JSON)
        task = TaskSpec(0, str(metadata["name"]), DEFAULT_DATASET_JSON,
                        modality_names(metadata), class_names(metadata))
        self.inner = MultiTaskPatchDataset([task], {0: cases}, patch_size, samples_per_epoch,
                                           foreground_probability, augment, seed, patches_per_case)
    def set_epoch(self, epoch): self.inner.set_epoch(epoch)
    def __len__(self): return len(self.inner)
    def __getitem__(self, index):
        image, label, _ = self.inner[index]
        return image, label


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, residual=False) -> None:
        super().__init__()
        groups = min(8, out_channels)
        while out_channels % groups:
            groups -= 1
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels), nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels), nn.LeakyReLU(0.01, inplace=True),
        )
        self.skip = None
        if residual:
            self.skip = nn.Identity() if in_channels == out_channels else nn.Conv3d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        output = self.block(x)
        return output if self.skip is None else output + self.skip(x)


class FoundationUNet3D(nn.Module):
    def __init__(self, max_input_channels, class_counts, base_channels=16, task_embedding_channels=8,
                 *, residual=False, deep_supervision=False):
        super().__init__()
        self.max_input_channels = int(max_input_channels)
        self.class_counts = tuple(int(value) for value in class_counts)
        self.max_classes = max(self.class_counts)
        self.task_embedding = nn.Embedding(len(self.class_counts), task_embedding_channels)
        b = int(base_channels)
        self.encoder1 = ConvBlock(max_input_channels + task_embedding_channels, b, residual)
        self.encoder2, self.encoder3 = ConvBlock(b, b * 2, residual), ConvBlock(b * 2, b * 4, residual)
        self.pool, self.bottleneck = nn.MaxPool3d(2), ConvBlock(b * 4, b * 8, residual)
        self.up3, self.decoder3 = nn.ConvTranspose3d(b * 8, b * 4, 2, 2), ConvBlock(b * 8, b * 4, residual)
        self.up2, self.decoder2 = nn.ConvTranspose3d(b * 4, b * 2, 2, 2), ConvBlock(b * 4, b * 2, residual)
        self.up1, self.decoder1 = nn.ConvTranspose3d(b * 2, b, 2, 2), ConvBlock(b * 2, b, residual)
        self.heads = nn.ModuleList([nn.Conv3d(b, count, 1) for count in self.class_counts])
        self.auxiliary_heads = nn.ModuleList([
            nn.ModuleList(nn.Conv3d(width, count, 1) for count in self.class_counts)
            for width in (2 * b, 4 * b)
        ]) if deep_supervision else None

    def _head_logits(self, features, task_ids, heads):
        outputs = []
        same_task = len(set(task_ids)) == 1
        for index, task_id in enumerate(task_ids[:1] if same_task else task_ids):
            logits = heads[task_id](features if same_task else features[index:index + 1])
            if logits.shape[1] < self.max_classes:
                logits = F.pad(logits, (0, 0, 0, 0, 0, 0, 0, self.max_classes - logits.shape[1]), value=-1e4)
            outputs.append(logits)
        return torch.cat(outputs)

    def forward(self, image, task_ids):
        embedding = self.task_embedding(task_ids).to(image.dtype)
        embedding = embedding[:, :, None, None, None].expand(-1, -1, *image.shape[2:])
        e1 = self.encoder1(torch.cat((image, embedding), 1))
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))
        center = self.bottleneck(self.pool(e3))
        d3 = self.decoder3(torch.cat((self.up3(center), e3), 1))
        d2 = self.decoder2(torch.cat((self.up2(d3), e2), 1))
        features = self.decoder1(torch.cat((self.up1(d2), e1), 1))
        ids = task_ids.tolist()
        logits = self._head_logits(features, ids, self.heads)
        if self.training and self.auxiliary_heads is not None:
            return (logits, *(self._head_logits(features, ids, heads)
                              for features, heads in zip((d2, d3), self.auxiliary_heads)))
        return logits


class UNet3D(FoundationUNet3D):
    def __init__(self, in_channels, num_classes, base_channels=16):
        super().__init__(in_channels, [num_classes], base_channels, 1)
    def forward(self, image, task_ids=None):
        if task_ids is None:
            task_ids = torch.zeros(image.shape[0], dtype=torch.long, device=image.device)
        return super().forward(image, task_ids)


def _soft_dice(logits, target, num_classes, present_only=False):
    probabilities = torch.softmax(logits[:, :num_classes], 1)
    one_hot = F.one_hot(target, num_classes).permute(0, 4, 1, 2, 3).float()
    dims = (0, 2, 3, 4)
    scores = (2 * torch.sum(probabilities * one_hot, dim=dims) + 1e-5) / (torch.sum(probabilities + one_hot, dim=dims) + 1e-5)
    if present_only and num_classes > 1:
        present = one_hot.sum(dim=dims)[1:] > 0
        # Cross-entropy handles negatives when the patch has no foreground.
        return (scores[1:] * present).sum() / present.sum().clamp_min(1) + (~present.any()).float()
    return scores[1:].mean() if num_classes > 1 else scores.mean()


def soft_dice_loss(logits, target, num_classes): return 1 - _soft_dice(logits, target, num_classes)


class MultiTaskDiceCrossEntropyLoss(nn.Module):
    def __init__(self, class_counts, dice_weight=0.6, *, present_only=False):
        super().__init__()
        self.class_counts, self.dice_weight = tuple(class_counts), float(dice_weight)
        self.present_only = present_only

    def forward(self, logits, target, task_ids):
        ids = task_ids.tolist()
        if isinstance(logits, tuple):
            losses = [self._loss(logits[0], target, ids)]
            for auxiliary in logits[1:]:
                resized = F.interpolate(target[:, None].float(), size=auxiliary.shape[2:],
                                        mode="nearest-exact")[:, 0].long()
                losses.append(self._loss(auxiliary, resized, ids))
            weights = [1, 0.5, 0.25]
            return sum(weight * loss for weight, loss in zip(weights, losses)) / sum(weights)
        return self._loss(logits, target, ids)

    def _loss(self, logits, target, task_ids):
        losses = []
        for index, task_id in enumerate(task_ids):
            count = self.class_counts[task_id]
            sample_logits, sample_target = logits[index:index + 1, :count], target[index:index + 1]
            dice = _soft_dice(sample_logits, sample_target, count, self.present_only)
            losses.append((1 - self.dice_weight) * F.cross_entropy(sample_logits, sample_target) + self.dice_weight * (1 - dice))
        return torch.stack(losses).mean()


class DiceCrossEntropyLoss(nn.Module):
    def __init__(self, num_classes, dice_weight=0.6):
        super().__init__(); self.inner = MultiTaskDiceCrossEntropyLoss([num_classes], dice_weight)
    def forward(self, logits, target):
        return self.inner(logits, target, torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device))


@torch.no_grad()
def dice_per_class(logits, target, num_classes):
    prediction, scores = logits[:, :num_classes].argmax(1), []
    for class_index in range(num_classes):
        predicted, expected = prediction == class_index, target == class_index
        scores.append((2 * (predicted & expected).sum().float() + 1e-5) / (predicted.sum().float() + expected.sum().float() + 1e-5))
    return torch.stack(scores)


def make_device(require_gpu=False):
    if torch.cuda.is_available(): return torch.device("cuda")
    if require_gpu:
        raise RuntimeError("CUDA GPU required, but PyTorch cannot see one. Install CUDA-enabled PyTorch and verify torch.cuda.is_available().")
    return torch.device("cpu")


def make_loaders(config: FoundationConfig, tasks):
    all_cases = load_all_cases(tasks)
    errors = validate_files(tasks, all_cases)
    if errors: raise FileNotFoundError("Dataset validation failed:\n" + "\n".join(errors[:20]))
    train_cases, validation_cases = split_all_cases(all_cases, config.validation_fraction, config.seed)
    train_dataset = MultiTaskPatchDataset(tasks, train_cases, config.patch_size,
        config.train_patches_per_epoch, config.foreground_probability, True,
        config.seed, config.patches_per_case)
    validation_dataset = MultiTaskPatchDataset(tasks, validation_cases, config.patch_size,
        config.validation_patches, config.foreground_probability, False, config.seed + 100_000, 1)
    options = dict(batch_size=config.batch_size, num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available())
    return DataLoader(train_dataset, shuffle=False, **options), DataLoader(validation_dataset, shuffle=False, **options), train_cases, validation_cases


def train_one_epoch(model, loader: Iterable, optimizer, criterion, device, scaler=None,
                    accumulation_steps=1, *, on_step=None):
    model.train(); optimizer.zero_grad(set_to_none=True)
    total, batches, accumulation_steps = 0.0, 0, max(1, int(accumulation_steps))
    for batch_index, batch in enumerate(loader):
        if len(batch) == 2:
            images, labels = batch; task_ids = torch.zeros(images.shape[0], dtype=torch.long)
        else: images, labels, task_ids = batch
        images, labels, task_ids = images.to(device, non_blocking=True), labels.to(device, non_blocking=True), task_ids.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(images, task_ids)
            try: loss = criterion(logits, labels, task_ids)
            except TypeError: loss = criterion(logits, labels)
            group_start = batch_index // accumulation_steps * accumulation_steps
            scaled_loss = loss / min(accumulation_steps, len(loader) - group_start)
        value = float(loss.detach().cpu())
        if not math.isfinite(value):
            raise FloatingPointError(f"Non-finite training loss at batch {batch_index + 1}")
        if scaler is not None and device.type == "cuda": scaler.scale(scaled_loss).backward()
        else: scaled_loss.backward()
        should_step = (batch_index + 1) % accumulation_steps == 0 or batch_index + 1 == len(loader)
        if should_step:
            if scaler is not None and device.type == "cuda":
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
                scaler.step(optimizer); scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0); optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        total, batches = total + value, batches + 1
        if should_step and on_step is not None:
            on_step(batches, total)
    return total / max(1, batches)


@torch.no_grad()
def evaluate_multitask(model, loader, criterion, device, tasks):
    model.eval(); losses, scores = [], {task.task_id: [] for task in tasks}
    for images, labels, task_ids in loader:
        images, labels, task_ids = images.to(device, non_blocking=True), labels.to(device, non_blocking=True), task_ids.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(images, task_ids); loss = criterion(logits, labels, task_ids)
        losses.append(float(loss.cpu()))
        for index, task_id in enumerate(task_ids.tolist()):
            scores[task_id].append(dice_per_class(logits[index:index + 1], labels[index:index + 1], tasks[task_id].num_classes).cpu().numpy())
    means = {task_id: np.mean(values, 0) if values else np.full(tasks[task_id].num_classes, np.nan) for task_id, values in scores.items()}
    return float(np.mean(losses)) if losses else math.nan, means


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes):
    model.eval(); losses, scores = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device); logits = model(images)
        losses.append(float(criterion(logits, labels).cpu())); scores.append(dice_per_class(logits, labels, num_classes).cpu().numpy())
    return float(np.mean(losses)), np.mean(scores, 0)


def mean_foreground_dice(scores):
    return float(np.nanmean([np.nanmean(score[1:]) for score in scores.values() if len(score) > 1]))


def _task_records(tasks):
    return [{"task_id": t.task_id, "name": t.name, "dataset_json": str(t.dataset_json),
             "modalities": t.modalities, "labels": t.labels} for t in tasks]


def save_foundation_checkpoint(path, model, optimizer, epoch, best_dice, config, tasks, history=None):
    destination = Path(path); destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": int(epoch), "best_dice": float(best_dice), "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(), "config": config.to_dict(),
        "tasks": _task_records(tasks), "history": history or []}, destination)
    return destination


def save_checkpoint(path, model, optimizer, epoch, best_dice, config, metadata):
    task = TaskSpec(0, str(metadata.get("name", "dataset")), Path(config.data_root) / "dataset.json", modality_names(metadata), class_names(metadata))
    return save_foundation_checkpoint(path, model, optimizer, epoch, best_dice, config, [task])


def load_checkpoint(path, model, optimizer=None, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None and checkpoint.get("optimizer_state"): optimizer.load_state_dict(checkpoint["optimizer_state"])
    return checkpoint


@torch.no_grad()
def predict_patch(model, image_patch, device, task_id=0):
    model.eval(); ids = torch.tensor([task_id], device=device)
    return torch.softmax(model(image_patch.unsqueeze(0).to(device), ids), 1)[0].cpu()
