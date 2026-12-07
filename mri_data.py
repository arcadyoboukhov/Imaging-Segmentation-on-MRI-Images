"""NIfTI geometry, training-only preprocessing plans, and standardized volumes."""

from __future__ import annotations

import gzip
import hashlib
import json
import tarfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform


@lru_cache(maxsize=16)
def archive_index(path: Path):
    with tarfile.open(path, "r:") as archive:
        return {PurePosixPath(member.name).as_posix(): member for member in archive if member.isfile()}


@contextmanager
def open_archive_member(archive: Path, name: str):
    member = archive_index(archive).get(name)
    if member is None:
        raise FileNotFoundError(f"{name} in {archive}")
    with tarfile.open(archive, "r:") as stream, stream.extractfile(member) as file:
        yield file


@contextmanager
def open_nifti(path: Path, archive: Path | None = None):
    if archive is None:
        yield nib.load(path)
        return
    with open_archive_member(archive, path.as_posix()) as raw:
        if path.suffix == ".gz":
            with gzip.GzipFile(fileobj=raw) as stream:
                yield nib.Nifti1Image.from_file_map({"image": nib.FileHolder(fileobj=stream)})
        else:
            yield nib.Nifti1Image.from_file_map({"image": nib.FileHolder(fileobj=raw)})


def _ras_spacing(volume):
    affine = volume.affine
    spacing = nib.affines.voxel_sizes(affine)
    if not np.isfinite(affine).all() or np.any(spacing <= 0):
        raise ValueError("Invalid NIfTI affine")
    axes = nib.orientations.io_orientation(affine)
    if not np.isfinite(axes).all():
        raise ValueError("Degenerate NIfTI affine")
    # The second result is the millimetre conversion for the affine.
    unit = volume.header.get_xyzt_units()[0]
    factor = {"unknown": 1, "mm": 1, "meter": 1000, "micron": 0.001}[unit]
    return spacing[np.argsort(axes[:, 0])] * factor, factor


def _affine_mm(volume):
    _, factor = _ras_spacing(volume)
    affine = volume.affine.copy()
    affine[:3] *= factor
    return affine


def _validated_arrays(image_nii, label_nii, task, case, canonical):
    _ras_spacing(image_nii)
    _ras_spacing(label_nii)
    if canonical:
        image_nii = nib.as_closest_canonical(image_nii)
        label_nii = nib.as_closest_canonical(label_nii)
    image = image_nii.get_fdata(dtype=np.float32, caching="unchanged")
    if image.ndim == 3:
        image = image[..., None]
    label = np.asanyarray(label_nii.dataobj)
    if label.ndim == 4 and label.shape[-1] == 1:
        label = label[..., 0]
    image_affine, label_affine = _affine_mm(image_nii), _affine_mm(label_nii)
    if image.ndim != 4 or image.shape[-1] != task.num_channels or image.shape[:3] != label.shape:
        raise ValueError(f"Image and label grids or modalities disagree for {case.case_id}")
    delta = np.abs(image_affine[:3] - label_affine[:3])
    corner_error_mm = delta[:, :3] @ (np.asarray(label.shape) - 1) + delta[:, 3]
    if np.any(corner_error_mm > 0.1):
        raise ValueError(f"Image and label affines disagree for {case.case_id}")
    if not np.issubdtype(label.dtype, np.integer):
        if not np.isfinite(label).all() or np.any(label != np.floor(label)):
            raise ValueError(f"Non-integer labels in {case.label}")
    if label.min() < 0 or label.max() >= task.num_classes:
        raise ValueError(f"Unknown labels in {case.label}")
    return image, label.astype(np.min_scalar_type(task.num_classes - 1), copy=False), image_affine


def read_case(case, task, *, canonical=True):
    if case.label is None:
        raise ValueError(f"Missing label for {case.case_id}")
    with open_nifti(case.image, case.archive) as image, open_nifti(case.label, case.archive) as label:
        return _validated_arrays(image, label, task, case, canonical)


@dataclass(frozen=True)
class VolumePlan:
    spacing_mm: tuple[float, float, float]
    ct_channels: dict[int, tuple[float, float, float, float]]

    @classmethod
    def from_dict(cls, value):
        return cls(tuple(value["spacing_mm"]), {
            int(channel): tuple(stats) for channel, stats in value["ct_channels"].items()
        })


def fit_volume_plan(task, cases, seed=42, max_ct_cases=32):
    """Fit spacing and bounded samples of foreground CT intensities on training cases."""
    spacings = []
    ct_samples = {channel: [] for channel, name in task.modalities.items() if name.upper() == "CT"}
    rng = np.random.default_rng(seed)
    ct_indices = set(rng.choice(len(cases), min(max_ct_cases, len(cases)), replace=False)) if ct_samples else set()
    for index, case in enumerate(cases):
        if index in ct_indices:
            image, label, affine = read_case(case, task)
            spacings.append(nib.affines.voxel_sizes(affine))
            foreground = np.flatnonzero(label)
            if foreground.size > 2048:
                foreground = rng.choice(foreground, 2048, replace=False)
            coords = np.unravel_index(foreground, label.shape)
            for channel in ct_samples:
                samples = image[(*coords, channel)]
                ct_samples[channel].append(samples[np.isfinite(samples)])
        else:
            with open_nifti(case.image, case.archive) as volume:
                spacing, _ = _ras_spacing(volume)
                spacings.append(spacing)
    if not spacings:
        raise ValueError(f"No training cases for {task.name}")
    ct_channels = {}
    for channel, samples in ct_samples.items():
        samples = np.concatenate(samples)
        if not samples.size:
            raise ValueError(f"No finite CT foreground intensities for {task.name}")
        low, high = np.percentile(samples, (0.5, 99.5))
        clipped = np.clip(samples, low, high)
        ct_channels[channel] = tuple(map(float, (low, high, clipped.mean(), clipped.std())))
    return VolumePlan(tuple(map(float, np.median(spacings, axis=0))), ct_channels)


def _normalize_volume(image, plan):
    for index in range(image.shape[-1]):
        channel = image[..., index]
        finite = np.isfinite(channel)
        if index in plan.ct_channels:
            low, high, mean, std = plan.ct_channels[index]
            channel[~finite] = low
        else:
            finite &= channel != 0
            if not finite.any():
                channel.fill(0)
                continue
            valid = channel[finite]
            low, high = np.percentile(valid, (0.5, 99.5))
            np.clip(valid, low, high, out=valid)
            mean, std = valid.mean(), valid.std()
        np.clip(channel, low, high, out=channel)
        channel -= mean
        channel /= max(std, 1e-6)
        if index not in plan.ct_channels:
            channel[~finite] = 0


def resample_voxels(values, source_affine, shape, target_affine, *, order, fill=0):
    mapping = np.linalg.solve(source_affine, target_affine)
    if values.shape == tuple(shape) and np.allclose(mapping, np.eye(4), rtol=0, atol=1e-6):
        return values
    mapping[np.abs(mapping) < 1e-10] = 0
    return affine_transform(values, mapping[:3, :3], mapping[:3, 3],
                            output_shape=tuple(shape), order=order, mode="grid-constant", cval=fill)


def prepare_volume(image, label, affine, plan, *, resample_label=True):
    spacing = nib.affines.voxel_sizes(affine)
    target = np.asarray(plan.spacing_mm)
    native_shape = image.shape[:3]
    shape = np.maximum(1, np.ceil(np.round((np.asarray(native_shape) - 1) * spacing / target, 6)).astype(int) + 1)
    target_affine = affine.copy()
    target_affine[:3, :3] *= target / spacing
    target_affine[:3, 3] += (affine[:3, :3] @ (np.asarray(native_shape) - 1)
                              - target_affine[:3, :3] @ (shape - 1)) / 2
    if not image.flags.writeable:
        image = image.copy()
    _normalize_volume(image, plan)
    if tuple(shape) != native_shape or not np.allclose(affine, target_affine, rtol=0, atol=1e-6):
        channels = np.empty((*shape, image.shape[-1]), dtype=np.float32)
        for channel in range(image.shape[-1]):
            fill = 0
            if channel in plan.ct_channels:
                low, _, mean, std = plan.ct_channels[channel]
                fill = (low - mean) / max(std, 1e-6)
            channels[..., channel] = resample_voxels(
                image[..., channel], affine, shape, target_affine, order=1, fill=fill
            )
        image = channels
        if resample_label and label is not None:
            label = resample_voxels(label, affine, shape, target_affine, order=0)
    return image, label, target_affine


def _case_cache_key(case, plan):
    paths = [case.archive] if case.archive else [case.image, case.label]
    inputs = [(str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in paths]
    payload = [1, str(case.image), str(case.label), inputs, asdict(plan)]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def training_volume(case, task, plan, cache_dir=None, cache_limit_bytes=None):
    path = Path(cache_dir) / f"{_case_cache_key(case, plan)}.npz" if cache_dir else None
    if path is not None and path.is_file():
        with np.load(path) as saved:
            return saved["image"], saved["label"]
    image, label, _ = prepare_volume(*read_case(case, task), plan)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if cache_limit_bytes is not None:
            used = sum(entry.stat().st_size for entry in path.parent.glob("*.npz"))
            if used + image.nbytes + label.nbytes + 1024 > cache_limit_bytes:
                return image, label
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                np.savez(stream, image=image, label=label)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return image, label
