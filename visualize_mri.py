#!/usr/bin/env python
"""Explore any Medical Segmentation Decathlon NIfTI volume in this project.

The viewer has no medical-imaging dependency: it reads uncompressed ``.nii`` and
gzip-compressed ``.nii.gz`` files directly and uses NumPy + Matplotlib to show
axial, coronal, and sagittal slices.  When a training image is selected, its
segmentation label is found automatically and drawn as a transparent overlay.
"""

from __future__ import annotations

import argparse
import gzip
import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_DIR / "DATA"


NIFTI_DTYPES = {
    2: "u1",       # uint8
    4: "i2",       # int16
    8: "i4",       # int32
    16: "f4",      # float32
    64: "f8",      # float64
    256: "i1",     # int8
    512: "u2",     # uint16
    768: "u4",     # uint32
    1024: "i8",    # int64
    1280: "u8",    # uint64
}


@dataclass
class Volume:
    data: np.ndarray
    spacing: tuple[float, ...]


@dataclass
class Selection:
    image: Path
    label: Path | None
    title: str
    label_names: dict[int, str]
    modality_names: dict[int, str]


def _open_nifti(path: Path) -> BinaryIO:
    return gzip.open(path, "rb") if path.name.lower().endswith(".gz") else path.open("rb")


def load_nifti(path: Path) -> Volume:
    """Load a NIfTI-1 single-file image without requiring nibabel."""
    with _open_nifti(path) as file:
        header = file.read(348)
        if len(header) != 348:
            raise ValueError(f"{path} does not contain a complete NIfTI-1 header")

        if struct.unpack("<i", header[:4])[0] == 348:
            endian = "<"
        elif struct.unpack(">i", header[:4])[0] == 348:
            endian = ">"
        else:
            raise ValueError(f"{path} is not a supported NIfTI-1 file")

        dims = struct.unpack(endian + "8h", header[40:56])
        ndim = int(dims[0])
        if not 1 <= ndim <= 7:
            raise ValueError(f"Invalid NIfTI dimension count ({ndim}) in {path}")
        shape = tuple(int(value) for value in dims[1 : ndim + 1])
        if any(value <= 0 for value in shape):
            raise ValueError(f"Invalid NIfTI shape {shape} in {path}")

        datatype = struct.unpack(endian + "h", header[70:72])[0]
        if datatype not in NIFTI_DTYPES:
            raise ValueError(
                f"NIfTI datatype code {datatype} in {path} is not supported by this viewer"
            )
        dtype = np.dtype(endian + NIFTI_DTYPES[datatype])
        pixdim = struct.unpack(endian + "8f", header[76:108])
        spacing = tuple(abs(float(value)) for value in pixdim[1 : ndim + 1])
        offset = max(352, int(struct.unpack(endian + "f", header[108:112])[0]))
        slope = float(struct.unpack(endian + "f", header[112:116])[0])
        intercept = float(struct.unpack(endian + "f", header[116:120])[0])

        file.seek(offset)
        count = int(np.prod(shape, dtype=np.int64))
        raw = file.read(count * dtype.itemsize)
        if len(raw) < count * dtype.itemsize:
            raise ValueError(f"Voxel data in {path} is shorter than its header specifies")
        data = np.frombuffer(raw, dtype=dtype, count=count).reshape(shape, order="F")
        if slope not in (0.0, 1.0) or intercept != 0.0:
            data = data.astype(np.float32) * (slope if slope else 1.0) + intercept
        else:
            data = np.asarray(data)
        return Volume(data=data, spacing=spacing)


def discover_datasets(data_dir: Path) -> list[Path]:
    return sorted(data_dir.rglob("dataset.json")) if data_dir.exists() else []


def read_dataset(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as file:
        return json.load(file)


def _numbered_names(values: object) -> dict[int, str]:
    if not isinstance(values, dict):
        return {}
    result = {}
    for key, value in values.items():
        try:
            result[int(key)] = str(value)
        except (TypeError, ValueError):
            pass
    return result


def list_datasets(data_dir: Path) -> None:
    datasets = discover_datasets(data_dir)
    if not datasets:
        print(f"No dataset.json files found below {data_dir}")
        return
    print("Available datasets:")
    for index, path in enumerate(datasets):
        metadata = read_dataset(path)
        training = metadata.get("training", [])
        test = metadata.get("test", [])
        relative = path.parent.relative_to(data_dir)
        print(
            f"  {index:>2}  {metadata.get('name', path.parent.name):<20} "
            f"{len(training):>3} train / {len(test):>3} test   {relative}"
        )


def choose_dataset(data_dir: Path, query: str | None) -> Path:
    datasets = discover_datasets(data_dir)
    if not datasets:
        raise FileNotFoundError(f"No dataset.json files were found below {data_dir}")
    if query is None:
        return datasets[0]
    if query.isdigit() and int(query) < len(datasets):
        return datasets[int(query)]
    lowered = query.lower()
    matches = []
    for path in datasets:
        metadata = read_dataset(path)
        haystack = f"{metadata.get('name', '')} {path.parent}"
        if lowered in haystack.lower():
            matches.append(path)
    if not matches:
        raise ValueError(f"No dataset matches {query!r}; run with --list to see choices")
    if len(matches) > 1:
        names = ", ".join(path.parent.name for path in matches)
        raise ValueError(f"Dataset name {query!r} is ambiguous: {names}")
    return matches[0]


def _dataset_file(base: Path, relative: str) -> Path:
    # Decathlon JSON always uses POSIX-style relative paths.
    return base.joinpath(*relative.removeprefix("./").split("/"))


def select_case(
    data_dir: Path,
    dataset_query: str | None,
    case_query: str,
    use_test: bool,
) -> Selection:
    dataset_path = choose_dataset(data_dir, dataset_query)
    metadata = read_dataset(dataset_path)
    base = dataset_path.parent
    entries = metadata.get("test" if use_test else "training", [])
    if not entries:
        raise ValueError(f"The selected dataset has no {'test' if use_test else 'training'} cases")

    entry = None
    if case_query.isdigit():
        index = int(case_query)
        if index >= len(entries):
            raise IndexError(f"Case index {index} is outside the available range 0..{len(entries)-1}")
        entry = entries[index]
    else:
        matches = [item for item in entries if case_query.lower() in str(item).lower()]
        if len(matches) != 1:
            raise ValueError(f"Case query {case_query!r} matched {len(matches)} cases")
        entry = matches[0]

    if isinstance(entry, dict):
        image = _dataset_file(base, entry["image"])
        label = _dataset_file(base, entry["label"]) if entry.get("label") else None
    else:
        image = _dataset_file(base, str(entry))
        label = None
    title = f"{metadata.get('name', base.name)} — {image.name}"
    return Selection(
        image=image,
        label=label,
        title=title,
        label_names=_numbered_names(metadata.get("labels")),
        modality_names=_numbered_names(metadata.get("modality")),
    )


def select_path(image: Path, label: Path | None) -> Selection:
    image = image.resolve()
    if label is None and image.parent.name.lower() == "imagestr":
        candidate = image.parent.parent / "labelsTr" / image.name
        if candidate.exists():
            label = candidate
    return Selection(image=image, label=label, title=image.name, label_names={}, modality_names={})


def plane_slice(volume: np.ndarray, axis: int, index: int) -> np.ndarray:
    # Rotating produces a conventional upright display while keeping image and label aligned.
    return np.rot90(np.take(volume, index, axis=axis))


def label_colors(count: int) -> ListedColormap:
    palette = [
        (0.00, 0.00, 0.00, 0.00),
        (1.00, 0.20, 0.18, 0.62),
        (0.10, 0.72, 1.00, 0.62),
        (1.00, 0.78, 0.10, 0.62),
        (0.35, 0.90, 0.35, 0.62),
        (0.78, 0.35, 1.00, 0.62),
        (1.00, 0.48, 0.12, 0.62),
    ]
    while len(palette) < count:
        index = len(palette)
        palette.append((*plt.cm.hsv(index / max(count, 1))[:3], 0.62))
    return ListedColormap(palette[:count])


class OrthogonalViewer:
    PLANE_NAMES = ("Sagittal", "Coronal", "Axial")

    def __init__(self, image: np.ndarray, label: np.ndarray | None, selection: Selection):
        self.image = image
        self.label = label
        self.selection = selection
        self.indices = [size // 2 for size in image.shape[:3]]
        self.active_axis = 2
        self.overlay_visible = label is not None

        finite = image[np.isfinite(image)]
        if finite.size:
            self.vmin, self.vmax = np.percentile(finite, (1, 99))
            if self.vmin == self.vmax:
                self.vmin, self.vmax = float(finite.min()), float(finite.max() + 1)
        else:
            self.vmin, self.vmax = 0.0, 1.0

        max_label = int(np.nanmax(label)) if label is not None and label.size else 0
        self.cmap = label_colors(max(max_label + 1, 2))
        self.norm = BoundaryNorm(np.arange(-0.5, max(max_label + 1, 2) + 0.5), self.cmap.N)
        self.figure, axes = plt.subplots(1, 3, figsize=(15, 6), constrained_layout=True)
        self.axes = list(axes)
        self.image_artists = []
        self.label_artists = []
        for axis, plot_axis in enumerate(self.axes):
            image_artist = plot_axis.imshow(
                plane_slice(image, axis, self.indices[axis]),
                cmap="gray",
                vmin=self.vmin,
                vmax=self.vmax,
                interpolation="nearest",
            )
            self.image_artists.append(image_artist)
            if label is not None:
                label_artist = plot_axis.imshow(
                    np.ma.masked_equal(plane_slice(label, axis, self.indices[axis]), 0),
                    cmap=self.cmap,
                    norm=self.norm,
                    interpolation="nearest",
                )
                self.label_artists.append(label_artist)
            else:
                self.label_artists.append(None)
            plot_axis.set_xticks([])
            plot_axis.set_yticks([])

        self.figure.canvas.mpl_connect("scroll_event", self.on_scroll)
        self.figure.canvas.mpl_connect("button_press_event", self.on_click)
        self.figure.canvas.mpl_connect("key_press_event", self.on_key)
        self.draw()

    def draw(self) -> None:
        for axis, plot_axis in enumerate(self.axes):
            self.image_artists[axis].set_data(plane_slice(self.image, axis, self.indices[axis]))
            label_artist = self.label_artists[axis]
            if label_artist is not None:
                label_artist.set_data(
                    np.ma.masked_equal(plane_slice(self.label, axis, self.indices[axis]), 0)
                )
                label_artist.set_visible(self.overlay_visible)
            marker = " •" if axis == self.active_axis else ""
            plot_axis.set_title(
                f"{self.PLANE_NAMES[axis]}{marker}\nslice {self.indices[axis] + 1}/{self.image.shape[axis]}"
            )
        overlay_hint = "  |  L: labels" if self.label is not None else ""
        self.figure.suptitle(
            f"{self.selection.title}\n"
            f"Click a view, then scroll or use ↑/↓{overlay_hint}  |  Q: close",
            fontsize=12,
        )
        self.figure.canvas.draw_idle()

    def change_slice(self, step: int) -> None:
        size = self.image.shape[self.active_axis]
        self.indices[self.active_axis] = int(np.clip(self.indices[self.active_axis] + step, 0, size - 1))
        self.draw()

    def on_click(self, event) -> None:
        if event.inaxes in self.axes:
            self.active_axis = self.axes.index(event.inaxes)
            self.draw()

    def on_scroll(self, event) -> None:
        if event.inaxes in self.axes:
            self.active_axis = self.axes.index(event.inaxes)
            self.change_slice(1 if event.button == "up" else -1)

    def on_key(self, event) -> None:
        if event.key in ("up", "right", "pageup"):
            self.change_slice(1)
        elif event.key in ("down", "left", "pagedown"):
            self.change_slice(-1)
        elif event.key and event.key.lower() == "l" and self.label is not None:
            self.overlay_visible = not self.overlay_visible
            self.draw()
        elif event.key and event.key.lower() in ("q", "escape"):
            plt.close(self.figure)


def best_slices(label: np.ndarray | None, shape: tuple[int, ...]) -> list[int]:
    if label is None or not np.any(label):
        return [size // 2 for size in shape[:3]]
    foreground = label > 0
    return [
        int(np.argmax(foreground.sum(axis=tuple(i for i in range(3) if i != axis))))
        for axis in range(3)
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactively view any NIfTI image and segmentation in DATA.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("image", nargs="?", type=Path, help="A .nii or .nii.gz image")
    parser.add_argument("--label", type=Path, help="Optional segmentation file")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Dataset root")
    parser.add_argument("--dataset", help="Dataset name fragment or index from --list")
    parser.add_argument("--case", default="0", help="Case index or filename fragment")
    parser.add_argument("--test", action="store_true", help="Choose from test rather than training cases")
    parser.add_argument("--channel", type=int, default=0, help="Channel for a 4D image")
    parser.add_argument("--list", action="store_true", help="List discovered datasets and exit")
    parser.add_argument("--save", type=Path, help="Save a three-plane PNG instead of opening a window")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.list:
        list_datasets(args.data_dir.resolve())
        return 0

    try:
        selection = (
            select_path(args.image, args.label)
            if args.image is not None
            else select_case(args.data_dir.resolve(), args.dataset, args.case, args.test)
        )
        if not selection.image.exists():
            raise FileNotFoundError(f"Image does not exist: {selection.image}")
        image_volume = load_nifti(selection.image)
        image = image_volume.data
        if image.ndim == 4:
            if not 0 <= args.channel < image.shape[3]:
                raise IndexError(f"Channel must be between 0 and {image.shape[3] - 1}")
            image = image[..., args.channel]
            modality = selection.modality_names.get(args.channel, f"channel {args.channel}")
            selection.title += f" ({modality})"
        if image.ndim != 3:
            raise ValueError(f"Expected a 3D or 4D image, but got shape {image.shape}")

        label = None
        if selection.label is not None:
            if not selection.label.exists():
                raise FileNotFoundError(f"Label does not exist: {selection.label}")
            label = load_nifti(selection.label).data
            if label.ndim == 4 and label.shape[3] == 1:
                label = label[..., 0]
            if label.shape != image.shape:
                raise ValueError(f"Image shape {image.shape} does not match label shape {label.shape}")

        viewer = OrthogonalViewer(image, label, selection)
        viewer.indices = best_slices(label, image.shape)
        viewer.draw()

        if label is not None:
            present = [int(value) for value in np.unique(label) if value != 0]
            handles = [
                Patch(
                    facecolor=viewer.cmap(viewer.norm(value)),
                    label=selection.label_names.get(value, f"label {value}"),
                )
                for value in present
            ]
            if handles:
                viewer.figure.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)), frameon=False)

        print(f"Image: {selection.image}")
        print(f"Shape: {image.shape}  spacing: {image_volume.spacing[:3]}")
        print(f"Label: {selection.label if label is not None else 'none'}")
        if args.save:
            destination = args.save.resolve()
            destination.parent.mkdir(parents=True, exist_ok=True)
            viewer.figure.savefig(destination, dpi=160, bbox_inches="tight")
            print(f"Saved: {destination}")
            plt.close(viewer.figure)
        else:
            plt.show()
        return 0
    except (FileNotFoundError, IndexError, OSError, ValueError, json.JSONDecodeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
