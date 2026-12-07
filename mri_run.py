"""Durable run files, a single-writer lock, and dataset identity."""

import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


@contextmanager
def atomic_file(path, *, suffix=".tmp", overwrite=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".", suffix=suffix, delete=False) as stream:
            temporary = Path(stream.name)
        yield temporary
        with temporary.open("rb+") as stream:
            os.fsync(stream.fileno())
        if overwrite:
            for attempt in range(8):
                try:
                    temporary.replace(path)
                    break
                except PermissionError:
                    # A Windows reader or scanner can briefly hold the target open.
                    if os.name != "nt" or attempt == 7:
                        raise
                    time.sleep(0.05 * (attempt + 1))
        elif os.name == "nt":
            temporary.rename(path)
        else:
            os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_file(path) as temporary:
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_checkpoint(path, state, *, overwrite=True):
    with atomic_file(path, overwrite=overwrite) as temporary:
        torch.save(state, temporary)


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another trainer holds the lock for {directory}") from error
        yield


def dataset_fingerprint(root, splits):
    """Digest case membership plus archive/extracted file sizes and modification times."""
    root = Path(root).resolve()
    sources = {}
    rows = {}
    for split, by_task in splits.items():
        rows[split] = []
        for key, cases in sorted(by_task.items()):
            for case in cases:
                paths = [case.archive] if case.archive else [case.image, case.label]
                keys = []
                for path in paths:
                    resolved = path.resolve()
                    name = (resolved.relative_to(root) if resolved.is_relative_to(root) else resolved).as_posix()
                    if name not in sources:
                        stat = path.stat()
                        sources[name] = [stat.st_size, stat.st_mtime_ns]
                    keys.append(name)
                image = case.image.as_posix() if case.archive else keys[0]
                label = case.label.as_posix() if case.archive else keys[1]
                rows[split].append([key, case.case_id, keys, image, label])
    payload = json.dumps([sources, rows], separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()
