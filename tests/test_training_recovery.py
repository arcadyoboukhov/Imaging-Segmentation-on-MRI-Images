import json
import shutil
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import nibabel as nib
import numpy as np
import torch

import train_foundation
from mri_pipeline import discover_tasks
from segment_volume import export, segment


class InterruptedRun(Exception):
    pass


class TrainingRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.work = Path("outputs") / f"recovery-test-{uuid4().hex}"
        self.addCleanup(shutil.rmtree, self.work)
        data = self.work / "data"
        (data / "imagesTr").mkdir(parents=True)
        (data / "labelsTr").mkdir()
        self.affine = np.array([[0, -1.5, 0, 16], [0, 0, 2, 7], [-1, 0, 0, 5], [0, 0, 0, 1.]])
        entries = []
        for index in range(10):
            name = f"scan-{index:02d}.nii.gz"
            entry = {"image": f"./imagesTr/{name}", "label": f"./labelsTr/{name}"}
            entries.append(entry)
            values = np.random.default_rng(index).normal(size=(9, 11, 8)).astype(np.float32)
            for key, array in [("image", values), ("label", (values > 0.5).astype(np.uint8))]:
                scan = nib.Nifti1Image(array, self.affine)
                scan.header.set_xyzt_units("mm")
                scan.set_qform(self.affine, 1)
                scan.set_sform(self.affine, 2)
                nib.save(scan, data / entry[key])
        (data / "dataset.json").write_text(json.dumps({
            "name": "Fixture", "modality": {"0": "MRI"},
            "labels": {"0": "background", "1": "region"}, "training": entries,
        }), encoding="utf-8")
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        self.tasks = discover_tasks(data)
        self.device = torch.device("cpu")
        self.args = Namespace(
            data_root=data, run_dir=self.work / "uninterrupted", resume=False, tasks=None,
            seed=42, validation_fraction=0.2, test_fraction=0.25, val_cases=None, validate_every=1,
            patch_size=[8, 8, 8], base_channels=4, batch_size=1, accumulation=2, learning_rate=0.0003,
            patches=5, patches_per_case=1, epochs=1, checkpoint_every=1, cache_dir=None, cache_gib=None,
        )

    def test_resume_training_and_validation(self):
        train_foundation.train(self.args, self.tasks, self.device)
        baseline_dir = self.args.run_dir
        self.args.run_dir = self.work / "interrupted"
        with patch.object(train_foundation, "fit_volume_plan", side_effect=InterruptedRun):
            with self.assertRaises(InterruptedRun):
                train_foundation.train(self.args, self.tasks, self.device)
        self.assertTrue((self.args.run_dir / "manifest.json").is_file())
        self.assertFalse((self.args.run_dir / "last.pt").exists())
        self.args.resume = True
        save = train_foundation.save_checkpoint

        def interrupt_after_update(path, state):
            save(path, state)
            if path.name == "last.pt" and state["batch"] == 2:
                raise InterruptedRun

        with patch.object(train_foundation, "save_checkpoint", side_effect=interrupt_after_update):
            with self.assertRaises(InterruptedRun):
                train_foundation.train(self.args, self.tasks, self.device)

        with patch.object(train_foundation, "_progress", side_effect=InterruptedRun):
            with self.assertRaises(InterruptedRun):
                train_foundation.train(self.args, self.tasks, self.device)
        journal = self.args.run_dir / "validation-0001.partial.json"
        completed = json.loads(journal.read_text(encoding="utf-8"))["Fixture"]
        self.assertEqual(len(completed), 1)
        with patch.object(train_foundation, "_progress") as progress:
            train_foundation.train(self.args, self.tasks, self.device)
            self.assertNotIn(next(iter(completed)), [call.args[1] for call in progress.call_args_list])

        baseline = torch.load(baseline_dir / "last.pt", weights_only=True)
        resumed = torch.load(self.args.run_dir / "last.pt", weights_only=True)
        for name, weights in baseline["model_state"].items():
            torch.testing.assert_close(weights, resumed["model_state"][name], rtol=0, atol=0)
        self.assertEqual(baseline["history"], resumed["history"])
        self.assertEqual((baseline_dir / "final-test.json").read_bytes(),
                         (self.args.run_dir / "final-test.json").read_bytes())
        experiment = resumed["experiment"]
        partitions = [set(experiment[key][0]) for key in ("training", "validation_all", "test")]
        self.assertEqual(sum(map(len, partitions)), len(set.union(*partitions)))

    def test_export_and_segment_preserve_source_grid(self):
        train_foundation.train(self.args, self.tasks, self.device)
        bundle = self.work / "inference.pt"
        scan = self.args.data_root / "imagesTr" / "scan-00.nii.gz"
        output = self.work / "mask.nii.gz"
        exported = export(self.args.run_dir / "best.pt", bundle)
        result = segment(bundle, "Fixture", scan, output, self.device)
        self.assertEqual(result["package_sha256"], exported["sha256"])
        reference = nib.load(scan)
        mask = nib.load(output)
        np.testing.assert_allclose(mask.affine, reference.affine)
        self.assertEqual(mask.shape, reference.shape)
        self.assertEqual(mask.get_data_dtype(), np.dtype("uint8"))
        self.assertEqual(mask.header.get_xyzt_units()[0], "mm")
        self.assertEqual(int(mask.header["qform_code"]), 1)
        self.assertEqual(int(mask.header["sform_code"]), 2)
        self.assertEqual(sum(result["voxels"].values()), int(np.prod(reference.shape)))
        with self.assertRaises(FileExistsError):
            segment(bundle, "Fixture", scan, output, self.device)
        wrong = self.work / "wrong-channel-count.nii.gz"
        invalid_output = self.work / "invalid-mask.nii.gz"
        values = reference.get_fdata(dtype=np.float32)
        nib.save(nib.Nifti1Image(np.stack([values, values], axis=-1), reference.affine), wrong)
        with self.assertRaisesRegex(ValueError, "expects 1 channels"):
            segment(bundle, "Fixture", wrong, invalid_output, self.device)
        self.assertFalse(invalid_output.exists())


if __name__ == "__main__":
    unittest.main()
