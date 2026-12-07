import unittest
from pathlib import Path

import numpy as np
import torch

from mri_evaluation import predict_volume
from mri_pipeline import TaskSpec
from nnunet_benchmark import ForegroundBalancedCrossEntropy, _refine_prediction


class PointwiseModel(torch.nn.Module):
    max_input_channels = 1

    def forward(self, inputs, task_ids):
        values = inputs[:, 0]
        return torch.stack((-values, values), dim=1)


class InferenceROITest(unittest.TestCase):
    def test_foreground_cross_entropy_has_fixed_class_share(self):
        objective = ForegroundBalancedCrossEntropy(0.20)
        logits = torch.zeros((1, 2, 10), requires_grad=True)
        labels = torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
        objective(logits, labels).backward()
        # At equal logits the foreground voxel gets 20% of the class-gradient mass.
        torch.testing.assert_close(logits.grad[0, 1, 0], torch.tensor(-0.10))
        torch.testing.assert_close(logits.grad[0, 0, 1:].sum(), torch.tensor(-0.40))
        for label in (0, 1):
            targets = torch.full_like(labels, label)
            torch.testing.assert_close(
                objective(logits.detach(), targets),
                torch.nn.functional.cross_entropy(logits.detach(), targets),
            )

    def test_region_preserves_dense_predictions_inside_and_skips_tiles(self):
        task = TaskSpec(0, "Fixture", Path("dataset.json"), {0: "CT"}, {0: "background", 1: "region"})
        image = np.random.default_rng(37).normal(size=(24, 20, 6, 1)).astype(np.float32)
        region = np.zeros(image.shape[:3], dtype=bool)
        region[3:8, 9:13, 1:5] = True
        model, device = PointwiseModel(), torch.device("cpu")
        dense_stats, sparse_stats = {}, {}
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        dense = predict_volume(model, image, task, (8, 8, 8), device, statistics=dense_stats)
        sparse = predict_volume(model, image, task, (8, 8, 8), device, roi=region, statistics=sparse_stats)
        np.testing.assert_array_equal(sparse[region], dense[region])
        self.assertFalse(sparse[~region].any())
        self.assertLess(sparse_stats["windows"], dense_stats["windows"])

    def test_coarse_refinement_stitches_crop_and_falls_back_for_empty_mask(self):
        image = np.zeros((1, 16, 20, 24), dtype=np.float32)
        coarse = np.zeros_like(image[0], dtype=np.uint8)
        coarse[0, 10, 10] = 1
        image[0, 1, 10, 10] = 1
        image[0, 12, 10, 10] = 1
        sizes = []

        def predict(crop, _):
            sizes.append(crop.shape[1:])
            return (crop[0] > 0).astype(np.uint8)

        properties = {"spacing": (8.0, 8.0, 8.0)}
        refined, details = _refine_prediction(image, properties, coarse, predict)
        self.assertEqual(sizes[-1], (4, 7, 7))
        self.assertEqual(details["reason"], "coarse_crop")
        self.assertEqual(refined.shape, coarse.shape)
        self.assertEqual(refined.sum(), 1)
        self.assertEqual(refined[1, 10, 10], 1)
        full, details = _refine_prediction(image, properties, np.zeros_like(coarse), predict)
        np.testing.assert_array_equal(full, image[0])
        self.assertEqual(details["reason"], "no_coarse_foreground")
        np.testing.assert_array_equal(
            _refine_prediction(image, properties, np.ones_like(coarse), predict)[0], full
        )
