# Imaging segmentation on MRI and CT scans

This project explores 3D medical image segmentation across the ten tasks in the Medical Segmentation Decathlon. It reads NIfTI scans, samples small 3D patches, and trains one U-Net backbone with a separate prediction head for each task. The scans include MRI and CT; the brain tumour task uses four MRI sequences.

## What the model does

The model predicts a label for every voxel in a patch. Shared layers learn features across tasks, while each task's output head predicts its own anatomy or tumour classes. MRI patches are clipped and standardized using nonzero voxels. CT patches are clipped to a fixed intensity range. Training samples foreground patches more often so small structures appear regularly.

## Recorded results

An existing local training run completed 50 epochs on an NVIDIA GeForce RTX 5060 Laptop GPU. It used 400 training patches and 80 validation patches per epoch, with 64 × 64 × 32 voxel patches. The model had 1,406,539 parameters.

| Measure | Recorded value |
| --- | ---: |
| Best mean foreground Dice on validation patches | **0.5093** (epoch 46) |
| Final mean foreground Dice on validation patches | 0.5069 (epoch 50) |
| Final training loss | 0.4958 |
| Final validation loss | 0.5615 |

Dice measures overlap between a prediction and its reference mask: 1 is perfect overlap and 0 is none. Here it is calculated per foreground class on sampled validation patches, then averaged across tasks. These figures are an experiment log, not a full-volume test-set benchmark. Validation is based on a seeded 15% case split within each task; results may differ with another split or run.

The local dataset catalog found **1,741 labeled training volumes** across the ten tasks. The data and trained weights are not distributed in this repository.

## Files

- `mri_pipeline.py`: dataset discovery, preprocessing, patch sampling, shared 3D U-Net, training, and evaluation functions.
- `visualize_mri.py`: a viewer for axial, coronal, and sagittal slices with segmentation overlays.

## Get started

Use Python 3.10 or newer. Install NumPy, Matplotlib, and a PyTorch build appropriate for your machine. CUDA is required by the training configuration shown below.

```bash
python -m pip install numpy matplotlib torch
```

Download the [Medical Segmentation Decathlon](http://medicaldecathlon.com/) tasks and extract them under `DATA/`, leaving each task's `dataset.json`, images, and labels together. The pipeline discovers task metadata recursively beneath that directory.

To inspect the available datasets and view a labeled case:

```bash
python visualize_mri.py --list
python visualize_mri.py --dataset BRATS --case 0
```

To train from a Python session in the repository root:

```python
import torch
from mri_pipeline import (
    FoundationConfig, FoundationUNet3D, MultiTaskDiceCrossEntropyLoss,
    discover_tasks, make_device, make_loaders, mean_foreground_dice,
    evaluate_multitask, seed_everything, train_one_epoch,
)

config = FoundationConfig()
seed_everything(config.seed)
tasks = discover_tasks(config.data_root)
train_loader, val_loader, _, _ = make_loaders(config, tasks)
device = make_device(config.require_gpu)
model = FoundationUNet3D(4, [t.num_classes for t in tasks],
                         config.base_channels, config.task_embedding_channels).to(device)
loss_fn = MultiTaskDiceCrossEntropyLoss([t.num_classes for t in tasks])
optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                              weight_decay=config.weight_decay)

for epoch in range(config.epochs):
    train_loader.dataset.set_epoch(epoch)
    val_loader.dataset.set_epoch(epoch)
    train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
    val_loss, scores = evaluate_multitask(model, val_loader, loss_fn, device, tasks)
    print(epoch + 1, train_loss, val_loss, mean_foreground_dice(scores))
```

This example prints metrics but does not save a checkpoint. See `save_foundation_checkpoint` in `mri_pipeline.py` if you want to retain trained weights.
