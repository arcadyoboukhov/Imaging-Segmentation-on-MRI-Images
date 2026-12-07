# 3D MRI and CT segmentation

A shared 3D U-Net for the ten [Medical Segmentation Decathlon](http://medicaldecathlon.com/) tasks, with a separate output head for each task. The model has 3.21 million trainable parameters. The project includes NIfTI preprocessing, resumable training, whole-scan evaluation, and an inference command that writes masks in the source scan’s geometry.

## Results

The clearest gain was on Hippocampus. A 15-epoch task-specific run reached **0.862 Dice** on the same 39 held-out whole scans where the original shared checkpoint scored **0.761**.

| Whole-scan comparison | Earlier checkpoint | Newer checkpoint |
| --- | ---: | ---: |
| Hippocampus, 39 scans | 0.761 | **0.862** |
| BRATS, 3 scans | 0.109 | **0.349** |
| One matched scan per task, mean across 10 tasks | 0.132 | **0.435** |

The Hippocampus result comes from the task-specific run. The other two rows use the standardized shared model at epoch 85. Its best mean Dice was **0.404** on a fixed 30-scan validation set, with **0.871** on Hippocampus and **0.863** on LeftAtrium. Each task had three scans in that set. Lung Dice was **0.005**, and tumour segmentation was the weakest part of the shared model. Training was paused at epoch 87, and the 149-case reserved test was still pending.

The original run reported 0.509 Dice on sampled patches. The table uses complete scans and matches cases within each comparison. Checkpoints and dataset archives are kept locally.

## Getting started

Install Python 3.10 or later, a PyTorch build for your machine, and the remaining dependencies.

```bash
python -m pip install torch numpy scipy nibabel matplotlib
```

Place the Decathlon `Task*.tar` archives or extracted task directories under `DATA/`. Use `--data-root` to point to a different location. The slice viewer requires extracted scans.

```bash
python train_foundation.py train --run-dir outputs/standardized
python visualize_mri.py --list
```

The training run aligns images and masks using their NIfTI affines and uses the median training spacing for each task. MRI intensities are standardized per scan, and CT intensity statistics are fitted on training cases. At inference, predictions from overlapping patches are combined and mapped back to the original voxel grid.

To reproduce the focused Hippocampus run:

```bash
python train_foundation.py train --tasks Hippocampus --run-dir outputs/hippocampus --epochs 15 --patches 128 --patch-size 48 64 48 --base-channels 16 --batch-size 2 --accumulation 1 --validate-every 5
```

The ten-task experiment used 1,331 training cases, 261 validation cases, and 149 reserved test cases. Its checkpoint selection used three fixed validation scans per task. Resume with the original arguments and `--resume`. The trainer saves optimizer state and completed validation cases so an interrupted run can pick up where it left off.

```bash
python train_foundation.py train --run-dir outputs/ten-task-training --cache-dir outputs/ten-task-volume-cache --cache-gib 80 --epochs 100 --patches 600 --patches-per-case 4 --test-fraction 0.10 --val-cases 3 --validate-every 5 --checkpoint-every 10
python train_foundation.py evaluate outputs/ten-task-training/best.pt --output outputs/full-validation.json
```

On Windows with Anaconda, set `$env:MKL_THREADING_LAYER = "SEQUENTIAL"` in PowerShell if Intel OpenMP reports a duplicate runtime. Training uses CUDA by default. Add `--cpu` for small checks.

## Run inference

```bash
python segment_volume.py export outputs/ten-task-training/best.pt outputs/segmentation-model.pt
python segment_volume.py predict outputs/segmentation-model.pt --task BRATS --image brain.nii.gz --output brain-mask.nii.gz
```

Supply a 3D NIfTI for single-channel tasks or a channel-last 4D NIfTI in the task’s modality order. The export bundles weights, task definitions, and preprocessing settings. The predictor reports the package checksum and voxel counts.

## Lung experiments

The nnU-Net benchmark uses a fixed split of 49 training scans and nine validation scans. Validation scans stay outside nnU-Net’s fingerprinting and preprocessing inputs. The reference uses [nnU-Net v2.6.4](https://github.com/MIC-DKFZ/nnUNet/releases/tag/v2.6.4). The [original Decathlon paper](https://arxiv.org/html/1809.10486#S3) reports 0.692 Lung Dice for the completed entry on the official test set.

After one 250-batch epoch, the low-resolution run predicted background on all nine validation scans. Giving tumour voxels 20% of the cross-entropy contribution raised mean Dice from **0.0000 to 0.0062** in a second single run, with false positives still dominating. The benchmark also supports a coarse-to-fine comparison that measures end-to-end inference time and native-grid Dice for both resolutions and the combined model.

```powershell
python -m venv --system-site-packages outputs/reference/nnunet-env
& .\outputs\reference\nnunet-env\Scripts\python.exe -m pip install nnunetv2==2.6.4
python nnunet_benchmark.py prepare --task Lung
$bench = (Resolve-Path outputs/nnunet-benchmark).Path
$env:nnUNet_raw = Join-Path $bench "raw"
$env:nnUNet_preprocessed = Join-Path $bench "preprocessed"
$env:nnUNet_results = Join-Path $bench "results"
& .\outputs\reference\nnunet-env\Scripts\nnUNetv2_plan_and_preprocess.exe -d 6 --verify_dataset_integrity -npfp 2 -gpu_memory_target 5 -c 3d_fullres 3d_lowres -np 2 1
& .\outputs\reference\nnunet-env\Scripts\python.exe nnunet_benchmark.py first-epoch --foreground-share 0.20 --seed 42
```

The split exporter reads the saved ten-task training manifest. Use `--manifest` to point it at another saved run. See `nnunet_benchmark.py --help` for the full-resolution, low-resolution, and refinement commands.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover interrupted training, validation recovery, NIfTI geometry, and cropped inference.
