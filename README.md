# BAC-Net

Official implementation of:

> **Beyond Pixel Consistency for Boundary Geometry Learning in Semi-Supervised Medical Image Segmentation**

BAC-Net is a semi-supervised medical image segmentation framework built around
cross-teaching between a U-Net and a Swin Transformer U-Net. The training
pipeline combines weak-strong consistency, boundary-aware supervision, a memory
bank for context assembly, and geometry-aware augmentation.

This repository contains the training and evaluation code for the method. The
paper citation and final publication metadata will be updated after acceptance.

**Authors:** Yuefei Wang, Hongtao Zhou, Rui Li, Zihao Liu, Kai Chen, Yang Luo,
and Kaiqi Sun

**Contact:** Yuefei Wang (<wangyuefei@cdu.edu.cn>)

## Highlights

- Cross-teaching between U-Net and Swin Transformer U-Net branches.
- Boundary gradient consistency between clean and liquify-augmented views.
- Tangent-normal boundary loss for foreground boundary supervision.
- Competitive enhancement from a memory bank of labeled instances.
- Weak-strong augmentation for unlabeled slices.
- Evaluation with Dice, Jaccard, HD95, and ASD.

## Repository Structure

```text
BAC-Net/
|-- train.py
|-- test.py
|-- val_2D.py
|-- README.md
|-- requirements.txt
|-- configs/
|   `-- swin_tiny_patch4_window7_224_lite.yaml
|-- dataloaders/
|   `-- dataset_BAC_Net.py
|-- networks/
|   |-- config.py
|   |-- net_factory.py
|   |-- unet.py
|   |-- vision_transformer.py
|   `-- swin_transformer_unet_skip_expand_decoder_sys.py
|-- utils/
|   |-- losses.py
|   `-- ramps.py
`-- pretrained_ckpt/
    `-- README.md
```

Large checkpoints, datasets, experiment logs, generated figures, and duplicate
development scripts are intentionally excluded.

## Environment

The code is intended for Python 3.8-3.10 and an NVIDIA GPU with CUDA.

```bash
conda create -n bacnet python=3.9 -y
conda activate bacnet
```

Install a PyTorch build that matches your CUDA version from the official PyTorch
instructions, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

The Swin Transformer implementation uses `timm.models.layers`, so the release
requirements keep `timm` below version 1.0.

## Data Layout

The default training and test paths follow a workspace layout with the code,
dataset, and model outputs as siblings:

```text
workspace/
|-- BAC-Net/
|-- data/
|   `-- ACDC/
`-- model/
```

Run the commands from the `BAC-Net` directory. The default output root is
`../model`.

### HDF5 Files

Each case is stored as an HDF5 file with two required datasets:

```text
image: float array, either [H, W] for a 2D slice or [D, H, W] for a volume
label: integer array with the same spatial shape as image
```

Background is class `0`. Foreground classes are consecutive integers starting
from `1`.

The data loader expects the following structure:

```text
ACDC/
|-- data/
|   |-- slices/
|   |   |-- case001_slice001.h5
|   |   `-- ...
|   `-- case001.h5
|-- train_slices.list
|-- val.list
`-- test.list
```

- `train_slices.list` contains the stems of slice files under `data/slices/`.
- `val.list` contains the stems of volume files under `data/`.
- `test.list` contains the stems of test volume files under `data/`.
- Do not include the `.h5` extension in list files.

For each training iteration, the data loader mixes labeled slices from the
beginning of `train_slices.list` with unlabeled slices according to
`labeled_num`.

## Pretrained Swin Weights

Download `swin_tiny_patch4_window7_224.pth` and place it here:

```text
pretrained_ckpt/swin_tiny_patch4_window7_224.pth
```

Download source:

<https://drive.google.com/drive/folders/1UC3XOoezeum0uck4KBVGa8osahs6rKUY>

The checkpoint is not committed because it is about 109 MB and exceeds the
regular GitHub file-size limit. The configuration uses the relative path
`./pretrained_ckpt/swin_tiny_patch4_window7_224.pth`.

## Training

The example below trains BAC-Net on ACDC with a 10% labeled split:

```bash
cd BAC-Net

python train.py \
  --root_path ../data/ACDC \
  --exp bacnet_acdc_10 \
  --label_ratio 10% \
  --batch_size 12 \
  --labeled_bs 6 \
  --max_iterations 30000 \
  --base_lr 0.01 \
  --gpu 0
```

For the 5%, 10%, 20%, and 100% splits, pass the corresponding value through
`--label_ratio` (`5%`, `10%`, `20%`, or `100%`). The number of labeled patients,
number of slices, and number of classes are selected from `--root_path`
automatically.

Outputs are written to:

```text
../model/<dataset>_<exp>_<labeled_num>_labeled/
```

The training directory contains:

```text
log.txt
log/
unet_best_model.pth
swin_unet_best_model.pth
train.py
```

### Supported Datasets

The training code detects the dataset name from `--root_path` and supports the
following label counts:

| Dataset | 5% | 10% | 20% | 100% |
| --- | ---: | ---: | ---: | ---: |
| ACDC | 3 | 7 | 14 | 70 |
| Prostate | 2 | 4 | 7 | 35 |
| Hippocampus | 8 | 16 | 31 | 156 |
| Vertebral | 5 | 10 | 21 | 106 |
| HepaticVessel | 9 | 18 | 36 | 181 |
| ATLAS | 2 | 4 | 7 | 36 |
| WORD | 4 | 7 | 14 | 72 |
| BTCV | 1 | 2 | 4 | 18 |
| KiPA22 | 2 | 4 | 8 | 42 |

## Testing

Use the same `--exp`, `--label_ratio`, dataset path, and dataset name used during
training:

```bash
python test.py \
  --root_path ../data/ACDC \
  --exp bacnet_acdc_10 \
  --label_ratio 10% \
  --model unet \
  --gpu 0
```

The current test entry point evaluates the U-Net branch and loads
`unet_best_model.pth` from the matching training output directory.

Predictions and metrics are written to:

```text
../model/<dataset>_<exp>_<labeled_num>_labeled/<model>_predictions_model/
```

The output includes:

- `<case>_pred.nii.gz`
- `<case>_img.nii.gz`
- `<case>_gt.nii.gz`
- `metrics_per_sample.csv`
- `../performance.txt` relative to the prediction directory

Reported metrics are Dice, Jaccard, HD95, and average surface distance (ASD).

## Command-Line Arguments

The most commonly used training arguments are:

| Argument | Meaning | Default |
| --- | --- | --- |
| `--root_path` | Dataset root | `../../data/ACDC` |
| `--exp` | Experiment name | `baseline` |
| `--label_ratio` | Labeled ratio | `5%` |
| `--gpu` | CUDA device index | `0` |
| `--batch_size` | Total batch size | `12` |
| `--labeled_bs` | Labeled samples per batch | `6` |
| `--max_iterations` | Training iterations | `30000` |
| `--base_lr` | SGD learning rate | `0.01` |
| `--consistency` | Consistency loss weight | `0.1` |
| `--tn_weight` | Tangent-normal loss weight | `0.1` |
| `--tn_band_tau` | Boundary band width | `5.0` |
| `--cfg` | Swin config file | `./configs/swin_tiny_patch4_window7_224_lite.yaml` |

The most commonly used test arguments are:

| Argument | Meaning | Default |
| --- | --- | --- |
| `--root_path` | Dataset root | `../../data/ACDC` |
| `--exp` | Training experiment name | `BAC_Net_CES` |
| `--label_ratio` | Labeled ratio | `10%` |
| `--model` | Checkpoint prefix | `unet` |
| `--gpu` | CUDA device index | `0` |

## Citation

If you find this work useful, please cite the paper:

```bibtex
@article{bacnet2026boundary,
  title   = {Beyond Pixel Consistency for Boundary Geometry Learning in
             Semi-Supervised Medical Image Segmentation},
  author  = {Wang, Yuefei and Zhou, Hongtao and Li, Rui and Liu, Zihao and
             Chen, Kai and Luo, Yang and Sun, Kaiqi},
  year    = {2026},
  note    = {Manuscript}
}
```

The final venue, complete author list, volume, and pages will be updated after
publication.

## Acknowledgements

This implementation builds on concepts and code patterns from U-Net,
Swin-Unet, PyTorch, timm, and MedPy. We thank the maintainers of these open
source projects.

## License

This repository is released under the MIT License. See `LICENSE`.
