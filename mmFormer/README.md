# mmFormer BraTS Segmentation

This repository contains a flat-file PyTorch implementation of an mmFormer-style
model for 3D brain tumor segmentation on BraTS-style MRI data. It supports four
MRI modalities, simulated missing-modality training, deterministic validation,
MC Dropout uncertainty estimation, checkpointing, evaluation reports, and PNG
visualization of prediction slices.

## What This Project Does

The model predicts three BraTS tumor regions from 3D MRI volumes:

- `WT`: whole tumor
- `TC`: tumor core
- `ET`: enhancing tumor

Expected input modalities are:

- `t1c`
- `t1n`
- `t2f`
- `t2w`

The segmentation target is read from `seg` files and converted into the three
binary output channels above.

## Repository Structure

```text
.
|-- config.py                 # Main training configuration and hyperparameters
|-- dataset.py                # BraTS dataset loading, preprocessing, splitting
|-- model.py                  # mmFormer model architecture
|-- losses.py                 # Dice + BCE loss with deep supervision
|-- metrics.py                # Dice, HD95, ECE, running metric helpers
|-- train.py                  # Training entry point
|-- inference.py              # Single-patient inference and NIfTI export
|-- evaluate/
|   |-- step1_check_labels.py # Dataset label sanity check
|   |-- step2_evaluate.py    # Validation-set evaluation
|   `-- step3_visualize.py   # PNG slice visualization
|-- checkpoints/              # Saved model checkpoints
|-- logs/                     # Training logs and TensorBoard events
|-- visualizations/           # Saved prediction visualizations
`-- eval_results.txt          # Example/latest evaluation output
```

## Requirements

This project does not currently include a `requirements.txt`, but the code
imports the following Python packages:

```text
torch
numpy
nibabel
scipy
pyyaml
matplotlib      # required for visualization only
tensorboard     # optional, for training logs
```

A CUDA-capable GPU is strongly recommended. The default configuration uses
3D volumes of size `96 x 96 x 96`, batch size `1`, gradient accumulation, and
mixed precision training.

Example setup:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch numpy nibabel scipy pyyaml matplotlib tensorboard
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch numpy nibabel scipy pyyaml matplotlib tensorboard
```

Install the PyTorch build that matches your CUDA version from the official
PyTorch installation instructions if GPU training is needed.

## Dataset Layout

Set `DATA_ROOT` in `config.py` before training:

```python
DATA_ROOT = '/path/to/dataset'
```

By default, the loader expects these folders under `DATA_ROOT`:

```text
DATA_ROOT/
|-- training_data_additional/
|   `-- BraTS-GLI-xxxxx-xxx/
|       |-- BraTS-GLI-xxxxx-xxx-t1c.nii.gz
|       |-- BraTS-GLI-xxxxx-xxx-t1n.nii.gz
|       |-- BraTS-GLI-xxxxx-xxx-t2f.nii.gz
|       |-- BraTS-GLI-xxxxx-xxx-t2w.nii.gz
|       `-- BraTS-GLI-xxxxx-xxx-seg.nii.gz
`-- training_data1_v2/
    `-- BraTS-GLI-xxxxx-xxx/
        |-- BraTS-GLI-xxxxx-xxx-t1c.nii.gz
        |-- BraTS-GLI-xxxxx-xxx-t1n.nii.gz
        |-- BraTS-GLI-xxxxx-xxx-t2f.nii.gz
        |-- BraTS-GLI-xxxxx-xxx-t2w.nii.gz
        `-- BraTS-GLI-xxxxx-xxx-seg.nii.gz
```

The validation set is not read from a separate validation folder. Instead,
`dataset.py` combines the configured training folders and creates a deterministic
train/validation split using:

```python
VAL_SPLIT = 0.2
SEED = 42
```

## Configuration

Most training options live in `config.py`, including:

- dataset paths
- input volume size
- number of epochs
- batch size
- learning rate
- model width and transformer settings
- checkpoint and log directories
- validation and checkpoint frequency
- missing-modality training probability

Important defaults:

```python
INPUT_SIZE = (96, 96, 96)
NUM_CLASSES = 3
BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 4
MAX_EPOCHS = 300
LR = 2e-4
MISSING_MODALITY_PROB = 0.7
```

## Training

From the project root:

```bash
python train.py
```

Resume from a checkpoint:

```bash
python train.py --resume checkpoints/best_model.pth
```

Override common hyperparameters from the command line:

```bash
python train.py --lr 1e-4 --epochs 200 --batch-size 1
```

Disable MC validation:

```bash
python train.py --no-mc-val
```

Training outputs:

- checkpoints are saved in `checkpoints/`
- logs are written to `logs/train.log`
- TensorBoard files are written to `logs/tensorboard/` if TensorBoard is installed

Open TensorBoard with:

```bash
tensorboard --logdir logs/tensorboard
```

## Evaluation Workflow

Run the evaluation helpers from the project root.

### 1. Check Labels

```bash
python evaluate/step1_check_labels.py
```

This checks segmentation files for common label issues, all-zero masks, and
unexpected label values. Note that this script has its own `DATA_ROOT` constant,
so update it if your dataset path differs from the default.

Output:

```text
label_diagnostic.txt
```

### 2. Evaluate Checkpoint

```bash
python evaluate/step2_evaluate.py
```

Use a specific checkpoint:

```bash
python evaluate/step2_evaluate.py --checkpoint checkpoints/best_model.pth
```

Run MC Dropout uncertainty evaluation:

```bash
python evaluate/step2_evaluate.py --mc --passes 20
```

Output:

```text
eval_results.txt
```

### 3. Visualize Predictions

```bash
python evaluate/step3_visualize.py
```

Visualize a specific validation patient:

```bash
python evaluate/step3_visualize.py --patient BraTS-GLI-00001-000
```

Output images are saved under:

```text
visualizations/
```

Each visualization compares:

- input MRI slice
- ground-truth segmentation overlay
- predicted segmentation overlay

## Inference

`inference.py` runs single-patient inference and exports predictions,
uncertainty maps, entropy maps, and probability maps as `.nii.gz` files.

The script expects a YAML config file by default:

```bash
python inference.py \
  --config config.yaml \
  --checkpoint checkpoints/best_model.pth \
  --patient_dir /path/to/BraTS-GLI-00001-000 \
  --output_dir predictions \
  --mc_passes 20
```

If `config.yaml` does not exist, create one with values matching `config.py`.
Example:

```yaml
input_size: [96, 96, 96]
base_ch: 32
dropout_p: 0.1
num_heads: 8
inter_modal_layers: 2
```

Expected patient folder layout:

```text
BraTS-GLI-00001-000/
|-- BraTS-GLI-00001-000-t1c.nii.gz
|-- BraTS-GLI-00001-000-t1n.nii.gz
|-- BraTS-GLI-00001-000-t2f.nii.gz
`-- BraTS-GLI-00001-000-t2w.nii.gz
```

Missing modalities are allowed. The script fills missing volumes with zeros and
passes a modality-availability mask into the model.

Outputs per patient:

```text
pred_wt.nii.gz
pred_tc.nii.gz
pred_et.nii.gz
uncertainty_wt.nii.gz
uncertainty_tc.nii.gz
uncertainty_et.nii.gz
entropy_wt.nii.gz
entropy_tc.nii.gz
entropy_et.nii.gz
probability_wt.nii.gz
probability_tc.nii.gz
probability_et.nii.gz
```

## Model Summary

The architecture in `model.py` includes:

- one modality encoder per MRI modality
- intra-modality transformer blocks at the deepest encoder stage
- inter-modality transformer fusion with modality masks
- progressive decoder with skip connections
- auxiliary heads for deep supervision
- MC Dropout support through `predict_with_uncertainty()`

Input tensors:

```text
image: [B, 4, D, H, W]
mask:  [B, 4]
```

Training output:

```text
seg_out:  [B, 3, D, H, W]
aux_outs: list of auxiliary logits
```

Inference uncertainty output:

```text
mean_pred, variance, entropy
```

## Current Results

The included `eval_results.txt` reports validation metrics for the saved model.
At the time of this README, the overall scores shown there are:

```text
Dice_WT:   0.5670
Dice_TC:   0.2560
Dice_ET:   0.2704
Dice_Mean: 0.3645
ECE:       0.0965
```

These values depend on the checkpoint, dataset path, split, and evaluation mode.

## Notes and Caveats

- `config.py` is the main source of truth for training.
- `evaluate/step1_check_labels.py` has a separate hard-coded `DATA_ROOT`; update
  it before running label diagnostics.
- `inference.py` defaults to `config.yaml`, but this repository currently uses
  `config.py` for training. Create a small YAML file for inference or pass a
  custom path with `--config`.
- Checkpoints and logs can be large. Avoid committing them to version control
  unless they are intentionally part of a release.
- The current code is a flat-file research implementation, not a packaged Python
  library.

## Quick Start

```bash
# 1. Install dependencies
pip install torch numpy nibabel scipy pyyaml matplotlib tensorboard

# 2. Edit DATA_ROOT in config.py

# 3. Optional: inspect labels
python evaluate/step1_check_labels.py

# 4. Train
python train.py

# 5. Evaluate
python evaluate/step2_evaluate.py --checkpoint checkpoints/best_model.pth

# 6. Visualize
python evaluate/step3_visualize.py --checkpoint checkpoints/best_model.pth
```
