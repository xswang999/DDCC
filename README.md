# DDCC

This repository implements a Multi-Source Multi-Target (MSMT) domain adaptation framework using Dynamic Dual Contrastive Constraints(DDCC) for cross-domain image classification tasks.

## Overview

The framework addresses the challenging problem of adapting models trained on multiple source domains to multiple target domains simultaneously. It combines two complementary discrepancy measures:

- **D-CCC**
- **D-DCC**

## Key Features

- Multi-source and multi-target domain adaptation
- Dynamic weight
- Pseudo-label generation
- ResNet-based feature extraction with pretrained weights support

## Project Structure

```
.
├── config/              # Configuration files
│   └── config.py        # Default configuration settings
├── data/                # Data loading and preprocessing
│   ├── categorical_dataset.py
│   ├── custom_dataset_dataloader.py
│   ├── image_folder.py
│   ├── single_dataset.py
│   └── utils.py
├── discrepancy/         # Discrepancy computation modules
│   ├── D-CCC.py         # Class-conditional discrepancy
│   ├── D-DCC.py         # Domain-conditional discrepancy
│   └── dynamic_weight_scheduler.py
├── experiments/
│   ├── config/          # Experiment-specific YAML configs
│   ├── dataset/         # Dataset directory
│   └── results/         # Training results and checkpoints
├── model/               # Neural network models
│   ├── model.py         # Main DDCC network
│   ├── resnet.py        # ResNet backbone
│   └── utils.py         # Model utilities
├── solver/              # Training logic
│   ├── base_solver.py   # Base solver class
│   ├── clustering.py    # Pseudo-label clustering
│   └── utils.py         # Solver utilities
├── tools/               # Training and data preparation scripts
│   ├── train.py         # Main training script
│   └── prepare_data.py  # Data loader preparation
└── utils/               # General utilities
    └── utils.py
```

## Installation

### Requirements

- Python 3.7+
- PyTorch 1.8+
- torchvision
- easydict
- PIL
- numpy

```bash
pip install torch torchvision pyyaml easydict pillow numpy
```

## Dataset Preparation

1. Organize your dataset following this structure:
```
dataset_root/
├── SourceDomain1/
│   ├── class1/
│   ├── class2/
│   └── ...
├── SourceDomain2/
│   └── ...
└── TargetDomain/
    └── ...
```

2. Create a `category.txt` file listing all class names (one per line)

## Configuration

Edit the YAML configuration file in `experiments/config/` or modify `config/config.py`:

### Key Parameters

- `DATASET.SOURCE_NAMES`: List of source domain names
- `DATASET.TARGET_NAMES`: List of target domain names
- `DATASET.NUM_CLASSES`: Number of classes
- `TRAIN.MAX_ITERATIONS`: Maximum training iterations
- `TRAIN.BASE_LR`: Base learning rate
- `CC.TOTAL_LOSS_WEIGHT`: Weight for alignment loss
- `CC.WEIGHT_SCHEDULE_TYPE`: Weight scheduling scheme ('fixed' or 'dynamic_weights')
- `CLUSTERING.PSEUDO_LABEL_THRESHOLD`: Confidence threshold for pseudo-labels
- `SEED`: Random seed for reproducibility
...

## Training

### Advanced Options

```bash
python tools/train.py \
    --cfg experiments/config/your_config.yaml \
    --method MSMT_DDCC \
    --exp_name my_experiment \
    --seed 42
```

### Resume Training

```bash
python tools/train.py \
    --cfg experiments/config/your_config.yaml \
    --resume path/to/checkpoint.resume
```

### Command-Line Arguments

- `--cfg`: Path to configuration YAML file
- `--method`: Training method (default: MSMT_DDCC)
- `--exp_name`: Experiment name for saving results
- `--seed`: Random seed for reproducibility
- `--weights`: Path to pretrained weights
- `--resume`: Path to checkpoint for resuming training
- `--set`: Override config values (e.g., `--set TRAIN.BASE_LR 0.001`)
...

## Method Details

### Training Process

1. **Initialization**: Load pretrained ResNet backbone with ImageNet weights
2. **Pseudo-Label Generation**: Generate pseudo-labels for target domains using source domain centers
3. **Alignment**: Compute D-CCC and D-DCC losses
4. **Dynamic Weighting**: Adaptively balance D-CCC and D-DCC based on component magnitudes
5. **Classification Loss**: Train classifier on labeled source data

### Loss Function

```
Total Loss = CE_Loss + λ*(D-CCC_Loss + D-DCC_Loss)
```

Where:
- `CE_Loss`: Cross-entropy loss on source
- `λ`: Total alignment loss weight

## Results
Training checkpoints and logs are saved in:
```
experiments/results/{DATASET_NAME}/{EXP_NAME}/
```

## Example: Office-Home Dataset

```bash
python tools/train.py \
    --cfg experiments/config/Office-Home/Art_Product_to_Clipart_RealWorld.yaml \
    --exp_name officehome_experiment \
    --seed 42
```

This trains on Art and Product as source domains, and adapts to Clipart and RealWorld as target domains.

## Evaluation

The model is automatically evaluated on target domains every `TEST_INTERVAL` iterations during training. Final accuracy is reported at the end of training.

## Reproducibility

For reproducible results:
1. Set `SEED` in config or use `--seed` argument
2. All random number generators are seeded (Python, NumPy, PyTorch)

## Acknowledgments

- ResNet implementation based on torchvision models
