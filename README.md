# Domain Generalization on Color-Augmented MNIST

This project implements a domain generalization experiment using MNIST digits with color augmentation to create spurious correlations. The goal is to test how well models generalize when trained on domains with different color patterns but tested on a third domain with its own color scheme.

## Project Overview

### Dataset Setup
- **Base Dataset**: MNIST digits (classes 0, 1, 2)
- **Training**: 500 images per class per domain (1500 total per domain)
- **Testing**: 200 images per class (600 total)
- **Domains**: 2 training domains + 1 test domain

### Color Augmentation Strategy

#### Training Domain 0:
- **Class 0**: Blue background, red digit
- **Class 1**: Green background, yellow digit  
- **Class 2**: Black background, white digit

#### Training Domain 1:
- **Class 0**: Pink background, orange digit
- **Class 1**: Purple background, white digit
- **Class 2**: Silver background, gold digit

#### Test Domain 2:
- **Class 0**: Gray background, neon green digit
- **Class 1**: Off-white background, shocking pink digit
- **Class 2**: Red background, white digit

### Models
1. **SimpleCNN**: 2 conv layers (8 and 16 filters), BN, ReLU, FC, classifier
2. **PureFC**: Input → 50 units → 20 units → classifier

## Methods Tested
1. **ERM (Empirical Risk Minimization)**: Standard training with combined data from both training domains
2. **Consensus Optimization**: Filter updates by domain agreement using cosine similarity

### Consensus Modes
- **Parameter Mode**: Treat entire tensor as single vector for consensus
- **Block Mode**: Split tensor along output dimension (neurons/filters) for per-block consensus

### Training Efficiency
- **No epoch testing**: Training runs faster by only evaluating at the end
- **GPU Acceleration**: Automatically uses MPS (Metal Performance Shaders) on Mac or CUDA on Linux/Windows

## Project Structure

```
DomainGeneralizationMnist/
├── data_generation.py    # Download MNIST and create color-augmented domains
├── models.py            # CNN and FC model definitions
├── dataset.py           # Dataset loading utilities
├── train.py            # Training script
├── test.py             # Testing script
├── visualize_domains.py # Visualization utilities
├── run_example.py      # Complete workflow example
├── requirements.txt    # Python dependencies
├── README.md          # This file
├── data/              # Data directory
│   ├── raw/           # Raw MNIST data
│   ├── processed/     # Color-augmented images
│   ├── domain_samples.png      # Domain visualization
│   └── color_statistics.png    # Color distribution plots
├── checkpoints/       # Saved model weights
├── results/           # Test results and analysis
│   ├── *.png         # Confusion matrices
│   ├── *_results.json # Detailed results in JSON format
│   └── *_summary.txt  # Text summaries
└── logs/             # Training logs
```

## Setup Instructions

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate the dataset**:
   ```bash
   python data_generation.py
   ```

## Usage

### Training

Train a CNN model with ERM:
```bash
python train.py --model cnn --model_name my_cnn_erm --method erm --epochs 50
```

Train a CNN model with Consensus Optimization (Parameter Mode):
```bash
python train.py --model cnn --model_name my_cnn_consensus_param --method consensus --consensus_mode parameter --consensus_threshold 0.3 --epochs 50
```

Train a CNN model with Consensus Optimization (Block Mode):
```bash
python train.py --model cnn --model_name my_cnn_consensus_block --method consensus --consensus_mode block --consensus_threshold 0.3 --epochs 50
```

Train an FC model:
```bash
python train.py --model fc --model_name my_fc_erm --method erm --epochs 50
```

Additional training options:
- `--method`: Training method (erm/consensus, default: erm)
- `--consensus_mode`: Consensus mode (parameter/block, only for consensus method)
- `--consensus_threshold`: Consensus threshold (default: 0.7, only for consensus method)
- `--batch_size`: Batch size (default: 64)
- `--lr`: Learning rate (default: 0.001)
- `--device`: Device to use (auto/cpu/cuda/mps, default: auto)

### Testing

Test a trained model on the test domain:
```bash
python test.py --checkpoint checkpoints/my_cnn_model_best.pth
```

Test on all domains and plot confusion matrix:
```bash
python test.py --checkpoint checkpoints/my_cnn_model_best.pth --test_all_domains --plot_confusion
```

## Expected Results

When models are trained on the color-augmented domains, they may learn spurious correlations between colors and digit classes. This should result in:

1. **High accuracy on training domains** where color-digit correlations exist
2. **Lower accuracy on test domain** where these correlations don't exist
3. **Domain generalization gap** between training and test performance

### Consensus Optimization Benefits
- **Parameter Mode**: May provide better generalization by ensuring all domains agree on parameter updates
- **Block Mode**: May provide more fine-grained consensus at the feature level
- **Threshold Tuning**: Lower thresholds (0.1-0.3) allow more updates, higher thresholds (0.7+) are more restrictive

The CNN model might be more robust to color changes due to its convolutional structure, while the FC model might rely more heavily on spurious color features.

## Key Features

- **Color Augmentation**: Systematic color manipulation to create spurious correlations
- **Multiple Models**: CNN and FC architectures for comparison
- **Consensus Optimization**: Domain agreement-based training method
- **Domain Analysis**: Test performance across all domains
- **Visualization**: Confusion matrices and performance plots
- **Checkpointing**: Save and load trained models
- **GPU Acceleration**: Automatic MPS/CUDA detection for faster training
- **Efficient Training**: No epoch testing for faster training runs

## Experiment Design

This setup allows you to:
1. Train models on domains with strong color-digit correlations
2. Test generalization to a third domain with different color patterns
3. Compare ERM vs Consensus Optimization approaches
4. Analyze Parameter vs Block consensus modes
5. Tune consensus thresholds for optimal performance
6. Compare how different architectures handle spurious features

The experiment demonstrates the challenge of domain generalization when spurious correlations are present in training data and evaluates the effectiveness of consensus-based optimization methods.
