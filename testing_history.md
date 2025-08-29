# Domain Generalization Testing History

## Overview
This document tracks all experiments conducted to test domain generalization methods on color-augmented MNIST.

## Dataset Setup
- **Base Dataset**: MNIST digits (classes 0, 1, 2)
- **Training**: 500 images per class per domain (1500 total per domain)
- **Testing**: 200 images per class (600 total)
- **Domains**: 4 training domains + 1 test domain

### Color Augmentation Strategy
- **Domain 0**: Dark colored backgrounds (blue, green, red for digits 0, 1, 2)
- **Domain 1**: Colored digits on black background (golden, white, pink for digits 0, 1, 2)
- **Domain 2**: Colored digits on white background (red, green, orange for digits 0, 1, 2)
- **Domain 3**: Different dark colored backgrounds (indigo, teal, purple for digits 0, 1, 2)
- **Test Domain**: Original grayscale images (no color augmentation)

## Models Tested
1. **SimpleCNN**: 2 conv layers (8 and 16 filters), BN, ReLU, FC, classifier
2. **PureFC**: Input → 50 units → 20 units → classifier

## Methods Tested
1. **ERM (Empirical Risk Minimization)**: Standard training with combined data
2. **Consensus Optimization**: Filter updates by domain agreement using cosine similarity

### Consensus Modes
- **Parameter Mode**: Treat entire tensor as single vector for consensus
- **Block Mode**: Split tensor along output dimension (neurons/filters) for per-block consensus

## Experiment Results

### Initial Testing (Quick Validation)
| Model | Method | Consensus Mode | Threshold | Epochs | Train Acc | Test Acc | Gap | Notes |
|-------|--------|----------------|-----------|--------|-----------|----------|-----|-------|
| CNN | ERM | - | - | 3 | 99.33% | 98.17% | 1.17% | Baseline |
| CNN | Consensus | Parameter | 0.7 | 3 | 25.98% | 21.0% | 4.98% | Too restrictive |
| CNN | Consensus | Parameter | 0.3 | 3 | 69.87% | 89.83% | -19.96% | Much better |
| FC | ERM | - | - | 3 | 98.15% | 96.83% | 1.32% | Baseline |
| FC | Consensus | Parameter | 0.3 | 3 | 50.28% | 37.83% | 12.45% | Poor performance |

## Issues Found and Fixed
1. **Base Optimizer Initialization**: Fixed in ConsensusOptimizer to use `self.param_groups`
2. **1D Tensor Handling**: Added fallback to parameter mode for bias terms in block mode
3. **Results Organization**: Organized results into folders by method and mode
4. **Consensus Threshold**: 0.7 was too restrictive, 0.3 works better

## Next Steps
- [ ] Test both parameter and block modes for CNN and FC
- [ ] Try different consensus thresholds (0.1, 0.2, 0.4, 0.5)
- [ ] Test with more epochs (10, 20, 50)
- [ ] Compare with other domain generalization methods
- [ ] Analyze which layers benefit most from consensus

## Key Observations
1. **Consensus threshold matters**: 0.7 is too restrictive, suppresses too many updates
2. **CNN vs FC**: CNN seems to benefit more from consensus than FC
3. **Domain gap**: ERM shows small gaps, consensus shows varying gaps depending on threshold
4. **Training stability**: Consensus requires careful tuning of hyperparameters
