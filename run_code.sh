#!/bin/bash

# Domain Generalization Experiments
# This script runs ERM, consensus parameter, consensus block, and alpha blending experiments

echo "Starting Domain Generalization Experiments..."

# Set device to auto (will use MPS on Mac, CUDA on Linux, CPU otherwise)
export DEVICE="auto"

# Define which methods to run (space-separated)
# Available methods: erm consensus_param consensus_block alpha_param alpha_block
TRAIN_MODES=(erm consensus_block)

# Create directories
mkdir -p checkpoints/cnn/erm
mkdir -p checkpoints/cnn/consensus_parameter
mkdir -p checkpoints/cnn/consensus_block
mkdir -p checkpoints/cnn/alpha_blending_parameter
mkdir -p checkpoints/cnn/alpha_blending_block
mkdir -p results/cnn/erm
mkdir -p results/cnn/consensus_parameter
mkdir -p results/cnn/consensus_block
mkdir -p results/cnn/alpha_blending_parameter
mkdir -p results/cnn/alpha_blending_block

# Loop through each training mode
for train_mode in "${TRAIN_MODES[@]}"; do
    echo "=========================================="
    echo "Processing method: $train_mode"
    echo "=========================================="
    
    if [ "$train_mode" = "erm" ]; then
        echo "Training ERM CNN model for 5 epochs"
        python3 train.py \
            --model cnn \
            --model_name erm_cnn_5epochs \
            --method erm \
            --epochs 5 \
            --batch_size 64 \
            --lr 0.001 \
            --device $DEVICE
        
        echo "Testing ERM CNN model on all domains"
        python3 test.py \
            --checkpoint checkpoints/cnn/erm/erm_cnn_5epochs_final.pth \
            --test_all_domains \
            --plot_confusion \
            --batch_size 64 \
            --device $DEVICE
            
    elif [ "$train_mode" = "consensus_param" ]; then
        echo "Training Consensus Parameter CNN model for 5 epochs"
        python3 train.py \
            --model cnn \
            --model_name consensus_param_cnn_5epochs \
            --method consensus \
            --consensus_mode parameter \
            --consensus_threshold 1 \
            --epochs 5 \
            --batch_size 64 \
            --lr 0.001 \
            --device $DEVICE
        
        echo "Testing Consensus Parameter CNN model on all domains"
        python3 test.py \
            --checkpoint checkpoints/cnn/consensus_parameter/consensus_param_cnn_5epochs_final.pth \
            --test_all_domains \
            --plot_confusion \
            --batch_size 64 \
            --device $DEVICE
            
    elif [ "$train_mode" = "consensus_block" ]; then
        echo "Training Consensus Block CNN model for 200 epochs"
        python3 train.py \
            --model cnn \
            --model_name consensus_block_cnn_200epochs \
            --method consensus \
            --consensus_mode block \
            --consensus_threshold 0.95 \
            --epochs 200 \
            --batch_size 64 \
            --lr 0.001 \
            --device $DEVICE
        
        echo "Testing Consensus Block CNN model on all domains"
        python3 test.py \
            --checkpoint checkpoints/cnn/consensus_block/consensus_block_cnn_200epochs_final.pth \
            --test_all_domains \
            --plot_confusion \
            --batch_size 64 \
            --device $DEVICE
            
    elif [ "$train_mode" = "alpha_param" ]; then
        echo "Training Alpha Blending Parameter CNN model for 5 epochs"
        python3 train.py \
            --model cnn \
            --model_name alpha_param_cnn_5epochs \
            --method alpha_blending \
            --consensus_mode parameter \
            --consensus_threshold 1 \
            --alpha 0.9 \
            --epochs 5 \
            --batch_size 64 \
            --lr 0.001 \
            --device $DEVICE
        
        echo "Testing Alpha Blending Parameter CNN model on all domains"
        python3 test.py \
            --checkpoint checkpoints/cnn/alpha_blending_parameter/alpha_param_cnn_5epochs_final.pth \
            --test_all_domains \
            --plot_confusion \
            --batch_size 64 \
            --device $DEVICE
            
    elif [ "$train_mode" = "alpha_block" ]; then
        echo "Training Alpha Blending Block CNN model for 10 epochs"
        python3 train.py \
            --model cnn \
            --model_name alpha_block_cnn_10epochs \
            --method alpha_blending \
            --consensus_mode block \
            --consensus_threshold 0.7 \
            --alpha 0.8 \
            --epochs 10 \
            --batch_size 64 \
            --lr 0.001 \
            --device $DEVICE
        
        echo "Testing Alpha Blending Block CNN model on all domains"
        python3 test.py \
            --checkpoint checkpoints/cnn/alpha_blending_block/alpha_block_cnn_10epochs_final.pth \
            --test_all_domains \
            --plot_confusion \
            --batch_size 64 \
            --device $DEVICE
            
    else
        echo "Unknown training mode: $train_mode"
        echo "Available modes: erm consensus_param consensus_block alpha_param alpha_block"
        continue
    fi
    
    echo "Completed method: $train_mode"
    echo ""
done

echo "=========================================="
echo "All experiments completed!"
echo "Results saved in results/cnn/"
echo "Models saved in checkpoints/cnn/"
echo "=========================================="

# List the generated files
echo "Generated files:"
echo "Results:"
ls -la results/cnn/*/
echo ""
echo "Checkpoints:"
ls -la checkpoints/cnn/*/
