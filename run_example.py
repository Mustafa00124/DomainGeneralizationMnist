#!/usr/bin/env python3
"""
Example script to run the complete domain generalization experiment
"""

import os
import subprocess
import sys

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n{'='*50}")
    print(f"Running: {description}")
    print(f"Command: {command}")
    print(f"{'='*50}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {e}")
        print(f"Error output: {e.stderr}")
        return False

def main():
    print("Domain Generalization MNIST Experiment")
    print("=" * 50)
    
    # Step 1: Install dependencies
    print("\n1. Installing dependencies...")
    if not run_command("pip install -r requirements.txt", "Installing requirements"):
        print("Failed to install dependencies. Please install manually.")
        return
    
    # Step 2: Generate dataset
    print("\n2. Generating color-augmented dataset...")
    if not run_command("python3 data_generation.py", "Generating dataset"):
        print("Failed to generate dataset.")
        return
    
    # Step 3: Visualize domains
    print("\n3. Visualizing domain samples...")
    if not run_command("python3 visualize_domains.py", "Visualizing domains"):
        print("Failed to visualize domains.")
    
    # Step 4: Train CNN model
    print("\n4. Training CNN model...")
    if not run_command("python3 train.py --model cnn --model_name example_cnn --epochs 20", "Training CNN"):
        print("Failed to train CNN model.")
        return
    
    # Step 5: Train FC model
    print("\n5. Training FC model...")
    if not run_command("python3 train.py --model fc --model_name example_fc --epochs 20", "Training FC"):
        print("Failed to train FC model.")
        return
    
    # Step 6: Test models
    print("\n6. Testing CNN model...")
    if not run_command("python3 test.py --checkpoint checkpoints/example_cnn_best.pth --test_all_domains --plot_confusion", "Testing CNN"):
        print("Failed to test CNN model.")
    
    print("\n7. Testing FC model...")
    if not run_command("python3 test.py --checkpoint checkpoints/example_fc_best.pth --test_all_domains --plot_confusion", "Testing FC"):
        print("Failed to test FC model.")
    
    print("\n" + "="*50)
    print("Experiment completed!")
    print("Check the following outputs:")
    print("- Generated images: data/processed/")
    print("- Saved models: checkpoints/")
    print("- Visualizations: domain_samples.png, color_statistics.png")
    print("- Confusion matrices: confusion_matrix_*.png")

if __name__ == "__main__":
    main()
