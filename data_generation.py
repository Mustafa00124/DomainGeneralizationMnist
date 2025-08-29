import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import ssl
import urllib.request

class ColorAugmentedMNIST(Dataset):
    def __init__(self, base_dataset, domain_config, transform=None):
        self.base_dataset = base_dataset
        self.domain_config = domain_config
        self.transform = transform
        
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        img, label = self.base_dataset[idx]
        img = np.array(img)
        
        # Apply color augmentation based on domain
        augmented_img = self.apply_color_augmentation(img, label, self.domain_config)
        
        if self.transform:
            augmented_img = self.transform(augmented_img)
        
        return augmented_img, label
    
    def apply_color_augmentation(self, img, label, domain_config):
        # Convert to RGB if grayscale
        if len(img.shape) == 2:
            img_rgb = np.stack([img] * 3, axis=-1)
        else:
            img_rgb = img.copy()
        
        if domain_config == 0:  # Domain 0: Blue background, red digit
            if label == 0:
                # Blue background, red digit
                mask_bg = img_rgb[:, :, 0] < 100
                img_rgb[mask_bg] = (0, 0, 255)  # Blue background
                mask_digit = img_rgb[:, :, 0] > 128
                img_rgb[mask_digit] = (255, 0, 0)  # Red digit
            elif label == 1:
                # Green background, yellow digit
                mask_bg = img_rgb[:, :, 0] < 100
                img_rgb[mask_bg] = (0, 255, 0)  # Green background
                mask_digit = img_rgb[:, :, 0] > 128
                img_rgb[mask_digit] = (255, 255, 0)  # Yellow digit
            elif label == 2:
                # Black background, white digit
                mask_bg = img_rgb[:, :, 0] < 100
                img_rgb[mask_bg] = (0, 0, 0)  # Black background
                mask_digit = img_rgb[:, :, 0] > 128
                img_rgb[mask_digit] = (255, 255, 255)  # White digit
            
        elif domain_config == 1:  # Domain 1: Pink background, orange digit / Purple background, white digit / Silver background, gold digit
            if label == 0:
                # Pink background, orange digit
                mask_bg = img_rgb[:, :, 0] < 100
                img_rgb[mask_bg] = (255, 192, 203)  # Pink background
                mask_digit = img_rgb[:, :, 0] > 128
                img_rgb[mask_digit] = (255, 165, 0)  # Orange digit
            elif label == 1:
                # Purple background, white digit
                mask_bg = img_rgb[:, :, 0] < 100
                img_rgb[mask_bg] = (128, 0, 128)  # Purple background
                mask_digit = img_rgb[:, :, 0] > 128
                img_rgb[mask_digit] = (255, 255, 255)  # White digit
            elif label == 2:
                # Silver background, gold digit
                mask_bg = img_rgb[:, :, 0] < 100
                img_rgb[mask_bg] = (192, 192, 192)  # Silver background
                mask_digit = img_rgb[:, :, 0] > 128
                img_rgb[mask_digit] = (255, 215, 0)  # Gold digit
            
        elif domain_config == 2:  # Test Domain: Gray background, neon digit / Offwhite background, shocking pink digit / Red background, white digit
            if label == 0:
                # Gray background, neon digit
                mask_bg = img_rgb[:, :, 0] < 100
                img_rgb[mask_bg] = (128, 128, 128)  # Gray background
                mask_digit = img_rgb[:, :, 0] > 128
                img_rgb[mask_digit] = (0, 255, 127)  # Neon green
            elif label == 1:
                # Offwhite background, shocking pink digit
                mask_bg = img_rgb[:, :, 0] < 100
                img_rgb[mask_bg] = (255, 255, 240)  # Offwhite background
                mask_digit = img_rgb[:, :, 0] > 128
                img_rgb[mask_digit] = (255, 20, 147)  # Shocking pink
            elif label == 2:
                # Red background, white digit
                mask_bg = img_rgb[:, :, 0] < 100
                img_rgb[mask_bg] = (255, 0, 0)  # Red background
                mask_digit = img_rgb[:, :, 0] > 128
                img_rgb[mask_digit] = (255, 255, 255)  # White digit
            
        return Image.fromarray(img_rgb.astype(np.uint8))

def download_and_process_mnist():
    """Download MNIST and create color-augmented datasets"""
    
    # Fix SSL certificate issue
    ssl._create_default_https_context = ssl._create_unverified_context
    
    # Create directories
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('data/raw', exist_ok=True)
    
    # Download MNIST
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    # Download datasets
    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )
    
    # Filter for classes 0, 1, 2
    train_indices = []
    test_indices = []
    
    for i, (_, label) in enumerate(train_dataset):
        if label in [0, 1, 2]:
            train_indices.append(i)
            if len(train_indices) >= 1500:  # 500 per class
                break
    
    for i, (_, label) in enumerate(test_dataset):
        if label in [0, 1, 2]:
            test_indices.append(i)
            if len(test_indices) >= 600:  # 200 per class
                break
    
    # Create subsets
    from torch.utils.data import Subset
    train_subset = Subset(train_dataset, train_indices)
    test_subset = Subset(test_dataset, test_indices)
    
    # Convert back to PIL for color augmentation
    def convert_to_pil(dataset_subset):
        pil_dataset = []
        for idx in dataset_subset.indices:
            img, label = dataset_subset.dataset[idx]
            # Convert tensor back to PIL
            img_pil = transforms.ToPILImage()(img)
            pil_dataset.append((img_pil, label))
        return pil_dataset
    
    train_pil_data = convert_to_pil(train_subset)
    test_pil_data = convert_to_pil(test_subset)
    
    # Create color-augmented datasets for each domain
    domains = [0, 1]  # 2 training domains
    
    for domain in domains:
        # Create domain directory
        domain_dir = f'data/processed/domain_{domain}'
        os.makedirs(domain_dir, exist_ok=True)
        
        # Create augmented dataset
        augmented_dataset = ColorAugmentedMNIST(train_pil_data, domain)
        
        # Save images
        for i, (img, label) in enumerate(augmented_dataset):
            img_path = os.path.join(domain_dir, f'img_{i}_label_{label}.png')
            img.save(img_path)
    
    # Save test data with domain 2 augmentation (test domain)
    test_dir = 'data/processed/test_domain'
    os.makedirs(test_dir, exist_ok=True)
    
    # Create test dataset with domain 2 augmentation
    test_augmented_dataset = ColorAugmentedMNIST(test_pil_data, 2)
    
    for i, (img, label) in enumerate(test_augmented_dataset):
        img_path = os.path.join(test_dir, f'img_{i}_label_{label}.png')
        img.save(img_path)
    
    print("Data generation completed!")
    print(f"Training domains created: {domains}")
    print("Test domain created: test_domain (with domain 2 augmentation)")
    print("Images saved in data/processed/")

if __name__ == "__main__":
    download_and_process_mnist()
