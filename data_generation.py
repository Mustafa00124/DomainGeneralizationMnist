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
        
        # Create masks based on original grayscale values (before any modifications)
        # Background: pixels < 128 (dark pixels)
        # Digit: pixels >= 128 (light pixels)
        original_gray = img_rgb[:, :, 0]  # Use the original grayscale values
        mask_bg = original_gray < 128
        mask_digit = original_gray >= 128
        
        if domain_config == 0:  # Domain 0: Blue background, red digit
            if label == 0:
                # Blue background, red digit
                img_rgb[mask_bg] = (0, 0, 255)  # Blue background
                img_rgb[mask_digit] = (255, 0, 0)  # Red digit
            elif label == 1:
                # Green background, yellow digit
                img_rgb[mask_bg] = (0, 255, 0)  # Green background
                img_rgb[mask_digit] = (255, 255, 0)  # Yellow digit
            elif label == 2:
                # Black background, white digit
                img_rgb[mask_bg] = (0, 0, 0)  # Black background
                img_rgb[mask_digit] = (255, 255, 255)  # White digit
            
        elif domain_config == 1:  # Domain 1: Pink background, orange digit / Purple background, white digit / Silver background, gold digit
            if label == 0:
                # Pink background, orange digit
                img_rgb[mask_bg] = (255, 192, 203)  # Pink background
                img_rgb[mask_digit] = (255, 165, 0)  # Orange digit
            elif label == 1:
                # Purple background, white digit
                img_rgb[mask_bg] = (128, 0, 128)  # Purple background
                img_rgb[mask_digit] = (255, 255, 255)  # White digit
            elif label == 2:
                # Silver background, gold digit
                img_rgb[mask_bg] = (192, 192, 192)  # Silver background
                img_rgb[mask_digit] = (255, 215, 0)  # Gold digit
            
        elif domain_config == 2:  # Domain 2: Mint digit, Saddle Brown background
            if label == 0:
                # Saddle Brown background, Mint digit
                img_rgb[mask_bg] = (139, 69, 19)  # Saddle Brown background
                img_rgb[mask_digit] = (62, 180, 137)  # Mint digit
            elif label == 1:
                # Saddle Brown background, Mint digit
                img_rgb[mask_bg] = (139, 69, 19)  # Saddle Brown background
                img_rgb[mask_digit] = (62, 180, 137)  # Mint digit
            elif label == 2:
                # Saddle Brown background, Mint digit
                img_rgb[mask_bg] = (139, 69, 19)  # Saddle Brown background
                img_rgb[mask_digit] = (62, 180, 137)  # Mint digit
                
        elif domain_config == 3:  # Test Domain 0: Anti-domain 0 (swap colors between classes)
            if label == 0:
                # Class 0 gets class 2 colors: Black background, white digit
                img_rgb[mask_bg] = (0, 0, 0)  # Black background
                img_rgb[mask_digit] = (255, 255, 255)  # White digit
            elif label == 1:
                # Class 1 gets class 0 colors: Blue background, red digit
                img_rgb[mask_bg] = (0, 0, 255)  # Blue background
                img_rgb[mask_digit] = (255, 0, 0)  # Red digit
            elif label == 2:
                # Class 2 gets class 1 colors: Green background, yellow digit
                img_rgb[mask_bg] = (0, 255, 0)  # Green background
                img_rgb[mask_digit] = (255, 255, 0)  # Yellow digit
                
        elif domain_config == 4:  # Test Domain 1: Anti-domain 1 (swap colors between classes)
            if label == 0:
                # Class 0 gets class 2 colors: Silver background, gold digit
                img_rgb[mask_bg] = (192, 192, 192)  # Silver background
                img_rgb[mask_digit] = (255, 215, 0)  # Gold digit
            elif label == 1:
                # Class 1 gets class 0 colors: Pink background, orange digit
                img_rgb[mask_bg] = (255, 192, 203)  # Pink background
                img_rgb[mask_digit] = (255, 165, 0)  # Orange digit
            elif label == 2:
                # Class 2 gets class 1 colors: Purple background, white digit
                img_rgb[mask_bg] = (128, 0, 128)  # Purple background
                img_rgb[mask_digit] = (255, 255, 255)  # White digit
                
        elif domain_config == 5:  # Test Domain 2: New Domain Same Colors
            if label == 0:
                # Off-white background, neon electric blue digit
                img_rgb[mask_bg] = (255, 255, 240)  # Off-white background
                img_rgb[mask_digit] = (0, 191, 255)  # Neon electric blue
            elif label == 1:
                # Off-white background, neon electric blue digit
                img_rgb[mask_bg] = (255, 255, 240)  # Off-white background
                img_rgb[mask_digit] = (0, 191, 255)  # Neon electric blue
            elif label == 2:
                # Off-white background, neon electric blue digit
                img_rgb[mask_bg] = (255, 255, 240)  # Off-white background
                img_rgb[mask_digit] = (0, 191, 255)  # Neon electric blue
                
        elif domain_config == 6:  # Test Domain 3: New domain Unique colors
            if label == 0:
                # Gray background, neon digit
                img_rgb[mask_bg] = (90, 90, 90)  # Gray background
                img_rgb[mask_digit] = (0, 255, 127)  # Neon green
            elif label == 1:
                # Offwhite background, shocking pink digit
                img_rgb[mask_bg] = (255, 255, 240)  # Offwhite background
                img_rgb[mask_digit] = (255, 20, 147)  # Shocking pink
            elif label == 2:
                # Red background, white digit
                img_rgb[mask_bg] = (255, 0, 0)  # Red background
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
    
    # Filter for classes 0, 1, 2 with equal distribution
    train_indices = []
    test_indices = []
    
    # Count samples per class
    train_class_counts = {0: 0, 1: 0, 2: 0}
    test_class_counts = {0: 0, 1: 0, 2: 0}
    
    # Collect training samples (500 per class = 1500 total)
    for i, (_, label) in enumerate(train_dataset):
        if label in [0, 1, 2] and train_class_counts[label] < 500:
            train_indices.append(i)
            train_class_counts[label] += 1
            if sum(train_class_counts.values()) >= 1500:  # All classes have 500 samples
                break
    
    # Collect test samples (200 per class = 600 total)
    for i, (_, label) in enumerate(test_dataset):
        if label in [0, 1, 2] and test_class_counts[label] < 200:
            test_indices.append(i)
            test_class_counts[label] += 1
            if sum(test_class_counts.values()) >= 600:  # All classes have 200 samples
                break
    
    print(f"Training samples per class: {train_class_counts}")
    print(f"Test samples per class: {test_class_counts}")
    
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
    domains = [0, 1, 2]  # 3 training domains
    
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
    
    # Save test data with multiple test domains
    test_domains = [3, 4, 5, 6]  # Test domains: 0, 1, 2, 3
    
    for test_domain_idx, domain_config in enumerate(test_domains):
        test_dir = f'data/processed/test_domain_{test_domain_idx}'
        os.makedirs(test_dir, exist_ok=True)
        
        # Create test dataset with the specified domain augmentation
        test_augmented_dataset = ColorAugmentedMNIST(test_pil_data, domain_config)
        
        for i, (img, label) in enumerate(test_augmented_dataset):
            img_path = os.path.join(test_dir, f'img_{i}_label_{label}.png')
            img.save(img_path)
    
    print("Data generation completed!")
    print(f"Training domains created: {domains}")
    print(f"Test domains created: test_domain_0, test_domain_1, test_domain_2, test_domain_3")
    print("Images saved in data/processed/")

if __name__ == "__main__":
    download_and_process_mnist()
