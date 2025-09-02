import matplotlib.pyplot as plt
import numpy as np
import os
from PIL import Image
import torchvision.transforms as transforms

def visualize_domain_samples():
    """Visualize sample images from each domain"""
    
    # Create data folder if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # Training domains
    train_domains = [0, 1, 2]  # Updated to include new domain 2
    # Test domains
    test_domains = ['test_domain_0', 'test_domain_1', 'test_domain_2', 'test_domain_3']
    
    # Create a side-by-side layout: training domains on left, test domains on right
    fig, axes = plt.subplots(3, 6, figsize=(20, 12))  # 3 rows (classes), 6 columns (3 train + 3 test)
    fig.suptitle('Color-Augmented MNIST Samples: Training Domains (Left) vs Test Domains (Right)', fontsize=16)
    
    # Plot training domains on the left side (columns 0, 1, 2)
    for domain_idx, domain in enumerate(train_domains):
        domain_path = f'data/processed/domain_{domain}'
        
        # Get sample images for each class
        for class_idx in range(3):  # Classes 0, 1, 2
            # Find an image for this class
            for filename in os.listdir(domain_path):
                if filename.endswith('.png') and f'label_{class_idx}' in filename:
                    img_path = os.path.join(domain_path, filename)
                    img = Image.open(img_path).convert('RGB')
                    
                    # Convert to numpy array
                    img_array = np.array(img)
                    
                    # Display on left side
                    ax = axes[class_idx, domain_idx]
                    ax.imshow(img_array)
                    ax.set_title(f'Train Domain {domain}, Class {class_idx}', fontsize=10)
                    ax.axis('off')
                    break
    
    # Plot test domains on the right side (columns 3, 4, 5)
    for test_idx, test_domain in enumerate(test_domains):
        domain_path = f'data/processed/{test_domain}'
        
        # Get sample images for each class
        for class_idx in range(3):  # Classes 0, 1, 2
            # Find an image for this class
            for filename in os.listdir(domain_path):
                if filename.endswith('.png') and f'label_{class_idx}' in filename:
                    img_path = os.path.join(domain_path, filename)
                    img = Image.open(img_path).convert('RGB')
                    
                    # Convert to numpy array
                    img_array = np.array(img)
                    
                    # Display on right side (columns 3, 4, 5)
                    ax = axes[class_idx, test_idx + 3]
                    ax.imshow(img_array)
                    ax.set_title(f'Test Domain {test_idx}, Class {class_idx}', fontsize=10)
                    ax.axis('off')
                    break
    
    # Add column labels
    fig.text(0.25, 0.95, 'Training Domains', ha='center', va='center', fontsize=14, weight='bold')
    fig.text(0.75, 0.95, 'Test Domains', ha='center', va='center', fontsize=14, weight='bold')
    
    plt.tight_layout()
    plt.savefig('data/domain_samples.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Domain visualization saved as 'data/domain_samples.png'")

def show_color_statistics():
    """Show color statistics for each domain"""
    
    # Create data folder if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # Training domains
    train_domains = [0, 1, 2]  # Updated to include new domain 2
    train_names = ['Blue/Red, Green/Yellow, Black/White', 'Pink/Orange, Purple/White, Silver/Gold', 'Mint/Saddle Brown']
    
    # Test domains
    test_domains = ['test_domain_0', 'test_domain_1', 'test_domain_2', 'test_domain_3']
    test_names = ['Gray/Neon, Offwhite/Pink, Red/White', 'Anti-Domain 0 (swapped colors)', 'Anti-Domain 1 (swapped colors)', 'Neon Blue/Off-white']
    
    all_domains = train_domains + test_domains
    all_names = train_names + test_names
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Color Distribution by Domain', fontsize=16)
    
    for idx, (domain, name) in enumerate(zip(all_domains, all_names)):
        if idx < 2:  # Training domains
            domain_path = f'data/processed/domain_{domain}'
        else:  # Test domains
            domain_path = f'data/processed/{domain}'
        
        # Collect some images
        all_pixels = []
        count = 0
        for filename in os.listdir(domain_path):
            if count >= 10:  # Sample 10 images per domain
                break
            if filename.endswith('.png'):
                img_path = os.path.join(domain_path, filename)
                img = Image.open(img_path).convert('RGB')
                img_array = np.array(img)
                all_pixels.extend(img_array.reshape(-1, 3))
                count += 1
        
        all_pixels = np.array(all_pixels)
        
        # Plot color distribution
        row = idx // 3
        col = idx % 3
        ax = axes[row, col]
        ax.scatter(all_pixels[:, 0], all_pixels[:, 1], c=all_pixels/255.0, alpha=0.1, s=1)
        ax.set_xlabel('Red Channel')
        ax.set_ylabel('Green Channel')
        ax.set_title(f'Domain {domain}: {name}', fontsize=10)
        ax.set_xlim(0, 255)
        ax.set_ylim(0, 255)
    
    plt.tight_layout()
    plt.savefig('data/color_statistics.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Color statistics saved as 'data/color_statistics.png'")

if __name__ == "__main__":
    print("Visualizing domain samples...")
    visualize_domain_samples()
    
    print("\nGenerating color statistics...")
    show_color_statistics()
    
    print("\nVisualization complete!")
