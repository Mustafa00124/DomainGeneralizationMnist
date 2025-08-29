import matplotlib.pyplot as plt
import numpy as np
import os
from PIL import Image
import torchvision.transforms as transforms

def visualize_domain_samples():
    """Visualize sample images from each domain"""
    
    # Create data folder if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    domains = [0, 1, 2]  # 2 training domains + 1 test domain
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    fig.suptitle('Color-Augmented MNIST Samples from Each Domain', fontsize=16)
    
    for domain_idx, domain in enumerate(domains):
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
                    
                    # Display
                    ax = axes[domain_idx, class_idx]
                    ax.imshow(img_array)
                    ax.set_title(f'Domain {domain}, Class {class_idx}')
                    ax.axis('off')
                    break
    
    plt.tight_layout()
    plt.savefig('data/domain_samples.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Domain visualization saved as 'data/domain_samples.png'")

def show_color_statistics():
    """Show color statistics for each domain"""
    
    # Create data folder if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    domains = [0, 1, 2]
    domain_names = ['Blue/Red, Green/Yellow, Black/White', 'Pink/Orange, Purple/White, Silver/Gold', 'Gray/Neon, Offwhite/Pink, Red/White']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Color Distribution by Domain', fontsize=16)
    
    for idx, (domain, name) in enumerate(zip(domains, domain_names)):
        domain_path = f'data/processed/domain_{domain}'
        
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
        ax = axes[idx]
        ax.scatter(all_pixels[:, 0], all_pixels[:, 1], c=all_pixels/255.0, alpha=0.1, s=1)
        ax.set_xlabel('Red Channel')
        ax.set_ylabel('Green Channel')
        ax.set_title(f'Domain {domain}: {name}')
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
