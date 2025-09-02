import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import os
import re

class DomainMNISTDataset(Dataset):
    """
    Dataset for loading color-augmented MNIST images from different domains
    """
    def __init__(self, domain_path, transform=None):
        self.domain_path = domain_path
        self.transform = transform
        self.images = []
        self.labels = []
        
        # Load all images and labels from the domain directory
        if os.path.exists(domain_path):
            for filename in os.listdir(domain_path):
                if filename.endswith('.png'):
                    # Extract label from filename: img_X_label_Y.png
                    match = re.search(r'label_(\d+)', filename)
                    if match:
                        label = int(match.group(1))
                        img_path = os.path.join(domain_path, filename)
                        self.images.append(img_path)
                        self.labels.append(label)
        
        print(f"Loaded {len(self.images)} images from {domain_path}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def get_transforms():
    """
    Get standard transforms for training and testing
    """
    train_transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, test_transform

def get_domain_dataloaders(batch_size=32, train_domains=[0, 1, 2, 3], test_domain='test_domain'):
    """
    Get dataloaders for training and testing domains
    """
    train_transform, test_transform = get_transforms()
    
    # Training dataloaders for each domain
    train_loaders = {}
    for domain in train_domains:
        domain_path = f'data/processed/domain_{domain}'
        dataset = DomainMNISTDataset(domain_path, transform=train_transform)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)
        train_loaders[f'domain_{domain}'] = dataloader
    
    # Test dataloader
    test_path = f'data/processed/{test_domain}'
    test_dataset = DomainMNISTDataset(test_path, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loaders, test_loader

def get_multiple_test_dataloaders(batch_size=32, train_domains=[0, 1], test_domains=['test_domain_0', 'test_domain_1', 'test_domain_2', 'test_domain_3']):
    """
    Get dataloaders for training and multiple testing domains
    """
    train_transform, test_transform = get_transforms()
    
    # Training dataloaders for each domain
    train_loaders = {}
    for domain in train_domains:
        domain_path = f'data/processed/domain_{domain}'
        dataset = DomainMNISTDataset(domain_path, transform=train_transform)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)
        train_loaders[f'domain_{domain}'] = dataloader
    
    # Test dataloaders for each test domain
    test_loaders = {}
    for test_domain in test_domains:
        test_path = f'data/processed/{test_domain}'
        test_dataset = DomainMNISTDataset(test_path, transform=test_transform)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
        test_loaders[test_domain] = test_loader
    
    return train_loaders, test_loaders

def get_combined_train_loader(batch_size=32, train_domains=[0, 1, 2, 3]):
    """
    Get a combined dataloader that includes all training domains
    """
    from torch.utils.data import ConcatDataset
    
    train_transform, _ = get_transforms()
    
    datasets = []
    for domain in train_domains:
        domain_path = f'data/processed/domain_{domain}'
        dataset = DomainMNISTDataset(domain_path, transform=train_transform)
        datasets.append(dataset)
    
    combined_dataset = ConcatDataset(datasets)
    combined_loader = DataLoader(combined_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    
    return combined_loader
