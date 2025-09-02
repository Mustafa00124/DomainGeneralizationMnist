import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import argparse
import os
import time
from tqdm import tqdm
import copy
import numpy as np
from PIL import Image
import torchvision.transforms as transforms

from models import get_model
from utils import ConsensusOptimizer, compute_consensus_gradients

class RegularMNISTDataset(Dataset):
    """Dataset for regular MNIST with 3 classes (0, 1, 2)"""
    def __init__(self, data_dir, train=True, num_samples_per_class=600):
        self.data_dir = data_dir
        self.train = train
        self.num_samples_per_class = num_samples_per_class
        
        # Load MNIST data
        if train:
            images_file = os.path.join(data_dir, 'raw', 'train-images-idx3-ubyte')
            labels_file = os.path.join(data_dir, 'raw', 'train-labels-idx1-ubyte')
        else:
            images_file = os.path.join(data_dir, 'raw', 't10k-images-idx3-ubyte')
            labels_file = os.path.join(data_dir, 'raw', 't10k-labels-idx1-ubyte')
        
        # Load images and labels
        with open(images_file, 'rb') as f:
            images = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
        
        with open(labels_file, 'rb') as f:
            labels = np.frombuffer(f.read(), np.uint8, offset=8)
        
        # Filter for classes 0, 1, 2
        mask = np.isin(labels, [0, 1, 2])
        self.images = images[mask]
        self.labels = labels[mask]
        
        # Limit samples per class
        self.images_filtered = []
        self.labels_filtered = []
        
        for class_id in [0, 1, 2]:
            class_mask = self.labels == class_id
            class_images = self.images[class_mask]
            class_labels = self.labels[class_mask]
            
            # Take first num_samples_per_class samples
            num_available = len(class_images)
            num_to_take = min(num_samples_per_class, num_available)
            
            self.images_filtered.extend(class_images[:num_to_take])
            self.labels_filtered.extend(class_labels[:num_to_take])
        
        self.images = np.array(self.images_filtered)
        self.labels = np.array(self.labels_filtered)
        
        # Normalize to [0, 1]
        self.images = self.images.astype(np.float32) / 255.0
        
        print(f"Loaded {len(self.images)} samples ({num_to_take} per class) for {'train' if train else 'test'}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        
        # Convert to tensor and repeat to 3 channels to match model expectation
        image = torch.from_numpy(image).unsqueeze(0)  # Add channel dimension
        image = image.repeat(3, 1, 1)  # Repeat to 3 channels (RGB)
        
        return image, label

def get_regular_mnist_dataloaders(batch_size=64, num_samples_per_class=600):
    """Get regular MNIST dataloaders"""
    data_dir = '/Users/mustafasiddiqui/Dev/DomainGeneralizationMnist/data/MNIST'
    
    # Create datasets
    train_dataset = RegularMNISTDataset(data_dir, train=True, num_samples_per_class=num_samples_per_class)
    test_dataset = RegularMNISTDataset(data_dir, train=False, num_samples_per_class=num_samples_per_class)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, test_loader

def train_epoch_erm(model, train_loader, criterion, optimizer, device):
    """Train for one epoch using ERM (standard training)"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc='Training (ERM)')
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'Acc': f'{100.*correct/total:.2f}%'
        })
    
    return running_loss / len(train_loader), correct / total

def train_epoch_consensus(model, train_loader, criterion, optimizer, device):
    """Train for one epoch using consensus optimization on regular MNIST"""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    # Split the data into "domains" by taking different batches
    # This simulates domain differences without actual domain gaps
    batch_size = train_loader.batch_size
    num_batches = len(train_loader)
    
    # Create two "domains" by splitting batches
    domain1_batches = []
    domain2_batches = []
    
    for i, (data, target) in enumerate(train_loader):
        if i % 2 == 0:
            domain1_batches.append((data, target))
        else:
            domain2_batches.append((data, target))
    
    # Use the shorter domain length
    min_batches = min(len(domain1_batches), len(domain2_batches))
    
    pbar = tqdm(range(min_batches), desc='Training (Consensus)')
    for batch_idx in pbar:
        per_domain_grads = []
        batch_loss = 0.0
        batch_correct = 0
        batch_total = 0
        
        # Get gradients from each "domain"
        for domain_batches in [domain1_batches, domain2_batches]:
            if batch_idx < len(domain_batches):
                data, target = domain_batches[batch_idx]
                data, target = data.to(device), target.to(device)
                
                # Forward pass
                output = model(data)
                loss = criterion(output, target)
                
                # Backward pass to compute gradients
                model.zero_grad()
                loss.backward()
                
                # Store gradients for this domain
                domain_grads = {}
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        domain_grads[param] = param.grad.clone()
                
                per_domain_grads.append(domain_grads)
                batch_loss += loss.item()
                
                # Compute accuracy
                _, predicted = output.max(1)
                batch_total += target.size(0)
                batch_correct += predicted.eq(target).sum().item()
        
        # Step with consensus optimization
        if len(per_domain_grads) > 0:
            optimizer.step(per_domain_grads=per_domain_grads)
        
        # Update metrics
        total_loss += batch_loss / 2
        total_correct += batch_correct
        total_samples += batch_total
        
        # Update progress bar
        pbar.set_postfix({
            'Loss': f'{batch_loss/2:.4f}',
            'Acc': f'{100.*total_correct/total_samples:.2f}%'
        })
    
    return total_loss / min_batches, total_correct / total_samples

def train_epoch_alpha_blending(model, train_loader, criterion, optimizer, device, 
                              consensus_threshold=0.7, consensus_mode="parameter", domain_threshold=2, alpha=0.8):
    """Train for one epoch using alpha blending on regular MNIST"""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    # Split the data into "domains" similar to consensus
    domain1_batches = []
    domain2_batches = []
    
    for i, (data, target) in enumerate(train_loader):
        if i % 2 == 0:
            domain1_batches.append((data, target))
        else:
            domain2_batches.append((data, target))
    
    min_batches = min(len(domain1_batches), len(domain2_batches))
    
    pbar = tqdm(range(min_batches), desc='Training (Alpha Blending)')
    for batch_idx in pbar:
        per_domain_grads = []
        batch_loss = 0.0
        batch_correct = 0
        batch_total = 0
        
        # Get gradients from each "domain" for consensus
        for domain_batches in [domain1_batches, domain2_batches]:
            if batch_idx < len(domain_batches):
                data, target = domain_batches[batch_idx]
                data, target = data.to(device), target.to(device)
                
                # Forward pass
                output = model(data)
                loss = criterion(output, target)
                
                # Backward pass to compute gradients
                model.zero_grad()
                loss.backward()
                
                # Store gradients for this domain
                domain_grads = {}
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        domain_grads[param] = param.grad.clone()
                
                per_domain_grads.append(domain_grads)
                batch_loss += loss.item()
                
                # Compute accuracy
                _, predicted = output.max(1)
                batch_total += target.size(0)
                batch_correct += predicted.eq(target).sum().item()
        
        # Get ERM gradients from combined data (use first domain as proxy)
        if batch_idx < len(domain1_batches):
            erm_data, erm_target = domain1_batches[batch_idx]
            erm_data, erm_target = erm_data.to(device), erm_target.to(device)
            
            # Forward pass
            erm_output = model(erm_data)
            erm_loss = criterion(erm_output, erm_target)
            
            # Backward pass to compute ERM gradients
            model.zero_grad()
            erm_loss.backward()
            
            # Store ERM gradients
            erm_grads = {}
            for name, param in model.named_parameters():
                if param.grad is not None:
                    erm_grads[param] = param.grad.clone()
        else:
            # If no ERM data available, use zero gradients
            erm_grads = {}
            for name, param in model.named_parameters():
                if param.grad is not None:
                    erm_grads[param] = torch.zeros_like(param.grad)
        
        # Compute consensus gradients
        consensus_grads = compute_consensus_gradients(
            per_domain_grads, 
            consensus_threshold=consensus_threshold,
            domain_threshold=domain_threshold,
            mode=consensus_mode
        )
        
        # Blend gradients: alpha * consensus + (1-alpha) * erm
        blended_grads = {}
        for param in model.parameters():
            if param in consensus_grads and param in erm_grads:
                blended_grads[param] = alpha * consensus_grads[param] + (1 - alpha) * erm_grads[param]
            elif param in consensus_grads:
                blended_grads[param] = alpha * consensus_grads[param]
            elif param in erm_grads:
                blended_grads[param] = (1 - alpha) * erm_grads[param]
        
        # Set the blended gradients and step
        for param in model.parameters():
            if param in blended_grads:
                param.grad = blended_grads[param]
        
        optimizer.step()
        
        # Update metrics
        total_loss += batch_loss / 2
        total_correct += batch_correct
        total_samples += batch_total
        
        # Update progress bar
        pbar.set_postfix({
            'Loss': f'{batch_loss/2:.4f}',
            'Acc': f'{100.*total_correct/total_samples:.2f}%'
        })
    
    return total_loss / min_batches, total_correct / total_samples

def evaluate(model, test_loader, criterion, device):
    """Evaluate model on test set"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in tqdm(test_loader, desc='Testing'):
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    return running_loss / len(test_loader), correct / total

def main():
    parser = argparse.ArgumentParser(description='Train models on regular MNIST')
    parser.add_argument('--model', type=str, default='cnn', choices=['cnn', 'fc'],
                       help='Model type: cnn or fc')
    parser.add_argument('--method', type=str, default='erm', choices=['erm', 'consensus', 'alpha_blending'],
                       help='Training method: erm (standard), consensus, or alpha_blending')
    parser.add_argument('--consensus_mode', type=str, default='parameter', choices=['parameter', 'block'],
                       help='Consensus mode: parameter or block (only for consensus and alpha_blending methods)')
    parser.add_argument('--consensus_threshold', type=float, default=0.7,
                       help='For parameter mode: fraction of conflicts to allow (0.0-1.0). For block mode: cosine similarity threshold (0.0-1.0)')
    parser.add_argument('--domain_threshold', type=int, default=2,
                       help='Minimum number of domains that must agree (only for consensus and alpha_blending methods)')
    parser.add_argument('--alpha', type=float, default=0.8,
                       help='Alpha weight for consensus gradient in alpha blending (only for alpha_blending method)')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode to show conflict statistics')
    
    args = parser.parse_args()
    
    # Set device
    if args.device == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    print(f"Model: {args.model}")
    print(f"Training method: {args.method}")
    if args.method in ['consensus', 'alpha_blending']:
        print(f"Consensus mode: {args.consensus_mode}")
        print(f"Consensus threshold: {args.consensus_threshold}")
        print(f"Domain threshold: {args.domain_threshold}")
    if args.method == 'alpha_blending':
        print(f"Alpha: {args.alpha}")
    
    # Create model
    model = get_model(args.model, num_classes=3)
    model = model.to(device)
    
    # Data loaders
    train_loader, test_loader = get_regular_mnist_dataloaders(batch_size=args.batch_size)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    
    if args.method == 'erm':
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
    elif args.method == 'consensus':
        # Use consensus optimizer
        optimizer = ConsensusOptimizer(
            model.parameters(), 
            lr=args.lr, 
            base_opt=optim.Adam,
            consensus_threshold=args.consensus_threshold,
            domain_threshold=args.domain_threshold,
            mode=args.consensus_mode,
            debug=args.debug
        )
    elif args.method == 'alpha_blending':
        # Use regular optimizer for alpha blending (we handle gradient blending manually)
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Training loop
    print(f"\nStarting training for {args.epochs} epochs...")
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        # Train
        if args.method == 'erm':
            train_loss, train_acc = train_epoch_erm(model, train_loader, criterion, optimizer, device)
        elif args.method == 'consensus':
            train_loss, train_acc = train_epoch_consensus(model, train_loader, criterion, optimizer, device)
        elif args.method == 'alpha_blending':
            train_loss, train_acc = train_epoch_alpha_blending(
                model, train_loader, criterion, optimizer, device,
                consensus_threshold=args.consensus_threshold,
                consensus_mode=args.consensus_mode,
                domain_threshold=args.domain_threshold,
                alpha=args.alpha
            )
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
    
    # Evaluate final model
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\nFinal evaluation:")
    print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")
    
    print(f"\nTraining completed!")
    print(f"Final test accuracy: {test_acc:.4f}")

if __name__ == "__main__":
    main()
