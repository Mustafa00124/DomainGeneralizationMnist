import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
import os
import time
from tqdm import tqdm
import copy

from models import get_model
from dataset import get_domain_dataloaders
from utils import ConsensusOptimizer, compute_consensus_gradients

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

def train_epoch_consensus(model, train_loaders, criterion, optimizer, device):
    """Train for one epoch using consensus optimization"""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    # Create iterators for each domain
    domain_iterators = {name: iter(loader) for name, loader in train_loaders.items()}
    
    # Get the minimum length across all domains
    min_batches = min(len(loader) for loader in train_loaders.values())
    
    pbar = tqdm(range(min_batches), desc='Training (Consensus)')
    for batch_idx in pbar:
        per_domain_grads = []
        batch_loss = 0.0
        batch_correct = 0
        batch_total = 0
        
        # Get gradients from each domain
        for domain_name, iterator in domain_iterators.items():
            try:
                data, target = next(iterator)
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
                
            except StopIteration:
                # If one domain runs out, use zero gradients
                domain_grads = {}
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        domain_grads[param] = torch.zeros_like(param.grad)
                per_domain_grads.append(domain_grads)
        
        # Step with consensus optimization
        if len(per_domain_grads) > 0:
            optimizer.step(per_domain_grads=per_domain_grads)
        
        # Update metrics
        total_loss += batch_loss / len(train_loaders)
        total_correct += batch_correct
        total_samples += batch_total
        
        # Update progress bar
        pbar.set_postfix({
            'Loss': f'{batch_loss/len(train_loaders):.4f}',
            'Acc': f'{100.*total_correct/total_samples:.2f}%'
        })
    
    return total_loss / min_batches, total_correct / total_samples

def train_epoch_alpha_blending(model, train_loaders, train_loader, criterion, optimizer, device, 
                              consensus_threshold=0.7, consensus_mode="parameter", domain_threshold=2, alpha=0.8):
    """Train for one epoch using alpha blending (consensus + ERM)"""
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    # Create iterators for each domain
    domain_iterators = {name: iter(loader) for name, loader in train_loaders.items()}
    erm_iterator = iter(train_loader)
    
    # Get the minimum length across all domains
    min_batches = min(len(loader) for loader in train_loaders.values())
    
    pbar = tqdm(range(min_batches), desc='Training (Alpha Blending)')
    for batch_idx in pbar:
        per_domain_grads = []
        batch_loss = 0.0
        batch_correct = 0
        batch_total = 0
        
        # Get gradients from each domain for consensus
        for domain_name, iterator in domain_iterators.items():
            try:
                data, target = next(iterator)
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
                
            except StopIteration:
                # If one domain runs out, use zero gradients
                domain_grads = {}
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        domain_grads[param] = torch.zeros_like(param.grad)
                per_domain_grads.append(domain_grads)
        
        # Get ERM gradients from combined data
        try:
            erm_data, erm_target = next(erm_iterator)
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
            
        except StopIteration:
            # If ERM data runs out, use zero gradients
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
        total_loss += batch_loss / len(train_loaders)
        total_correct += batch_correct
        total_samples += batch_total
        
        # Update progress bar
        pbar.set_postfix({
            'Loss': f'{batch_loss/len(train_loaders):.4f}',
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
    parser = argparse.ArgumentParser(description='Train domain generalization models')
    parser.add_argument('--model', type=str, default='cnn', choices=['cnn', 'fc'],
                       help='Model type: cnn or fc')
    parser.add_argument('--model_name', type=str, required=True,
                       help='Name for saving the model')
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
    parser.add_argument('--epochs', type=int, default=50,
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
    print(f"Model name: {args.model_name}")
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
    
    # Create directories
    method_folder = args.method
    if args.method == 'consensus':
        method_folder = f"consensus_{args.consensus_mode}"
    elif args.method == 'alpha_blending':
        method_folder = f"alpha_blending_{args.consensus_mode}"
    
    checkpoint_dir = f'checkpoints/{args.model}/{method_folder}'
    results_dir = f'results/{args.model}/{method_folder}'
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    # Data loaders
    if args.method == 'erm':
        # For ERM, use combined loader
        from dataset import get_combined_train_loader
        train_loader = get_combined_train_loader(batch_size=args.batch_size, train_domains=[0, 1])
        _, test_loader = get_domain_dataloaders(batch_size=args.batch_size, train_domains=[0, 1])
    elif args.method == 'consensus':
        # For consensus, use per-domain loaders
        train_loaders, test_loader = get_domain_dataloaders(batch_size=args.batch_size, train_domains=[0, 1])
    elif args.method == 'alpha_blending':
        # For alpha blending, need both per-domain and combined loaders
        from dataset import get_combined_train_loader
        train_loaders, test_loader = get_domain_dataloaders(batch_size=args.batch_size, train_domains=[0, 1])
        train_loader = get_combined_train_loader(batch_size=args.batch_size, train_domains=[0, 1])
    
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
    
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    
    # Training loop
    best_acc = 0.0
    train_losses = []
    train_accs = []
    test_losses = []
    test_accs = []
    
    print(f"\nStarting training for {args.epochs} epochs...")
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        # Train
        if args.method == 'erm':
            import time
            train_start = time.time()
            train_loss, train_acc = train_epoch_erm(model, train_loader, criterion, optimizer, device)
            train_end = time.time()
            print(f"DEBUG ERM: train_epoch_erm returned at {train_end}, took {train_end-train_start:.4f}s")
        elif args.method == 'consensus':
            train_loss, train_acc = train_epoch_consensus(model, train_loaders, criterion, optimizer, device)
        elif args.method == 'alpha_blending':
            train_loss, train_acc = train_epoch_alpha_blending(
                model, train_loaders, train_loader, criterion, optimizer, device,
                consensus_threshold=args.consensus_threshold,
                consensus_mode=args.consensus_mode,
                domain_threshold=args.domain_threshold,
                alpha=args.alpha
            )
        
        # Update learning rate
        # scheduler.step()
        
        # Save metrics
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
    
    # Evaluate final model
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\nFinal evaluation:")
    print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")
    
    # Save final model
    final_checkpoint = {
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_acc': train_acc,
        'test_acc': test_acc,
        'model_type': args.model,
        'model_name': args.model_name,
        'method': args.method,
        'consensus_mode': args.consensus_mode if args.method in ['consensus', 'alpha_blending'] else None,
        'consensus_threshold': args.consensus_threshold if args.method in ['consensus', 'alpha_blending'] else None,
        'domain_threshold': args.domain_threshold if args.method in ['consensus', 'alpha_blending'] else None,
        'alpha': args.alpha if args.method == 'alpha_blending' else None
    }
    torch.save(final_checkpoint, f'{checkpoint_dir}/{args.model_name}_final.pth')
    
    print(f"\nTraining completed!")
    print(f"Final test accuracy: {test_acc:.4f}")
    print(f"Models saved in {checkpoint_dir}/{args.model_name}_*.pth")

if __name__ == "__main__":
    main()
