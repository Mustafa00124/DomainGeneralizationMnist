import torch
import torch.nn as nn
import argparse
import os
from tqdm import tqdm
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import json
from datetime import datetime

from models import get_model
from dataset import get_domain_dataloaders

def load_model(checkpoint_path, device):
    """Load a trained model from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Create model
    model_type = checkpoint.get('model_type', 'cnn')
    model = get_model(model_type, num_classes=3)
    
    # Load state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Loaded model from {checkpoint_path}")
    print(f"Model type: {model_type}")
    print(f"Training accuracy: {checkpoint.get('train_acc', 'N/A'):.4f}")
    print(f"Test accuracy: {checkpoint.get('test_acc', 'N/A'):.4f}")
    best_acc = checkpoint.get('best_acc', 'N/A')
    if isinstance(best_acc, (int, float)):
        print(f"Best accuracy: {best_acc:.4f}")
    else:
        print(f"Best accuracy: {best_acc}")
    print(f"Epoch: {checkpoint.get('epoch', 'N/A')}")
    
    return model

def evaluate_model(model, test_loader, device):
    """Evaluate model and return detailed metrics"""
    model.eval()
    all_predictions = []
    all_targets = []
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in tqdm(test_loader, desc='Testing'):
            data, target = data.to(device), target.to(device)
            output = model(data)
            
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    accuracy = correct / total
    return accuracy, all_predictions, all_targets

def save_results_to_file(results, checkpoint_path, avg_train_acc, test_acc, results_dir):
    """Save results to a JSON file"""
    model_name = os.path.basename(checkpoint_path).split(".")[0]
    
    results_dict = {
        'model_name': model_name,
        'checkpoint_path': checkpoint_path,
        'timestamp': datetime.now().isoformat(),
        'domain_results': {},
        'summary': {
            'average_training_accuracy': float(avg_train_acc),
            'test_accuracy': float(test_acc),
            'domain_generalization_gap': float(avg_train_acc - test_acc)
        }
    }
    
    for domain_name, result in results.items():
        results_dict['domain_results'][domain_name] = {
            'accuracy': float(result['accuracy'])
        }
    
    # Save to JSON file
    results_file = os.path.join(results_dir, f'{model_name}_results.json')
    with open(results_file, 'w') as f:
        json.dump(results_dict, f, indent=2)
    
    print(f"Results saved to {results_file}")

def plot_confusion_matrix(y_true, y_pred, save_path='confusion_matrix.png'):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['0', '1', '2'], 
                yticklabels=['0', '1', '2'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to {save_path}")

def test_domain_performance(model, train_domains, test_domain, device, batch_size=32):
    """Test model performance on all domains"""
    results = {}
    
    # Test on each training domain
    for domain in train_domains:
        print(f"\nTesting on training domain {domain}...")
        train_loaders, _ = get_domain_dataloaders(batch_size=batch_size, 
                                                train_domains=[domain], 
                                                test_domain='test_domain')
        
        domain_loader = train_loaders[f'domain_{domain}']
        accuracy, predictions, targets = evaluate_model(model, domain_loader, device)
        results[f'train_domain_{domain}'] = {
            'accuracy': accuracy,
            'predictions': predictions,
            'targets': targets
        }
        print(f"Domain {domain} accuracy: {accuracy:.4f}")
    
    # Test on test domain
    print(f"\nTesting on test domain...")
    _, test_loader = get_domain_dataloaders(batch_size=batch_size, 
                                          train_domains=train_domains, 
                                          test_domain=test_domain)
    
    accuracy, predictions, targets = evaluate_model(model, test_loader, device)
    results['test_domain'] = {
        'accuracy': accuracy,
        'predictions': predictions,
        'targets': targets
    }
    print(f"Test domain accuracy: {accuracy:.4f}")
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Test trained domain generalization models')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for testing')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    parser.add_argument('--plot_confusion', action='store_true',
                       help='Plot confusion matrix')
    parser.add_argument('--test_all_domains', action='store_true',
                       help='Test on all domains (training and test)')
    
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
    
    # Load model
    if not os.path.exists(args.checkpoint):
        print(f"Checkpoint not found: {args.checkpoint}")
        return
    
    model = load_model(args.checkpoint, device)
    
    # Test on test domain
    _, test_loader = get_domain_dataloaders(batch_size=args.batch_size)
    
    print("\nEvaluating model on test domain...")
    accuracy, predictions, targets = evaluate_model(model, test_loader, device)
    
    print(f"\nTest Domain Results:")
    print(f"Accuracy: {accuracy:.4f}")
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(targets, predictions, target_names=['0', '1', '2']))
    
    # Plot confusion matrix
    if args.plot_confusion:
        model_name = os.path.basename(args.checkpoint).split(".")[0]
        # Get method and mode from checkpoint
        checkpoint = torch.load(args.checkpoint, map_location=device)
        method = checkpoint.get('method', 'erm')
        consensus_mode = checkpoint.get('consensus_mode', 'parameter')
        
        if method == 'consensus':
            results_dir = f'results/consensus_{consensus_mode}'
        else:
            results_dir = f'results/{method}'
        
        os.makedirs(results_dir, exist_ok=True)
        plot_confusion_matrix(targets, predictions, 
                            save_path=os.path.join(results_dir, f'confusion_matrix_{model_name}.png'))
    
    # Test on all domains if requested
    if args.test_all_domains:
        print("\n" + "="*50)
        print("Testing on all domains...")
        train_domains = [0, 1]
        results = test_domain_performance(model, train_domains, 'test_domain', device, args.batch_size)
        
        print("\n" + "="*50)
        print("Domain Performance Summary:")
        for domain_name, result in results.items():
            print(f"{domain_name}: {result['accuracy']:.4f}")
        
        # Calculate average performance on training domains
        train_accuracies = [results[f'train_domain_{i}']['accuracy'] for i in train_domains]
        avg_train_acc = np.mean(train_accuracies)
        test_acc = results['test_domain']['accuracy']
        
        print(f"\nAverage training domain accuracy: {avg_train_acc:.4f}")
        print(f"Test domain accuracy: {test_acc:.4f}")
        print(f"Domain generalization gap: {avg_train_acc - test_acc:.4f}")
        
        # Save results to file
        checkpoint = torch.load(args.checkpoint, map_location=device)
        method = checkpoint.get('method', 'erm')
        consensus_mode = checkpoint.get('consensus_mode', 'parameter')
        
        if method == 'consensus':
            results_dir = f'results/consensus_{consensus_mode}'
        else:
            results_dir = f'results/{method}'
        
        os.makedirs(results_dir, exist_ok=True)
        save_results_to_file(results, args.checkpoint, avg_train_acc, test_acc, results_dir)

if __name__ == "__main__":
    main()
