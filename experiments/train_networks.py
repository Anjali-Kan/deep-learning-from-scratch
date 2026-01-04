"""
Neural Network Training Experiments

Comprehensive comparison of neural network architectures and optimizers
on CIFAR-10 (grayscale).

Experiments:
1. Train 8 architectures with 3 optimizers each
2. Compare training/test error curves
3. Find best learning rates
4. Analyze effects of depth, activation functions, residual connections

Results are saved to results/figures/ for visualization.
"""

import os
import sys
sys.path.insert(0, '..')

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List
from tqdm import tqdm

from neural_networks import (
    create_model, xavier_init, ARCHITECTURES,
    create_optimizer, OPTIMIZERS,
    download_cifar10, get_cifar10_loaders,
    train_model, compute_error_rate
)


# Configuration
ARCHITECTURES_TO_TEST = [
    'perceptron',
    'shallow_mlp', 
    'deep_mlp',
    'deep_mlp_relu',
    'cnn',
    'cnn_dropout',
    'vgg',
    'resnet',
]

OPTIMIZERS_TO_TEST = ['sgd', 'sgd_momentum', 'adam']

# Use Xavier init for CNNs and ResNet
USE_XAVIER = ['cnn', 'cnn_dropout', 'vgg', 'resnet']

# Learning rate search space
LR_CANDIDATES = {
    'sgd': [0.1, 0.01, 0.001],
    'sgd_momentum': [0.1, 0.01, 0.001],
    'adam': [0.001, 0.0001, 0.00001],
}

N_EPOCHS = 20
BATCH_SIZE = 256


def run_architecture_comparison(data_dir: str, 
                                output_dir: str,
                                device: torch.device) -> Dict:
    """
    Run full comparison of architectures and optimizers.
    
    Args:
        data_dir: Path to CIFAR-10 data
        output_dir: Directory for saving results
        device: Torch device
        
    Returns:
        Dictionary with all results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    print("Loading CIFAR-10 (grayscale)...")
    train_loader, test_loader = get_cifar10_loaders(
        data_dir, batch_size=BATCH_SIZE, grayscale=True
    )
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Store results
    all_results = {}
    best_lrs = {}
    
    for arch_name in ARCHITECTURES_TO_TEST:
        print(f"\n{'='*60}")
        print(f"Architecture: {arch_name}")
        print(f"{'='*60}")
        
        all_results[arch_name] = {}
        best_lrs[arch_name] = {}
        
        use_xavier = arch_name in USE_XAVIER
        
        for opt_name in OPTIMIZERS_TO_TEST:
            print(f"\n  Optimizer: {opt_name}")
            
            lr_candidates = LR_CANDIDATES[opt_name]
            best_lr = None
            best_error = float('inf')
            best_history = None
            
            for lr in lr_candidates:
                print(f"    LR={lr}...", end=" ")
                
                # Create fresh model
                model = create_model(arch_name, use_xavier=use_xavier)
                model = model.to(device)
                
                # Create optimizer
                if opt_name == 'sgd':
                    optimizer = create_optimizer('sgd', model.parameters(), lr=lr)
                elif opt_name == 'sgd_momentum':
                    optimizer = create_optimizer('sgd_momentum', model.parameters(), 
                                                lr=lr, beta=0.9)
                else:  # adam
                    optimizer = create_optimizer('adam', model.parameters(), lr=lr)
                
                # Train
                history = train_model(
                    model, train_loader, test_loader, optimizer,
                    n_epochs=N_EPOCHS, device=device, verbose=False
                )
                
                final_test_error = history['test_error'][-1]
                print(f"Final test error: {final_test_error:.4f}")
                
                if final_test_error < best_error:
                    best_error = final_test_error
                    best_lr = lr
                    best_history = history
            
            all_results[arch_name][opt_name] = best_history
            best_lrs[arch_name][opt_name] = best_lr
            print(f"    Best LR: {best_lr}, Best error: {best_error:.4f}")
    
    return {
        'histories': all_results,
        'best_lrs': best_lrs,
    }


def plot_training_curves(results: Dict, output_dir: str):
    """Plot training and test error curves."""
    
    histories = results['histories']
    
    # Plot training error
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    for idx, arch_name in enumerate(ARCHITECTURES_TO_TEST):
        ax = axes[idx]
        
        for opt_name in OPTIMIZERS_TO_TEST:
            history = histories[arch_name][opt_name]
            epochs = range(1, len(history['train_error']) + 1)
            ax.plot(epochs, history['train_error'], label=opt_name, linewidth=2)
        
        ax.set_title(arch_name.replace('_', ' ').title())
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Training Error')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Training Error vs Epoch', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_errors.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved training_errors.png")
    
    # Plot test error
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    for idx, arch_name in enumerate(ARCHITECTURES_TO_TEST):
        ax = axes[idx]
        
        for opt_name in OPTIMIZERS_TO_TEST:
            history = histories[arch_name][opt_name]
            epochs = range(1, len(history['test_error']) + 1)
            ax.plot(epochs, history['test_error'], label=opt_name, linewidth=2)
        
        ax.set_title(arch_name.replace('_', ' ').title())
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Test Error')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Test Error vs Epoch', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'test_errors.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved test_errors.png")


def plot_lr_table(results: Dict, output_dir: str):
    """Create a table visualization of best learning rates."""
    
    best_lrs = results['best_lrs']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('off')
    
    # Prepare table data
    col_labels = ['Architecture'] + OPTIMIZERS_TO_TEST
    row_data = []
    
    for arch_name in ARCHITECTURES_TO_TEST:
        row = [arch_name.replace('_', ' ').title()]
        for opt_name in OPTIMIZERS_TO_TEST:
            lr = best_lrs[arch_name][opt_name]
            row.append(f'{lr:.0e}' if lr < 0.01 else f'{lr}')
        row_data.append(row)
    
    table = ax.table(
        cellText=row_data,
        colLabels=col_labels,
        loc='center',
        cellLoc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    # Style header
    for j, label in enumerate(col_labels):
        cell = table[(0, j)]
        cell.set_facecolor('#4472C4')
        cell.set_text_props(color='white', fontweight='bold')
    
    plt.title('Best Learning Rates by Architecture and Optimizer', 
              fontsize=14, fontweight='bold', pad=20)
    plt.savefig(os.path.join(output_dir, 'learning_rates.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved learning_rates.png")


def create_summary_plot(results: Dict, output_dir: str):
    """Create a summary comparison plot."""
    
    histories = results['histories']
    
    # Final test errors
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(ARCHITECTURES_TO_TEST))
    width = 0.25
    
    for i, opt_name in enumerate(OPTIMIZERS_TO_TEST):
        errors = [histories[arch][opt_name]['test_error'][-1] 
                  for arch in ARCHITECTURES_TO_TEST]
        ax.bar(x + i*width, errors, width, label=opt_name)
    
    ax.set_xlabel('Architecture')
    ax.set_ylabel('Final Test Error')
    ax.set_title('Final Test Error Comparison', fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels([a.replace('_', '\n') for a in ARCHITECTURES_TO_TEST], fontsize=9)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'summary_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved summary_comparison.png")


def main():
    """Run all experiments."""
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Paths
    data_dir = '../data/cifar-10-batches-py'
    output_dir = '../results/figures'
    
    # Download data if needed
    if not os.path.exists(data_dir):
        print("Downloading CIFAR-10...")
        download_cifar10('../data')
    
    # Run experiments
    print("\n" + "="*60)
    print("NEURAL NETWORK ARCHITECTURE COMPARISON")
    print("="*60)
    
    results = run_architecture_comparison(data_dir, output_dir, device)
    
    # Generate plots
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    plot_training_curves(results, output_dir)
    plot_lr_table(results, output_dir)
    create_summary_plot(results, output_dir)
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    print("\nBest Learning Rates:")
    for arch in ARCHITECTURES_TO_TEST:
        print(f"\n  {arch}:")
        for opt in OPTIMIZERS_TO_TEST:
            lr = results['best_lrs'][arch][opt]
            error = results['histories'][arch][opt]['test_error'][-1]
            print(f"    {opt}: LR={lr}, Final error={error:.4f}")
    
    # Analysis questions
    print("\n" + "-"*60)
    print("Key Findings:")
    print("-"*60)
    
    # CNN vs CNN+Dropout
    cnn_err = results['histories']['cnn']['adam']['test_error'][-1]
    cnn_drop_err = results['histories']['cnn_dropout']['adam']['test_error'][-1]
    print(f"\nCNN vs CNN+Dropout (Adam):")
    print(f"  CNN: {cnn_err:.4f}, CNN+Dropout: {cnn_drop_err:.4f}")
    print(f"  Dropout {'helped' if cnn_drop_err < cnn_err else 'did not help'}")
    
    # VGG vs ResNet
    vgg_err = results['histories']['vgg']['adam']['test_error'][-1]
    resnet_err = results['histories']['resnet']['adam']['test_error'][-1]
    print(f"\nVGG vs ResNet (Adam):")
    print(f"  VGG: {vgg_err:.4f}, ResNet: {resnet_err:.4f}")
    print(f"  ResNet {'outperformed' if resnet_err < vgg_err else 'did not outperform'} VGG")
    
    print("\n" + "="*60)
    print("Experiments completed! Results saved to:", output_dir)
    print("="*60)


if __name__ == '__main__':
    main()
