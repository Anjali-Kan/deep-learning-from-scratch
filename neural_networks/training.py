"""
Training Utilities

Functions for training and evaluating neural networks.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Tuple, List, Dict, Optional, Callable
from tqdm import tqdm


def train_epoch(model: nn.Module, 
                train_loader: DataLoader,
                optimizer: torch.optim.Optimizer,
                criterion: nn.Module,
                device: torch.device) -> float:
    """
    Train for one epoch.
    
    Args:
        model: Neural network model
        train_loader: Training data loader
        optimizer: Optimizer
        criterion: Loss function
        device: Device to train on
        
    Returns:
        Average training loss for the epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for data, targets in train_loader:
        data, targets = data.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches


def evaluate(model: nn.Module,
             data_loader: DataLoader,
             criterion: nn.Module,
             device: torch.device) -> Tuple[float, float]:
    """
    Evaluate model on a dataset.
    
    Args:
        model: Neural network model
        data_loader: Data loader
        criterion: Loss function
        device: Device
        
    Returns:
        Tuple of (average loss, accuracy)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, targets in data_loader:
            data, targets = data.to(device), targets.to(device)
            outputs = model(data)
            
            loss = criterion(outputs, targets)
            total_loss += loss.item() * data.size(0)
            
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    avg_loss = total_loss / total
    accuracy = correct / total
    
    return avg_loss, accuracy


def compute_error_rate(model: nn.Module,
                       data_loader: DataLoader,
                       device: torch.device) -> float:
    """
    Compute classification error rate.
    
    Args:
        model: Neural network model
        data_loader: Data loader
        device: Device
        
    Returns:
        Error rate (1 - accuracy)
    """
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, targets in data_loader:
            data, targets = data.to(device), targets.to(device)
            outputs = model(data)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    return 1.0 - (correct / total)


def train_model(model: nn.Module,
                train_loader: DataLoader,
                test_loader: DataLoader,
                optimizer: torch.optim.Optimizer,
                n_epochs: int = 20,
                device: Optional[torch.device] = None,
                verbose: bool = True) -> Dict[str, List[float]]:
    """
    Train a model and track metrics.
    
    Args:
        model: Neural network model
        train_loader: Training data loader
        test_loader: Test data loader
        optimizer: Optimizer
        n_epochs: Number of training epochs
        device: Device (auto-detected if None)
        verbose: Whether to print progress
        
    Returns:
        Dictionary with training history:
        - 'train_error': Training error rate per epoch
        - 'test_error': Test error rate per epoch
        - 'train_loss': Training loss per epoch
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    
    history = {
        'train_error': [],
        'test_error': [],
        'train_loss': [],
    }
    
    iterator = tqdm(range(n_epochs), desc='Training') if verbose else range(n_epochs)
    
    for epoch in iterator:
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Evaluate
        train_error = compute_error_rate(model, train_loader, device)
        test_error = compute_error_rate(model, test_loader, device)
        
        history['train_loss'].append(train_loss)
        history['train_error'].append(train_error)
        history['test_error'].append(test_error)
        
        if verbose:
            iterator.set_postfix({
                'loss': f'{train_loss:.4f}',
                'train_err': f'{train_error:.4f}',
                'test_err': f'{test_error:.4f}'
            })
    
    return history


def find_best_lr(model_fn: Callable,
                 train_loader: DataLoader,
                 test_loader: DataLoader,
                 optimizer_fn: Callable,
                 learning_rates: List[float],
                 n_epochs: int = 20,
                 device: Optional[torch.device] = None) -> Tuple[float, Dict]:
    """
    Find the best learning rate from a list of candidates.
    
    Args:
        model_fn: Function that returns a fresh model instance
        train_loader: Training data loader
        test_loader: Test data loader
        optimizer_fn: Function that takes (params, lr) and returns optimizer
        learning_rates: List of learning rates to try
        n_epochs: Number of epochs per trial
        device: Device
        
    Returns:
        Tuple of (best_lr, results_dict)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    results = {}
    best_lr = None
    best_error = float('inf')
    
    for lr in learning_rates:
        model = model_fn()
        optimizer = optimizer_fn(model.parameters(), lr=lr)
        
        history = train_model(
            model, train_loader, test_loader, optimizer,
            n_epochs=n_epochs, device=device, verbose=False
        )
        
        final_test_error = history['test_error'][-1]
        results[lr] = history
        
        if final_test_error < best_error:
            best_error = final_test_error
            best_lr = lr
    
    return best_lr, results
