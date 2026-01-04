"""
Neural Networks: From-Scratch Implementations

A collection of neural network architectures and training utilities
implemented from first principles.
"""

from .architectures import (
    SingleLayerPerceptron,
    ShallowMLP,
    DeepMLP,
    DeepMLPReLU,
    CNN,
    CNNDropout,
    DeepCNN,
    ResNet,
    xavier_init,
    create_model,
    ARCHITECTURES,
)

from .optimizers import (
    SGD,
    SGDMomentum,
    Adam,
    create_optimizer,
    OPTIMIZERS,
)

from .data import (
    download_cifar10,
    load_cifar10,
    get_cifar10_loaders,
    CIFAR10_CLASSES,
)

from .training import (
    train_epoch,
    evaluate,
    compute_error_rate,
    train_model,
    find_best_lr,
)

__all__ = [
    # Architectures
    'SingleLayerPerceptron', 'ShallowMLP', 'DeepMLP', 'DeepMLPReLU',
    'CNN', 'CNNDropout', 'DeepCNN', 'ResNet',
    'xavier_init', 'create_model', 'ARCHITECTURES',
    
    # Optimizers
    'SGD', 'SGDMomentum', 'Adam', 'create_optimizer', 'OPTIMIZERS',
    
    # Data
    'download_cifar10', 'load_cifar10', 'get_cifar10_loaders', 'CIFAR10_CLASSES',
    
    # Training
    'train_epoch', 'evaluate', 'compute_error_rate', 'train_model', 'find_best_lr',
]
