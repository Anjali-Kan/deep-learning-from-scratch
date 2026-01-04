"""
Data Utilities

Functions for loading and preprocessing image datasets.
Supports CIFAR-10 with grayscale conversion and normalization.

CIFAR-10 Dataset:
- 60,000 32x32 color images in 10 classes
- 50,000 training images and 10,000 test images
- Download from: https://www.cs.toronto.edu/~kriz/cifar.html
"""

import numpy as np
import pickle
import os
import urllib.request
import tarfile
from typing import Tuple

import torch
from torch.utils.data import Dataset, DataLoader


def download_cifar10(data_dir: str = './data') -> str:
    """
    Download CIFAR-10 dataset if not already present.
    
    Args:
        data_dir: Directory to store the dataset
        
    Returns:
        Path to extracted dataset
    """
    url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
    filename = "cifar-10-python.tar.gz"
    extract_dir = "cifar-10-batches-py"
    
    os.makedirs(data_dir, exist_ok=True)
    filepath = os.path.join(data_dir, filename)
    extracted_path = os.path.join(data_dir, extract_dir)
    
    # Check if already extracted
    if os.path.exists(extracted_path):
        print(f"CIFAR-10 already exists at {extracted_path}")
        return extracted_path
    
    # Download if needed
    if not os.path.exists(filepath):
        print(f"Downloading CIFAR-10 from {url}...")
        urllib.request.urlretrieve(url, filepath)
        print(f"Downloaded to {filepath}")
    
    # Extract
    print(f"Extracting {filepath}...")
    with tarfile.open(filepath, 'r:gz') as tar:
        tar.extractall(data_dir)
    print(f"Extracted to {extracted_path}")
    
    return extracted_path


def load_batch(filename: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a single batch file from CIFAR-10.
    
    Args:
        filename: Path to batch file
        
    Returns:
        Tuple of (images, labels) where images is (N, 3, 32, 32)
    """
    with open(filename, 'rb') as f:
        batch = pickle.load(f, encoding='latin1')
        data = batch['data'].reshape(-1, 3, 32, 32).astype(np.float32)
        labels = np.array(batch['labels'], dtype=np.int64)
        return data, labels


def rgb_to_grayscale(images: np.ndarray) -> np.ndarray:
    """
    Convert RGB images to grayscale using standard luminosity weights.
    
    Uses the ITU-R BT.601 standard:
        Y = 0.299*R + 0.587*G + 0.114*B
    
    Args:
        images: Array of shape (N, 3, H, W)
        
    Returns:
        Grayscale images of shape (N, 1, H, W)
    """
    weights = np.array([0.299, 0.587, 0.114]).reshape(1, 3, 1, 1)
    gray = np.sum(images * weights, axis=1, keepdims=True)
    return gray


def normalize(images: np.ndarray) -> np.ndarray:
    """Normalize images to [0, 1] range."""
    return images / 255.0


def load_cifar10(data_dir: str, grayscale: bool = True) -> Tuple[np.ndarray, ...]:
    """
    Load CIFAR-10 dataset.
    
    Args:
        data_dir: Path to cifar-10-batches-py directory
        grayscale: Whether to convert to grayscale
        
    Returns:
        Tuple of (train_data, train_labels, test_data, test_labels)
    """
    # Load training batches
    train_data = []
    train_labels = []
    
    for i in range(1, 6):
        batch_file = os.path.join(data_dir, f'data_batch_{i}')
        data, labels = load_batch(batch_file)
        train_data.append(data)
        train_labels.append(labels)
    
    train_data = np.concatenate(train_data, axis=0)
    train_labels = np.concatenate(train_labels, axis=0)
    
    # Load test batch
    test_file = os.path.join(data_dir, 'test_batch')
    test_data, test_labels = load_batch(test_file)
    
    # Preprocess
    if grayscale:
        train_data = rgb_to_grayscale(train_data)
        test_data = rgb_to_grayscale(test_data)
    
    train_data = normalize(train_data)
    test_data = normalize(test_data)
    
    return train_data, train_labels, test_data, test_labels


class ImageDataset(Dataset):
    """PyTorch Dataset wrapper for image classification."""
    
    def __init__(self, data: np.ndarray, labels: np.ndarray):
        self.data = torch.FloatTensor(data)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def get_cifar10_loaders(data_dir: str = './data/cifar-10-batches-py',
                        batch_size: int = 128,
                        grayscale: bool = True,
                        num_workers: int = 0) -> Tuple[DataLoader, DataLoader]:
    """
    Get CIFAR-10 data loaders.
    
    Args:
        data_dir: Path to CIFAR-10 data
        batch_size: Batch size for training
        grayscale: Whether to use grayscale images
        num_workers: Number of data loading workers
        
    Returns:
        Tuple of (train_loader, test_loader)
    """
    train_data, train_labels, test_data, test_labels = load_cifar10(
        data_dir, grayscale=grayscale
    )
    
    train_dataset = ImageDataset(train_data, train_labels)
    test_dataset = ImageDataset(test_data, test_labels)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=num_workers
    )
    
    return train_loader, test_loader


# CIFAR-10 class names for reference
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]
