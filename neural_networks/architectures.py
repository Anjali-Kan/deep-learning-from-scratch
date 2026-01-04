"""
Neural Network Architectures

Implementation of classic and modern neural network architectures for image classification,
from simple linear classifiers to ResNets.

Architectures included:
- Single-layer Perceptron (linear classifier)
- Shallow MLP (1 hidden layer)
- Deep MLP with tanh activation
- Deep MLP with ReLU activation
- CNN (basic convolutional network)
- CNN with Dropout (regularization)
- VGG-style Deep CNN
- ResNet (residual connections)

All architectures follow standard conventions and are designed for 32x32 grayscale images
(e.g., CIFAR-10 converted to grayscale).

References:
- LeCun et al., "Gradient-based learning applied to document recognition" (1998)
- Simonyan & Zisserman, "Very Deep Convolutional Networks" (VGG, 2014)
- He et al., "Deep Residual Learning for Image Recognition" (ResNet, 2015)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleLayerPerceptron(nn.Module):
    """
    Linear classifier (logistic regression for multi-class).
    
    Architecture: Input(1024) -> Linear(10)
    Parameters: 10,250
    """
    
    def __init__(self, input_dim: int = 1024, num_classes: int = 10):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_classes)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.fc(x)


class ShallowMLP(nn.Module):
    """
    Single hidden layer MLP with tanh activation.
    
    Architecture: Input(1024) -> Linear(128) -> tanh -> Linear(10)
    Parameters: ~132,490
    """
    
    def __init__(self, input_dim: int = 1024, hidden_dim: int = 128, 
                 num_classes: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = torch.tanh(self.fc1(x))
        return self.fc2(x)


class DeepMLP(nn.Module):
    """
    Deep MLP with tanh activations.
    
    Architecture: Input -> [Linear(128) -> tanh] x 3 -> Linear(10)
    
    Demonstrates vanishing gradient problem with deep tanh networks.
    """
    
    def __init__(self, input_dim: int = 1024, hidden_dim: int = 128,
                 num_layers: int = 3, num_classes: int = 10):
        super().__init__()
        
        layers = [nn.Linear(input_dim, hidden_dim)]
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
        
        self.hidden_layers = nn.ModuleList(layers)
        self.output = nn.Linear(hidden_dim, num_classes)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        for layer in self.hidden_layers:
            x = torch.tanh(layer(x))
        return self.output(x)


class DeepMLPReLU(nn.Module):
    """
    Deep MLP with ReLU activations.
    
    Architecture: Input -> [Linear(128) -> ReLU] x 3 -> Linear(10) -> ReLU
    
    Note: ReLU on output layer is unconventional but included for comparison.
    Standard practice uses linear output for classification.
    """
    
    def __init__(self, input_dim: int = 1024, hidden_dim: int = 128,
                 num_layers: int = 3, num_classes: int = 10):
        super().__init__()
        
        layers = [nn.Linear(input_dim, hidden_dim)]
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
        
        self.hidden_layers = nn.ModuleList(layers)
        self.output = nn.Linear(hidden_dim, num_classes)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        for layer in self.hidden_layers:
            x = F.relu(layer(x))
        return F.relu(self.output(x))


class CNN(nn.Module):
    """
    Basic Convolutional Neural Network.
    
    Architecture:
        Conv(32, 3x3) -> ReLU -> MaxPool(2x2) ->
        Conv(64, 3x3) -> ReLU -> MaxPool(2x2) ->
        Flatten -> Linear(10)
    
    A simple but effective architecture for small image classification.
    """
    
    def __init__(self, in_channels: int = 1, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        # After two pooling operations: 32 -> 16 -> 8
        self.fc = nn.Linear(64 * 8 * 8, num_classes)
    
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        return self.fc(x)


class CNNDropout(nn.Module):
    """
    CNN with Dropout regularization.
    
    Same architecture as CNN but with dropout before the final layer.
    Dropout helps prevent overfitting by randomly zeroing activations
    during training.
    """
    
    def __init__(self, in_channels: int = 1, num_classes: int = 10,
                 dropout_rate: float = 0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(64 * 8 * 8, num_classes)
    
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        return self.fc(x)


class DeepCNN(nn.Module):
    """
    VGG-style Deep CNN.
    
    Architecture:
        Conv(32) -> ReLU -> Conv(32) -> ReLU -> MaxPool ->
        Conv(64) -> ReLU -> Conv(64) -> ReLU -> MaxPool ->
        Flatten -> Dropout -> Linear(10)
    
    Inspired by VGGNet's design principle of stacking 3x3 convolutions.
    Two 3x3 convs have the same receptive field as one 5x5 but fewer parameters.
    
    Reference: Simonyan & Zisserman, "Very Deep Convolutional Networks" (2014)
    """
    
    def __init__(self, in_channels: int = 1, num_classes: int = 10,
                 dropout_rate: float = 0.5):
        super().__init__()
        # Block 1: 32 filters
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        
        # Block 2: 64 filters
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(64 * 8 * 8, num_classes)
    
    def forward(self, x):
        # Block 1
        x = F.relu(self.conv1(x))
        x = self.pool(F.relu(self.conv2(x)))
        
        # Block 2
        x = F.relu(self.conv3(x))
        x = self.pool(F.relu(self.conv4(x)))
        
        # Classifier
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        return self.fc(x)


class ResNet(nn.Module):
    """
    Residual Network with skip connections.
    
    Architecture:
        Block 1: Conv(32) -> ReLU -> Conv(32) + Projection(input) -> ReLU -> MaxPool
        Block 2: Conv(64) -> ReLU -> Conv(64) + Projection(block1) -> ReLU -> MaxPool
        Flatten -> Dropout -> Linear(10)
    
    Skip connections allow gradients to flow directly through the network,
    enabling training of much deeper networks.
    
    Reference: He et al., "Deep Residual Learning" (2015)
    """
    
    def __init__(self, in_channels: int = 1, num_classes: int = 10,
                 dropout_rate: float = 0.5):
        super().__init__()
        
        # Residual block 1
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.proj1 = nn.Conv2d(in_channels, 32, kernel_size=1)  # 1x1 projection
        
        # Residual block 2
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.proj2 = nn.Conv2d(32, 64, kernel_size=1)  # 1x1 projection
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(64 * 8 * 8, num_classes)
    
    def forward(self, x):
        # Residual block 1
        identity = self.proj1(x)
        out = F.relu(self.conv1(x))
        out = self.conv2(out)
        out = F.relu(out + identity)  # Skip connection
        out = self.pool(out)
        
        # Residual block 2
        identity = self.proj2(out)
        out_temp = F.relu(self.conv3(out))
        out_temp = self.conv4(out_temp)
        out = F.relu(out_temp + identity)  # Skip connection
        out = self.pool(out)
        
        # Classifier
        out = out.view(out.size(0), -1)
        out = self.dropout(out)
        return self.fc(out)


# =============================================================================
# Weight Initialization
# =============================================================================

def xavier_init(model: nn.Module) -> None:
    """
    Apply Xavier/Glorot initialization to model weights.
    
    Xavier initialization sets weights from N(0, 2/(fan_in + fan_out)),
    which helps maintain variance of activations across layers.
    
    Reference: Glorot & Bengio, "Understanding the difficulty of training 
               deep feedforward neural networks" (2010)
    """
    for name, param in model.named_parameters():
        if 'weight' in name and len(param.shape) >= 2:
            if len(param.shape) == 2:  # Linear layer
                fan_in, fan_out = param.shape
            elif len(param.shape) == 4:  # Conv layer
                fan_in = param.shape[1] * param.shape[2] * param.shape[3]
                fan_out = param.shape[0] * param.shape[2] * param.shape[3]
            else:
                continue
            
            std = (1.0 / (fan_in + fan_out)) ** 0.5
            with torch.no_grad():
                param.normal_(mean=0.0, std=std)
        
        elif 'bias' in name:
            nn.init.zeros_(param)


# =============================================================================
# Model Registry
# =============================================================================

ARCHITECTURES = {
    'perceptron': SingleLayerPerceptron,
    'shallow_mlp': ShallowMLP,
    'deep_mlp': DeepMLP,
    'deep_mlp_relu': DeepMLPReLU,
    'cnn': CNN,
    'cnn_dropout': CNNDropout,
    'vgg': DeepCNN,
    'resnet': ResNet,
}


def create_model(name: str, use_xavier: bool = False, **kwargs) -> nn.Module:
    """
    Factory function to create models by name.
    
    Args:
        name: Architecture name (see ARCHITECTURES)
        use_xavier: Whether to apply Xavier initialization
        **kwargs: Additional arguments for the model
        
    Returns:
        Initialized model
    """
    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {name}. "
                        f"Available: {list(ARCHITECTURES.keys())}")
    
    model = ARCHITECTURES[name](**kwargs)
    
    if use_xavier:
        xavier_init(model)
    
    return model
