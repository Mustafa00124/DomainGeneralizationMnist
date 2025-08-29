import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    """
    Simple CNN with 2 conv layers:
    - Conv1: 8 filters with BN, ReLU
    - Conv2: 16 filters with BN, ReLU
    - FC layer
    - Classifier layer
    """
    def __init__(self, num_classes=3):
        super(SimpleCNN, self).__init__()
        
        # First conv layer: 8 filters
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(8)
        
        # Second conv layer: 16 filters
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(16)
        
        # Pooling
        self.pool = nn.MaxPool2d(2, 2)
        
        # Calculate the size after conv layers and pooling
        # Input: 28x28, after 2 poolings: 7x7
        conv_output_size = 16 * 7 * 7
        
        # FC layer
        self.fc = nn.Linear(conv_output_size, 128)
        
        # Classifier layer
        self.classifier = nn.Linear(128, num_classes)
        
        self.dropout = nn.Dropout(0.5)
        
    def forward(self, x):
        # Conv layers with BN and ReLU
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)  # 14x14
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)  # 7x7
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # FC layers
        x = F.relu(self.fc(x))
        x = self.dropout(x)
        
        # Classifier
        x = self.classifier(x)
        
        return x

class PureFC(nn.Module):
    """
    Pure FC network:
    - Input layer
    - Hidden layer 1: 50 units
    - Hidden layer 2: 20 units
    - Classifier layer
    """
    def __init__(self, input_size=28*28*3, num_classes=3):
        super(PureFC, self).__init__()
        
        self.input_size = input_size
        
        # Input layer to first hidden layer (50 units)
        self.fc1 = nn.Linear(input_size, 50)
        
        # Second hidden layer (20 units)
        self.fc2 = nn.Linear(50, 20)
        
        # Classifier layer
        self.classifier = nn.Linear(20, num_classes)
        
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        # Flatten input
        x = x.view(x.size(0), -1)
        
        # FC layers with ReLU
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        
        # Classifier
        x = self.classifier(x)
        
        return x

def get_model(model_type, num_classes=3):
    """
    Factory function to get model based on type
    Args:
        model_type: 'cnn' or 'fc'
        num_classes: number of classes (default 3 for 0,1,2)
    """
    if model_type.lower() == 'cnn':
        return SimpleCNN(num_classes=num_classes)
    elif model_type.lower() == 'fc':
        return PureFC(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Use 'cnn' or 'fc'")
