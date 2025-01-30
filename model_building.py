import torch
from torchvision import models
from torch import nn

# Diese Funktion erstellt ein Modell basierend auf dem angegebenen Modelltyp
# und der Anzahl der Klassen (num_classes). Unterstützte Modelltypen sind 
# 'mobilenet', 'resnet', 'densenet' und 'cnn'.
def build_model(num_classes, model_type='cnn'):
    if model_type == 'mobilenet':
        base_model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        base_model.classifier[1] = nn.Linear(base_model.classifier[1].in_features, num_classes)
        model = base_model
    elif model_type == 'resnet':
        base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        base_model.fc = nn.Linear(base_model.fc.in_features, num_classes)
        model = base_model
    elif model_type == 'densenet':
        base_model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        base_model.classifier = nn.Linear(base_model.classifier.in_features, num_classes)
        model = base_model
    elif model_type == 'cnn':
        model = CNN(num_classes)
    else:
        raise ValueError("Ungültiger Modelltyp. Unterstützte Typen: 'mobilenet', 'resnet', 'densenet', 'cnn'.")
    return model

# Diese Klasse definiert ein einfaches Convolutional Neural Network (CNN)
# mit mehreren Convolutional-, ReLU- und MaxPooling-Schichten,
# gefolgt von voll verbundenen Schichten für die Klassifikation.
class CNN(nn.Module):
    def __init__(self, num_classes):
        super(CNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(256 * 8 * 8, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(1024, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

# Diese Funktion prüft, ob eine GPU verfügbar ist und gibt das
# entsprechende Gerät (CUDA oder CPU) zurück.
def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')