import os
from torchvision import transforms, datasets
from torch.utils.data import DataLoader

# Datenvorverarbeitung für das Training
# Bildgrößenanpassung, zufällige Rotation und horizontale Spiegelung für Augmentation
# Umwandlung in Tensor und Normalisierung mit vorgegebenen Mittelwerten und Standardabweichungen
train_transforms = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomRotation(20),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Datenvorverarbeitung für Validierungs- und Testdatensätze
# Bildgrößenanpassung und Umwandlung in Tensor sowie Normalisierung
val_test_transforms = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Diese Funktion erstellt einen DataLoader für ein gegebenes Verzeichnis
# Die Bilder werden mit den bereitgestellten Transformationen verarbeitet
def load_data(data_dir, transforms, batch_size=16):
    dataset = datasets.ImageFolder(data_dir, transform=transforms)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    return dataloader

# Diese Funktion lädt die Trainings-, Validierungs- und Testdatensätze
# und gibt die entsprechenden DataLoader zurück
def load_all_data(plant_dir):
    train_dir = os.path.join(plant_dir, 'Train')
    val_dir = os.path.join(plant_dir, 'Val')
    test_dir = os.path.join(plant_dir, 'Test')

    train_loader = load_data(train_dir, train_transforms)
    val_loader = load_data(val_dir, val_test_transforms)
    test_loader = load_data(test_dir, val_test_transforms)

    return train_loader, val_loader, test_loader