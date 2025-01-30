import os
import torch
from torch import nn, optim
from torch.amp import GradScaler, autocast
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from data_preparation import load_all_data
from model_building import build_model, get_device

# Funktion zum Training und zur Validierung des Modells
# Diese Funktion trainiert das Modell für eine bestimmte Anzahl von Epochen,
# führt das Training und die Validierung durch, und speichert die Verlaufsdaten (Loss und Accuracy).
def train_model(model, train_loader, val_loader, criterion, optimizer, device, epochs=30):
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    scaler = GradScaler()

    for epoch in range(epochs):
        model.train()
        train_loss, correct_train, total_train = 0, 0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            
            with autocast(device_type='cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct_train += (preds == labels).sum().item()
            total_train += labels.size(0)
        
        train_acc = correct_train / total_train
        history['train_loss'].append(train_loss / len(train_loader))
        history['train_acc'].append(train_acc)
        
        # Validierungsphase
        model.eval()
        val_loss, correct_val, total_val = 0, 0, 0
        all_labels, all_preds = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                correct_val += (preds == labels).sum().item()
                total_val += labels.size(0)
                
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
        
        val_acc = correct_val / total_val
        history['val_loss'].append(val_loss / len(val_loader))
        history['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
    return history, all_labels, all_preds

# Funktion zur Visualisierung und zum Speichern der Ergebnisse
# Diese Funktion erstellt und speichert Plots für den Trainings- und Validierungsverlauf (Loss und Accuracy)
def plot_and_save_history(history, plant_name, model_name):
    plt.figure(figsize=(12, 5))
    # Loss
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title(f'{model_name} Loss - {plant_name}')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    # Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Accuracy')
    plt.plot(history['val_acc'], label='Validation Accuracy')
    plt.title(f'{model_name} Accuracy - {plant_name}')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{plant_name}_{model_name}_history.png')
    plt.show()

# Funktion zum Erstellen und Speichern der Konfusionsmatrix
# Diese Funktion erstellt und speichert eine Konfusionsmatrix zur Analyse der Vorhersagen
def plot_confusion_matrix(labels, preds, class_names, plant_name, model_name):
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(12, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap="Blues")
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'{model_name} Confusion Matrix - {plant_name}')
    plt.savefig(f'{plant_name}_{model_name}_confusion_matrix.png')
    plt.show()

# Hauptteil des Trainingsprozesses
# Diese Funktion durchläuft alle Pflanzen in den Daten und trainiert Modelle für jede Pflanze
# Es lädt die Daten, erstellt das Modell, trainiert und validiert es, und speichert die Ergebnisse
def main():
    base_dir = 'Dataset'
    device = get_device()
    print(f"Verwendetes Gerät: {device}")

    for plant in os.listdir(base_dir):
        plant_dir = os.path.join(base_dir, plant)
        if os.path.isdir(plant_dir):
            train_loader, val_loader, test_loader = load_all_data(plant_dir)
            num_classes = len(train_loader.dataset.classes)
            model_type = 'densenet'
            print(f"Training {model_type} Modell für {plant}...")
            model = build_model(num_classes, model_type).to(device)
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.AdamW(model.parameters(), lr=0.00001)

            history, all_labels, all_preds = train_model(model, train_loader, val_loader, criterion, optimizer, device, epochs=30)
            plot_and_save_history(history, plant, model_type)
            plot_confusion_matrix(all_labels, all_preds, train_loader.dataset.classes, plant, model_type)

            # Klassennamen speichern
            class_names_path = f'{plant}_{model_type}_class_names.pt'
            torch.save(train_loader.dataset.classes, class_names_path)
            
            # Modell speichern
            torch.save(model.state_dict(), f'{plant}_{model_type}_best_model.pth')

    print("Training abgeschlossen!")

if __name__ == '__main__':
    main()
