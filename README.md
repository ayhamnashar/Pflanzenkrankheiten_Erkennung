# Automatisierte Erkennung von Pflanzenkrankheiten

Dieses Projekt verwendet Deep Learning, um verschiedene Pflanzenkrankheiten anhand von Bildern zu erkennen. Es besteht aus mehreren Python-Dateien, die jeweils spezifische Aufgaben übernehmen, um das gesamte System zu realisieren.

## Inhaltsverzeichnis
- [Verwendung](#verwendung)
- [Projektstruktur](#projektstruktur)
- [Beschreibung der Dateien](#beschreibung-der-dateien)
- [Zukünftige Verbesserungen](#zukünftige-verbesserungen)

## Verwendung

1. **Datenvorbereitung**:
    - Führe `data_preparation.py` aus, um die Daten vorzubereiten und in Trainings-, Validierungs- und Testdatensätze zu unterteilen.
    ```bash
    python data_preparation.py
    ```

2. **Modelltraining**:
    - Trainiere das Modell mit `training.py`. Dies erstellt und trainiert das Modell basierend auf den vorbereiteten Daten.
    ```bash
    python training.py
    ```

3. **Webanwendung**:
    - Starte die Webanwendung mit Streamlit, um Pflanzenkrankheiten anhand von hochgeladenen Bildern zu diagnostizieren.
    ```bash
    streamlit run app.py
    ```

## Projektstruktur

    ├── Parameters
    │   ├── Apple_densenet_best_model.pth
    │   ├── ...
    ├── Dataset
    │   ├── Apple
    │   │   ├── Train
    │   │   ├── Val
    │   │   └── Test
    │   ├── ...
    ├── data_preparation.py
    ├── model_building.py
    ├── training.py
    ├── app.py
    └── README.md

## Beschreibung der Dateien

### `data_preparation.py`

Diese Datei enthält Skripte zur Vorverarbeitung der Bilddaten und zum Laden der Datensätze.
- **`train_transforms`**: Definiert die Transformationen für Trainingsbilder, einschließlich Größenänderung, zufälliger Rotation und Spiegelung zur Datenaugmentation.
- **`val_test_transforms`**: Definiert die Transformationen für Validierungs- und Testbilder.
- **`load_data(data_dir, transforms, batch_size=16)`**: Lädt Bilder aus einem Verzeichnis und wendet die Transformationen an, gibt einen DataLoader zurück.
- **`load_all_data(plant_dir)`**: Lädt Trainings-, Validierungs- und Testdatensätze für eine bestimmte Pflanze und gibt die entsprechenden DataLoader zurück.

### `model_building.py`

Diese Datei enthält Skripte zum Erstellen und Konfigurieren der Modelle.
- **`build_model(num_classes, model_type='cnn')`**: Erstellt ein Modell basierend auf dem angegebenen Modelltyp (z.B. DenseNet, ResNet, MobileNet oder ein einfaches CNN).
- **`CNN`**: Definiert eine Klasse für ein einfaches Convolutional Neural Network (CNN) mit mehreren Faltungs-, ReLU- und MaxPooling-Schichten.
- **`get_device()`**: Prüft, ob eine GPU verfügbar ist, und gibt das entsprechende Gerät (CUDA oder CPU) zurück.

### `training.py`

Diese Datei enthält Skripte zum Trainieren der Modelle und zur Visualisierung der Ergebnisse.
- **`train_model(model, train_loader, val_loader, criterion, optimizer, device, epochs=30)`**: Trainiert das Modell für eine bestimmte Anzahl von Epochen, führt das Training und die Validierung durch und speichert die Verlaufsdaten (Loss und Accuracy).
- **`plot_and_save_history(history, plant_name, model_name)`**: Erstellt und speichert Plots für den Trainings- und Validierungsverlauf (Loss und Accuracy).
- **`plot_confusion_matrix(labels, preds, class_names, plant_name, model_name)`**: Erstellt und speichert eine Konfusionsmatrix zur Analyse der Vorhersagen.
- **`main()`**: Der Hauptteil des Trainingsprozesses. Lädt die Daten, erstellt das Modell, trainiert und validiert es und speichert die Ergebnisse.

### `app.py`

Diese Datei enthält das Skript für die Streamlit-basierte Web-Anwendung, mit der Benutzer Bilder hochladen und die Krankheiten vorhersagen können.
- **`load_model(plant, model_type='densenet')`**: Lädt ein gespeichertes Modell für eine bestimmte Pflanze und Modelltyp und gibt das Modell sowie die Klassennamen zurück.
- **`predict_disease(model, image, class_names)`**: Führt eine Vorhersage für das hochgeladene Bild durch und gibt die vorhergesagte Klasse zurück.
- **Streamlit App**: Definiert die Benutzeroberfläche der Webanwendung, ermöglicht die Auswahl der Pflanzensorte und das Hochladen von Bildern zur Diagnose.

## Zukünftige Verbesserungen

- **Integration zusätzlicher Datenquellen**: Um eine breitere Abdeckung von Pflanzenkrankheiten zu gewährleisten.
- **Erweiterung zur mobilen App**: Um den Zugang und die Nutzung durch mobile Endgeräte zu erleichtern.
- **Automatische Erkennung der Pflanzenart**: Um den Eingabeprozess zu vereinfachen und Eingabefehler zu reduzieren.

---