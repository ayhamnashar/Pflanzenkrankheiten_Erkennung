import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image
from torchvision import models
import os

# Pfad zu gespeicherten Modellen
MODEL_PATH = "Parameters"

# Verfügbare Pflanzensorten und ihre Klassen
PLANTS = {
    'Apple': 4,
    'Bell Pepper': 2,
    'Cherry': 2,
    'Corn': 4,
    'Grape': 4,
    'Peach': 2,
    'Potato': 3,
    'Strawberry': 2,
    'Tomato': 6
}

# Transformations für Bilder
# Diese Transformationskette passt die Größe des Bildes an, konvertiert es in ein Tensor
# und normalisiert es mit vorgegebenen Mittelwerten und Standardabweichungen.
image_transforms = transforms.Compose([
    transforms.Resize((128, 128)),  # Anpassung an die Modellinput-Größe
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Funktion zum Laden des Modells
# Diese Funktion lädt ein gespeichertes Modell für eine bestimmte Pflanze und Modelltyp
# und gibt das Modell sowie die Klassennamen zurück.
@st.cache_resource  # Caching für schnelleres Laden
def load_model(plant, model_type='densenet'):
    num_classes = PLANTS[plant]  # Anzahl der Klassen basierend auf der Pflanze
    model_path = os.path.join(MODEL_PATH, f"{plant}_{model_type}_best_model.pth")
    class_names_path = os.path.join(MODEL_PATH, f"{plant}_{model_type}_class_names.pt")
    
    if not os.path.exists(model_path) or not os.path.exists(class_names_path):
        st.error(f"Das Modell oder die Klassennamen für {plant} wurden nicht gefunden. Stelle sicher, dass sie existieren.")
        return None, None

    model = models.densenet121(pretrained=False)  # DenseNet121 Basis
    model.classifier = torch.nn.Linear(model.classifier.in_features, num_classes)
    
    try:
        state_dict = torch.load(model_path, map_location=torch.device('cpu'))
        model.load_state_dict(state_dict)
    except RuntimeError as e:
        st.error(f"Fehler beim Laden des Modells: {e}")
        return None, None

    model.eval()  # Setzt das Modell in den Evaluierungsmodus
    class_names = torch.load(class_names_path)
    return model, class_names

# Funktion zur Vorhersage
# Diese Funktion nimmt ein Modell, ein Bild und die Klassennamen,
# transformiert das Bild und gibt die vorhergesagte Klasse zurück.
def predict_disease(model, image, class_names):
    # Sicherstellen, dass das Bild im RGB-Modus ist
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    image = image_transforms(image).unsqueeze(0)  # Bild transformieren und Batch-Dimension hinzufügen
    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)
    
    # Echten Krankheitsnamen zurückgeben
    return class_names[predicted.item()]

# Streamlit App
# Der Hauptteil der Webanwendung, die es Nutzern ermöglicht, ein Bild hochzuladen und eine Pflanzensorte auszuwählen
# um die Krankheit zu bestimmen.
st.title("Pflanzenkrankheiten-Klassifikator")
st.write("Wählen Sie die Pflanzensorte aus und laden Sie ein Bild hoch, um die Krankheit zu bestimmen.")

# Pflanzenauswahl
plant = st.selectbox("Wählen Sie die Pflanzensorte:", list(PLANTS.keys()))

# Bild-Upload
uploaded_file = st.file_uploader("Laden Sie ein Bild der Pflanze hoch:", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    # Bild anzeigen
    image = Image.open(uploaded_file)
    st.image(image, caption="Hochgeladenes Bild", use_container_width=True)

    # Modell und Klassennamen laden
    st.write("Modell wird geladen...")
    model, class_names = load_model(plant)

    if model is not None:
        # Vorhersage
        st.write("Das Bild wird analysiert...")
        prediction = predict_disease(model, image, class_names)

        # Krankheit anzeigen
        st.write(f"Ergebnis: Die Pflanze hat **{prediction}**.")
