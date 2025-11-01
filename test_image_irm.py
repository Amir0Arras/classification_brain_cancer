from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# Charger le modèle
model = load_model("brain_cancer_model.h5")
print("✅ Modèle chargé")
# Chemin de ton image
img_path = r"C:\Users\LEGION\Desktop\Brain_Project\img_glioma_brain.jpg"

# Charger l'image et la redimensionner
img = image.load_img(img_path, target_size=(150, 150))

# Convertir en tableau numpy
img_array = image.img_to_array(img)

# Ajouter une dimension pour le batch (1 image)
img_array = np.expand_dims(img_array, axis=0)

# Normaliser les pixels (comme pour l'entraînement)
img_array /= 255.0
# Prédiction
pred = model.predict(img_array)
class_idx = np.argmax(pred)  # Index de la classe la plus probable

# Correspondance index → nom de classe
class_names = ['brain_tumor', 'brain_menin', 'brain_glioma']
print(f"⚡ Classe prédite : {class_names[class_idx]}")
print(f"Probabilités : {pred[0]}")

