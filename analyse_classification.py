from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import itertools

# Charger ton modèle entraîné
model = load_model("brain_cancer_model.h5")
print("✅ Modèle chargé avec succès")

# Charger ton jeu de test
data_dir = r"C:\Users\LEGION\Desktop\Brain_Project\Brain_Tumor_Split"
test_gen = ImageDataGenerator(rescale=1./255)
test_data = test_gen.flow_from_directory(
    data_dir + "/Testing",
    target_size=(150, 150),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

# Évaluer le modèle sur le test
loss, acc = model.evaluate(test_data)
print(f"🎯 Validation accuracy: {acc:.2f}, Validation loss: {loss:.2f}")

# --- Prédictions et matrice de confusion ---
preds = model.predict(test_data)
y_pred = np.argmax(preds, axis=1)
y_true = test_data.classes
class_names = list(test_data.class_indices.keys())

print("\nRapport de classification:")
print(classification_report(y_true, y_pred, target_names=class_names))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6,6))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Matrice de confusion')
plt.colorbar()
ticks = np.arange(len(class_names))
plt.xticks(ticks, class_names, rotation=45)
plt.yticks(ticks, class_names)
thresh = cm.max() / 2
for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
    plt.text(j, i, cm[i, j], horizontalalignment='center',
             color='white' if cm[i, j] > thresh else 'black')
plt.ylabel('Vrai label')
plt.xlabel('Label prédit')
plt.tight_layout()
plt.show()


# === 5️⃣ Courbes d'entraînement ===
import pickle

with open("history.pkl", "rb") as f:
    history = pickle.load(f)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history['accuracy'], label='Train Accuracy')
plt.plot(history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history['loss'], label='Train Loss')
plt.plot(history['val_loss'], label='Validation Loss')
plt.title('Loss')
plt.legend()

plt.show()


