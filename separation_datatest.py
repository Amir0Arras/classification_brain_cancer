original_dataset = r"C:\Users\LEGION\Desktop\jeu de donnes\Brain_Cancer raw MRI data\Brain_Cancer"
import os
print(os.path.exists(original_dataset))
print(os.listdir(original_dataset))
import os
import shutil
import random

# Dossier d'origine

# Nouveaux dossiers
base_dir = "Brain_Tumor_Split"
train_dir = os.path.join(base_dir, "Training")
test_dir = os.path.join(base_dir, "Testing")

# Créer les dossiers Training et Testing
os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

# Pour chaque classe, créer un dossier train/test et copier les images
for category in os.listdir(original_dataset):
    category_path = os.path.join(original_dataset, category)
    if not os.path.isdir(category_path):
        continue
    
    # Liste des images
    images = os.listdir(category_path)
    random.shuffle(images)
    
    split_index = int(0.8 * len(images))  # 80% pour l'entraînement
    train_images = images[:split_index]
    test_images = images[split_index:]
    
    # Créer les dossiers pour chaque classe
    os.makedirs(os.path.join(train_dir, category), exist_ok=True)
    os.makedirs(os.path.join(test_dir, category), exist_ok=True)
    
    # Copier les fichiers
    for img in train_images:
        shutil.copy(os.path.join(category_path, img),
                    os.path.join(train_dir, category, img))
        
    for img in test_images:
        shutil.copy(os.path.join(category_path, img),
                    os.path.join(test_dir, category, img))

print("✅ Séparation train/test terminée !")
