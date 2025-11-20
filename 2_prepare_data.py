import os
import shutil
import random
import yaml
from pathlib import Path

# --- CONFIGURATION (À ADAPTER SELON VOS DOSSIERS) ---

# Chemin vers vos images actuelles (probablement ./Moroccan-Vehicle-Registration-Plates/images)
# Assurez-vous que ce dossier contient bien les images (.jpg, .png, etc.)
SOURCE_IMAGES_DIR = './Moroccan-Vehicle-Registration-Plates/dataset/images' 

# Chemin vers vos fichiers .txt actuels
SOURCE_LABELS_DIR = './Moroccan-Vehicle-Registration-Plates/dataset/annotations'

# Dossier où sera créé le dataset prêt pour YOLO
OUTPUT_DIR = './yolo_dataset_final'

# Ratio pour la validation (0.2 = 20% des images pour tester le modèle)
VAL_RATIO = 0.2

# Nom de la classe (pour le fichier data.yaml)
CLASS_NAMES = ['license_plate'] 

# -------------------------------------------------------

def create_dir_structure(base_path):
    """Crée l'arborescence de dossiers requise par YOLOv8."""
    dirs = [
        os.path.join(base_path, 'images', 'train'),
        os.path.join(base_path, 'images', 'val'),
        os.path.join(base_path, 'labels', 'train'),
        os.path.join(base_path, 'labels', 'val')
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print(f"✅ Structure de dossiers créée dans : {base_path}")

def get_image_files(directory):
    """Récupère tous les fichiers images supportés."""
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    return [f for f in os.listdir(directory) if f.lower().endswith(valid_extensions)]

def verify_normalization(label_path):
    """Vérifie rapidement si les coordonnées sont bien normalisées (entre 0 et 1)."""
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = list(map(float, line.strip().split()))
                # parts[0] est la classe, parts[1:] sont les coordonnées
                if len(parts) >= 5:
                    coords = parts[1:]
                    if any(c > 1.0 for c in coords):
                        return False # Pas normalisé
        return True
    except Exception:
        return True # On suppose valide si erreur de lecture

def main():
    # 1. Vérifications de base
    if not os.path.exists(SOURCE_IMAGES_DIR) or not os.path.exists(SOURCE_LABELS_DIR):
        print("❌ Erreur : Les dossiers sources n'existent pas. Vérifiez les chemins en haut du script.")
        return

    # 2. Créer la structure
    create_dir_structure(OUTPUT_DIR)

    # 3. Lister les images et les apparier avec les labels
    image_files = get_image_files(SOURCE_IMAGES_DIR)
    data_pairs = [] # Liste de tuples (chemin_image, chemin_label)

    print(f"🔍 Recherche d'images dans {SOURCE_IMAGES_DIR}...")
    
    missing_labels = 0
    
    for img_file in image_files:
        img_name_no_ext = os.path.splitext(img_file)[0]
        label_file = img_name_no_ext + '.txt'
        label_path = os.path.join(SOURCE_LABELS_DIR, label_file)
        
        img_path = os.path.join(SOURCE_IMAGES_DIR, img_file)

        if os.path.exists(label_path):
            data_pairs.append((img_path, label_path))
        else:
            # Parfois les noms de fichiers diffèrent légèrement, loggez-le si besoin
            missing_labels += 1

    print(f"📊 Total images trouvées : {len(image_files)}")
    print(f"✅ Paires Image-Label valides : {len(data_pairs)}")
    if missing_labels > 0:
        print(f"⚠️ Labels manquants pour {missing_labels} images (elles seront ignorées).")

    if len(data_pairs) == 0:
        print("❌ Aucune paire valide trouvée. Arrêt.")
        return

    # 4. Vérification rapide de la normalisation sur le premier fichier
    if not verify_normalization(data_pairs[0][1]):
        print("⚠️ ATTENTION : Les coordonnées dans les fichiers .txt ne semblent pas normalisées (valeurs > 1).")
        print("   YOLOv8 exige des valeurs entre 0 et 1. Vérifiez votre source Kaggle.")
        # Ici, vous pourriez ajouter une fonction de conversion si nécessaire
    else:
        print("✅ Vérification : Les coordonnées semblent correctement normalisées (0-1).")

    # 5. Mélanger et Diviser (Train / Val)
    random.shuffle(data_pairs)
    split_index = int(len(data_pairs) * (1 - VAL_RATIO))
    
    train_set = data_pairs[:split_index]
    val_set = data_pairs[split_index:]

    print(f"📦 Copie des fichiers... (Train: {len(train_set)}, Val: {len(val_set)})")

    # Fonction helper pour copier
    def copy_files(dataset, split_name):
        for img_src, label_src in dataset:
            # Destination
            img_dst = os.path.join(OUTPUT_DIR, 'images', split_name, os.path.basename(img_src))
            label_dst = os.path.join(OUTPUT_DIR, 'labels', split_name, os.path.basename(label_src))
            
            shutil.copy2(img_src, img_dst)
            shutil.copy2(label_src, label_dst)

    copy_files(train_set, 'train')
    copy_files(val_set, 'val')

    # 6. Créer le fichier data.yaml
    yaml_content = {
        'path': os.path.abspath(OUTPUT_DIR), # Chemin absolu recommandé
        'train': 'images/train',
        'val': 'images/val',
        'names': {i: name for i, name in enumerate(CLASS_NAMES)}
    }

    yaml_path = 'yolo_dataset_final/moroccan_plates.yaml' # On le crée à la racine pour l'utiliser facilement
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False)

    print("\n🎉 Terminé !")
    print(f"📂 Dataset prêt dans : {OUTPUT_DIR}")
    print(f"📝 Fichier de configuration créé : {yaml_path}")
    print("\n👉 Prochaine étape : Utilisez 'data.yaml' dans votre notebook d'entraînement YOLO.")

if __name__ == "__main__":
    main()