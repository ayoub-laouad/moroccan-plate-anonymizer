# 🚗 Anonymiseur de Plaques d'Immatriculation Marocaines (YOLOv8)

Un système de vision par ordinateur complet pour la détection et l'anonymisation (floutage) automatique de plaques d'immatriculation marocaines en temps réel. Ce projet démontre une migration technologique réussie d'une approche classique (HaarCascade) vers le Deep Learning moderne (YOLOv8), avec une interface utilisateur interactive Streamlit.

---

## 🚀 Fonctionnalités Clés

- **Détection Haute Précision** : Utilisation d'un modèle YOLOv8s fine-tuné spécifiquement sur les plaques marocaines.
- **Traitement Hybride** : Supporte les images (.jpg, .png) et les vidéos (.mp4, .avi).
- **Confidentialité par Design** : Floutage gaussien dynamique appliqué uniquement sur les régions d'intérêt (ROI) détectées.
- **Interface Interactive** : Dashboard Streamlit permettant d'ajuster en temps réel le seuil de confiance et l'intensité du flou.

---

## 📂 Architecture du Projet

Le projet est structuré pour séparer clairement l'exploration de données, l'entraînement et le déploiement de l'application.

```
moroccan-plate-anonymizer/
│
├── 1_Exploration_Data.ipynb   # Analyse exploratoire du dataset Kaggle (EDA)
├── 2_prepare_data.py          # Script ETL : Conversion et split (Train/Val) pour YOLO
├── 3_Entrainement_YOLOv8.ipynb # Notebook d'entraînement (exécuté sur Colab/GPU)
├── 4_app.py                   # Application Streamlit (Frontend + Logique d'inférence)
│
├── yolov8s.pt                 # Modèle YOLOv8 'small' (poids pré-entraînés)
├── best.pt                    # Modèle FINAL fine-tuné sur les plaques marocaines
│
├── convert_to_yolo.py         # Utilitaires de conversion de format
├── requirements.txt           # Dépendances du projet
└── README.md                  # Documentation
```

---

## 🔧 Installation et Utilisation

### 1. Prérequis

- Python 3.8 ou supérieur
- Un environnement virtuel est recommandé (venv ou conda)

### 2. Installation

```bash
# Cloner le dépôt
git clone https://github.com/ayoub-laouad/moroccan-plate-anonymizer.git
cd moroccan-plate-anonymizer

# Créer et activer l'environnement virtuel (Windows)
python -m venv .venv
.\.venv\Scripts\activate

# Installer les dépendances
pip install -r requirements.txt
```

### 3. Lancer l'Application

Assurez-vous que le fichier `best.pt` est présent à la racine du projet.

```bash
streamlit run 4_app.py
```

L'application sera accessible à l'adresse : [http://localhost:8501](http://localhost:8501)

---

## 📊 Données et Entraînement

### Le Dataset

Le modèle a été entraîné sur le jeu de données public **Moroccan Vehicle Registration Plates** disponible sur Kaggle.

- **Source** : Kaggle
- **Classes** : 1 (Plaque d'immatriculation)
- **Format** : YOLO (converti depuis XML/TXT brut via `2_prepare_data.py`)

### Performance du Modèle

Comparaison entre l'approche initiale (HaarCascade) et l'approche finale (YOLOv8) :

| Critère             | HaarCascade (Initial) | YOLOv8 (Final)       |
|---------------------|-----------------------|----------------------|
| **Précision (mAP)** | Faible (~40-50%)     | Élevée (~90%+)       |
| **Faux Positifs**   | Fréquents (Panneaux, Textes) | Très Rares          |
| **Sensibilité (Angle)** | Très sensible (Face uniquement) | Robuste (Multi-angles) |
| **Vitesse**         | Très Rapide (CPU)    | Temps Réel (GPU)     |

---

## 🛠️ Stack Technique

- **Deep Learning Framework** : Ultralytics YOLOv8 (PyTorch)
- **Web Framework** : Streamlit
- **Computer Vision** : OpenCV (cv2), NumPy
- **Visualisation & EDA** : Matplotlib, Pandas

---

## 👤 Auteur

**Ayoub Laouad**  
Étudiant en Master M2SI (Systèmes d'Information et Systèmes Intelligents) à l'INSEA.  

- [LinkedIn](https://www.linkedin.com/in/ayoub-laouad)  
- [GitHub](https://github.com/ayoub-laouad)  

Ce projet a été réalisé dans le cadre d'un module de Vision par Ordinateur à l'INSEA.