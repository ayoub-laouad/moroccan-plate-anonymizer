import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import os
import tempfile
from datetime import datetime
from pathlib import Path
import json

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="Plate Anonymizer Pro",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- STYLES CSS PERSONNALISÉS ---
st.markdown("""
    <style>
        /* Couleurs professionnelles */
        :root {
            --primary-color: #1f77b4;
            --secondary-color: #ff7f0e;
            --success-color: #2ca02c;
            --danger-color: #d62728;
        }
        
        .main-header {
            background: linear-gradient(135deg, #1f77b4 0%, #2ca02c 100%);
            padding: 2rem;
            border-radius: 10px;
            color: white;
            margin-bottom: 2rem;
        }
        
        .info-box {
            background-color: #f0f2f6;
            padding: 1rem;
            border-radius: 8px;
            border-left: 4px solid #1f77b4;
            margin-bottom: 1rem;
        }
        
        .stats-container {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-bottom: 2rem;
        }
        
        .stat-card {
            background: white;
            padding: 1.5rem;
            border-radius: 8px;
            border: 1px solid #e0e0e0;
            text-align: center;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        
        .stat-value {
            font-size: 2rem;
            font-weight: bold;
            color: #1f77b4;
        }
        
        .stat-label {
            color: #666;
            font-size: 0.9rem;
            margin-top: 0.5rem;
        }
        
        .tab-content {
            background: white;
            padding: 2rem;
            border-radius: 8px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }
    </style>
""", unsafe_allow_html=True)

# --- HEADER PROFESSIONNEL ---
st.markdown("""
    <div class="main-header">
        <h1>🔐 Plate Anonymizer Pro</h1>
        <p>Système avancé d'anonymisation de plaques d'immatriculation</p>
        <small>YOLOv8 | Détection en temps réel | Traitement haute performance</small>
    </div>
""", unsafe_allow_html=True)

# --- GESTION DE L'ÉTAT (SESSION STATE) ---
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
if 'total_detections' not in st.session_state:
    st.session_state.total_detections = 0
if 'processing_time' not in st.session_state:
    st.session_state.processing_time = 0

# --- BARRE LATÉRALE (CONFIGURATION) ---
with st.sidebar:
    st.header("⚙️ Configuration")
    
    with st.expander("📋 Modèle & Paramètres", expanded=True):
        # Chemin du modèle
        default_path = "best.pt"
        possible_paths = [
            "best.pt",
            "runs/detect/yolov8s_moroccan_plates2/weights/best.pt",
            "yolov8n.pt"
        ]
        
        found_path = default_path
        for p in possible_paths:
            if os.path.exists(p):
                found_path = p
                break
        
        model_path_input = st.text_input("Chemin du modèle (.pt)", value=found_path)
        
        # Paramètres de détection
        st.subheader("Détection")
        conf_threshold = st.slider(
            "Seuil de Confiance",
            0.1, 1.0, 0.40, 0.05,
            help="Augmentez pour plus de précision, diminuez pour détecter plus"
        )
        
        iou_threshold = st.slider(
            "Seuil IOU (NMS)",
            0.1, 1.0, 0.45, 0.05,
            help="Suppression des détections dupliquées"
        )
        
        # Paramètres de floutage
        st.subheader("Floutage")
        blur_intensity = st.slider(
            "Intensité du Flou",
            1, 150, 50, 2,
            help="Plus élevé = plus flou"
        )
        k_size = blur_intensity if blur_intensity % 2 != 0 else blur_intensity + 1
        
        blur_type = st.selectbox(
            "Type de floutage",
            ["Gaussien", "Pixelisation", "Boîte"]
        )
        
        # Affichage des cadres
        show_boxes = st.checkbox("Afficher les cadres de détection", value=True)
    
    # Chargement du modèle
    st.divider()
    
    @st.cache_resource
    def load_model(path):
        return YOLO(path)
    
    try:
        with st.spinner("Chargement du modèle..."):
            model = load_model(model_path_input)
            st.session_state.model_loaded = True
            st.success(f"✅ Modèle chargé : {os.path.basename(model_path_input)}")
    except Exception as e:
        st.error(f"❌ Erreur : {str(e)}")
        st.stop()
    
    # Informations
    st.divider()
    st.subheader("ℹ️ Informations")
    st.info("""
    **Formats supportés :**
    - Images: JPG, PNG, JPEG
    - Vidéos: MP4, AVI, MOV
    - Live Stream: Webcam
    """)

# --- FONCTIONS DE TRAITEMENT ---
def apply_blur(roi, kernel_size, blur_type):
    """Applique différents types de floutage."""
    try:
        if blur_type == "Gaussien":
            return cv2.GaussianBlur(roi, (kernel_size, kernel_size), 0)
        elif blur_type == "Pixelisation":
            small = cv2.resize(roi, (10, 10), interpolation=cv2.INTER_LINEAR)
            return cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
        elif blur_type == "Boîte":
            return cv2.blur(roi, (kernel_size, kernel_size))
    except:
        return roi
    return roi

def process_frame(img_array, model, conf, iou, kernel_size, blur_type, show_boxes):
    """Traite une image : détection + floutage."""
    import time
    start_time = time.time()
    
    img_processed = img_array.copy()
    
    results = model.predict(
        img_processed,
        conf=conf,
        iou=iou,
        verbose=False
    )
    
    detection_count = 0
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            detection_count += 1
            
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            h, w = img_processed.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            roi = img_processed[y1:y2, x1:x2]
            
            if roi.size > 0:
                try:
                    blurred_roi = apply_blur(roi, kernel_size, blur_type)
                    img_processed[y1:y2, x1:x2] = blurred_roi
                    
                    if show_boxes:
                        cv2.rectangle(img_processed, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        conf_score = float(box.conf[0])
                        cv2.putText(
                            img_processed,
                            f"Plaque {conf_score:.2f}",
                            (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 0),
                            1
                        )
                except:
                    pass
    
    processing_time = time.time() - start_time
    return img_processed, detection_count, processing_time

# --- ONGLETS PRINCIPAUX ---
tab1, tab2, tab3, tab4 = st.tabs([
    "🖼️ Image",
    "📹 Vidéo",
    "📹 Live Stream",
    "📊 Statistiques"
])

# === ONGLET IMAGE ===
with tab1:
    st.markdown('<div class="tab-content">', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1], gap="medium")
    
    with col1:
        st.subheader("Télécharger une image")
        uploaded_img = st.file_uploader(
            "Sélectionnez une image",
            type=['jpg', 'jpeg', 'png'],
            key="image_uploader"
        )
    
    if uploaded_img:
        with col1:
            image_pil = Image.open(uploaded_img)
            image_np = np.array(image_pil)
            st.image(image_np, caption="Image Originale", use_container_width=True)
            
            img_info = f"""
            **Informations :**
            - Dimensions: {image_np.shape[1]} x {image_np.shape[0]} px
            - Poids: {uploaded_img.size / 1024:.2f} KB
            """
            st.markdown(img_info)
        
        with col2:
            st.subheader("Image Traitée")
            
            if st.button("▶️ Lancer l'anonymisation", key="process_img"):
                with st.spinner("Analyse en cours..."):
                    processed_img, count, proc_time = process_frame(
                        image_np,
                        model,
                        conf_threshold,
                        iou_threshold,
                        k_size,
                        blur_type,
                        show_boxes
                    )
                
                st.image(processed_img, caption=f"Résultat ({count} plaques anonymisées)", use_container_width=True)
                
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("Plaques détectées", count)
                with col_b:
                    st.metric("Temps de traitement", f"{proc_time:.2f}s")
                with col_c:
                    st.metric("FPS équivalent", f"{1/proc_time:.1f}" if proc_time > 0 else "N/A")
                
                # Téléchargement
                result_pil = Image.fromarray(processed_img)
                buf = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
                result_pil.save(buf.name)
                
                with open(buf.name, "rb") as f:
                    st.download_button(
                        "⬇️ Télécharger le résultat",
                        f.read(),
                        file_name=f"anonymized_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                        mime="image/png"
                    )
    
    st.markdown('</div>', unsafe_allow_html=True)

# === ONGLET VIDÉO ===
with tab2:
    st.markdown('<div class="tab-content">', unsafe_allow_html=True)
    
    st.subheader("📹 Traitement de vidéo")
    
    uploaded_vid = st.file_uploader(
        "Sélectionnez une vidéo",
        type=['mp4', 'avi', 'mov'],
        key="video_uploader"
    )
    
    if uploaded_vid:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_vid.read())
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            vid_info = f"""
            **Informations :**
            - Poids: {uploaded_vid.size / (1024*1024):.2f} MB
            - Format: {uploaded_vid.name.split('.')[-1].upper()}
            """
            st.markdown(vid_info)
        
        if st.button("▶️ Lancer l'anonymisation vidéo", key="process_vid"):
            cap = cv2.VideoCapture(tfile.name)
            
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            output_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_file.name, fourcc, fps, (width, height))
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            frame_idx = 0
            total_plates = 0
            
            with st.spinner("Traitement en cours..."):
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    processed_frame_rgb, count, _ = process_frame(
                        frame_rgb,
                        model,
                        conf_threshold,
                        iou_threshold,
                        k_size,
                        blur_type,
                        show_boxes
                    )
                    
                    total_plates += count
                    
                    processed_frame_bgr = cv2.cvtColor(processed_frame_rgb, cv2.COLOR_RGB2BGR)
                    out.write(processed_frame_bgr)
                    
                    frame_idx += 1
                    progress = min(frame_idx / frame_count, 1.0)
                    progress_bar.progress(progress)
                    
                    status_text.text(f"Frame {frame_idx}/{frame_count} | Plaques: {total_plates}")
            
            cap.release()
            out.release()
            
            st.success("✅ Traitement terminé !")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total de plaques", total_plates)
            with col2:
                st.metric("Frames traitées", frame_count)
            with col3:
                st.metric("Résolution", f"{width}x{height}")
            
            st.video(output_file.name)
            with open(output_file.name, "rb") as f:
                st.download_button(
                    "⬇️ Télécharger la vidéo",
                    f.read(),
                    file_name=f"anonymized_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4",
                    mime="video/mp4"
                )
    
    st.markdown('</div>', unsafe_allow_html=True)

# === ONGLET LIVE STREAM ===
with tab3:
    st.markdown('<div class="tab-content">', unsafe_allow_html=True)
    
    st.subheader("📹 Anonymisation en Temps Réel")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.info("💡 Utilisez votre webcam pour l'anonymisation en direct. Le flux sera traité en temps réel avec YOLOv8.")
    
    with col2:
        stream_duration = st.number_input(
            "Durée du flux (secondes)",
            min_value=5,
            max_value=300,
            value=30
        )
    
    if st.button("🎥 Démarrer le flux en direct"):
        placeholder = st.empty()
        
        try:
            cap = cv2.VideoCapture(0)
            
            if not cap.isOpened():
                st.error("❌ Webcam non accessible. Vérifiez les permissions.")
            else:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                
                metrics_placeholder = st.empty()
                
                frame_count = 0
                total_plates = 0
                start_time = datetime.now()
                
                while (datetime.now() - start_time).total_seconds() < stream_duration:
                    ret, frame = cap.read()
                    
                    if not ret:
                        break
                    
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    processed_frame, count, proc_time = process_frame(
                        frame_rgb,
                        model,
                        conf_threshold,
                        iou_threshold,
                        k_size,
                        blur_type,
                        show_boxes
                    )
                    
                    total_plates += count
                    frame_count += 1
                    
                    placeholder.image(processed_frame, use_container_width=True)
                    
                    if frame_count % 5 == 0:
                        elapsed = (datetime.now() - start_time).total_seconds()
                        fps = frame_count / elapsed if elapsed > 0 else 0
                        
                        with metrics_placeholder.container():
                            col_m1, col_m2, col_m3 = st.columns(3)
                            with col_m1:
                                st.metric("Frames", frame_count)
                            with col_m2:
                                st.metric("Plaques", total_plates)
                            with col_m3:
                                st.metric("FPS", f"{fps:.1f}")
                
                cap.release()
                st.success("✅ Flux terminé !")
        
        except Exception as e:
            st.error(f"❌ Erreur : {str(e)}")
    
    st.markdown('</div>', unsafe_allow_html=True)

# === ONGLET STATISTIQUES ===
with tab4:
    st.markdown('<div class="tab-content">', unsafe_allow_html=True)
    
    st.subheader("📊 Informations Système")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Modèle Actif", "YOLOv8" if st.session_state.model_loaded else "Non chargé")
    
    with col2:
        st.metric("Seuil de Confiance", f"{conf_threshold:.2f}")
    
    with col3:
        st.metric("Type de Floutage", blur_type)
    
    st.divider()
    
    st.subheader("Configurations Disponibles")
    
    config_info = {
        "Modèle": model_path_input,
        "Seuil Confiance": conf_threshold,
        "Seuil IOU": iou_threshold,
        "Intensité Flou": blur_intensity,
        "Type Floutage": blur_type,
        "Affichage Cadres": show_boxes
    }
    
    st.json(config_info)
    
    st.divider()
    
    st.markdown("""
    ### À propos
    
    **Plate Anonymizer Pro** est une solution complète d'anonymisation de plaques d'immatriculation.
    
    - **Technologie** : YOLOv8 (Détection d'objets en temps réel)
    - **Traitement** : OpenCV + NumPy
    - **Interface** : Streamlit
    - **Formats** : Images, Vidéos, Live Stream
    
    ### Utilisation
    1. Configurez les paramètres dans la barre latérale
    2. Choisissez votre source (image, vidéo ou webcam)
    3. Lancez le traitement
    4. Téléchargez vos résultats
    """)
    
    st.markdown('</div>', unsafe_allow_html=True)