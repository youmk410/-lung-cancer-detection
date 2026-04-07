import numpy as np
import pandas as pd
import streamlit as st
import joblib
import tensorflow as tf
from PIL import Image

IMG_SIZE = (128, 128)

st.set_page_config(page_title="Détection du cancer pulmonaire", layout="centered")
st.title("Détection du cancer pulmonaire")
st.write("Application de prédiction basée sur un modèle tabulaire, un modèle image et un modèle multimodal.")

@st.cache_resource
def load_models():
    tab_model = joblib.load("models/model_tabulaire.joblib")
    image_model = tf.keras.models.load_model("models/image_only_model.keras")
    multimodal_model = tf.keras.models.load_model("models/multimodal_model.keras")
    return tab_model, image_model, multimodal_model

def preprocess_image(uploaded_file):
    img = Image.open(uploaded_file).convert("L")
    img = img.resize(IMG_SIZE)
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=-1)
    arr = np.expand_dims(arr, axis=0)
    return arr

tab_model, image_model, multimodal_model = load_models()

st.header("1. Saisie des données patient")

age = st.number_input("Âge", min_value=1, max_value=100, value=60)

sexe_masculin = st.selectbox(
    "Sexe",
    options=[0, 1],
    format_func=lambda x: "Femme" if x == 0 else "Homme"
)

presence_nodule = st.selectbox("Présence d'un nodule", options=[0, 1])
subtilite_nodule = st.slider("Subtilité du nodule", min_value=1, max_value=5, value=3)
taille_nodule_px = st.number_input("Taille du nodule (px)", min_value=0, value=1)

x_nodule_norm = st.number_input("Position X du nodule (normalisée)", min_value=0.0, max_value=1.0, value=0.50, step=0.01)
y_nodule_norm = st.number_input("Position Y du nodule (normalisée)", min_value=0.0, max_value=1.0, value=0.50, step=0.01)

tabagisme_paquets_annee = st.number_input("Tabagisme (paquets-année)", min_value=0.0, value=10.0, step=0.1)

toux_chronique = st.selectbox("Toux chronique", options=[0, 1])
dyspnee = st.selectbox("Dyspnée", options=[0, 1])
douleur_thoracique = st.selectbox("Douleur thoracique", options=[0, 1])
perte_poids = st.selectbox("Perte de poids", options=[0, 1])

spo2 = st.number_input("SpO2", min_value=50, max_value=100, value=95)
antecedent_familial = st.selectbox("Antécédent familial", options=[0, 1])

st.header("2. Chargement de la radio thoracique")
uploaded_file = st.file_uploader("Importer une image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Image chargée", use_container_width=True)

if st.button("Lancer la prédiction"):
    if uploaded_file is None:
        st.error("Veuillez charger une image.")
    else:
        # IMPORTANT : mêmes colonnes, mêmes noms, même ordre que dans train_tabular.py
        X_input = pd.DataFrame([{
            "age": age,
            "sexe_masculin": sexe_masculin,
            "presence_nodule": presence_nodule,
            "subtilite_nodule": subtilite_nodule,
            "taille_nodule_px": taille_nodule_px,
            "x_nodule_norm": x_nodule_norm,
            "y_nodule_norm": y_nodule_norm,
            "tabagisme_paquets_annee": tabagisme_paquets_annee,
            "toux_chronique": toux_chronique,
            "dyspnee": dyspnee,
            "douleur_thoracique": douleur_thoracique,
            "perte_poids": perte_poids,
            "spo2": spo2,
            "antecedent_familial": antecedent_familial
        }])

        # Modèle tabulaire
        probas_tab = tab_model.predict_proba(X_input)[0]
        pred_tab = int(np.argmax(probas_tab))

        # Modèle image seul
        img_array = preprocess_image(uploaded_file)
        pred_img = float(image_model.predict(img_array, verbose=0)[0][0])

        # Modèle multimodal
        tab_probs_input = np.array([[probas_tab[0], probas_tab[1], probas_tab[2]]], dtype=np.float32)
        pred_multi = float(multimodal_model.predict([img_array, tab_probs_input], verbose=0)[0][0])

        st.header("3. Résultats")

        st.subheader("Résultat du modèle tabulaire")
        st.write(f"Classe prédite : {pred_tab}")
        st.write(f"Probabilité risque faible : {probas_tab[0]:.3f}")
        st.write(f"Probabilité risque intermédiaire : {probas_tab[1]:.3f}")
        st.write(f"Probabilité risque élevé : {probas_tab[2]:.3f}")

        st.subheader("Résultat du modèle image seul")
        st.write(f"Probabilité cancer pulmonaire probable : {pred_img:.3f}")

        st.subheader("Résultat du modèle multimodal")
        st.write(f"Probabilité cancer pulmonaire probable : {pred_multi:.3f}")

        if pred_multi >= 0.5:
            st.error("Conclusion finale : cancer pulmonaire probable")
        else:
            st.success("Conclusion finale : cancer pulmonaire non probable")