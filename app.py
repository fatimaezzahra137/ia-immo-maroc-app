import streamlit as st
import joblib
import numpy as np

# Configuration de la page
st.set_page_config(page_title="IA Immo Maroc", page_icon="🇲🇦", layout="centered")

# Chargement du modèle
try:
    model = joblib.load("modele_immobilier.pkl")
except:
    st.error("⚠️ Le fichier 'modele_immobilier.pkl' est introuvable. Lancez d'abord train.py !")

# --- INTERFACE ---
st.title("🇲🇦 IA Immo Maroc")
st.subheader("Estimateur de prix immobilier par Intelligence Artificielle")
st.write("---")

# 1. Sélection de la Ville
villes_dict = {
    "Agadir": 0,
    "Marrakech": 1,
    "Tanger": 2,
    "Rabat": 3,
    "Casablanca": 4
}
ville_nom = st.selectbox("📍 Choisissez la ville :", list(villes_dict.keys()))

# 2. Entrées Surface et Chambres
col1, col2 = st.columns(2)

with col1:
    surface = st.number_input("📏 Surface (en m²)", min_value=10, max_value=1000, value=80, step=5)

with col2:
    chambres = st.slider("🛏️ Nombre de chambres", min_value=1, max_value=10, value=2)

st.write("---")

# 3. Bouton de Prédiction
if st.button("🚀 Calculer l'estimation"):
    # Conversion du nom de la ville en code numérique pour l'IA
    ville_code = villes_dict[ville_nom]
    
    # Préparation de la donnée pour le modèle (doit être un tableau 2D)
    donnees_entree = np.array([[surface, chambres, ville_code]])
    
    # Prédiction
    resultat = model.predict(donnees_entree)
    prix_final = resultat[0]

    # Affichage du résultat final
    st.balloons() # Petit effet de fête pour la réussite
    st.success(f"### Estimation pour {ville_nom} :")
    st.header(f"{prix_final:,.2f} MAD")
    
    # Petit message de contexte
    st.info(f"Analyse basée sur un logement de {surface}m² avec {chambres} chambre(s).")

# Pied de page
st.write("---")
st.caption("Projet éducatif - Modèle de Régression Linéaire Multiple")
