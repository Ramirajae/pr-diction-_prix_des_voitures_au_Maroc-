import streamlit as st
import joblib
import numpy as np

# Charger le modèle
model = joblib.load("meilleur_modele_xgboost.pkl")

# Paramètres de standardisation du prix
mean_prix = 150000
std_prix = 50000

st.title("💸 Estimation du prix d'une voiture - Maroc")

# Interface utilisateur
annee = st.slider("Année", 1900, 2025, 2015)
boite = st.selectbox("Type de boîte", ["Manuelle", "Automatique"])
carburant = st.selectbox("Carburant", ["Essence", "Diesel", "Hybride", "Electrique", "LPG"])
marque = st.text_input("Marque", "Toyota")
modele = st.text_input("Identifiant du modèle", "Prado")
nombre_portres = st.slider("Nombre de portes", 2, 5, 5)
origine = st.text_input("Origine", "WW au Maroc")
premiere_main = st.checkbox("Première main")
puissance_fiscale = st.slider("Puissance fiscale", 0, 20, 8)
etat = st.selectbox(
    "État", 
    ["Neuf", "Excellent", "Très Bon", "Bon", "Correct", "Endommagé", "Pour Pièces"]
)
titre = st.text_input("Identifiant du titre", "Toyota Prado vx 2005")
description = st.text_input("Identifiant de la description", "Toyota Prado vx Carburant Diesel Boite Manuelle Modele 2005 Ville à Rabat")
boutique = st.text_input("Nom de la boutique", "BoutiqueA")
max_kilometrage = st.number_input("Kilométrage maximum", 0, 500000, 249999)
nb_equipements = st.slider("Nombre d’équipements", 0, 50, 36)

# Mapping
boite_map = {"Manuelle": 0, "Automatique": 1}
carburant_map = {
    "Essence": 0, "Diesel": 1, "Hybride": 2, 
    "Electrique": 3, "LPG": 4
}
etat_map = {
    "Neuf": 0,
    "Excellent": 1,
    "Très Bon": 2,
    "Bon": 3,
    "Correct": 4,
    "Endommagé": 5,
    "Pour Pièces": 6
}
origines_connues = ["Neuf", "Occasion", "Importé", "WW au Maroc", "Dédouanée"]

def fake_label_encoder(value, categories):
    return categories.index(value) if value in categories else -1

# Encodage origine (seule valeur encodée textuellement)
origine_encoded = fake_label_encoder(origine, origines_connues)

# Préparation des données
try:
    input_data = np.array([[
        annee,
        boite_map[boite],
        carburant_map[carburant],
        hash(marque) % 1000,  # Encodage simple pour marque
        hash(modele) % 1000,  # Encodage simple pour champ texte libre
        nombre_portres,
        origine_encoded,
        int(premiere_main),
        puissance_fiscale,
        etat_map[etat],
        hash(titre) % 1000,
        hash(description) % 1000,
        hash(boutique) % 1000,
        max_kilometrage,
        nb_equipements
    ]])

    if origine_encoded == -1:
        st.error("❌ L'origine doit être parmi : Neuf, Occasion, Importé.")
    elif np.isnan(input_data).any() or np.isinf(input_data).any():
        st.error("❌ L'entrée contient des valeurs NaN ou infinies. Veuillez vérifier vos données.")
    else:
        raw_pred = model.predict(input_data)[0]
        prix = (raw_pred * std_prix) + mean_prix
        st.success(f"💰 Prix estimé : {int(prix):,} MAD")

except ValueError:
    st.error("❌ Entrées invalides : certains champs doivent contenir des valeurs valides.")
except Exception as e:
    st.error(f"⚠️ Erreur lors de la prédiction : {e}")