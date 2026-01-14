import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# 1. Données d'entraînement (Maroc)
# Codes Villes : 0: Agadir, 1: Marrakech, 2: Tanger, 3: Rabat, 4: Casablanca
data = {
    'surface': [50, 80, 100, 120, 60, 90, 110, 150, 70, 100, 40, 200],
    'chambres': [1, 2, 3, 3, 2, 3, 3, 4, 2, 3, 1, 5],
    'ville_code': [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 4], 
    'prix_mad': [450000, 900000, 1100000, 1800000, 950000, 750000, 1200000, 1600000, 1050000, 1600000, 350000, 3500000]
}

df = pd.DataFrame(data)

# 2. Définition des caractéristiques (X) et de la cible (y)
X = df[['surface', 'chambres', 'ville_code']] 
y = df['prix_mad']

# 3. Création et entraînement du modèle
model = LinearRegression()
model.fit(X, y)

# 4. Sauvegarde du modèle "cerveau"
joblib.dump(model, "modele_immobilier.pkl")

print("✅ Modèle Marocain (Surface + Chambres + Villes) entraîné et sauvegardé !")