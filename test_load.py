
from model_pipeline import load_model

# Charger le modèle sauvegardé
model = load_model("test_classifier.joblib")

# Vérifier le chargement
print("Type du modèle :", type(model))
print("Nombre d'arbres :", model.n_estimators)
print("Test de chargement réussi !")
