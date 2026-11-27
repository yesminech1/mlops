
from model_pipeline import prepare_data, train_model, save_model
import os


X_train, X_test, y_train, y_test = prepare_data("Churn_Modelling.csv")


model = train_model(X_train, y_train)


save_model(model, "test_classifier.joblib")

if os.path.exists("test_classifier.joblib"):
    print("Test réussi : le modèle a été sauvegardé !")
else:
    print("Erreur : le fichier n'existe pas.")
