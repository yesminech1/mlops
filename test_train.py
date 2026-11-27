
from model_pipeline import prepare_data, train_model


X_train, X_test, y_train, y_test = prepare_data("Churn_Modelling.csv")


model = train_model(X_train, y_train)

print("Modèle entraîné avec succès !")
print("Type du modèle :", type(model))
print("Nombre d'arbres :", model.n_estimators)
