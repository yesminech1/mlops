
from model_pipeline import prepare_data, train_model, evaluate_model


X_train, X_test, y_train, y_test = prepare_data("Churn_Modelling.csv")


model = train_model(X_train, y_train)


accuracy = evaluate_model(model, X_test, y_test)

print("\nAccuracy retournée :", accuracy)
