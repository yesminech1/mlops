
from model_pipeline import prepare_data


X_train, X_test, y_train, y_test = prepare_data("Churn_Modelling.csv")


print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

print("\nPremières lignes de X_train:")
print(X_train.head())

print("\nPremières valeurs de y_train:")
print(y_train.head())

print("\nValeurs manquantes:")
print(X_train.isnull().sum())
