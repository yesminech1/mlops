import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def prepare_data(filename):

    df = pd.read_csv(filename)

    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    df = df.drop(["Surname", "Geography"], axis=1)

    X = df.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = df["Exited"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):

    model = RandomForestClassifier(n_estimators=100, random_state=42)

    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print("Accuracy score:", accuracy * 100, "%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return accuracy


def save_model(model, filename="classifier.joblib"):

    joblib.dump(model, filename)
    print("Model saved successfully!")


def load_model(filename="classifier.joblib"):

    model = joblib.load(filename)
    print("Model loaded successfully!")

    return model
