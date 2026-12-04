
import subprocess  # nosec B404
import sys

from prefect import task, flow

from main import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model
)

DATA_FILE = "Churn_Modelling.csv"
MODEL_FILE = "classifier.joblib"


# ---------------- TASKS ----------------

@task
def install_dependencies():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements.txt"
        ],
        check=True
    )  # nosec B603


@task
def prepare_data_task():
    return prepare_data(DATA_FILE)


@task
def train_model_task(X_train, y_train):
    return train_model(X_train, y_train)


@task
def save_model_task(model):
    save_model(model, MODEL_FILE)


@task
def load_model_task():
    return load_model(MODEL_FILE)


@task
def evaluate_model_task(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)


# ---------------- TASK API ----------------

@task(name="Lancer FastAPI")
def start_api(host="0.0.0.0", port=8000):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--host",
            host,
            "--port",
            str(port)
        ],
        check=True
    )  # nosec B603


# ---------------- FLOW ALL ----------------

@flow(name="all")
def all():
    install_dependencies()

    data = prepare_data_task()
    X_train, X_test, y_train, y_test = data

    model = train_model_task(X_train, y_train)

    save_model_task(model)

    loaded_model = load_model_task()

    evaluate_model_task(loaded_model, X_test, y_test)


# ---------------- FLOW TRAIN ----------------

@flow(name="train")
def train():
    data = prepare_data_task()
    X_train, X_test, y_train, y_test = data

    model = train_model_task(X_train, y_train)

    save_model_task(model)


# ---------------- FLOW EVALUATE ----------------

@flow(name="evaluate")
def evaluate():
    data = prepare_data_task()
    X_train, X_test, y_train, y_test = data

    model = load_model_task()

    evaluate_model_task(model, X_test, y_test)


# ---------------- FLOW API ----------------

@flow(name="api")
def api():
    start_api()


# ---------------- EXECUTION ----------------

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--flow",
        required=True,
        choices=["all", "train", "evaluate", "api"]
    )

    args = parser.parse_args()

    if args.flow == "all":
        all()

    elif args.flow == "train":
        train()

    elif args.flow == "evaluate":
        evaluate()

    elif args.flow == "api":
        api()

