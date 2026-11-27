import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():

    parser = argparse.ArgumentParser(description="Customer Churn Prediction")

    parser.add_argument(
        "--data", default="Churn_Modelling.csv", help="Dataset filename"
    )

    parser.add_argument("--model", default="classifier.joblib", help="Model filename")

    args = parser.parse_args()

    X_train, X_test, y_train, y_test = prepare_data(args.data)

    model = train_model(X_train, y_train)

    evaluate_model(model, X_test, y_test)

    save_model(model, args.model)

    loaded_model = load_model(args.model)


if __name__ == "__main__":
    main()
