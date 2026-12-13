"""Logistic Regression baseline for predicting booking cancellation."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data.load import load_raw_data
from src.evaluation.metrics import calculate_metrics
from src.features.feature_selection import SET_A_FEATURES
from src.preprocessing.pipeline import clean_data
from src.preprocessing.split import split_data
from src.preprocessing.transform import create_preprocessor
from src.utils.config import PROJECT_ROOT, load_config


def train_logistic_classification(config):
    df = clean_data(load_raw_data(), task="classification")
    X = df[SET_A_FEATURES].copy()
    y = df["IsCanceled"].copy()

    # Stratify both splits and leave the final test set untouched.
    X_dev, _, y_dev, _ = split_data(X, y, stratify=True)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25,
        random_state=config["random_state"], stratify=y_dev,
    )

    model = Pipeline([
        ("preprocessor", create_preprocessor(X_train)),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])
    model.fit(X_train, y_train)
    metrics = calculate_metrics(model, X_val, y_val, "classification")

    results = pd.DataFrame([{
        "model": "Logistic Regression",
        "configuration": "untuned",
        "feature_set": "A",
        "features": X.shape[1],
        "evaluation_set": "validation",
        "split_strategy": "stratified",
        "random_state": config["random_state"],
        "training_rows": len(X_train),
        "validation_rows": len(X_val),
        **metrics,
    }])
    output_dir = PROJECT_ROOT / config["tables_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "logistic_classification_baseline.csv"
    results.to_csv(results_path, index=False)

    pd.DataFrame(
        [[metrics["TN"], metrics["FP"]], [metrics["FN"], metrics["TP"]]],
        index=["actual_not_canceled", "actual_canceled"],
        columns=["predicted_not_canceled", "predicted_canceled"],
    ).to_csv(
        output_dir / "logistic_classification_confusion_matrix.csv",
        index_label="actual_class",
    )
    print(results.round(4).to_string(index=False))
    print(f"Saved: {results_path}")
    return model, results


if __name__ == "__main__":
    train_logistic_classification(load_config())
