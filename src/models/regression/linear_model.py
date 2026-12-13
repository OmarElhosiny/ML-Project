"""Linear Regression baseline for predicting booking ADR."""

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data.load import load_raw_data
from src.evaluation.metrics import calculate_metrics
from src.features.feature_selection import SET_A_FEATURES
from src.preprocessing.pipeline import clean_data
from src.preprocessing.split import split_data
from src.preprocessing.transform import create_preprocessor
from src.utils.config import PROJECT_ROOT, load_config


def train_linear_regression(config):
    df = clean_data(load_raw_data(), task="regression")
    X = df[SET_A_FEATURES].copy()
    y = df["ADR"].copy()

    # Reserve the final test set; evaluate the baseline on validation only.
    X_dev, _, y_dev, _ = split_data(X, y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=config["random_state"],
    )

    model = Pipeline([
        ("preprocessor", create_preprocessor(X_train)),
        ("regressor", LinearRegression()),
    ])
    model.fit(X_train, y_train)

    results = pd.DataFrame([{
        "model": "Linear Regression",
        "configuration": "untuned",
        "feature_set": "A",
        "features": X.shape[1],
        "evaluation_set": "validation",
        "random_state": config["random_state"],
        "training_rows": len(X_train),
        "validation_rows": len(X_val),
        **calculate_metrics(model, X_val, y_val, "regression"),
    }])
    output_path = PROJECT_ROOT / config["tables_dir"] / "linear_regression_baseline.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    print(results.round(4).to_string(index=False))
    print(f"Saved: {output_path}")
    return model, results


if __name__ == "__main__":
    train_linear_regression(load_config())
