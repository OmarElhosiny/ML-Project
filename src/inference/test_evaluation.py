"""One-time evaluation of the selected final models on the untouched test set."""
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from src.data.load import load_raw_data
from src.features.feature_selection import SET_A_FEATURES
from src.inference.predict import load_model
from src.preprocessing.pipeline import clean_data
from src.preprocessing.split import split_data
from src.utils.config import PROJECT_ROOT, load_config


def _selected_model(task, tables_dir):
    """Name and CV score of the model chosen by `finalize` for this task."""
    selection = pd.read_csv(tables_dir / "final_model_selection.csv")
    row = selection[(selection["task"] == task) & (selection["selected"])].iloc[0]
    return row["model"], row["cv_mean"]


def evaluate_regression(config, tables_dir):
    df = clean_data(load_raw_data(config), task="regression")
    X, y = df[SET_A_FEATURES].copy(), df["ADR"].copy()

    # Same split as training and tuning -> the same untouched test set
    _, X_test, _, y_test = split_data(X, y)

    model = load_model("final_regressor", config)
    y_pred = model.predict(X_test)
    name, cv_rmse = _selected_model("regression", tables_dir)

    return {
        "task": "regression",
        "model": name,
        "test_rows": len(X_test),
        "cv_RMSE": cv_rmse,
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": mean_squared_error(y_test, y_pred) ** 0.5,
        "R2": r2_score(y_test, y_pred),
    }


def evaluate_classification(config, tables_dir):
    df = clean_data(load_raw_data(config), task="classification")
    X, y = df[SET_A_FEATURES].copy(), df["IsCanceled"].copy()

    # Same stratified split as training and tuning -> the same untouched test set
    _, X_test, _, y_test = split_data(X, y, stratify=True)

    model = load_model("final_classifier", config)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    name, cv_f1 = _selected_model("classification", tables_dir)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    pd.DataFrame(
        cm,
        index=["actual_not_canceled", "actual_canceled"],
        columns=["predicted_not_canceled", "predicted_canceled"],
    ).to_csv(tables_dir / "final_test_confusion_matrix.csv", index_label="actual_class")

    return {
        "task": "classification",
        "model": name,
        "test_rows": len(X_test),
        "cv_F1": cv_f1,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, y_prob),
    }


def evaluate_on_test(config=None):
    """Run ONCE, after `finalize`, when every model's tuning is finished."""
    config = config or load_config()
    tables_dir = PROJECT_ROOT / config["tables_dir"]

    results = pd.DataFrame([
        evaluate_regression(config, tables_dir),
        evaluate_classification(config, tables_dir),
    ])

    output_path = tables_dir / "final_test_results.csv"
    results.to_csv(output_path, index=False)

    print("\n===== Final models on the test set =====")
    print(results.round(4).T.to_string(header=False))
    print(f"\nSaved: {output_path}")
    return results