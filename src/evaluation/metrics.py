import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.utils.config import PROJECT_ROOT


def calculate_metrics(model, X, y, task):
    predictions = model.predict(X)

    if task == "regression":
        return {
            "MAE": mean_absolute_error(y, predictions),
            "RMSE": mean_squared_error(y, predictions) ** 0.5,
            "R2": r2_score(y, predictions),
        }

    if task == "classification":
        positive_index = list(model.classes_).index(1)
        probabilities = model.predict_proba(X)[:, positive_index]

        tn, fp, fn, tp = confusion_matrix(
            y, predictions, labels=[0, 1]
        ).ravel()

        return {
            "Accuracy": accuracy_score(y, predictions),
            "Precision": precision_score(
                y, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y, predictions, zero_division=0
            ),
            "F1": f1_score(y, predictions, zero_division=0),
            "ROC_AUC": roc_auc_score(y, probabilities),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        }

    raise ValueError("task must be regression or classification")


def save_comparison(
    results,
    task,
    evaluation_set,
    protocol_id,
    config,
):
    if task not in ("regression", "classification"):
        raise ValueError("task must be regression or classification")

    if evaluation_set not in ("cv", "validation", "test"):
        raise ValueError("evaluation_set must be cv, validation, or test")

    table = pd.DataFrame(results)

    required = {
        "model",
        "configuration",
        "task",
        "evaluation_set",
        "protocol_id",
    }

    if evaluation_set == "cv":
        required.update({"selection_metric", "cv_mean", "cv_std"})

    missing = required - set(table.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if table.empty:
        raise ValueError("No results supplied")

    if not table["task"].eq(task).all():
        raise ValueError("All rows must belong to the same task")

    if not table["evaluation_set"].eq(evaluation_set).all():
        raise ValueError("Do not mix CV, validation, and test results")

    if not table["protocol_id"].eq(protocol_id).all():
        raise ValueError("All rows must use the same experimental protocol")

    if not table["configuration"].isin(["baseline", "tuned"]).all():
        raise ValueError("configuration must be baseline or tuned")

    if table.duplicated(["model", "configuration"]).any():
        raise ValueError("Duplicate model/configuration rows")

    if evaluation_set == "cv":
        metric = "RMSE" if task == "regression" else "F1"

        if not table["selection_metric"].eq(metric).all():
            raise ValueError(f"Expected CV selection metric: {metric}")

        table = table.sort_values(
            "cv_mean",
            ascending=(task == "regression"),
        )
    else:
        table = table.sort_values(["model", "configuration"])

    output_dir = PROJECT_ROOT / config["tables_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{task}_{evaluation_set}_comparison.csv"
    table.to_csv(output_path, index=False)

    print(table.round(4).to_string(index=False))
    print(f"\nSaved: {output_path}")

    return table