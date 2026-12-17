import json
from time import perf_counter

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data.load import load_raw_data
from src.evaluation.tuning import tune_model
from src.features.feature_selection import SET_A_FEATURES
from src.inference.predict import save_model
from src.preprocessing.pipeline import clean_data
from src.preprocessing.split import split_data
from src.preprocessing.transform import create_preprocessor
from src.utils.config import PROJECT_ROOT, load_config


def create_xgb_classifier(config):
    return XGBClassifier(
        objective="binary:logistic",
        random_state=config["random_state"],
        n_jobs=-1,
    )


def train_xgb_classification(config):
    df = clean_data(load_raw_data(), task="classification")

    X = df[SET_A_FEATURES].copy()
    y = df["IsCanceled"].copy()

    X_dev, X_test, y_dev, y_test = split_data(
        X, y, stratify=True
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=0.25,
        random_state=config["random_state"],
        stratify=y_dev,
    )

    model = Pipeline([
        ("preprocessor", create_preprocessor(X_train)),
        ("classifier", create_xgb_classifier(config)),
    ])

    print("Training XGBoost Classifier with Set A...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]

    results = pd.DataFrame([{
        "model": "XGBoost Classifier",
        "configuration": "untuned",
        "feature_set": "A",
        "features": X.shape[1],
        "evaluation_set": "validation",
        "split_strategy": "stratified",
        "random_state": config["random_state"],
        "training_rows": len(X_train),
        "validation_rows": len(X_val),
        "Accuracy": accuracy_score(y_val, y_pred),
        "Precision": precision_score(
            y_val, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_val, y_pred, zero_division=0
        ),
        "F1": f1_score(y_val, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_val, y_prob),
    }])

    cm = confusion_matrix(y_val, y_pred, labels=[0, 1])

    output_dir = PROJECT_ROOT / config["tables_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "xgb_classification_baseline.csv"
    results.to_csv(results_path, index=False)

    confusion_table = pd.DataFrame(
        cm,
        index=["actual_not_canceled", "actual_canceled"],
        columns=["predicted_not_canceled", "predicted_canceled"],
    )

    confusion_table.to_csv(
        output_dir / "xgb_classification_confusion_matrix.csv",
        index_label="actual_class",
    )

    print(results.round(4).to_string(index=False))
    print("\nConfusion Matrix:")
    print("Rows = actual, columns = predicted; class order = [0, 1]")
    print(cm)
    print(f"\nSaved: {results_path}")

    return model, results


def tune_xgb_classification(config):
    df = clean_data(load_raw_data(), task="classification")

    X = df[SET_A_FEATURES].copy()
    y = df["IsCanceled"].copy()

    X_dev, X_test, y_dev, y_test = split_data(
        X, y, stratify=True
    )

    pipeline = Pipeline([
        ("preprocessor", create_preprocessor(X_dev)),
        ("classifier", create_xgb_classifier(config)),
    ])

    cv = StratifiedKFold(
        n_splits=config["cv_folds"],
        shuffle=True,
        random_state=config["random_state"],
    )

    print("Evaluating baseline with cross_val_score...")

    started = perf_counter()

    baseline_scores = cross_val_score(
        pipeline,
        X_dev,
        y_dev,
        cv=cv,
        scoring="f1",
        n_jobs=1,
        error_score="raise",
    )

    baseline_seconds = perf_counter() - started

    search_space = {
        "classifier__n_estimators": [200, 400, 600],
        "classifier__max_depth": [3, 5, 7],
        "classifier__learning_rate": [0.05, 0.1, 0.2],
        "classifier__min_child_weight": [1, 3, 5],
        "classifier__subsample": [0.8, 1.0],
        "classifier__colsample_bytree": [0.8, 1.0],
        "classifier__reg_lambda": [1, 5, 10],
        "classifier__scale_pos_weight": [1.0, 1.5, 2.0, 2.5],
    }

    best_model, summary = tune_model(
        pipeline=pipeline,
        param_distributions=search_space,
        X_dev=X_dev,
        y_dev=y_dev,
        task="classification",
        model_name="xgb",
        config=config,
        protocol_id="dev_cv5",
        n_iter=40,
    )

    baseline_row = {
        "model": "XGBoost Classifier",
        "task": "classification",
        "configuration": "baseline",
        "feature_set": "A",
        "features": X.shape[1],
        "evaluation_set": "cv",
        "protocol_id": "dev_cv5",
        "selection_metric": "F1",
        "split_strategy": "stratified",
        "cv_folds": config["cv_folds"],
        "random_state": config["random_state"],
        "development_rows": len(X_dev),
        "cv_mean": baseline_scores.mean(),
        "cv_std": baseline_scores.std(),
        "search_seconds": 0.0,
        "parameters": json.dumps(
            pipeline.named_steps["classifier"].get_params(),
            default=str,
            sort_keys=True,
        ),
    }

    tuned_row = baseline_row.copy()
    tuned_row.update({
        "configuration": "tuned",
        "cv_mean": float(summary.iloc[0]["cv_mean"]),
        "cv_std": float(summary.iloc[0]["cv_std"]),
        "search_seconds": float(
            summary.iloc[0]["search_seconds"]
        ),
        "parameters": json.dumps(
            best_model.named_steps["classifier"].get_params(),
            default=str,
            sort_keys=True,
        ),
    })

    comparison = pd.DataFrame([baseline_row, tuned_row])

    output_dir = PROJECT_ROOT / config["tables_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir
        / "xgb_classification_baseline_vs_tuned_score.csv"
    )

    comparison.to_csv(output_path, index=False)

    print(
        f"\nBaseline CV evaluation time: "
        f"{baseline_seconds:.2f} seconds"
    )
    print("\nBaseline vs Tuned:")
    print("cv_mean and cv_std refer to F1.")

    columns = ["configuration", "cv_mean", "cv_std"]
    print(comparison[columns].round(4).to_string(index=False))
    print(f"\nSaved: {output_path}")

    save_model(best_model, "xgb_classification_tuned", config)

    return best_model, comparison


if __name__ == "__main__":
    train_xgb_classification(load_config())