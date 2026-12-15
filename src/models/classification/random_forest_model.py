import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data.load import load_raw_data
from src.features.feature_selection import SET_A_FEATURES
from src.preprocessing.pipeline import clean_data
from src.preprocessing.split import split_data
from src.preprocessing.transform import create_preprocessor
from src.utils.config import PROJECT_ROOT, load_config


def create_rf_classifier(config):
    return RandomForestClassifier(
        random_state=config["random_state"],
        n_jobs=-1,
    )


def train_rf_classification(config):
    """Train baseline Random Forest on IsCanceled and evaluate on the validation split."""
    df = clean_data(load_raw_data(), task="classification")

    X = df[SET_A_FEATURES].copy()
    y = df["IsCanceled"].copy()

    # Shared stratified split: final test set stays untouched
    X_dev, X_test, y_dev, y_test = split_data(X, y, stratify=True)

    # Stratified validation split from development data only
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=0.25,
        random_state=config["random_state"],
        stratify=y_dev,
    )

    model = Pipeline([
        ("preprocessor", create_preprocessor(X_train)),
        ("classifier", create_rf_classifier(config)),
    ])

    print("Training Random Forest Classifier with Set A...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]

    results = pd.DataFrame([{
        "model": "Random Forest Classifier",
        "configuration": "untuned",
        "feature_set": "A",
        "features": X.shape[1],
        "evaluation_set": "validation",
        "split_strategy": "stratified",
        "random_state": config["random_state"],
        "training_rows": len(X_train),
        "validation_rows": len(X_val),
        "Accuracy": accuracy_score(y_val, y_pred),
        "Precision": precision_score(y_val, y_pred, zero_division=0),
        "Recall": recall_score(y_val, y_pred, zero_division=0),
        "F1": f1_score(y_val, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_val, y_prob),
    }])

    output_dir = PROJECT_ROOT / config["tables_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "rf_classification_baseline.csv"
    results.to_csv(results_path, index=False)

    cm = confusion_matrix(y_val, y_pred, labels=[0, 1])
    pd.DataFrame(
        cm,
        index=["actual_not_canceled", "actual_canceled"],
        columns=["predicted_not_canceled", "predicted_canceled"],
    ).to_csv(
        output_dir / "rf_classification_confusion_matrix.csv",
        index_label="actual_class",
    )

    print(results.round(4).to_string(index=False))
    print("\nConfusion Matrix:")
    print("Rows = actual, columns = predicted; class order = [0, 1]")
    print(cm)
    print(f"\nSaved: {results_path}")

    return model, results


# ===== Tuning (shared protocol: src/evaluation/tuning.py) =====

PROTOCOL_ID = "dev_cv5"  # must match the rest of the team

RF_CLS_SEARCH_SPACE = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [None, 20, 30],
    "classifier__min_samples_split": [2, 5],
    "classifier__min_samples_leaf": [1, 2],
    "classifier__max_features": ["sqrt", 0.3, 0.5],
    "classifier__class_weight": [None, "balanced", "balanced_subsample"],
}


def tune_rf_classification(config, n_iter=40, n_jobs=12):
    """Baseline CV and tuned CV on the development set with the shared protocol."""
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    from src.evaluation.tuning import tune_model
    from src.inference.predict import save_model

    df = clean_data(load_raw_data(), task="classification")
    X = df[SET_A_FEATURES].copy()
    y = df["IsCanceled"].copy()

    # Stratified split; test set stays untouched
    X_dev, X_test, y_dev, y_test = split_data(X, y, stratify=True)

    def make_pipeline():
        return Pipeline([
            ("preprocessor", create_preprocessor(X_dev)),
            ("classifier", RandomForestClassifier(
                random_state=config["random_state"], n_jobs=n_jobs
            )),
        ])

    # Baseline with the same CV protocol as the tuning
    cv = StratifiedKFold(
        n_splits=config["cv_folds"],
        shuffle=True,
        random_state=config["random_state"],
    )
    print("Baseline Random Forest Classifier: 5-fold CV on the development set...")
    baseline_f1 = cross_val_score(
        make_pipeline(), X_dev, y_dev,
        cv=cv, scoring="f1", n_jobs=1,
    )
    print(f"Baseline CV F1: {baseline_f1.mean():.4f} ± {baseline_f1.std():.4f}")

    # Tuning
    model, summary = tune_model(
        pipeline=make_pipeline(),
        param_distributions=RF_CLS_SEARCH_SPACE,
        X_dev=X_dev,
        y_dev=y_dev,
        task="classification",
        model_name="rf",
        config=config,
        protocol_id=PROTOCOL_ID,
        n_iter=n_iter,
    )

    comparison = pd.DataFrame([
        {
            "model": "Random Forest Classifier",
            "configuration": "baseline",
            "protocol_id": PROTOCOL_ID,
            "cv_F1_mean": baseline_f1.mean(),
            "cv_F1_std": baseline_f1.std(),
        },
        {
            "model": "Random Forest Classifier",
            "configuration": "tuned",
            "protocol_id": PROTOCOL_ID,
            "cv_F1_mean": summary["cv_mean"].iloc[0],
            "cv_F1_std": summary["cv_std"].iloc[0],
        },
    ])

    output_path = PROJECT_ROOT / config["tables_dir"] / "rf_classification_baseline_vs_tuned.csv"
    comparison.to_csv(output_path, index=False)

    print("\n" + comparison.round(4).to_string(index=False))
    print(f"Saved: {output_path}")

    # Tuned pipeline (refit on the full development set) for final model selection
    save_model(model, "rf_classification_tuned", config)

    return model, comparison


if __name__ == "__main__":
    import sys

    if "--tune" in sys.argv:
        tune_rf_classification(load_config())
    else:
        train_rf_classification(load_config())