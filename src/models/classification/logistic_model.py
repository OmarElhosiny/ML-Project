import pandas as pd
from time import perf_counter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from src.data.load import load_raw_data
from src.evaluation.metrics import calculate_metrics
from src.evaluation.tuning import tune_model
from src.features.feature_selection import SET_A_FEATURES
from src.preprocessing.pipeline import clean_data
from src.preprocessing.split import split_data
from src.preprocessing.transform import create_preprocessor
from src.utils.config import PROJECT_ROOT, load_config
from src.inference.predict import save_model


def train_logistic_classification(config):
    df = clean_data(load_raw_data(), task="classification")
    X = df[SET_A_FEATURES].copy()
    y = df["IsCanceled"].copy()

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
        [[metrics["TN"], metrics["FP"]],
         [metrics["FN"], metrics["TP"]]],
        index=["actual_not_canceled", "actual_canceled"],
        columns=["predicted_not_canceled", "predicted_canceled"],
    ).to_csv(
        output_dir / "logistic_classification_confusion_matrix.csv",
        index_label="actual_class",
    )

    print(results.round(4).to_string(index=False))
    print(f"Saved: {results_path}")

    return model, results


def tune_logistic_classification(config):
    df = clean_data(load_raw_data(), task="classification")
    X = df[SET_A_FEATURES].copy()
    y = df["IsCanceled"].copy()

    X_dev, _, y_dev, _ = split_data(X, y, stratify=True)

    pipeline = Pipeline([
        ("preprocessor", create_preprocessor(X_dev)),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])

    my_folds = StratifiedKFold(
        n_splits=config["cv_folds"],
        shuffle=True,
        random_state=config["random_state"]
    )

    
    start = perf_counter()

    baseline_scores = cross_val_score(
        pipeline,
        X_dev,
        y_dev,
        cv=my_folds,
        scoring="f1"
    )

    baseline_time = perf_counter() - start

    search_space = {
        "classifier__C": [0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 1, 10, 100],
        "classifier__class_weight": [None, "balanced"]
        }

    best_model, summary = tune_model(
        pipeline=pipeline,
        param_distributions=search_space,
        X_dev=X_dev,
        y_dev=y_dev,
        task="classification",
        model_name="logistic",
        config=config,
        protocol_id="dev_cv5",
        n_iter=18   
    )


    save_model(best_model, "logistic_classification_tuned", config)

    baseline_mean = baseline_scores.mean()
    baseline_std = baseline_scores.std()

    tuned_mean = summary.iloc[0]["cv_mean"]
    tuned_std = summary.iloc[0]["cv_std"]

    comparison = pd.DataFrame([
        {
            "model": "Logistic Regression",
            "configuration": "baseline",
            "cv_mean": baseline_mean,
            "cv_std": baseline_std,
            "cv_evaluation_seconds": baseline_time
        },
        {
            "model": "Logistic Regression",
            "configuration": "tuned",
            "cv_mean": tuned_mean,
            "cv_std": tuned_std
        }
    ])

    comparison["task"] = "classification"
    comparison["protocol_id"] = "dev_cv5"
    comparison["evaluation_set"] = "cv"
    comparison["selection_metric"] = "F1"
    comparison["cv_folds"] = config["cv_folds"]
    comparison["random_state"] = config["random_state"]

    output_path = PROJECT_ROOT / config["tables_dir"] / "logistic_classification_baseline_vs_tuned.csv"

    comparison.to_csv(output_path, index=False)
    print(comparison.round(4).to_string(index=False))

    return best_model, comparison


if __name__ == "__main__":
    train_logistic_classification(load_config())