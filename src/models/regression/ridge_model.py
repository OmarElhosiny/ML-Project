from time import perf_counter
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from src.data.load import load_raw_data
from src.evaluation.metrics import calculate_metrics
from src.evaluation.tuning import tune_model
from src.features.feature_selection import SET_A_FEATURES
from src.inference.predict import save_model
from src.preprocessing.pipeline import clean_data
from src.preprocessing.split import split_data
from src.preprocessing.transform import create_preprocessor
from src.utils.config import PROJECT_ROOT, load_config


def load_development_data():
    df = clean_data(load_raw_data(), task="regression")
    X_dev, _, y_dev, _ = split_data(df[SET_A_FEATURES], df["ADR"])
    return X_dev, y_dev


def train_ridge_regression(config):
    X_dev, y_dev = load_development_data()

    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev,
        test_size=0.25,
        random_state=config["random_state"]
    )

    model = Pipeline([
        ("preprocessor", create_preprocessor(X_train)),
        ("regressor", Ridge()),
    ])

    model.fit(X_train, y_train)

    results = pd.DataFrame([{
        "model": "Ridge Regression",
        "configuration": "untuned",
        "alpha": 1.0,
        "feature_set": "A",
        "features": X_train.shape[1],
        "evaluation_set": "validation",
        "random_state": config["random_state"],
        "training_rows": len(X_train),
        "validation_rows": len(X_val),
        **calculate_metrics(model, X_val, y_val, "regression"),
    }])

    output_dir = PROJECT_ROOT / config["tables_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output_dir / "ridge_regression_baseline.csv",
        index=False
    )

    save_model(model, "ridge_regressor", config)

    print(results.round(4).to_string(index=False))

    return model, results


def tune_ridge_regression(config):
    X_dev, y_dev = load_development_data()

    pipeline = Pipeline([
        ("preprocessor", create_preprocessor(X_dev)),
        ("regressor", Ridge()),
    ])

    folds = KFold(
        n_splits=config["cv_folds"],
        shuffle=True,
        random_state=config["random_state"]
    )

    start = perf_counter()

    baseline_scores = cross_val_score(
        pipeline, X_dev, y_dev,
        cv=folds,
        scoring="neg_root_mean_squared_error",
        error_score="raise"
    )

    baseline_time = perf_counter() - start
    
    baseline_mean = -baseline_scores.mean()
    baseline_std = baseline_scores.std()

    alphas = [0.01, 0.1, 1, 10, 100]

    best_model, summary = tune_model(
        pipeline=pipeline,
        param_distributions={"regressor__alpha": alphas},
        X_dev=X_dev,
        y_dev=y_dev,
        task="regression",
        model_name="ridge",
        config=config,
        protocol_id="dev_cv5",
        n_iter=5,
    )

    tuned_mean = summary.iloc[0]["cv_mean"]
    tuned_std = summary.iloc[0]["cv_std"]

    comparison = pd.DataFrame([
        {
            "model": "Ridge Regression",
            "configuration": "baseline",
            "alpha": 1.0,
            "cv_mean": baseline_mean,
            "cv_std": baseline_std,
            "cv_evaluation_seconds": baseline_time
        },
        {
            "model": "Ridge Regression",
            "configuration": "tuned",
            "alpha": best_model.named_steps["regressor"].alpha,
            "cv_mean": tuned_mean,
            "cv_std": tuned_std
        }
    ])

    comparison["task"] = "regression"
    comparison["protocol_id"] = "dev_cv5"
    comparison["evaluation_set"] = "cv"
    comparison["selection_metric"] = "RMSE"
    comparison["cv_folds"] = config["cv_folds"]
    comparison["random_state"] = config["random_state"]

    output_dir = PROJECT_ROOT / config["tables_dir"]

    comparison.to_csv(
        output_dir / "ridge_regression_baseline_vs_tuned.csv",
        index=False
    )

    save_model(best_model, "ridge_regression_tuned", config)

    print(comparison.round(4).to_string(index=False))

    return best_model, comparison


if __name__ == "__main__":
    config = load_config()
    train_ridge_regression(config)
    tune_ridge_regression(config)