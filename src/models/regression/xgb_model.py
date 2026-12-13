import json
from time import perf_counter

import pandas as pd

from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    KFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.data.load import load_raw_data
from src.evaluation.tuning import tune_model
from src.features.feature_selection import SET_A_FEATURES
from src.inference.predict import save_model
from src.preprocessing.pipeline import clean_data
from src.preprocessing.split import split_data
from src.preprocessing.transform import create_preprocessor
from src.utils.config import PROJECT_ROOT, load_config


def create_xgb_regressor(config):
    return XGBRegressor(
        objective="reg:squarederror",
        random_state=config["random_state"],
        n_jobs=-1,
    )


def train_xgb_regression(config):
    df = clean_data(load_raw_data(), task="regression")

    X = df[SET_A_FEATURES].copy()
    y = df["ADR"].copy()

    X_dev, X_test, y_dev, y_test = split_data(X, y)

    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=0.25,
        random_state=config["random_state"],
    )

    model = Pipeline([
        ("preprocessor", create_preprocessor(X_train)),
        ("regressor", create_xgb_regressor(config)),
    ])

    print("Training XGBoost Regressor with Set A...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)

    results = pd.DataFrame([{
        "model": "XGBoost Regressor",
        "configuration": "untuned",
        "feature_set": "A",
        "features": X.shape[1],
        "evaluation_set": "validation",
        "random_state": config["random_state"],
        "training_rows": len(X_train),
        "validation_rows": len(X_val),
        "MAE": mean_absolute_error(y_val, y_pred),
        "RMSE": mean_squared_error(y_val, y_pred) ** 0.5,
        "R2": r2_score(y_val, y_pred),
    }])

    output_path = (
        PROJECT_ROOT
        / config["tables_dir"]
        / "xgb_regression_baseline.csv"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)

    print(results.round(4).to_string(index=False))
    print(f"Saved: {output_path}")

    return model, results


def tune_xgb_regression(config):
    df = clean_data(load_raw_data(), task="regression")

    X = df[SET_A_FEATURES].copy()
    y = df["ADR"].copy()

    X_dev, X_test, y_dev, y_test = split_data(X, y)

    pipeline = Pipeline([
        ("preprocessor", create_preprocessor(X_dev)),
        ("regressor", create_xgb_regressor(config)),
    ])

    cv = KFold(
        n_splits=config["cv_folds"],
        shuffle=True,
        random_state=config["random_state"],
    )

    scoring = {
        "RMSE": "neg_root_mean_squared_error",
        "MAE": "neg_mean_absolute_error",
        "R2": "r2",
    }

    print(
        f"Evaluating baseline with "
        f"{config['cv_folds']}-fold CV..."
    )

    started = perf_counter()

    baseline_cv = cross_validate(
        pipeline,
        X_dev,
        y_dev,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise",
    )

    baseline_seconds = perf_counter() - started

    search_space = {
        "regressor__n_estimators": [400, 600, 800],
        "regressor__max_depth": [5, 7, 9],
        "regressor__learning_rate": [0.05, 0.1, 0.2],
        "regressor__min_child_weight": [3, 5, 10],
        "regressor__subsample": [0.8, 1.0],
        "regressor__colsample_bytree": [0.8, 1.0],
        "regressor__reg_lambda": [1, 5, 10],
    }

    best_model, tuning_summary = tune_model(
        pipeline=pipeline,
        param_distributions=search_space,
        X_dev=X_dev,
        y_dev=y_dev,
        task="regression",
        model_name="xgb",
        config=config,
        protocol_id="dev_cv5",
        n_iter=40,
    )

    print("\nCalculating CV metrics for the selected configuration...")

    started = perf_counter()

    tuned_cv = cross_validate(
        clone(best_model),
        X_dev,
        y_dev,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise",
    )

    tuned_seconds = perf_counter() - started

    rows = []

    experiments = [
        ("baseline", baseline_cv, baseline_seconds),
        ("tuned", tuned_cv, tuned_seconds),
    ]

    for configuration, scores, cv_seconds in experiments:
        rows.append({
            "model": "XGBoost Regressor",
            "task": "regression",
            "configuration": configuration,
            "feature_set": "A",
            "features": X.shape[1],
            "evaluation_set": "cv",
            "protocol_id": "dev_cv5",
            "selection_metric": "RMSE",
            "cv_folds": config["cv_folds"],
            "random_state": config["random_state"],
            "development_rows": len(X_dev),
            "cv_mean": -scores["test_RMSE"].mean(),
            "cv_std": scores["test_RMSE"].std(),
            "MAE_cv_mean": -scores["test_MAE"].mean(),
            "R2_cv_mean": scores["test_R2"].mean(),
            "cv_evaluation_seconds": cv_seconds,
            "mean_fold_fit_seconds": scores["fit_time"].mean(),
        })

    comparison = pd.DataFrame(rows)

    comparison["search_seconds"] = [
        0.0,
        tuning_summary.iloc[0]["search_seconds"],
    ]

    comparison["parameters"] = [
        json.dumps(
            pipeline.named_steps["regressor"].get_params(),
            default=str,
            sort_keys=True,
        ),
        json.dumps(
            best_model.named_steps["regressor"].get_params(),
            default=str,
            sort_keys=True,
        ),
    ]

    output_dir = PROJECT_ROOT / config["tables_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison_path = (
        output_dir / "xgb_regression_baseline_vs_tuned.csv"
    )

    comparison.to_csv(comparison_path, index=False)

    columns = [
        "configuration",
        "cv_mean",
        "cv_std",
        "MAE_cv_mean",
        "R2_cv_mean",
    ]

    print("\nBaseline vs Tuned:")
    print("cv_mean and cv_std refer to RMSE.")
    print(comparison[columns].round(4).to_string(index=False))
    print(f"\nSaved: {comparison_path}")

    save_model(best_model, "xgb_regression_tuned", config)

    return best_model, comparison


if __name__ == "__main__":
    train_xgb_regression(load_config())