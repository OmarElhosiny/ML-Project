import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data.load import load_raw_data
from src.features.feature_selection import SET_A_FEATURES
from src.preprocessing.pipeline import clean_data
from src.preprocessing.split import split_data
from src.preprocessing.transform import create_preprocessor
from src.utils.config import PROJECT_ROOT, load_config


def create_rf_regressor(config):
    return RandomForestRegressor(
        random_state=config["random_state"],
        n_jobs=-1,
    )


def train_rf_regression(config):
    """Train baseline Random Forest on ADR and evaluate on the validation split."""
    df = clean_data(load_raw_data(), task="regression")

    X = df[SET_A_FEATURES].copy()
    y = df["ADR"].copy()

    # Shared split: final test set stays untouched
    X_dev, X_test, y_dev, y_test = split_data(X, y)

    # Validation split from development data only
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=0.25,
        random_state=config["random_state"],
    )

    model = Pipeline([
        ("preprocessor", create_preprocessor(X_train)),
        ("regressor", create_rf_regressor(config)),
    ])

    print("Training Random Forest Regressor with Set A...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)

    results = pd.DataFrame([{
        "model": "Random Forest Regressor",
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

    output_path = PROJECT_ROOT / config["tables_dir"] / "rf_regression_baseline.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)

    print(results.round(4).to_string(index=False))
    print(f"Saved: {output_path}")

    return model, results


# ===== Tuning (shared protocol: src/evaluation/tuning.py) =====

PROTOCOL_ID = "dev_cv5"  # must match the rest of the team

RF_REG_SEARCH_SPACE = {
    "regressor__n_estimators": [100, 200],
    "regressor__max_depth": [None, 20, 30],
    "regressor__min_samples_split": [2, 5],
    "regressor__min_samples_leaf": [1, 2],
    "regressor__max_features": ["sqrt", 0.3, 0.5],
}


def tune_rf_regression(config, n_iter=40, n_jobs=12):
    """Baseline CV and tuned CV on the development set with the shared protocol."""
    from sklearn.model_selection import KFold, cross_val_score

    from src.evaluation.tuning import tune_model
    from src.inference.predict import save_model

    df = clean_data(load_raw_data(), task="regression")
    X = df[SET_A_FEATURES].copy()
    y = df["ADR"].copy()

    # Test set stays untouched
    X_dev, X_test, y_dev, y_test = split_data(X, y)

    def make_pipeline():
        return Pipeline([
            ("preprocessor", create_preprocessor(X_dev)),
            ("regressor", RandomForestRegressor(
                random_state=config["random_state"], n_jobs=n_jobs
            )),
        ])

    # Baseline with the same CV protocol as the tuning
    cv = KFold(
        n_splits=config["cv_folds"],
        shuffle=True,
        random_state=config["random_state"],
    )
    print("Baseline Random Forest Regressor: 5-fold CV on the development set...")
    baseline_rmse = -cross_val_score(
        make_pipeline(), X_dev, y_dev,
        cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1,
    )
    print(f"Baseline CV RMSE: {baseline_rmse.mean():.4f} ± {baseline_rmse.std():.4f}")

    # Tuning
    model, summary = tune_model(
        pipeline=make_pipeline(),
        param_distributions=RF_REG_SEARCH_SPACE,
        X_dev=X_dev,
        y_dev=y_dev,
        task="regression",
        model_name="rf",
        config=config,
        protocol_id=PROTOCOL_ID,
        n_iter=n_iter,
    )

    comparison = pd.DataFrame([
        {
            "model": "Random Forest Regressor",
            "configuration": "baseline",
            "protocol_id": PROTOCOL_ID,
            "cv_RMSE_mean": baseline_rmse.mean(),
            "cv_RMSE_std": baseline_rmse.std(),
        },
        {
            "model": "Random Forest Regressor",
            "configuration": "tuned",
            "protocol_id": PROTOCOL_ID,
            "cv_RMSE_mean": summary["cv_mean"].iloc[0],
            "cv_RMSE_std": summary["cv_std"].iloc[0],
        },
    ])

    output_path = PROJECT_ROOT / config["tables_dir"] / "rf_regression_baseline_vs_tuned.csv"
    comparison.to_csv(output_path, index=False)

    print("\n" + comparison.round(4).to_string(index=False))
    print(f"Saved: {output_path}")

    # Tuned pipeline (refit on the full development set) for final model selection
    save_model(model, "rf_regression_tuned", config)

    return model, comparison


if __name__ == "__main__":
    import sys

    if "--tune" in sys.argv:
        tune_rf_regression(load_config())
    else:
        train_rf_regression(load_config())