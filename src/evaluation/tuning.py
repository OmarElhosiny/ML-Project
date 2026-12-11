import json
from time import perf_counter

import pandas as pd
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    RandomizedSearchCV,
)
from sklearn.pipeline import Pipeline

from src.utils.config import PROJECT_ROOT


def tune_model(
    pipeline,
    param_distributions,
    X_dev,
    y_dev,
    task,
    model_name,
    config,
    protocol_id,
    n_iter=20,
):
    if task not in ("regression", "classification"):
        raise ValueError("task must be regression or classification")

    if not isinstance(pipeline, Pipeline):
        raise ValueError("Pass the full preprocessing and model Pipeline")

    if not isinstance(protocol_id, str) or not protocol_id.strip():
        raise ValueError("Provide a non-empty protocol_id")

    random_state = config["random_state"]
    cv_folds = config["cv_folds"]

    if task == "classification":
        cv = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=random_state,
        )
        scoring = "f1"
        metric = "F1"
    else:
        cv = KFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=random_state,
        )
        scoring = "neg_root_mean_squared_error"
        metric = "RMSE"

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        random_state=random_state,
        n_jobs=1,
        refit=True,
        return_train_score=False,
        error_score="raise",
        verbose=1,
    )

    started = perf_counter()
    search.fit(X_dev, y_dev)
    elapsed = perf_counter() - started

    best_index = search.best_index_
    best_score = search.best_score_

    if task == "regression":
        best_score = -best_score

    summary = pd.DataFrame([{
        "model": model_name,
        "task": task,
        "configuration": "tuned",
        "evaluation_set": "cv",
        "protocol_id": protocol_id,
        "selection_metric": metric,
        "cv_mean": best_score,
        "cv_std": search.cv_results_["std_test_score"][best_index],
        "cv_folds": cv_folds,
        "random_state": random_state,
        "requested_iterations": n_iter,
        "evaluated_candidates": len(search.cv_results_["params"]),
        "search_seconds": elapsed,
        "best_refit_seconds": search.refit_time_,
        "best_params": json.dumps(
            search.best_params_,
            default=str,
            sort_keys=True,
        ),
        "search_space": json.dumps(
            param_distributions,
            default=str,
            sort_keys=True,
        ),
    }])

    output_dir = PROJECT_ROOT / config["tables_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{model_name}_{task}"

    summary.to_csv(
        output_dir / f"{prefix}_tuning.csv",
        index=False,
    )

    pd.DataFrame(search.cv_results_).to_csv(
        output_dir / f"{prefix}_cv_results.csv",
        index=False,
    )

    print("\nBest parameters:")
    print(search.best_params_)
    print(f"Best CV {metric}: {best_score:.4f}")
    print(f"Search time: {elapsed:.2f} seconds")

    return search.best_estimator_, summary