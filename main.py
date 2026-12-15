import argparse

from src.utils.config import PROJECT_ROOT, load_config


def check_data(config, args):
    """Check whether the configured raw dataset exists."""
    data_path = PROJECT_ROOT / config["raw_data_path"]
    if data_path.exists():
        print(f"Dataset found: {data_path}")
    else:
        print(f"Dataset not found: {data_path}")
        print("Place the dataset at the configured path.")


def run_analysis(config, args):
    """EDA: summary statistics and figures in outputs/figures/ (Reem)."""
    from src.data.eda import run_eda

    run_eda(config)


def run_preprocessing(config, args):
    """Clean the raw data for each task and save it to data/processed/ (Mark)."""
    from src.data.load import load_raw_data
    from src.preprocessing.pipeline import clean_data

    raw_df = load_raw_data(config)
    output_dir = PROJECT_ROOT / config["processed_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Raw rows: {len(raw_df)}")
    for task in ("regression", "classification", "clustering"):
        df = clean_data(raw_df, task=task)
        path = output_dir / f"cleaned_{task}.csv"
        df.to_csv(path, index=False)
        print(f"{task}: {len(df)} rows -> {path}")


def run_training(config, args):
    """Train the supervised models and save them to artifacts/."""
    from src.inference.predict import save_model

    if args.task in ("regression", "all"):
        from src.models.regression.linear_model import train_linear_regression
        from src.models.regression.random_forest_model import train_rf_regression
        from src.models.regression.xgb_model import train_xgb_regression

        linear_model, _ = train_linear_regression(config)
        rf_model, _ = train_rf_regression(config)
        xgb_model, _ = train_xgb_regression(config)

        save_model(linear_model, "linear_regressor", config)
        save_model(rf_model, "rf_regressor", config)
        save_model(xgb_model, "xgb_regressor", config)



    if args.task in ("classification", "all"):
        from src.models.classification.logistic_model import train_logistic_classification
        from src.models.classification.random_forest_model import train_rf_classification
        from src.models.classification.xgb_model import train_xgb_classification

        logistic_model, _ = train_logistic_classification(config)
        rf_model, _ = train_rf_classification(config)
        xgb_model, _ = train_xgb_classification(config)

        save_model(logistic_model, "logistic_classifier", config)
        save_model(rf_model, "rf_classifier", config)
        save_model(xgb_model, "xgb_classifier", config)



def run_clustering(config, args):
    """Run K-Means (Reem), Agglomerative (Omar) and GMM (Fatma)."""
    from src.models.clustering.agglomerative_model import main as run_agglomerative
    from src.models.clustering.gmm_model import main as run_gmm
    from src.models.clustering.kmeans_model import run_kmeans

    print("===== K-Means =====")
    run_kmeans()

    print("\n===== Agglomerative =====")
    run_agglomerative()

    print("\n===== GMM =====")
    run_gmm()


def run_evaluation(config, args):
    """Evaluate the final models on the untouched test set (run once, after finalize)."""
    if not args.confirm:
        print("This evaluates the final models on the TEST set and should be run only once,")
        print("after every model is tuned and `python main.py finalize` has been run.")
        print("Run again with:  python main.py evaluate --confirm")
        return

    from src.inference.test_evaluation import evaluate_on_test

    evaluate_on_test(config)


def run_prediction(config, args):
    """Predict for one booking from a JSON file using a saved model."""
    from src.inference.predict import (
        load_booking_json,
        predict_adr,
        predict_cancellation,
    )

    names = {
        "regression": {
            "final": "final_regressor",
            "rf": "rf_regressor",
            "xgb": "xgb_regressor",
            "linear": "linear_regressor",
        },
        "classification": {
            "final": "final_classifier",
            "rf": "rf_classifier",
            "xgb": "xgb_classifier",
            "linear": "logistic_classifier",
        },
    }
    model_name = names[args.task][args.model]
    booking = load_booking_json(args.input)

    if args.task == "regression":
        adr = predict_adr(booking, model_name=model_name)
        print(f"[{model_name}] Predicted ADR: {adr:.2f}")
    else:
        probability = predict_cancellation(booking, model_name=model_name)
        label = "Canceled" if probability >= 0.5 else "Not canceled"
        print(f"[{model_name}] Cancellation probability: {probability:.2%} ({label})")


def run_dimred(config, args):
    """Run PCA and LDA experiments (Omar)."""
    from src.dimred.lda import run_lda_experiments
    from src.dimred.pca import run_pca_experiments

    run_pca_experiments(config)
    run_lda_experiments(config)

def run_finalize(config, args):
    """Select the best tuned model per task by CV and save it as the final model."""
    from src.inference.finalize import select_final_models

    select_final_models(config)

def main():
    parser = argparse.ArgumentParser(description="City Hotel (H2) ML Project CLI")
    parser.add_argument("--config", default="config.yaml",
                        help="Path to the YAML configuration file")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check-data", help="Check whether the raw dataset exists")
    sub.add_parser("analyze", help="Run EDA and save figures")
    sub.add_parser("preprocess", help="Clean the data and save it to data/processed/")

    train = sub.add_parser("train", help="Train and save supervised models")
    train.add_argument("--task", choices=["regression", "classification", "all"],
                       default="all")

    sub.add_parser("cluster", help="Run K-Means and GMM clustering")
    evaluate = sub.add_parser("evaluate", help="Evaluate the final models on the test set (once)")
    evaluate.add_argument("--confirm", action="store_true",
                          help="Confirm the one-time test-set evaluation")
    sub.add_parser("dimred", help="Run PCA and LDA experiments")
    sub.add_parser("finalize", help="Select the best tuned models as final_regressor/final_classifier")

    predict = sub.add_parser("predict", help="Predict for one booking")
    predict.add_argument("--task", choices=["regression", "classification"],
                         required=True)
    predict.add_argument("--input", required=True,
                         help="Path to a JSON file with booking features")
    predict.add_argument("--model", choices=["final", "rf", "xgb", "linear"],
                         default="final",
                         help="Saved model to use (default: the selected final model)")

    args = parser.parse_args()
    config = load_config(args.config)

    commands = {
        "check-data": check_data,
        "analyze": run_analysis,
        "preprocess": run_preprocessing,
        "train": run_training,
        "cluster": run_clustering,
        "evaluate": run_evaluation,
        "predict": run_prediction,
        "dimred": run_dimred,
        "finalize": run_finalize,
    }
    commands[args.command](config, args)


if __name__ == "__main__":
    main()