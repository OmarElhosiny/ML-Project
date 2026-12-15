"""Select the final model per task from the shared tuning tables (protocol dev_cv5)."""
import pandas as pd

from src.inference.predict import _artifacts_dir, load_model, save_model
from src.utils.config import PROJECT_ROOT, load_config

PROTOCOL_ID = "dev_cv5"

TASKS = {
    # task: (final artifact name, metric, lower is better?)
    "regression": ("final_regressor", "RMSE", True),
    "classification": ("final_classifier", "F1", False),
}


def collect_candidates(task, config):
    """Read every <model>_<task>_tuning.csv written by src/evaluation/tuning.py."""
    tables_dir = PROJECT_ROOT / config["tables_dir"]
    frames = [pd.read_csv(path) for path in sorted(tables_dir.glob(f"*_{task}_tuning.csv"))]
    if not frames:
        raise FileNotFoundError(f"No tuning tables found for {task} in {tables_dir}")

    candidates = pd.concat(frames, ignore_index=True)
    candidates = candidates[candidates["protocol_id"] == PROTOCOL_ID].copy()
    candidates["artifact"] = candidates["model"] + f"_{task}_tuned"
    return candidates


def select_final_models(config=None):
    config = config or load_config()
    artifacts_dir = _artifacts_dir(config)
    rows = []

    for task, (final_name, metric, lower_is_better) in TASKS.items():
        candidates = collect_candidates(task, config).sort_values(
            "cv_mean", ascending=lower_is_better
        )
        print(f"\n===== {task}: candidates (CV {metric}, protocol {PROTOCOL_ID}) =====")
        print(candidates[["model", "cv_mean", "cv_std"]].round(4).to_string(index=False))

        best = candidates.iloc[0]
        artifact_path = artifacts_dir / f"{best['artifact']}.joblib"
        if not artifact_path.exists():
            raise FileNotFoundError(
                f"Best {task} model is '{best['model']}' but {artifact_path} is missing.\n"
                f"Run that model's tuning on this machine first."
            )

        save_model(load_model(best["artifact"], config), final_name, config)
        print(f"Selected for {task}: {best['model']} "
              f"(CV {metric} = {best['cv_mean']:.4f} ± {best['cv_std']:.4f})")

        for rank, (_, row) in enumerate(candidates.iterrows(), start=1):
            rows.append({
                "task": task,
                "rank": rank,
                "model": row["model"],
                "protocol_id": PROTOCOL_ID,
                "selection_metric": metric,
                "cv_mean": row["cv_mean"],
                "cv_std": row["cv_std"],
                "selected": rank == 1,
                "saved_as": final_name if rank == 1 else "",
            })

    selection = pd.DataFrame(rows)
    output_path = PROJECT_ROOT / config["tables_dir"] / "final_model_selection.csv"
    selection.to_csv(output_path, index=False)
    print(f"\nSaved: {output_path}")
    return selection


if __name__ == "__main__":
    select_final_models()