"""Small MLflow wrapper: one local SQLite file, no server. Look at it with
`uvx mlflow ui --backend-store-uri sqlite:///mlflow.db`."""
from __future__ import annotations

import mlflow


def track(experiment: str, name: str, params: dict, training: dict, scores: dict[str, float]) -> None:
    """One MLflow run: settings, the training curve and the scores."""
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        for key in ("loss", "mean_reward"):
            for step, value in enumerate(training.get(key, [])):
                mlflow.log_metric(key, value, step=step)
        mlflow.log_metrics({k: training[k] for k in ("seconds", "steps", "pairs") if k in training} | scores)


def ranking(experiment: str, metric: str) -> list[tuple[str, float]]:
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    runs = mlflow.search_runs(experiment_names=[experiment], order_by=[f"metrics.{metric} DESC"], output_format="list")
    return [(r.info.run_name, r.data.metrics[metric]) for r in runs]
