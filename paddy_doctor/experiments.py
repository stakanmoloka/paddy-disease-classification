"""Train and compare classifiers with Hydra and MLflow."""

import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path

import hydra
import lightning as L
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from hydra.utils import to_absolute_path
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from mlflow import MlflowClient
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from paddy_doctor.data import PROJECT_ROOT
from paddy_doctor.models import PaddyClassifier
from paddy_doctor.training_data import IMAGE_SIZE, PaddyDataModule


def _git_metadata(root: Path) -> tuple[str, bool]:
    try:
        commit_id = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return commit_id, not status
    except (OSError, subprocess.CalledProcessError):
        return "unknown", False


def _make_plots(
    classes,
    y_true,
    y_pred,
    output: Path,
    experiment_id: str,
    split_id: str,
    split_hash: str,
    current_model: str,
):
    output.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(
        y_true, y_pred, labels=range(len(classes)), normalize="true"
    )
    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set(
        xticks=range(len(classes)),
        yticks=range(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Предсказанный класс",
        ylabel="Истинный класс",
        title="Нормированная матрица ошибок",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    confusion_path = output / "confusion_matrix.png"
    fig.savefig(confusion_path, dpi=160)
    plt.close(fig)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(classes)), zero_division=0
    )
    x = np.arange(len(classes))
    width = 0.26
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - width, precision, width, label="Precision")
    ax.bar(x, recall, width, label="Recall")
    ax.bar(x + width, f1, width, label="F1")
    ax.set(
        xticks=x,
        xticklabels=classes,
        ylim=(0, 1),
        ylabel="Score",
        title="Метрики по классам",
    )
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    ax.legend()
    fig.tight_layout()
    class_path = output / "class_metrics.png"
    fig.savefig(class_path, dpi=160)
    plt.close(fig)

    client = MlflowClient()
    runs = client.search_runs(
        [experiment_id], max_results=500, order_by=["attributes.start_time ASC"]
    )
    points = {}
    for run in runs:
        if (
            run.data.params.get("split_id") != split_id
            or run.data.params.get("split_sha256") != split_hash
        ):
            continue
        model_name = run.data.params.get(
            "model.name", run.data.params.get("model", "model")
        )
        acc = run.data.metrics.get("accuracy")
        macro = run.data.metrics.get("macro_f1")
        if acc is not None and macro is not None:
            points[model_name] = (acc, macro)
    points[current_model] = (
        accuracy_score(y_true, y_pred),
        f1_score(
            y_true, y_pred, labels=range(len(classes)), average="macro", zero_division=0
        ),
    )
    names = list(points)
    x = np.arange(len(names))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.4), 5))
    ax.bar(x - width / 2, [points[n][0] for n in names], width, label="Accuracy")
    ax.bar(x + width / 2, [points[n][1] for n in names], width, label="Macro F1")
    ax.set(
        xticks=x,
        xticklabels=names,
        ylim=(0, 1),
        ylabel="Score",
        title="Сравнение запусков на общем validation split",
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    ax.legend()
    fig.tight_layout()
    comparison_path = output / "model_comparison.png"
    fig.savefig(comparison_path, dpi=160)
    plt.close(fig)
    return [confusion_path, class_path, comparison_path], precision, recall, f1


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    plt.switch_backend("Agg")
    root = Path(to_absolute_path(cfg.data.root)).resolve()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    L.seed_everything(cfg.seed, workers=True)
    data = PaddyDataModule(
        root=root,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        val_fraction=cfg.data.val_fraction,
        seed=cfg.seed,
        split_file=cfg.split_file,
    )
    data.prepare_data()
    data.setup("fit")
    model = PaddyClassifier(
        cfg.model.name,
        data.classes,
        cfg.model.learning_rate,
        cfg.model.weight_decay,
        cfg.model.pretrained,
        initialize_from_weights=cfg.model.pretrained,
    )

    artifact_dir = root / cfg.output_dir / cfg.split_id / cfg.model.name
    checkpoint = ModelCheckpoint(
        dirpath=artifact_dir / "checkpoints",
        filename="epoch{epoch:02d}-f1{val_macro_f1:.4f}",
        monitor="val_macro_f1",
        mode="max",
        save_top_k=1,
        save_last=True,
        auto_insert_metric_name=False,
    )
    callbacks = [
        checkpoint,
        EarlyStopping(monitor="val_macro_f1", mode="max", patience=cfg.patience),
    ]
    accelerator = cfg.trainer.accelerator
    if accelerator == "auto":
        accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    precision = cfg.trainer.precision if accelerator == "gpu" else "32-true"
    trainer = L.Trainer(
        max_epochs=cfg.trainer.max_epochs,
        accelerator=accelerator,
        devices=cfg.trainer.devices,
        precision=precision,
        deterministic=cfg.trainer.deterministic,
        callbacks=callbacks,
        default_root_dir=artifact_dir,
        logger=False,
        enable_progress_bar=True,
    )

    mlflow.set_tracking_uri(cfg.tracking_uri)
    mlflow.set_experiment(cfg.experiment_name)
    with mlflow.start_run(run_name=cfg.run_name) as active_run:
        commit_id, git_worktree_clean = _git_metadata(PROJECT_ROOT)
        params = OmegaConf.to_container(cfg, resolve=True)

        def flatten(values, prefix=""):
            flattened = {}
            for key, value in values.items():
                name = f"{prefix}.{key}" if prefix else key
                if isinstance(value, dict):
                    flattened.update(flatten(value, name))
                else:
                    flattened[name] = (
                        json.dumps(value, ensure_ascii=False)
                        if isinstance(value, (list, dict))
                        else str(value)
                    )
            return flattened

        split_path = root / cfg.split_file
        split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
        mlflow.log_params(
            {
                **flatten(params),
                "git_commit_id": commit_id,
                "git_worktree_clean": git_worktree_clean,
                "split_sha256": split_hash,
                "image_size": IMAGE_SIZE,
            }
        )
        mlflow.log_dict(params, "config.yaml")
        mlflow.log_artifact(str(split_path), artifact_path="data")
        trainer.fit(model, datamodule=data)
        best_path = checkpoint.best_model_path or None
        best_model = (
            PaddyClassifier.load_from_checkpoint(best_path) if best_path else model
        )
        best_model.eval()
        device = torch.device("cuda" if accelerator == "gpu" else "cpu")
        best_model.to(device)
        y_true, y_pred = [], []
        with torch.inference_mode():
            for images, labels in data.val_dataloader():
                predictions = best_model(images.to(device)).argmax(dim=1).cpu().numpy()
                y_pred.extend(predictions.tolist())
                y_true.extend(labels.numpy().tolist())
        accuracy = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(
            y_true,
            y_pred,
            labels=range(len(data.classes)),
            average="macro",
            zero_division=0,
        )
        balanced = balanced_accuracy_score(y_true, y_pred)
        mlflow.log_metrics(
            {
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "balanced_accuracy": balanced,
                "best_val_macro_f1": (
                    float(checkpoint.best_model_score.cpu())
                    if checkpoint.best_model_score is not None
                    else macro_f1
                ),
            }
        )
        report = classification_report(
            y_true,
            y_pred,
            labels=range(len(data.classes)),
            target_names=data.classes,
            output_dict=True,
            zero_division=0,
        )
        metrics_dir = artifact_dir / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        report_path = metrics_dir / "classification_report.csv"
        with report_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["class", "precision", "recall", "f1-score", "support"])
            for label, scores in report.items():
                if isinstance(scores, dict):
                    writer.writerow(
                        [
                            label,
                            scores.get("precision", ""),
                            scores.get("recall", ""),
                            scores.get("f1-score", ""),
                            scores.get("support", ""),
                        ]
                    )
        mlflow.log_artifact(str(report_path), "metrics")
        plot_dir = root / cfg.plots_dir
        paths, precision_scores, recall_scores, f1_scores = _make_plots(
            data.classes,
            y_true,
            y_pred,
            plot_dir,
            active_run.info.experiment_id,
            cfg.split_id,
            split_hash,
            cfg.model.name,
        )
        for index, label in enumerate(data.classes):
            mlflow.log_metric(f"precision_{label}", float(precision_scores[index]))
            mlflow.log_metric(f"recall_{label}", float(recall_scores[index]))
            mlflow.log_metric(f"f1_{label}", float(f1_scores[index]))
        for path in paths:
            mlflow.log_artifact(str(path), "plots")
        if best_path:
            mlflow.log_artifact(best_path, "model")
        summary = {
            "model": cfg.model.name,
            "git_commit_id": commit_id,
            "split_id": cfg.split_id,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "balanced_accuracy": balanced,
            "best_checkpoint": best_path,
            "mlflow_run_id": active_run.info.run_id,
        }
        summary_path = artifact_dir / "summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(summary_path), "metrics")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
