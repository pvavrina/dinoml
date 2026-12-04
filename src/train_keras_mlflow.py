import os

# Enforce CPU-only execution before importing TensorFlow
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import mlflow
import mlflow.keras
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


@dataclass(frozen=True)
class ExperimentConfig:
    run_name: str
    hidden_units: int
    dropout_rate: float
    learning_rate: float
    batch_size: int
    epochs: int
    seed: int = 42


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_data(test_size: float = 0.25, noise: float = 0.2, seed: int = 42):
    X, y = make_moons(n_samples=2000, noise=noise, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    return X_train_scaled, y_train, X_val_scaled, y_val


def build_model(input_dim: int, cfg: ExperimentConfig) -> keras.Model:
    inputs = keras.Input(shape=(input_dim,))
    x = layers.Dense(cfg.hidden_units, activation="relu")(inputs)
    if cfg.dropout_rate > 0.0:
        x = layers.Dropout(cfg.dropout_rate)(x)
    x = layers.Dense(cfg.hidden_units // 2, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="mlp_moons_classifier")
    optimizer = keras.optimizers.Adam(learning_rate=cfg.learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_single_experiment(
    cfg: ExperimentConfig,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Dict[str, float]:
    set_global_seed(cfg.seed)
    model = build_model(input_dim=X_train.shape[1], cfg=cfg)

    with mlflow.start_run(run_name=cfg.run_name):
        mlflow.set_tags(
            {
                "framework": "tensorflow-keras",
                "compute_target": "cpu",
                "dataset": "sklearn-make-moons",
                "project": "DinoML",
            }
        )
        mlflow.log_params(
            {
                "hidden_units": cfg.hidden_units,
                "dropout_rate": cfg.dropout_rate,
                "learning_rate": cfg.learning_rate,
                "batch_size": cfg.batch_size,
                "epochs": cfg.epochs,
                "seed": cfg.seed,
            }
        )

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            batch_size=cfg.batch_size,
            epochs=cfg.epochs,
            verbose=0,
        )

        # Log per-epoch metrics so learning curves are visible in MLflow UI
        for epoch_idx in range(cfg.epochs):
            step = epoch_idx + 1
            mlflow.log_metrics(
                {
                    "train_loss": float(history.history["loss"][epoch_idx]),
                    "train_acc": float(history.history["accuracy"][epoch_idx]),
                    "val_loss": float(history.history["val_loss"][epoch_idx]),
                    "val_acc": float(history.history["val_acc"][epoch_idx]),
                },
                step=step,
            )

        final_train_loss = float(history.history["loss"][-1])
        final_train_acc = float(history.history["accuracy"][-1])
        final_val_loss = float(history.history["val_loss"][-1])
        final_val_acc = float(history.history["val_acc"][-1])

        mlflow.log_metrics(
            {
                "final_train_loss": final_train_loss,
                "final_train_acc": final_train_acc,
                "final_val_loss": final_val_loss,
                "final_val_acc": final_val_acc,
            }
        )

        # Provide an input example so MLflow records a clear model signature
        input_example = X_train[:5]
        mlflow.keras.log_model(model, artifact_path="model", input_example=input_example)

        return {
            "run_name": cfg.run_name,
            "val_acc": final_val_acc,
            "val_loss": final_val_loss,
            "train_acc": final_train_acc,
            "train_loss": final_train_loss,
        }


def get_default_configs() -> List[ExperimentConfig]:
    return [
        ExperimentConfig(
            run_name="mlp-baseline-u32-lr1e2-bs32",
            hidden_units=32,
            dropout_rate=0.0,
            learning_rate=1e-2,
            batch_size=32,
            epochs=25,
        ),
        ExperimentConfig(
            run_name="mlp-tuned-u64-lr5e3-bs32",
            hidden_units=64,
            dropout_rate=0.1,
            learning_rate=5e-3,
            batch_size=32,
            epochs=25,
        ),
        ExperimentConfig(
            run_name="mlp-tuned-u64-lr1e3-bs16",
            hidden_units=64,
            dropout_rate=0.2,
            learning_rate=1e-3,
            batch_size=16,
            epochs=30,
        ),
    ]


def print_comparison_table(results: List[Dict[str, float]]) -> None:
    ranked = sorted(results, key=lambda item: (-item["val_acc"], item["val_loss"]))
    print("\n=== MLflow Run Comparison (ranked by val_acc desc, val_loss asc) ===")
    print(f"{'Run Name':<32} | {'val_acc':>8} | {'val_loss':>8} | {'train_acc':>9}")
    print("-" * 68)
    for row in ranked:
        print(
            f"{row['run_name']:<32} | {row['val_acc']:>8.4f} | {row['val_loss']:>8.4f} | {row['train_acc']:>9.4f}"
        )


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    db_path = repo_root / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path}"

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("dinoml-keras-cpu")

    X_train, y_train, X_val, y_val = load_data()
    configs = get_default_configs()

    results: List[Dict[str, float]] = []
    for cfg in configs:
        metrics_summary = run_single_experiment(cfg, X_train, y_train, X_val, y_val)
        results.append(metrics_summary)
        print(
            f"Finished {cfg.run_name}: val_acc={metrics_summary['val_acc']:.4f}, "
            f"val_loss={metrics_summary['val_loss']:.4f}"
        )

    print_comparison_table(results)


if __name__ == "__main__":
    main()
