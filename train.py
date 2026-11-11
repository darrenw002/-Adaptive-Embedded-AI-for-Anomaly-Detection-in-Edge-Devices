
import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# Configuration
# ============================================================

DATA_DIR = Path("./data/processed")
OUTPUT_DIR = Path("./model_output")

NORMAL_FILE = DATA_DIR / "normal_features.csv"
ANOMALOUS_FILE = DATA_DIR / "anomalous_features.csv"

RANDOM_SEED = 42

# Model architecture
INPUT_SIZE = 112
HIDDEN_SIZE = 32
LATENT_SIZE = 8

# Training
EPOCHS = 200
BATCH_SIZE = 256
LEARNING_RATE = 0.001
PATIENCE = 20

# Recording-level dataset split
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

# Threshold selection
THRESHOLD_PERCENTILE = 99

# Reproducibility
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ============================================================
# Device
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {DEVICE}")

if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# ============================================================
# Autoencoder
# ============================================================

class Autoencoder(nn.Module):

    def __init__(
        self,
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        latent_size=LATENT_SIZE
    ):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, latent_size),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, input_size)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


# ============================================================
# Load dataset
# ============================================================

def load_dataset():

    if not NORMAL_FILE.exists():
        raise FileNotFoundError(NORMAL_FILE)

    if not ANOMALOUS_FILE.exists():
        raise FileNotFoundError(ANOMALOUS_FILE)

    normal_df = pd.read_csv(NORMAL_FILE)
    anomalous_df = pd.read_csv(ANOMALOUS_FILE)

    feature_columns = [
        col for col in normal_df.columns
        if col.startswith("seg")
    ]

    if len(feature_columns) != INPUT_SIZE:
        raise ValueError(
            f"Expected {INPUT_SIZE} features, "
            f"found {len(feature_columns)}"
        )

    missing = [
        col for col in feature_columns
        if col not in anomalous_df.columns
    ]

    if missing:
        raise ValueError(
            f"Anomalous dataset is missing features: {missing}"
        )

    required_metadata = ["run_id", "window_id"]

    for col in required_metadata:
        if col not in normal_df.columns:
            raise ValueError(f"Missing column: {col}")

        if col not in anomalous_df.columns:
            raise ValueError(f"Missing column: {col}")

    normal_df = normal_df.dropna(
        subset=feature_columns
    ).copy()

    anomalous_df = anomalous_df.dropna(
        subset=feature_columns
    ).copy()

    normal_df = normal_df[
        np.isfinite(
            normal_df[feature_columns].to_numpy()
        ).all(axis=1)
    ].copy()

    anomalous_df = anomalous_df[
        np.isfinite(
            anomalous_df[feature_columns].to_numpy()
        ).all(axis=1)
    ].copy()

    print("\nDATASET")
    print("=" * 60)
    print(f"Normal windows: {len(normal_df)}")
    print(f"Anomalous windows: {len(anomalous_df)}")
    print(f"Normal recordings: {normal_df['run_id'].nunique()}")
    print(
        f"Anomalous recordings: "
        f"{anomalous_df['run_id'].nunique()}"
    )
    print(f"Features per window: {len(feature_columns)}")

    return normal_df, anomalous_df, feature_columns


# ============================================================
# Split normal recordings
# ============================================================

def split_normal_recordings(normal_df):

    run_ids = normal_df["run_id"].unique().tolist()

    if len(run_ids) < 3:
        raise ValueError(
            "At least 3 normal recordings are required "
            "for training, validation, and test splits."
        )

    rng = np.random.default_rng(RANDOM_SEED)
    rng.shuffle(run_ids)

    num_runs = len(run_ids)

    train_count = max(
        1, int(num_runs * TRAIN_RATIO)
    )

    validation_count = max(
        1, int(num_runs * VALIDATION_RATIO)
    )

    if train_count + validation_count >= num_runs:
        train_count = num_runs - 2
        validation_count = 1

    train_ids = run_ids[:train_count]

    validation_ids = run_ids[
        train_count:train_count + validation_count
    ]

    test_ids = run_ids[
        train_count + validation_count:
    ]

    train_df = normal_df[
        normal_df["run_id"].isin(train_ids)
    ].copy()

    validation_df = normal_df[
        normal_df["run_id"].isin(validation_ids)
    ].copy()

    test_df = normal_df[
        normal_df["run_id"].isin(test_ids)
    ].copy()

    print("\nRECORDING SPLIT")
    print("=" * 60)

    print(f"Training recordings: {len(train_ids)}")
    print(f"Validation recordings: {len(validation_ids)}")
    print(f"Test recordings: {len(test_ids)}")

    print(f"Training windows: {len(train_df)}")
    print(f"Validation windows: {len(validation_df)}")
    print(f"Test windows: {len(test_df)}")

    return train_df, validation_df, test_df


# ============================================================
# Normalize features
# ============================================================

def normalize_features(
    train_df,
    validation_df,
    test_df,
    anomalous_df,
    feature_columns
):

    # Fit only on normal training data.
    mean = train_df[feature_columns].mean().to_numpy(
        dtype=np.float32
    )

    std = train_df[feature_columns].std(
        ddof=0
    ).to_numpy(dtype=np.float32)

    std[std < 1e-8] = 1.0

    def transform(df):

        values = df[feature_columns].to_numpy(
            dtype=np.float32
        )

        return (values - mean) / std

    return (
        transform(train_df),
        transform(validation_df),
        transform(test_df),
        transform(anomalous_df),
        mean,
        std
    )


# ============================================================
# Data loaders
# ============================================================

def create_loader(data, shuffle=False):

    tensor = torch.tensor(
        data,
        dtype=torch.float32
    )

    return DataLoader(
        TensorDataset(tensor),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        pin_memory=(DEVICE.type == "cuda")
    )


# ============================================================
# Reconstruction error calculation
# ============================================================

def reconstruction_errors(model, data):

    model.eval()

    loader = create_loader(data)

    errors = []

    with torch.no_grad():

        for (batch,) in loader:

            batch = batch.to(DEVICE)

            reconstructed = model(batch)

            batch_errors = torch.mean(
                (reconstructed - batch) ** 2,
                dim=1
            )

            errors.extend(
                batch_errors.cpu().numpy()
            )

    return np.asarray(errors)


# ============================================================
# Error statistics
# ============================================================

def print_error_statistics(name, errors):

    print(f"\n{name}")
    print("-" * 60)

    for percentile in [50, 90, 95, 99]:

        value = np.percentile(
            errors,
            percentile
        )

        print(
            f"{percentile}th percentile: {value:.6f}"
        )

    print(f"Mean: {np.mean(errors):.6f}")
    print(f"Std:  {np.std(errors):.6f}")


# ============================================================
# Per-recording error analysis
# ============================================================

def analyze_recordings(df, errors, name):

    results = pd.DataFrame({
        "run_id": df["run_id"].to_numpy(),
        "reconstruction_error": errors
    })

    grouped = results.groupby("run_id")[
        "reconstruction_error"
    ]

    recording_stats = grouped.agg(
        windows="count",
        mean="mean",
        median="median",
        std="std"
    )

    p95 = grouped.quantile(0.95).rename("p95")
    p99 = grouped.quantile(0.99).rename("p99")

    recording_stats = recording_stats.join(
        p95
    ).join(p99)

    recording_stats = recording_stats.reset_index()

    print(f"\n{name} ERRORS BY RECORDING")
    print("=" * 85)

    print(
        recording_stats.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    return recording_stats


# ============================================================
# Training
# ============================================================

def calculate_loss(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for (batch,) in loader:

            batch = batch.to(DEVICE)

            reconstructed = model(batch)

            loss = criterion(
                reconstructed,
                batch
            )

            total_loss += loss.item() * len(batch)
            total_samples += len(batch)

    return total_loss / total_samples


def train_model(
    model,
    train_loader,
    validation_loader
):

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_loss = float("inf")
    best_weights = None
    epochs_without_improvement = 0

    print("\nTRAINING")
    print("=" * 60)

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0
        total_samples = 0

        for (batch,) in train_loader:

            batch = batch.to(DEVICE)

            optimizer.zero_grad()

            reconstructed = model(batch)

            loss = criterion(
                reconstructed,
                batch
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * len(batch)
            total_samples += len(batch)

        train_loss = total_loss / total_samples

        validation_loss = calculate_loss(
            model,
            validation_loader,
            criterion
        )

        print(
            f"Epoch {epoch + 1:03d}/{EPOCHS} | "
            f"Train: {train_loss:.6f} | "
            f"Validation: {validation_loss:.6f}"
        )

        if validation_loss < best_loss:

            best_loss = validation_loss

            best_weights = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping.")
            break

    if best_weights is None:
        raise RuntimeError("No valid model weights were saved.")

    model.load_state_dict(best_weights)

    print(f"\nBest validation loss: {best_loss:.6f}")

    return model


# ============================================================
# ROC AUC
# ============================================================

def calculate_auc(normal_errors, anomalous_errors):

    scores = np.concatenate([
        normal_errors,
        anomalous_errors
    ])

    labels = np.concatenate([
        np.zeros(len(normal_errors)),
        np.ones(len(anomalous_errors))
    ])

    ranks = pd.Series(scores).rank().to_numpy()

    n_normal = len(normal_errors)
    n_anomalous = len(anomalous_errors)

    auc = (
        ranks[labels == 1].sum()
        - n_anomalous * (n_anomalous + 1) / 2
    ) / (n_normal * n_anomalous)

    return auc


# ============================================================
# Evaluation
# ============================================================

def evaluate_model(
    model,
    X_train,
    X_validation,
    X_test_normal,
    X_anomalous,
    train_df,
    validation_df,
    test_normal_df,
    anomalous_df
):

    print("\nCALCULATING RECONSTRUCTION ERRORS")

    train_errors = reconstruction_errors(
        model,
        X_train
    )

    validation_errors = reconstruction_errors(
        model,
        X_validation
    )

    normal_errors = reconstruction_errors(
        model,
        X_test_normal
    )

    anomalous_errors = reconstruction_errors(
        model,
        X_anomalous
    )

    # --------------------------------------------------------
    # Overall distributions
    # --------------------------------------------------------

    print("\nRECONSTRUCTION ERROR DISTRIBUTIONS")
    print("=" * 60)

    print_error_statistics(
        "Training Normal",
        train_errors
    )

    print_error_statistics(
        "Validation Normal",
        validation_errors
    )

    print_error_statistics(
        "Test Normal",
        normal_errors
    )

    print_error_statistics(
        "Test Anomalous",
        anomalous_errors
    )

    # --------------------------------------------------------
    # Validation vs test normal comparison
    # --------------------------------------------------------

    print("\nNORMAL VALIDATION VS TEST")
    print("=" * 65)

    print(
        f"{'Percentile':<15}"
        f"{'Validation':<20}"
        f"{'Test':<20}"
    )

    for percentile in [90, 95, 97, 98, 99, 99.5, 99.9]:

        validation_value = np.percentile(
            validation_errors,
            percentile
        )

        test_value = np.percentile(
            normal_errors,
            percentile
        )

        print(
            f"{percentile:<15}"
            f"{validation_value:<20.6f}"
            f"{test_value:<20.6f}"
        )

    # --------------------------------------------------------
    # Per-recording analysis
    # --------------------------------------------------------

    train_recording_stats = analyze_recordings(
        train_df,
        train_errors,
        "TRAINING NORMAL"
    )

    validation_recording_stats = analyze_recordings(
        validation_df,
        validation_errors,
        "VALIDATION NORMAL"
    )

    test_recording_stats = analyze_recordings(
        test_normal_df,
        normal_errors,
        "TEST NORMAL"
    )

    anomalous_recording_stats = analyze_recordings(
        anomalous_df,
        anomalous_errors,
        "TEST ANOMALOUS"
    )

    # --------------------------------------------------------
    # Threshold
    # --------------------------------------------------------

    threshold = np.percentile(
        validation_errors,
        THRESHOLD_PERCENTILE
    )

    normal_predictions = (
        normal_errors > threshold
    )

    anomalous_predictions = (
        anomalous_errors > threshold
    )

    false_positive_rate = np.mean(
        normal_predictions
    )

    detection_rate = np.mean(
        anomalous_predictions
    )

    auc = calculate_auc(
        normal_errors,
        anomalous_errors
    )

    print("\nMODEL EVALUATION")
    print("=" * 60)

    print(f"Threshold: {threshold:.6f}")
    print(
        f"Threshold percentile: "
        f"{THRESHOLD_PERCENTILE}th"
    )

    print("\nNormal test:")
    print(f"Windows: {len(normal_errors)}")
    print(f"False positive rate: {false_positive_rate * 100:.2f}%")

    print("\nAnomalous test:")
    print(f"Windows: {len(anomalous_errors)}")
    print(f"Detection rate: {detection_rate * 100:.2f}%")

    print(f"\nROC AUC: {auc:.4f}")

    # --------------------------------------------------------
    # Exploratory threshold analysis
    # --------------------------------------------------------

    print("\nTHRESHOLD ANALYSIS")
    print("=" * 75)

    print(
        f"{'Normal percentile':<22}"
        f"{'Threshold':<16}"
        f"{'FPR':<16}"
        f"{'Detection rate':<16}"
    )

    for percentile in [90, 95, 97, 98, 99, 99.5, 99.9]:

        candidate = np.percentile(
            validation_errors,
            percentile
        )

        fpr = np.mean(
            normal_errors > candidate
        )

        tpr = np.mean(
            anomalous_errors > candidate
        )

        print(
            f"{percentile:<22}"
            f"{candidate:<16.4f}"
            f"{fpr * 100:<16.2f}%"
            f"{tpr * 100:<16.2f}%"
        )

    return {
        "threshold": threshold,
        "auc": auc,
        "train_errors": train_errors,
        "validation_errors": validation_errors,
        "normal_errors": normal_errors,
        "anomalous_errors": anomalous_errors,
        "train_recording_stats": train_recording_stats,
        "validation_recording_stats": validation_recording_stats,
        "test_recording_stats": test_recording_stats,
        "anomalous_recording_stats": anomalous_recording_stats
    }


# ============================================================
# Save results
# ============================================================

def save_results(
    model,
    feature_columns,
    mean,
    std,
    results,
    train_df,
    validation_df,
    test_normal_df,
    anomalous_df
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    threshold = results["threshold"]

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "input_size": INPUT_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "latent_size": LATENT_SIZE,
        "feature_columns": feature_columns,
        "threshold": float(threshold)
    }

    torch.save(
        checkpoint,
        OUTPUT_DIR / "autoencoder.pth"
    )

    np.savez(
        OUTPUT_DIR / "normalization.npz",
        mean=mean,
        std=std
    )

    config = {
        "input_size": INPUT_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "latent_size": LATENT_SIZE,
        "threshold": float(threshold),
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "feature_columns": feature_columns,
        "mean": mean.tolist(),
        "std": std.tolist()
    }

    with open(
        OUTPUT_DIR / "model_config.json",
        "w"
    ) as f:

        json.dump(
            config,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # Per-window evaluation results
    # --------------------------------------------------------

    result_frames = []

    for df, errors, label in [
        (train_df, results["train_errors"], 0),
        (validation_df, results["validation_errors"], 0),
        (test_normal_df, results["normal_errors"], 0),
        (anomalous_df, results["anomalous_errors"], 1)
    ]:

        frame = pd.DataFrame({
            "run_id": df["run_id"].to_numpy(),
            "window_id": df["window_id"].to_numpy(),
            "actual_anomalous": label,
            "reconstruction_error": errors,
            "predicted_anomalous": (
                errors > threshold
            ).astype(int)
        })

        if df is train_df:
            frame["dataset_split"] = "train"
        elif df is validation_df:
            frame["dataset_split"] = "validation"
        elif df is test_normal_df:
            frame["dataset_split"] = "test_normal"
        else:
            frame["dataset_split"] = "test_anomalous"

        result_frames.append(frame)

    pd.concat(
        result_frames,
        ignore_index=True
    ).to_csv(
        OUTPUT_DIR / "evaluation_results.csv",
        index=False
    )

    # --------------------------------------------------------
    # Per-recording statistics
    # --------------------------------------------------------

    recording_frames = []

    for stats, split in [
        (results["train_recording_stats"], "train"),
        (results["validation_recording_stats"], "validation"),
        (results["test_recording_stats"], "test_normal"),
        (results["anomalous_recording_stats"], "test_anomalous")
    ]:

        frame = stats.copy()
        frame["dataset_split"] = split
        recording_frames.append(frame)

    pd.concat(
        recording_frames,
        ignore_index=True
    ).to_csv(
        OUTPUT_DIR / "recording_statistics.csv",
        index=False
    )

    print("\nSAVED FILES")
    print("=" * 60)

    print(OUTPUT_DIR / "autoencoder.pth")
    print(OUTPUT_DIR / "normalization.npz")
    print(OUTPUT_DIR / "model_config.json")
    print(OUTPUT_DIR / "evaluation_results.csv")
    print(OUTPUT_DIR / "recording_statistics.csv")


# ============================================================
# Main
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    (
        normal_df,
        anomalous_df,
        feature_columns
    ) = load_dataset()

    (
        train_df,
        validation_df,
        test_normal_df
    ) = split_normal_recordings(
        normal_df
    )

    (
        X_train,
        X_validation,
        X_test_normal,
        X_anomalous,
        mean,
        std
    ) = normalize_features(
        train_df,
        validation_df,
        test_normal_df,
        anomalous_df,
        feature_columns
    )

    train_loader = create_loader(
        X_train,
        shuffle=True
    )

    validation_loader = create_loader(
        X_validation,
        shuffle=False
    )

    model = Autoencoder().to(DEVICE)

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    print("\nMODEL")
    print("=" * 60)

    print(f"Architecture: {INPUT_SIZE} -> {HIDDEN_SIZE} -> "
          f"{LATENT_SIZE} -> {HIDDEN_SIZE} -> {INPUT_SIZE}")

    print(f"Parameters: {parameter_count:,}")

    print(
        f"Float32 weight size: "
        f"{parameter_count * 4 / 1024:.2f} KB"
    )

    model = train_model(
        model,
        train_loader,
        validation_loader
    )

    results = evaluate_model(
        model,
        X_train,
        X_validation,
        X_test_normal,
        X_anomalous,
        train_df,
        validation_df,
        test_normal_df,
        anomalous_df
    )

    save_results(
        model,
        feature_columns,
        mean,
        std,
        results,
        train_df,
        validation_df,
        test_normal_df,
        anomalous_df
    )


if __name__ == "__main__":
    main()
