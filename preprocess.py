
from pathlib import Path
import re

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("./data")
OUTPUT_DIR = DATA_DIR / "processed"

# Only process recordings with this number of added weights.
TARGET_WEIGHTS = 2

# Sampling configuration
SAMPLE_RATE = 100
WINDOW_SECONDS = 2.0
OVERLAP = 0.50
SEGMENTS_PER_WINDOW = 4

# RPM median filter configuration.
#
# 401 samples at 100 Hz = 4.01 seconds.
# A centered median filter removes isolated spikes and
# relatively short bursts of erroneous RPM measurements.
#
# IMPORTANT:
# Increasing this value makes the filter more aggressive.
# Decreasing it makes the filter more responsive to short
# genuine RPM changes.
RPM_MEDIAN_WINDOW = 401

# Model input signals
SIGNALS = [
    "ax",
    "ay",
    "az",
    "gx",
    "gy",
    "gz",
    "rpm",
]

# Features extracted from each signal
FEATURES = [
    "mean",
    "std",
    "rms",
    "p2p",
]


# ============================================================
# METADATA
# ============================================================

def read_metadata(filepath):
    """
    Read metadata from the comment lines at the beginning
    of a recording CSV.

    Example:
        # weights,2
        # anomalous,0
        # magnets_per_revolution,4
    """

    metadata = {}

    with open(filepath, "r") as file:
        for line in file:

            line = line.strip()

            if not line.startswith("#"):
                break

            line = line[1:].strip()

            if "," not in line:
                continue

            key, value = line.split(",", 1)

            metadata[key.strip()] = value.strip()

    return metadata


def parse_int_metadata(metadata, key, default=None):
    value = metadata.get(key)

    if value is None:
        return default

    return int(value)


# ============================================================
# RPM FILTER
# ============================================================

def median_filter_rpm(rpm, window_size=RPM_MEDIAN_WINDOW):
    """
    Apply a centered rolling median filter to RPM.

    Edge padding prevents the filter window from becoming
    smaller near the beginning and end of the recording.

    Only RPM is filtered. All other sensor signals remain
    unchanged.
    """

    if window_size < 1:
        raise ValueError("Median filter window must be positive.")

    if window_size % 2 == 0:
        raise ValueError("Median filter window must be odd.")

    rpm = np.asarray(rpm, dtype=np.float64)

    if len(rpm) < window_size:
        raise ValueError(
            f"Recording has {len(rpm)} RPM samples, "
            f"but median filter requires {window_size}."
        )

    # Pad both ends using their nearest values.
    half_window = window_size // 2

    padded = np.pad(
        rpm,
        (half_window, half_window),
        mode="edge",
    )

    # Centered rolling median.
    filtered = (
        pd.Series(padded)
        .rolling(
            window=window_size,
            center=True,
            min_periods=window_size,
        )
        .median()
        .to_numpy()
    )

    # Remove padding.
    filtered = filtered[
        half_window:-half_window
    ]

    return filtered


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(signal):
    """
    Extract four statistical features from a signal segment.
    """

    signal = np.asarray(signal, dtype=np.float64)

    return {
        "mean": np.mean(signal),
        "std": np.std(signal, ddof=0),
        "rms": np.sqrt(np.mean(signal ** 2)),
        "p2p": np.max(signal) - np.min(signal),
    }


def extract_window_features(window):
    """
    Divide a window into four chronological segments.

    Each segment contains:
        50 samples = 0.5 seconds

    Each segment produces:
        7 signals * 4 features = 28 features

    Total:
        4 segments * 28 features = 112 features
    """

    segment_size = len(window) // SEGMENTS_PER_WINDOW

    features = {}

    for segment_idx in range(SEGMENTS_PER_WINDOW):

        start = segment_idx * segment_size
        end = start + segment_size

        segment = window.iloc[start:end]

        segment_number = segment_idx + 1

        for signal_name in SIGNALS:

            values = segment[signal_name].to_numpy()

            stats = extract_features(values)

            for feature_name, value in stats.items():

                column_name = (
                    f"seg{segment_number}_"
                    f"{signal_name}_"
                    f"{feature_name}"
                )

                features[column_name] = value

    return features


# ============================================================
# PROCESS INDIVIDUAL RECORDING
# ============================================================

def process_recording(filepath):

    print(f"\nProcessing: {filepath.name}")

    metadata = read_metadata(filepath)

    weights = parse_int_metadata(
        metadata,
        "weights",
    )

    anomalous = parse_int_metadata(
        metadata,
        "anomalous",
    )

    recording_started = metadata.get(
        "recording_started",
        "",
    )

    # Ignore recordings with missing labels or weights.
    if weights is None or anomalous is None:
        print("  Skipping: missing weights or anomalous metadata.")
        return None, None

    # Read CSV while ignoring metadata comment lines.
    df = pd.read_csv(filepath, comment="#")

    required_columns = [
        "time_us",
        *SIGNALS,
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        print(f"  Skipping: missing columns {missing}")
        return None, None

    # Ensure sensor columns are numeric.
    for column in required_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # Remove invalid sensor samples.
    original_length = len(df)

    df = df.dropna(
        subset=required_columns
    ).reset_index(drop=True)

    removed_samples = original_length - len(df)

    if removed_samples:
        print(f"  Removed {removed_samples} invalid samples.")

    # Only use the selected operating configuration.
    if weights != TARGET_WEIGHTS:
        print(f"  Skipping: weights={weights}")
        return None, None

    if len(df) < int(SAMPLE_RATE * WINDOW_SECONDS):
        print("  Skipping: recording is too short.")
        return None, None

    # --------------------------------------------------------
    # RPM FILTERING
    # --------------------------------------------------------

    raw_rpm = df["rpm"].to_numpy(dtype=np.float64)

    filtered_rpm = median_filter_rpm(raw_rpm)

    df["rpm"] = filtered_rpm

    raw_spikes = np.sum(raw_rpm > 100)
    filtered_spikes = np.sum(filtered_rpm > 100)

    print(f"  Samples: {len(df)}")
    print(f"  Raw RPM median: {np.median(raw_rpm):.2f}")
    print(f"  Filtered RPM median: {np.median(filtered_rpm):.2f}")
    print(f"  Raw samples above 100 RPM: {raw_spikes}")
    print(f"  Filtered samples above 100 RPM: {filtered_spikes}")
    print(
        f"  Raw RPM maximum: {np.max(raw_rpm):.2f}"
    )
    print(
        f"  Filtered RPM maximum: {np.max(filtered_rpm):.2f}"
    )

    # --------------------------------------------------------
    # WINDOW CONFIGURATION
    # --------------------------------------------------------

    window_size = int(
        SAMPLE_RATE * WINDOW_SECONDS
    )

    step_size = int(
        window_size * (1.0 - OVERLAP)
    )

    segment_size = window_size // SEGMENTS_PER_WINDOW

    if window_size % SEGMENTS_PER_WINDOW != 0:
        raise ValueError(
            "Window size must be divisible by number of segments."
        )

    if segment_size != int(SAMPLE_RATE * 0.5):
        print(
            f"  Segment size: {segment_size} samples"
        )

    # --------------------------------------------------------
    # EXTRACT FEATURES
    # --------------------------------------------------------

    run_id = filepath.stem

    recording_features = []

    for window_id, start in enumerate(
        range(0, len(df) - window_size + 1, step_size)
    ):

        end = start + window_size

        window = df.iloc[start:end]

        features = extract_window_features(window)

        # Metadata stays outside model input.
        features["run_id"] = run_id
        features["window_id"] = window_id
        features["anomalous"] = anomalous
        features["weights"] = weights
        features["recording_started"] = recording_started

        recording_features.append(features)

    feature_df = pd.DataFrame(recording_features)

    print(f"  Generated windows: {len(feature_df)}")
    print(f"  Features per window: {len(SIGNALS) * 4 * SEGMENTS_PER_WINDOW}")

    # RPM filtering diagnostics.
    diagnostics = {
        "run_id": run_id,
        "weights": weights,
        "anomalous": anomalous,
        "sample_count": len(df),
        "raw_rpm_median": np.median(raw_rpm),
        "filtered_rpm_median": np.median(filtered_rpm),
        "raw_rpm_max": np.max(raw_rpm),
        "filtered_rpm_max": np.max(filtered_rpm),
        "raw_samples_above_100": int(raw_spikes),
        "filtered_samples_above_100": int(filtered_spikes),
        "median_filter_window": RPM_MEDIAN_WINDOW,
    }

    return feature_df, diagnostics


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    files = sorted(DATA_DIR.glob("*.csv"))

    if not files:
        print(f"No CSV recordings found in {DATA_DIR}")
        return

    all_features = []
    all_diagnostics = []

    print("=" * 65)
    print("DATA PREPROCESSING")
    print("=" * 65)

    print(f"Data directory: {DATA_DIR}")
    print(f"Target weights: {TARGET_WEIGHTS}")
    print(f"Sampling rate: {SAMPLE_RATE} Hz")
    print(f"Window duration: {WINDOW_SECONDS} seconds")
    print(f"Window overlap: {OVERLAP * 100:.0f}%")
    print(f"Segments per window: {SEGMENTS_PER_WINDOW}")
    print(
        f"RPM median filter: {RPM_MEDIAN_WINDOW} samples "
        f"({RPM_MEDIAN_WINDOW / SAMPLE_RATE:.2f} seconds)"
    )

    for filepath in files:

        feature_df, diagnostics = process_recording(
            filepath
        )

        if feature_df is not None and not feature_df.empty:

            all_features.append(feature_df)
            all_diagnostics.append(diagnostics)

    if not all_features:
        print("\nNo recordings were processed.")
        return

    # Combine recordings.
    combined = pd.concat(
        all_features,
        ignore_index=True,
    )

    # Identify model feature columns.
    feature_columns = [
        col for col in combined.columns
        if re.match(r"^seg\d+_", col)
    ]

    # Keep metadata after model features.
    metadata_columns = [
        "run_id",
        "window_id",
        "anomalous",
        "weights",
        "recording_started",
    ]

    combined = combined[
        feature_columns + metadata_columns
    ]

    # Split by label.
    normal = combined[
        combined["anomalous"] == 0
    ].copy()

    anomalous = combined[
        combined["anomalous"] == 1
    ].copy()

    # --------------------------------------------------------
    # SAVE OUTPUTS
    # --------------------------------------------------------

    combined.to_csv(
        OUTPUT_DIR / "features_all.csv",
        index=False,
    )

    normal.to_csv(
        OUTPUT_DIR / "normal_features.csv",
        index=False,
    )

    anomalous.to_csv(
        OUTPUT_DIR / "anomalous_features.csv",
        index=False,
    )

    diagnostics_df = pd.DataFrame(
        all_diagnostics
    )

    diagnostics_df.to_csv(
        OUTPUT_DIR / "rpm_filter_diagnostics.csv",
        index=False,
    )

    # Recording summary.
    summary = (
        combined.groupby(
            ["run_id", "weights", "anomalous"],
            as_index=False,
        )
        .agg(
            window_count=("window_id", "count"),
            recording_started=("recording_started", "first"),
        )
    )

    summary.to_csv(
        OUTPUT_DIR / "recording_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("PREPROCESSING SUMMARY")
    print("=" * 65)

    print(f"Processed recordings: {len(all_features)}")
    print(f"Total windows: {len(combined)}")
    print(f"Normal windows: {len(normal)}")
    print(f"Anomalous windows: {len(anomalous)}")
    print(f"Features per window: {len(feature_columns)}")

    print("\nSaved files:")

    print(
        f"  {OUTPUT_DIR / 'features_all.csv'}"
    )

    print(
        f"  {OUTPUT_DIR / 'normal_features.csv'}"
    )

    print(
        f"  {OUTPUT_DIR / 'anomalous_features.csv'}"
    )

    print(
        f"  {OUTPUT_DIR / 'recording_summary.csv'}"
    )

    print(
        f"  {OUTPUT_DIR / 'rpm_filter_diagnostics.csv'}"
    )

    print("\nPreprocessing complete.")


if __name__ == "__main__":
    main()
