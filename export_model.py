
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = Path("model_output/autoencoder.pth")
NORMALIZATION_PATH = Path("model_output/normalization.npz")
CONFIG_PATH = Path("model_output/model_config.json")

OUTPUT_PATH = Path("ModelWeights.h")

EXPECTED_DIMS = [112, 32, 8, 32, 112]


# ============================================================
# LOAD PYTORCH MODEL WEIGHTS
# ============================================================

def load_state_dict(model_path):
    """
    Load a PyTorch checkpoint and extract its state dictionary.

    Supports:
      - A state dictionary saved directly.
      - A checkpoint containing model_state_dict.
      - A checkpoint containing state_dict.
    """

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False,
    )

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        else:
            state_dict = checkpoint

    else:
        raise ValueError("Unexpected checkpoint format.")

    # Handle DataParallel checkpoints.
    cleaned = {}

    for key, value in state_dict.items():

        if key.startswith("module."):
            key = key[len("module."):]

        cleaned[key] = value

    return cleaned


def extract_linear_layers(state_dict):
    """
    Extract Linear layer weights and biases.

    PyTorch Linear weights have shape:
        (output_features, input_features)

    The state dictionary preserves module registration order,
    which is used here to preserve the network's layer order.
    """

    layers = []

    for key, weight in state_dict.items():

        if not key.endswith(".weight"):
            continue

        if not isinstance(weight, torch.Tensor):
            continue

        if weight.ndim != 2:
            continue

        bias_key = key[:-len("weight")] + "bias"

        if bias_key not in state_dict:
            raise ValueError(
                f"Missing bias for layer: {key}"
            )

        bias = state_dict[bias_key]

        if not isinstance(bias, torch.Tensor):
            raise ValueError(
                f"Invalid bias tensor for layer: {bias_key}"
            )

        weight_array = weight.detach().cpu().numpy().astype(
            np.float32
        )

        bias_array = bias.detach().cpu().numpy().astype(
            np.float32
        )

        layers.append({
            "name": key.rsplit(".", 1)[0],
            "weight": weight_array,
            "bias": bias_array,
        })

    if len(layers) != 4:
        raise ValueError(
            f"Expected 4 Linear layers, found {len(layers)}.\n"
            f"Detected layers: {[layer['name'] for layer in layers]}"
        )

    # Verify dimensions and ordering.
    dimensions = [layers[0]["weight"].shape[1]]

    for layer in layers:
        output_size, input_size = layer["weight"].shape

        if input_size != dimensions[-1]:
            raise ValueError(
                "Layer dimensions do not connect correctly."
            )

        if layer["bias"].shape != (output_size,):
            raise ValueError(
                f"Unexpected bias shape in {layer['name']}"
            )

        dimensions.append(output_size)

    if dimensions != EXPECTED_DIMS:
        raise ValueError(
            f"Unexpected model architecture.\n"
            f"Expected: {EXPECTED_DIMS}\n"
            f"Found:    {dimensions}"
        )

    print("\nExtracted model layers:")

    for i, layer in enumerate(layers):
        print(
            f"  Layer {i + 1}: {layer['name']} "
            f"{layer['weight'].shape}"
        )

    return layers


# ============================================================
# LOAD NORMALIZATION PARAMETERS
# ============================================================

def find_normalization_array(data, candidates, label):
    """
    Find a normalization array by preferred key names,
    then fall back to a unique array of the expected size.
    """

    keys = list(data.keys())

    # First try known key names.
    for candidate in candidates:

        if candidate in data:
            array = np.asarray(data[candidate])

            if array.shape == (112,):
                return array.astype(np.float32)

    # Fall back to any matching 112-element array.
    matches = [
        key for key in keys
        if np.asarray(data[key]).shape == (112,)
    ]

    if len(matches) == 1:
        print(
            f"  Automatically detected {label}: {matches[0]}"
        )

        return np.asarray(
            data[matches[0]],
            dtype=np.float32,
        )

    raise ValueError(
        f"Could not uniquely identify {label}.\n"
        f"Available keys: {keys}\n"
        f"Use --mean-key or --std-key to specify the key."
    )


def load_normalization(path, mean_key=None, std_key=None):
    """
    Load the training normalization mean and standard deviation.
    """

    data = np.load(path)

    print("\nNormalization arrays:")
    for key in data.files:
        print(f"  {key}: {data[key].shape}")

    mean_candidates = [
        mean_key,
        "mean",
        "feature_mean",
        "normalization_mean",
        "mu",
    ]

    std_candidates = [
        std_key,
        "std",
        "feature_std",
        "normalization_std",
        "sigma",
    ]

    mean = find_normalization_array(
        data,
        [key for key in mean_candidates if key],
        "mean",
    )

    std = find_normalization_array(
        data,
        [key for key in std_candidates if key],
        "standard deviation",
    )

    if not np.all(np.isfinite(mean)):
        raise ValueError("Normalization mean contains invalid values.")

    if not np.all(np.isfinite(std)):
        raise ValueError("Normalization std contains invalid values.")

    if np.any(std <= 0):
        raise ValueError("Normalization std must be positive.")

    return mean, std


# ============================================================
# LOAD ANOMALY THRESHOLD
# ============================================================

def find_threshold_recursive(obj):
    """
    Search a JSON dictionary recursively for a numeric
    field containing 'threshold' in its name.
    """

    if isinstance(obj, dict):

        for key, value in obj.items():

            if "threshold" in key.lower():

                if isinstance(value, (int, float)):
                    return float(value)

            result = find_threshold_recursive(value)

            if result is not None:
                return result

    elif isinstance(obj, list):

        for value in obj:
            result = find_threshold_recursive(value)

            if result is not None:
                return result

    return None


def load_threshold(config_path, override=None):

    if override is not None:
        return float(override)

    with open(config_path, "r") as file:
        config = json.load(file)

    threshold = find_threshold_recursive(config)

    if threshold is None:
        raise ValueError(
            "Could not find an anomaly threshold in model_config.json.\n"
            "Pass it explicitly using --threshold."
        )

    return threshold


# ============================================================
# C++ HEADER GENERATION
# ============================================================

def format_float(value):
    """
    Format a Python float as a C++ float literal.
    """

    value = float(value)

    if not np.isfinite(value):
        raise ValueError("Cannot export non-finite model values.")

    return f"{value:.9g}f"


def format_array(name, values, dimensions=None):
    """
    Generate a constexpr C++ float array.

    Arrays are emitted in flattened row-major order.
    """

    values = np.asarray(
        values,
        dtype=np.float32,
    )

    flat = values.flatten(order="C")

    if dimensions is None:
        declaration = f"inline constexpr float {name}[{len(flat)}]"
    else:
        declaration = (
            f"inline constexpr float {name}"
            f"[{dimensions[0]}][{dimensions[1]}]"
        )

    lines = [
        declaration + " = {"
    ]

    for i in range(0, len(flat), 6):

        chunk = flat[i:i + 6]

        formatted = ", ".join(
            format_float(value)
            for value in chunk
        )

        comma = "," if i + 6 < len(flat) else ""

        lines.append(f"    {formatted}{comma}")

    lines.append("};")

    return "\n".join(lines)


def generate_header(
    layers,
    mean,
    std,
    threshold,
    output_path,
):

    lines = []

    lines.append("// ====================================================")
    lines.append("// AUTO-GENERATED MODEL PARAMETERS")
    lines.append("// Generated by export_model.py")
    lines.append("// Do not manually edit this file.")
    lines.append("// ====================================================")
    lines.append("")
    lines.append("#pragma once")
    lines.append("")
    lines.append("namespace ModelWeights {")
    lines.append("")

    # Model dimensions.
    lines.append("constexpr int INPUT_SIZE = 112;")
    lines.append("constexpr int HIDDEN_SIZE_1 = 32;")
    lines.append("constexpr int BOTTLENECK_SIZE = 8;")
    lines.append("constexpr int HIDDEN_SIZE_2 = 32;")
    lines.append("constexpr int OUTPUT_SIZE = 112;")
    lines.append("constexpr int NUM_LAYERS = 4;")
    lines.append("")

    # Normalization parameters.
    lines.append("// Training normalization parameters")
    lines.append(format_array("NORMALIZATION_MEAN", mean))
    lines.append("")
    lines.append(format_array("NORMALIZATION_STD", std))
    lines.append("")

    # Neural network weights and biases.
    for i, layer in enumerate(layers):

        layer_number = i + 1

        weight = layer["weight"]
        bias = layer["bias"]

        output_size, input_size = weight.shape

        lines.append(
            f"// Layer {layer_number}: "
            f"{input_size} -> {output_size}"
        )

        lines.append(
            format_array(
                f"W{layer_number}",
                weight,
                dimensions=[output_size, input_size],
            )
        )

        lines.append("")

        lines.append(
            format_array(
                f"B{layer_number}",
                bias,
            )
        )

        lines.append("")

    # Threshold.
    lines.append("// Original training anomaly threshold")
    lines.append(
        f"inline constexpr float ANOMALY_THRESHOLD = "
        f"{format_float(threshold)};"
    )

    lines.append("")
    lines.append("} // namespace ModelWeights")
    lines.append("")

    output_path.write_text(
        "\n".join(lines)
    )

    print(f"\nGenerated: {output_path}")


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Export PyTorch autoencoder to an Arduino C++ header."
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
    )

    parser.add_argument(
        "--normalization",
        type=Path,
        default=NORMALIZATION_PATH,
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override the anomaly threshold from model_config.json.",
    )

    parser.add_argument(
        "--mean-key",
        type=str,
        default=None,
        help="Explicit mean array key in normalization.npz.",
    )

    parser.add_argument(
        "--std-key",
        type=str,
        default=None,
        help="Explicit standard deviation array key in normalization.npz.",
    )

    args = parser.parse_args()

    print("=" * 65)
    print("PYTORCH TO ARDUINO MODEL EXPORT")
    print("=" * 65)

    for path in [
        args.model,
        args.normalization,
        args.config,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    # Load model.
    print("\nLoading PyTorch model...")

    state_dict = load_state_dict(args.model)

    layers = extract_linear_layers(state_dict)

    # Load normalization.
    print("\nLoading normalization parameters...")

    mean, std = load_normalization(
        args.normalization,
        mean_key=args.mean_key,
        std_key=args.std_key,
    )

    # Load threshold.
    print("\nLoading anomaly threshold...")

    threshold = load_threshold(
        args.config,
        override=args.threshold,
    )

    print(f"  Threshold: {threshold:.8f}")

    # Generate header.
    generate_header(
        layers,
        mean,
        std,
        threshold,
        args.output,
    )

    # Report model size.
    parameter_count = sum(
        layer["weight"].size + layer["bias"].size
        for layer in layers
    )

    print("\n" + "=" * 65)
    print("EXPORT SUMMARY")
    print("=" * 65)

    print(f"Architecture: {EXPECTED_DIMS}")
    print(f"Parameters: {parameter_count:,}")
    print(
        f"Float32 parameter memory: "
        f"{parameter_count * 4 / 1024:.2f} KiB"
    )
    print(f"Normalization values: {len(mean) + len(std)}")
    print(f"Anomaly threshold: {threshold:.8f}")
    print(f"Output: {args.output}")

    print("\nExport completed successfully.")


if __name__ == "__main__":
    main()
