
from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path("./data")

FILES = [
    "run_weights2_normal_20261103_232308.csv",
    "run_weights2_normal_20261103_230701.csv",
    "run_weights2_normal_20261103_225400.csv",
]

for filename in FILES:

    path = DATA_DIR / filename

    if not path.exists():
        print(f"Missing: {path}")
        continue

    df = pd.read_csv(path, comment="#")

    rpm = df["rpm"].to_numpy(dtype=float)

    print("\n" + "=" * 65)
    print(filename)
    print("=" * 65)

    print(f"Samples: {len(rpm)}")
    print(f"Mean RPM: {np.mean(rpm):.2f}")
    print(f"Median RPM: {np.median(rpm):.2f}")
    print(f"Minimum RPM: {np.min(rpm):.2f}")
    print(f"Maximum RPM: {np.max(rpm):.2f}")
    print(f"Standard deviation: {np.std(rpm):.2f}")

    print("\nRPM percentiles:")

    for p in [50, 90, 95, 99, 99.5, 99.9, 100]:
        print(
            f"{p:5.1f}th: "
            f"{np.percentile(rpm, p):.2f}"
        )

    # Identify unusually high RPM samples.
    indices = np.where(rpm > 100)[0]

    print(f"\nSamples above 100 RPM: {len(indices)}")

    for idx in indices[:20]:
        print(
            f"Sample {idx}: "
            f"RPM = {rpm[idx]:.2f}"
        )
