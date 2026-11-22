import csv
from pathlib import Path

import numpy as np
from scipy.io import loadmat

DATA_DIR = Path("data/raw")
OUTPUT = Path("results/dataset_manifest.csv")

GROUPS = {
    "Normal": [97, 98, 99, 100],
    "Inner Race": [109, 110, 111, 112],
    "Ball": [122, 123, 124, 125],
    "Outer Race": [135, 136, 137, 138],
}

rows = []

for condition, file_ids in GROUPS.items():
    for load_hp, file_id in enumerate(file_ids):
        path = DATA_DIR / f"{file_id}.mat"


        variable = f"X{file_id:03d}_DE_time"
        data = loadmat(path, variable_names=[variable])
        # MATLAB variables for files 97–99 use zero-padded IDs.
        variable = f"X{file_id:03d}_DE_time"

        if variable not in data:
            raise KeyError(f"{path}: missing {variable}")

        signal = data[variable].ravel()

        if not np.isfinite(signal).all():
            raise ValueError(f"{path}: non-finite measurements")

        rows.append(
            {
                "file": path.name,
                "variable": variable,
                "condition": condition,
                "load_hp": load_hp,
                "sampling_rate_hz": 48000,
                "samples": signal.size,
                "partition": (
                    "train" if load_hp == 0
                    else "validation" if load_hp == 1
                    else "test"
                ),
            }
        )

OUTPUT.parent.mkdir(exist_ok=True)

with OUTPUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"Validated {len(rows)} recordings")
print(f"Saved: {OUTPUT}")
