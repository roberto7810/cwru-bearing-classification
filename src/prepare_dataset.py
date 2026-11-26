from pathlib import Path

import numpy as np
from scipy.io import loadmat

from preprocessing import create_windows, resample_signal


# Each list contains recordings for motor loads 0, 1, 2 and 3 HP.
RECORDINGS = {
    0: [97, 98, 99, 100],       # Normal bearing
    1: [109, 110, 111, 112],    # Inner race fault
    2: [122, 123, 124, 125],    # Ball fault
    3: [135, 136, 137, 138],    # Outer race fault
}

# Separate experiments by motor load to prevent window leakage.
SPLITS = {
    0: "train",
    1: "val",
    2: "test",
    3: "test",
}


def main():
    # Store the windows and labels belonging to each partition.
    data = {
        split: {"X": [], "y": []}
        for split in ("train", "val", "test")
    }

    for label, recordings in RECORDINGS.items():
        for load_hp, record_id in enumerate(recordings):

            # Read only the drive-end vibration measurements.
            variable = f"X{record_id:03d}_DE_time"
            path = Path(f"data/raw/{record_id}.mat")

            mat = loadmat(path, variable_names=[variable])
            signal = mat[variable].ravel()

            # Apply the preprocessing functions we already tested.
            resampled = resample_signal(signal)
            windows = create_windows(resampled)

            # Assign every window the label of its original recording.
            split = SPLITS[load_hp]

            data[split]["X"].append(windows)
            data[split]["y"].append(
                np.full(len(windows), label, dtype=np.int64)
            )

    # Combine windows from recordings belonging to the same split.
    for split in data:
        data[split]["X"] = np.concatenate(data[split]["X"])
        data[split]["y"] = np.concatenate(data[split]["y"])

    # Fit normalization parameters using TRAINING measurements only.
    train_mean = data["train"]["X"].mean()
    train_std = data["train"]["X"].std()

    if not np.isfinite(train_std) or train_std <= 0:
        raise ValueError("Invalid training standard deviation")

    # Apply identical normalization to all three partitions.
    for split in data:
        data[split]["X"] = (
            (data[split]["X"] - train_mean) / train_std
        ).astype(np.float32)

    # Save the processed data for both machine-learning models.
    output = Path("results/processed/dataset.npz")
    output.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output,
        X_train=data["train"]["X"],
        y_train=data["train"]["y"],
        X_val=data["val"]["X"],
        y_val=data["val"]["y"],
        X_test=data["test"]["X"],
        y_test=data["test"]["y"],
        train_mean=train_mean,
        train_std=train_std,
    )

    # Display dimensions to verify the generated dataset.
    for split in data:
        X = data[split]["X"]
        y = data[split]["y"]

        print(f"{split}: X={X.shape}, y={y.shape}")

    print(f"\nTraining mean: {train_mean:.6f}")
    print(f"Training std:  {train_std:.6f}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
