"""Verify that saved models reproduce their validation results."""

import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.fft import rfft
from sklearn.metrics import f1_score

# Make the project's src directory available for imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train_cnn import BearingCNN


def main():
    # Use validation data, not the final test recordings.
    data = np.load(
        "results/processed/dataset.npz",
        allow_pickle=False,
    )

    X = data["X_val"]
    y = data["y_val"]

    # Verify the saved SVM classifier.
    svm = joblib.load("results/models/bearing_svm.joblib")
    svm_predictions = svm.predict(np.abs(rfft(X, axis=1)))

    svm_f1 = f1_score(y, svm_predictions, average="macro")
    print(f"SVM validation Macro-F1: {svm_f1:.4f}")

    # Restore the selected CNN checkpoint.
    checkpoint = torch.load(
        "results/models/bearing_cnn_seed2026.pt",
        map_location="cpu",
        weights_only=True,
    )

    cnn = BearingCNN()
    cnn.load_state_dict(checkpoint["model_state_dict"])
    cnn.eval()

    # Evaluate without changing learned parameters.
    with torch.inference_mode():
        predictions = cnn(
            torch.from_numpy(X)
        ).argmax(dim=1).numpy()

    cnn_f1 = f1_score(y, predictions, average="macro")

    print(f"CNN validation Macro-F1: {cnn_f1:.4f}")
    print(f"Saved CNN epoch: {checkpoint['epoch']}")

    # Confirm the saved models reproduce recorded results.
    assert np.isclose(svm_f1, 0.8641, atol=0.0001)
    assert np.isclose(
        cnn_f1,
        checkpoint["validation_macro_f1"],
        atol=1e-6,
    )

    print("MODEL CHECKPOINT VERIFICATION: PASSED")


if __name__ == "__main__":
    main()
