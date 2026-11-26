from pathlib import Path

import joblib
import numpy as np
import torch

from scipy.fft import rfft
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from train_cnn import BearingCNN


# The four bearing conditions used throughout our experiment.
CLASSES = ["Normal", "Inner Race", "Ball", "Outer Race"]


def evaluate(name, labels, predictions):
    """Measure how accurately a trained model classifies bearings."""

    balanced_acc = balanced_accuracy_score(labels, predictions)
    macro_f1 = f1_score(labels, predictions, average="macro")

    print(f"\n{'=' * 45}")
    print(f"Model: {name}")
    print(f"{'=' * 45}")

    print(f"Balanced accuracy: {balanced_acc:.4f}")
    print(f"Macro-F1:          {macro_f1:.4f}")

    # Rows represent actual conditions; columns represent predictions.
    matrix = confusion_matrix(
        labels, predictions, labels=[0, 1, 2, 3]
    )

    print("\nConfusion matrix:")
    print(matrix)

    print("\nClassification report:")
    print(
        classification_report(
            labels,
            predictions,
            labels=[0, 1, 2, 3],
            target_names=CLASSES,
            zero_division=0,
        )
    )

    return matrix


def main():
    # Load only the previously unseen 2 HP and 3 HP recordings.
    data = np.load(
        "results/processed/dataset.npz",
        allow_pickle=False,
    )

    X_test = data["X_test"]
    y_test = data["y_test"]

    print("Test windows:", len(X_test))

    # --------------------------------------------------
    # MODEL 1: FFT + SVM
    # --------------------------------------------------

    # Load the SVM trained in our earlier experiment.
    svm = joblib.load("results/models/bearing_svm.joblib")

    # The SVM expects frequency features, not raw vibration.
    X_test_fft = np.abs(rfft(X_test, axis=1))

    svm_predictions = svm.predict(X_test_fft)

    svm_matrix = evaluate(
        "FFT + SVM", y_test, svm_predictions
    )

    # --------------------------------------------------
    # MODEL 2: CNN
    # --------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load the CNN selected using validation results.
    checkpoint = torch.load(
        "results/models/bearing_cnn_seed2026.pt",
        map_location=device,
        weights_only=True,
    )

    cnn = BearingCNN().to(device)
    cnn.load_state_dict(checkpoint["model_state_dict"])

    # Evaluation mode disables training-specific behavior.
    cnn.eval()

    # Convert test windows into PyTorch tensors.
    X_tensor = torch.from_numpy(X_test).to(device)

    # Predict without updating any model parameters.
    with torch.inference_mode():
        outputs = cnn(X_tensor)
        cnn_predictions = outputs.argmax(dim=1).cpu().numpy()

    cnn_matrix = evaluate(
        "1D-CNN", y_test, cnn_predictions
    )

    # Preserve confusion matrices for the final report.
    output = Path("results/experiments")
    output.mkdir(parents=True, exist_ok=True)

    np.savetxt(
        output / "svm_confusion_matrix.csv",
        svm_matrix,
        delimiter=",",
        fmt="%d",
    )

    np.savetxt(
        output / "cnn_confusion_matrix.csv",
        cnn_matrix,
        delimiter=",",
        fmt="%d",
    )

    print("\nSaved confusion matrices.")


if __name__ == "__main__":
    main()
