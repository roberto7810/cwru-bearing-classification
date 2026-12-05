from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


RESULTS = Path("results/experiments")
FIGURES = Path("results/figures")
FIGURES.mkdir(parents=True, exist_ok=True)

CLASSES = ["Normal", "Inner Race", "Ball", "Outer Race"]


def plot_confusion_matrix(filename, title, output):
    """Visualize correct classifications and model mistakes."""

    matrix = np.loadtxt(
        RESULTS / filename,
        delimiter=",",
        dtype=int,
    )

    assert matrix.shape == (4, 4)

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(matrix)
    fig.colorbar(image, ax=ax, label="Number of windows")

    ax.set_xticks(range(4), CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(4), CLASSES)

    ax.set_xlabel("Predicted bearing condition")
    ax.set_ylabel("Actual bearing condition")
    ax.set_title(title)

    # Show the exact number of predictions in every cell.
    for row in range(4):
        for col in range(4):
            value = matrix[row, col]
            ax.text(
                col, row, str(value),
                ha="center", va="center",
                color="white" if value > matrix.max() / 2 else "black",
            )

    fig.tight_layout()
    fig.savefig(FIGURES / output, dpi=300)
    plt.close(fig)

    print(f"Saved: {FIGURES / output}")


def plot_latency():
    """Compare measured single-window prediction latency."""

    measurements = np.genfromtxt(
        RESULTS / "inference_latency.csv",
        delimiter=",",
        names=True,
    )

    svm = measurements["svm_ms"]
    cnn = measurements["cnn_ms"]

    labels = ["FFT + SVM", "1D-CNN"]
    medians = [np.median(svm), np.median(cnn)]
    p95 = [np.percentile(svm, 95), np.percentile(cnn, 95)]

    x = np.arange(2)
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.bar(x - width / 2, medians, width, label="Median")
    ax.bar(x + width / 2, p95, width, label="95th percentile")

    ax.set_xticks(x, labels)
    ax.set_ylabel("Inference latency (milliseconds)")
    ax.set_title("Single-window inference latency")
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURES / "inference_latency.png", dpi=300)
    plt.close(fig)

    print(f"Saved: {FIGURES / 'inference_latency.png'}")


def main():
    plot_confusion_matrix(
        "svm_confusion_matrix.csv",
        "FFT + SVM — Test Confusion Matrix",
        "svm_confusion_matrix.png",
    )

    plot_confusion_matrix(
        "cnn_confusion_matrix.csv",
        "1D-CNN — Test Confusion Matrix",
        "cnn_confusion_matrix.png",
    )

    plot_latency()


if __name__ == "__main__":
    main()
