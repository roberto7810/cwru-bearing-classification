from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch
from scipy.fft import rfft

from train_cnn import BearingCNN


def main():
    # Load the same test windows for both models.
    data = np.load("results/processed/dataset.npz")
    windows = data["X_test"]

    # Load the trained models without retraining them.
    svm = joblib.load("results/models/bearing_svm.joblib")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        "results/models/bearing_cnn_seed2026.pt",
        map_location=device,
        weights_only=True,
    )

    cnn = BearingCNN().to(device)
    cnn.load_state_dict(checkpoint["model_state_dict"])
    cnn.eval()

    def predict_svm(window):
        # Include FFT extraction in the SVM prediction time.
        features = np.abs(rfft(window, axis=1))
        return svm.predict(features)[0]

    def predict_cnn(window):
        # Include transfer to the GPU and retrieval of the prediction.
        tensor = torch.from_numpy(window).to(device)

        with torch.inference_mode():
            prediction = cnn(tensor).argmax(dim=1).item()

        return prediction

    # Use 200 randomly selected test windows.
    rng = np.random.default_rng(42)
    indices = rng.choice(len(windows), size=200, replace=False)

    def benchmark(predict):
        # Warm up the model before measuring execution time.
        for i in indices[:20]:
            predict(windows[i:i + 1])

        measurements = []

        for i in indices:
            # GPU operations must finish before timing begins.
            if device.type == "cuda":
                torch.cuda.synchronize()

            start = perf_counter()

            predict(windows[i:i + 1])

            # Include completion of GPU operations in the timing.
            if device.type == "cuda":
                torch.cuda.synchronize()

            elapsed_ms = (perf_counter() - start) * 1000
            measurements.append(elapsed_ms)

        return np.asarray(measurements)

    svm_times = benchmark(predict_svm)
    cnn_times = benchmark(predict_cnn)

    print("CNN device:", device)
    print("Windows measured:", len(indices))

    for name, times in [
        ("FFT + SVM", svm_times),
        ("1D-CNN", cnn_times),
    ]:
        print(f"\n{name}")
        print(f"Median latency: {np.median(times):.4f} ms")
        print(f"Mean latency:   {np.mean(times):.4f} ms")
        print(f"95th percentile: {np.percentile(times, 95):.4f} ms")

    # Save the measurements for the final report.
    output = Path("results/experiments/inference_latency.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    np.savetxt(
        output,
        np.column_stack([svm_times, cnn_times]),
        delimiter=",",
        header="svm_ms,cnn_ms",
        comments="",
    )

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
