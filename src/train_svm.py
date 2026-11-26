import numpy as np
from scipy.fft import rfft
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from pathlib import Path
import joblib

def extract_features(windows):
    """
    Transform vibration measurements into frequency features.

    Each 1,024-sample window becomes 513 frequency measurements.
    """
    return np.abs(rfft(windows, axis=1))


def main():
    # Load the dataset we prepared in the previous stage.
    data = np.load("results/processed/dataset.npz")

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_val = data["X_val"]
    y_val = data["y_val"]

    # Check the data before training.
    assert X_train.shape[1] == X_val.shape[1] == 1024
    assert np.isfinite(X_train).all()
    assert np.isfinite(X_val).all()
    assert set(np.unique(y_train)) == {0, 1, 2, 3}

    # Convert vibration signals into frequency information.
    X_train_fft = extract_features(X_train)
    X_val_fft = extract_features(X_val)

    # Scale frequency features using training data only,
    # then train a Support Vector Machine classifier.
    model = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=1.0),
    )

    model.fit(X_train_fft, y_train)
    # Save the trained SVM so we can evaluate it later
# without having to train it again.
    output = Path("results/models/bearing_svm.joblib")
    output.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, output)

    print(f"Saved SVM: {output}")
    # Predict bearing conditions using validation recordings.
    predictions = model.predict(X_val_fft)

    # Evaluate how well the model recognizes all four classes.
    accuracy = balanced_accuracy_score(y_val, predictions)
    macro_f1 = f1_score(y_val, predictions, average="macro")

    print("Training windows:", len(X_train))
    print("Validation windows:", len(X_val))
    print("FFT features:", X_train_fft.shape[1])

    print(f"\nBalanced accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")


if __name__ == "__main__":
    main()
