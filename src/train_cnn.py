from pathlib import Path
import os
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# Fixed settings for our first training experiment.
# Allow each experiment to choose its own random seed.
SEED = int(os.environ.get("CNN_SEED", "42"))
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001

torch.manual_seed(SEED)
np.random.seed(SEED)


class BearingCNN(nn.Module):
    """Three-layer CNN for classifying bearing vibration signals."""

    def __init__(self):
        super().__init__()

        # Each convolution learns patterns within the vibration signal.
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            # Summarize the detected patterns.
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )

        # Convert learned patterns into four classification scores.
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(64, 4),
        )

    def forward(self, x):
        # Conv1d expects: (batch, channels, measurements).
        x = x.unsqueeze(1)
        x = self.features(x)
        return self.classifier(x)


def main():
    # Use our GPU when CUDA is available.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load the dataset prepared during preprocessing.
    data = np.load("results/processed/dataset.npz")

    X_train = torch.tensor(data["X_train"], dtype=torch.float32)
    y_train = torch.tensor(data["y_train"], dtype=torch.long)

    X_val = torch.tensor(data["X_val"], dtype=torch.float32)
    y_val = torch.tensor(data["y_val"], dtype=torch.long)

    # Divide the training examples into manageable batches.
    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    # Create our neural network.
    model = BearingCNN().to(device)

    # The loss measures how incorrect the predictions are.
    criterion = nn.CrossEntropyLoss()

    # Adam adjusts the model's parameters to reduce the loss.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_f1 = -1.0
    # Keep a separate trained model for each experimental run.
    checkpoint = Path(f"results/models/bearing_cnn_seed{SEED}.pt")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(EPOCHS):

        # TRAINING: learn from the 0 HP recordings.
        model.train()
        total_loss = 0.0

        for X, y in train_loader:
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            predictions = model(X)
            loss = criterion(predictions, y)

            # Calculate gradients and update model parameters.
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(X)

        average_loss = total_loss / len(X_train)

        # VALIDATION: measure performance without learning.
        model.eval()
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for X, y in val_loader:
                X = X.to(device)

                outputs = model(X)
                predicted_classes = outputs.argmax(dim=1)

                all_predictions.extend(
                    predicted_classes.cpu().numpy()
                )
                all_labels.extend(y.numpy())

        accuracy = balanced_accuracy_score(
            all_labels, all_predictions
        )
        macro_f1 = f1_score(
            all_labels, all_predictions, average="macro"
        )

        # Keep the model with the best validation Macro-F1.
        if macro_f1 > best_f1:
            best_f1 = macro_f1

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "validation_macro_f1": best_f1,
                },
                checkpoint,
            )

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} "
            f"| Loss: {average_loss:.4f} "
            f"| Balanced accuracy: {accuracy:.4f} "
            f"| Macro-F1: {macro_f1:.4f}"
        )

    print(f"\nBest validation Macro-F1: {best_f1:.4f}")
    print(f"Saved best model: {checkpoint}")


if __name__ == "__main__":
    main()
