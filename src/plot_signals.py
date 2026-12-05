import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from pathlib import Path

# Both recordings belong to the 48 kHz dataset used in the experiment.
recordings = [
    ("Healthy", "97.mat", "X097_DE_time", 48000),
    ("Inner Race Fault", "109.mat", "X109_DE_time", 48000),
]
duration = 0.1  # 100 milliseconds

fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, sharey=True)

for ax, (label, filename, variable, fs) in zip(axes, recordings):

    data = loadmat(f"data/raw/{filename}")
    signal = data[variable].ravel()

    n_samples = int(duration * fs)

    segment = signal[:n_samples]

    time = np.arange(n_samples) / fs

    ax.plot(time, segment, linewidth=0.8)
    ax.set_title(f"{label} ({fs} Hz)")
    ax.set_ylabel("Amplitude")
    ax.grid(True)

axes[-1].set_xlabel("Time (seconds)")

fig.tight_layout()

Path("results").mkdir(exist_ok=True)
fig.savefig("results/vibration_comparison.png", dpi=150)

plt.close(fig)

print("Saved: results/vibration_comparison.png")
