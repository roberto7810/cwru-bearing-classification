import numpy as np
from scipy.io import loadmat

# Import our project's reusable resampling implementation.
from preprocessing import resample_signal

data = loadmat(
    "data/raw/97.mat",
    variable_names=["X097_DE_time"],
)

signal = data["X097_DE_time"].ravel()

# Downsample from 48 kHz to 12 kHz with anti-alias filtering.
resampled = resample_signal(signal)

print("Original samples:", signal.size)
print("Resampled samples:", resampled.size)

print("Original duration:", signal.size / 48000)
print("Resampled duration:", resampled.size / 12000)

# Test whether the resampling filter suppresses frequencies
# that cannot be represented at the new 12 kHz sampling rate.

fs_original = 48_000
duration = 1.0

t = np.arange(int(fs_original * duration)) / fs_original

# One frequency is below the new Nyquist limit (6 kHz),
# while the other is above it.
low_frequency = np.sin(2 * np.pi * 1_000 * t)
high_frequency = np.sin(2 * np.pi * 10_000 * t)

# Apply the same resampling method to both test signals.
low_resampled = resample_signal(low_frequency)
high_resampled = resample_signal(high_frequency)

# RMS measures the magnitude of each resulting signal.
low_rms = np.sqrt(np.mean(low_resampled**2))
high_rms = np.sqrt(np.mean(high_resampled**2))

print(f"\n1 kHz RMS after resampling: {low_rms:.6f}")
print(f"10 kHz RMS after resampling: {high_rms:.6f}")
