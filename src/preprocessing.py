import numpy as np
from scipy.signal import resample_poly


def resample_signal(signal: np.ndarray) -> np.ndarray:
    """
    Resample a vibration signal from 48 kHz to 12 kHz.

    The resulting signal contains approximately one-quarter
    as many samples while preserving its recording duration.
    """

    # Our preprocessing pipeline expects a one-dimensional
    # vibration signal, not a matrix or multiple channels.
    if signal.ndim != 1:
        raise ValueError("Expected a one-dimensional signal")

    # Reject invalid measurements before signal processing.
    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal contains NaN or infinite values")

    # Reduce the sampling rate by a factor of four.
    # SciPy applies an anti-aliasing FIR filter during resampling.
    return resample_poly(signal, up=1, down=4)

def create_windows(
    signal: np.ndarray, window_size: int = 1024
    ) -> np.ndarray:
    """
    Divide a 1D signal into non-overlapping windows.

    Discard any remaining samples that cannot form
    a complete window.
    """

    # Windowing expects a single vibration signal.
    if signal.ndim != 1:
        raise ValueError("Expected a one-dimensional signal")

    if window_size <= 0:
        raise ValueError("Window size must be positive")

    # Determine how many complete windows fit into the recording.
    num_windows = signal.size // window_size

    # Remove the incomplete portion at the end.
    trimmed = signal[: num_windows * window_size]

    # Convert the 1D signal into a matrix:
    # rows = individual windows, columns = vibration samples.
    return trimmed.reshape(num_windows, window_size)
