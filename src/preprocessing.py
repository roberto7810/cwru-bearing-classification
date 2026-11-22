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
