import numpy as np
from scipy.signal import butter, filtfilt


def bandpass_filter(signal: np.ndarray, lowcut: float = 0.5, highcut: float = 40.0, fs: int = 500, order: int = 4) -> np.ndarray:
    """Applies a zero-phase Butterworth bandpass filter to remove baseline wander and high-frequency noise."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, signal, axis=-1)


def normalize_leads(ecg_batch: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Z-score normalization per lead across the temporal dimension."""
    mean = np.mean(ecg_batch, axis=-1, keepdims=True)
    std = np.std(ecg_batch, axis=-1, keepdims=True)
    return (ecg_batch - mean) / (std + eps)
