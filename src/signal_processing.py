import cv2
import numpy as np
from scipy.signal import butter, filtfilt


def extract_rgb_signals(cap: cv2.VideoCapture) -> tuple[np.ndarray, float]:
    """
    Extract mean RGB values from each frame of a video.

    Parameters
    ----------
    cap : cv2.VideoCapture
        An opened VideoCapture object.

    Returns
    -------
    rgb_signals : np.ndarray
        Array of shape (num_frames, 3), containing mean R, G, B values per frame.
    fps : float
        Frame rate of the video.
    """
    fps = cap.get(cv2.CAP_PROP_FPS)
    rgb_values = []

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            break

        # Calculate mean color channel values over height and width of frame dimensions
        mean_bgr = np.mean(frame, axis=(0, 1))
        mean_rgb = mean_bgr[::-1]
        rgb_values.append(mean_rgb)

    cap.release()

    return np.array(rgb_values), fps


def _normalize_signal(signal: np.ndarray) -> np.ndarray:
    """
    Normalize signal to zero mean and unit standard deviation.
    """
    return (signal - np.mean(signal)) / np.std(signal)


def _bandpass_filter(
        signal: np.ndarray,
        fps: float,
        low: float = 0.8,
        high: float = 3.5,
        order: int = 4
) -> np.ndarray:
    """
    Bandpass-filter a signal in the typical heart-rate range.

    Parameters
    ----------
    signal : np.ndarray
        One-dimensional input signal.
    fps : float
        Sampling frequency in Hz.
    low : float
        Lower cutoff frequency in Hz.
    high : float
        Upper cutoff frequency in Hz.
    order : int
        Butterworth filter order.

    Returns
    -------
    np.ndarray
        Filtered signal.
    """
    # nyquist always equivalent to half the sampling rate, gives filter a time dimension
    nyquist = 0.5 * fps

    # defining frequencies beyond which to supress
    low_cutoff = low / nyquist
    high_cutoff = high / nyquist

    b, a = butter(order, [low_cutoff, high_cutoff], btype="band")
    return filtfilt(b, a, signal)


def preprocess_rgb_signals(
        rgb_signals: np.ndarray,
        fps: float,
        low: float = 0.7,
        high: float = 3.0,
        order: int = 4
) -> np.ndarray:
    """
    Normalize, detrend, and bandpass-filter all RGB channels.

    Parameters
    ----------
    rgb_signals : np.ndarray
        Array of shape (n_frames, 3), containing R, G, B values.
    fps : float
        Sampling frequency in Hz.
    low : float
        Lower cutoff frequency in Hz.
    high : float
        Upper cutoff frequency in Hz.
    order : int
        Butterworth filter order.

    Returns
    -------
    np.ndarray
        Preprocessed RGB signals with shape (n_frames, 3).
    """
    processed = np.zeros_like(rgb_signals, dtype=float)

    # process each channel individually
    for channel in range(3):
        signal = rgb_signals[:, channel]

        signal = _bandpass_filter(signal, fps, low, high, order)
        signal = _normalize_signal(signal)

        processed[:, channel] = signal

    return processed


if __name__ == "__main__":
    capture = cv2.VideoCapture("../data/processed/forehead_roi.avi")
    signals, fps = extract_rgb_signals(capture)

    from src import visualization
    signals = preprocess_rgb_signals(signals, fps, 0.7, 3.0)
    visualization.plot_rgb_signals_separate(signals, fps)
    visualization.plot_rgb_signals(signals, fps)
