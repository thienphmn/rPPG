import scipy as sp
import numpy as np


def estimate_hr_peaks(
        signal: np.ndarray,
        fps: float
) -> tuple[list[float], list[int]]:
    """
    Estimate heart rate from peak locations.

    Returns
    -------
    tuple[float, list[int]]
        Estimated heart rate in bpm and detected peak indices.
    """
    # Set minimum interval for indices between detected peaks
    min_distance = int(fps * 0.6)
    peaks, _ = sp.signal.find_peaks(signal, distance=min_distance)

    # Calculate time intervals between peaks
    peak_intervals = np.diff(peaks) / fps
    mean_peak_interval = np.mean(peak_intervals)

    # Estimate heart rate
    hr = [float(60 / mean_peak_interval)]

    return hr, peaks


def estimate_hr_peaks_sliding(
        signal: np.ndarray,
        fps: float,
        window_seconds: float = 10.0,
        step_seconds: float = 1.0,
) -> tuple[list[float], list[int]]:
    """
    Estimate heart rate in sliding windows.

    Returns
    -------
    tuple[list[float], list[int]]
        Heart-rate estimates and detected peak indices.
    """
    # Parameters for sliding window
    window_size = int(window_seconds * fps)
    step_size = int(step_seconds * fps)

    # Minimum interval between detected peaks
    min_distance = int(0.6 * fps)

    # Begin hr_estimates list with nan values for estimates without sufficient window context
    n_initial_nan = int(window_seconds / step_seconds)
    hr_estimates = [np.nan] * n_initial_nan

    peak_indices = []

    # Core loop to advance context window extract peak indices & hr-estimates
    for start in range(0, len(signal) - window_size + 1, step_size):
        # Context window advancement
        end = start + window_size
        window = signal[start:end]

        peaks, _ = sp.signal.find_peaks(window, distance=min_distance)

        # Peak indices extraction
        peaks = peaks + start
        peaks_list = peaks.tolist()
        peak_indices.extend(peaks_list)

        # Heart rate estimation
        peak_intervals = np.diff(peaks) / fps
        mean_peak_interval = np.mean(peak_intervals)
        hr = float(60 / mean_peak_interval)
        hr_estimates.append(hr)

    return hr_estimates, np.unique(peak_indices).tolist()


if __name__ == "__main__":
    rgb_signals = np.loadtxt("../data/signals/wrist/rgb_signals.csv", delimiter=",")

    channels = ["red", "green", "blue"]
    signals = {}
    for i, channel in enumerate(channels):
        signals[channel] = rgb_signals[:, i]

    heartbeats, peaks = estimate_hr_peaks_sliding(signals["red"], fps=30)
    print(heartbeats)
    print(peaks)

    np.savetxt("test.csv", peaks, delimiter=",")
