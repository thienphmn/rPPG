import numpy as np
import matplotlib.pyplot as plt


def _create_time_axis(signal: np.ndarray, fps: float) -> np.ndarray:
    """
    Create a time axis for a sampled signal.

    Parameters
    ----------
    signal : int
        Number of samples in the signal.
    fps : float
        Sampling frequency in Hz (frames per second).

    Returns
    -------
    np.ndarray
        Time vector in seconds.
    """
    n_samples = signal.shape[0]
    return np.array(np.arange(n_samples) / fps)


def plot_rgb_signals(rgb_signals: np.ndarray, fps: float, title: str = "RGB Signals") -> None:
    """
    Plot the mean RGB signals as time series.

    Parameters
    ----------
    rgb_signals : np.ndarray
        Array of shape (n_frames, 3) containing mean RGB values for each frame.
    fps : float
        Sampling frequency in Hz.
    title : str
        Title of the plot.
    """
    time = _create_time_axis(rgb_signals, fps)

    plt.figure(figsize=(12, 5))
    plt.plot(time, rgb_signals[:, 0], label="Red", color="red")
    plt.plot(time, rgb_signals[:, 1], label="Green", color="green")
    plt.plot(time, rgb_signals[:, 2], label="Blue", color="blue")

    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_rgb_signals_separate(
        rgb_signals: np.ndarray,
        fps: float,
        title: str = "RGB Signals"
) -> None:
    """
    Plot the RGB signals in three separate subplots.

    Parameters
    ----------
    rgb_signals : np.ndarray
        Array of shape (n_frames, 3) containing mean RGB values for each frame.
    fps : float
        Sampling frequency in Hz.
    title : str
        Figure title.
    """
    time = _create_time_axis(rgb_signals, fps)

    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(12, 8), sharex=True)

    channels = [
        ("Red", "red", 0),
        ("Green", "green", 1),
        ("Blue", "blue", 2)
    ]

    for ax, (name, color, idx) in zip(axes, channels):
        ax.plot(time, rgb_signals[:, idx], color=color)
        ax.set_ylabel("Amplitude")
        ax.set_title(name)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle(title)

    plt.tight_layout()
    plt.show()


def plot_signal_with_peaks(
        signal: np.ndarray,
        peak_indices: np.ndarray,
        fps: float,
        title: str = "Signal with Detected Peaks",
        color: str = "green"
) -> None:
    """
    Plot one signal and mark detected peak locations.

    Parameters
    ----------
    signal : np.ndarray
        One-dimensional signal array.
    peak_indices : np.ndarray
        One-dimensional array containing the indices of detected peaks.
    fps : float
        Sampling frequency in Hz.
    title : str, optional
        Figure title.
    color : str, optional
        Color of the signal line.
    """
    peak_indices = np.asarray(peak_indices, dtype=int)

    time = np.arange(signal.shape[0]) / fps

    plt.figure(figsize=(12, 4))

    plt.plot(time, signal, color=color, label="Signal")
    plt.scatter(
        time[peak_indices],
        signal[peak_indices],
        color="black",
        marker="x",
        s=70,
        label="Detected peaks",
        zorder=3
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right")

    plt.tight_layout()
    plt.show()


def plot_sliding_window_hr(
    hr_estimates: np.ndarray,
    step_size: float = 1.0,
    window_size: float = 10.0,
    title: str = "Sliding Window Heart Rate Estimation"
) -> None:
    """
    Plot heart rate estimates obtained with a sliding window.

    Parameters
    ----------
    hr_estimates : np.ndarray
        One-dimensional array containing the estimated heart rates in bpm.
        Values before the first valid estimate may be NaN.
    step_size : float, optional
        Time between consecutive estimates in seconds.
    window_size : float, optional
        Length of the sliding window in seconds.
    title : str, optional
        Figure title.
    """
    # Time at which each estimate is produced
    time = np.arange(len(hr_estimates)) * step_size

    plt.figure(figsize=(10, 4))

    plt.plot(
        time,
        hr_estimates,
        linewidth=2,
        label=f"{window_size:.0f} s window"
    )
    plt.axvline(
        window_size,
        color="black",
        linestyle="--",
        linewidth=1,
        label="First estimate available"
    )
    plt.xlabel("Recording time (s)")
    plt.ylabel("Estimated heart rate (bpm)")
    plt.title(title)

    plt.xlim(0, time[-1])
    plt.ylim(0, 100)
    plt.xlim(0, time[-1])
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    hr = np.loadtxt("/Users/thien/Documents/Development/HRmonitor/data/results/face/hr_green.csv", delimiter=",")
    print(np.nanmax(hr))
    print(np.nanmin(hr))