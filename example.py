# External libraries
import cv2
import numpy as np

# Own libraries
from src import heartrate_estimation
from src import signal_processing
from src import video_io
from src import visualization


def load_face() -> tuple[cv2.VideoCapture, str]:
    """Load face example with a tracked moving roi."""

    # load raw video with face
    raw_video = cv2.VideoCapture("/Users/thien/Documents/Development/HRmonitor/data/raw/face.MOV")

    # extract tracked ROI and save to files
    video_io.save_tracked_roi(raw_video, "data/processed/forehead_roi.avi")

    # load ROI into memory
    roi_video = cv2.VideoCapture("data/processed/forehead_roi.avi")

    return roi_video, "face"


def load_wrist() -> tuple[cv2.VideoCapture, str]:
    """Load wrist example with a static roi."""

    # load raw video with frist
    raw_video = cv2.VideoCapture("/Users/thien/Documents/Development/HRmonitor/data/raw/wrist.MOV")

    # extract static ROI and save to files
    video_io.save_static_roi_video(
        raw_video,
        "data/processed/wrist_roi.avi",
        450,
        750,
        150,
        150
    )

    # load ROI into memory
    roi_video = cv2.VideoCapture("data/processed/wrist_roi.avi")

    return roi_video, "wrist"


if __name__ == "__main__":
    # Change for desired example: Wrist (static roi) or Face (tracked roi)
    # Set step_size for sliding window estimate for proper visualization
    roi, region = load_face()
    step_size = 1

    # extract RGB signal
    rgb_signals, fps = signal_processing.extract_rgb_signals(roi)

    # apply normalization, bandpass filtering and detrending
    rgb_signals = signal_processing.preprocess_rgb_signals(rgb_signals, fps, 0.7, 3.0)
    np.savetxt(f"./data/signals/{region}/rgb_signals.csv", rgb_signals, delimiter=",")

    # extract individual channels and calculate heartbeat and extract peak indices
    channels = ["red", "green", "blue"]
    signals = {}
    heart_rates = {}
    peaks = {}
    for i, channel in enumerate(channels):
        signals[channel] = rgb_signals[:, i]

    for channel, signal in signals.items():
        np.savetxt(f"./data/signals/{region}/{channel}.csv", signal, delimiter=",")
        heart_rates[channel], peaks[channel] = heartrate_estimation.estimate_hr_peaks_sliding(
            signal,
            fps=30,
            step_seconds=step_size,
            window_seconds=10
        )
        # heart_rates[channel], peaks[channel] = heartrate_estimation.estimate_hr_peaks(signal, fps=30)
        np.savetxt(f"./data/results/{region}/hr_{channel}.csv", heart_rates[channel], delimiter=",")

    # visualize signal along with detected peaks, visualize heart rate estimates for sliding window estimate over time
    visualization.plot_rgb_signals_separate(rgb_signals, 30, "RGB Signals")

    for channel in channels:
        visualization.plot_signal_with_peaks(
            signal=signals[channel],
            peak_indices=peaks[channel],
            fps=30,
            title=f"{channel} channel with detected peaks",
            color=f"{channel}"
        )
        visualization.plot_sliding_window_hr(
            heart_rates[channel],
            step_size=step_size,
            window_size=10
        )
