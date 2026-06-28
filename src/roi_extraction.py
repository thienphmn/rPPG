import cv2
import numpy as np


def _get_landmark_px(landmarks, index:int, frame_width:int, frame_height:int) -> tuple[int, int]:
    """
    Convert a normalized MediaPipe landmark coordinate into pixel coordinates.

    Parameters
    ----------
    landmarks :
        Sequence of MediaPipe landmarks.
    index : int
        Landmark index.
    frame_width : int
        Width of the image in pixels.
    frame_height : int
        Height of the image in pixels.

    Returns
    -------
    tuple[int, int]
        Pixel coordinates (x, y) of the selected landmark.
    """
    lm = landmarks[index]
    x = int(lm.x * frame_width)
    y = int(lm.y * frame_height)
    return x, y


def extract_forehead_roi(frame: np.ndarray, landmarks) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """
    Extract a forehead ROI using MediaPipe Face Mesh landmarks.

    The ROI is defined relative to the eyebrow and cheek landmarks and
    scales automatically with the detected face size.

    Parameters
    ----------
    frame : np.ndarray
        BGR image frame.
    landmarks :
        Face Mesh landmarks returned by MediaPipe.

    Returns
    -------
    tuple[np.ndarray, tuple[int, int, int, int]]
        roi :
            Cropped forehead image.
        box :
            Bounding box coordinates (x1, y1, x2, y2).
    """
    h, w, _ = frame.shape

    landmarks = landmarks.landmark

    # Get eyebrow landmarks
    left_eyebrow = _get_landmark_px(landmarks, 105, w, h)
    right_eyebrow = _get_landmark_px(landmarks, 334, w, h)

    # Get cheek landmarks
    left_cheek = _get_landmark_px(landmarks, 234, w, h)
    right_cheek = _get_landmark_px(landmarks, 454, w, h)

    # Approximate eyebrow height and face width
    eyebrow_y = min(left_eyebrow[1], right_eyebrow[1])
    face_width = abs(right_cheek[0] - left_cheek[0])

    # Forehead box dimensions
    roi_width = int(face_width * 0.35)
    roi_height = int(face_width * 0.25)

    center_x = int((left_eyebrow[0] + right_eyebrow[0]) / 2)

    x1 = center_x - roi_width // 2
    x2 = center_x + roi_width // 2

    # Place ROI above eyebrows
    y2 = eyebrow_y - int(0.03 * face_width)
    y1 = y2 - roi_height

    # Clamp to image boundaries
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)

    roi = frame[y1:y2, x1:x2]

    return roi, (x1, y1, x2, y2)


def draw_landmark_indices(frame, landmarks):
    """
    Draw all MediaPipe Face Mesh landmark indices on an image.

    This function is primarily intended for debugging and selecting
    suitable landmarks for ROI extraction.

    Parameters
    ----------
    frame : np.ndarray
        BGR image frame.
    landmarks :
        Face Mesh landmarks returned by MediaPipe.

    Returns
    -------
    np.ndarray
        Input frame with landmark points and indices drawn.
    """

    h, w, _ = frame.shape

    for idx, landmark in enumerate(landmarks.landmark):
        x = int(landmark.x * w)
        y = int(landmark.y * h)

        # Draw landmark point
        cv2.circle(
            frame,
            (x, y),
            radius=1,
            color=(0, 255, 0),
            thickness=-1
        )

        # Draw landmark index
        cv2.putText(frame,
                    str(idx),
                    (x + 2, y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.3,
                    (0, 0, 255),
                    1, cv2.LINE_AA)
    return frame


if __name__ == "__main__":
    pass

