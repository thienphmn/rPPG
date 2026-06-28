import cv2
import mediapipe as mp
from src import roi_extraction


def display_video(
        cap: cv2.VideoCapture,
        x: int = None,
        y: int = None,
        width: int = None,
        height: int = None,
        face_landmarks: bool = False,
) -> None:
    """
    Display frames from an OpenCV VideoCapture until the stream ends or the user
    presses 'q'. Optionally draws a rectangular ROI on each frame.

    Parameters
    ----------
    cap : cv2.VideoCapture
        An already-opened OpenCV VideoCapture (file, camera, etc.).
    x : int | None, optional
        X coordinate (column) of the top-left corner of the ROI. If any of
        x, y, width, height is None or falsy, no ROI is drawn. (default: None)
    y : int | None, optional
        Y coordinate (row) of the top-left corner of the ROI. (default: None)
    width : int | None, optional
        Width of the ROI in pixels. (default: None)
    height : int | None, optional
        Height of the ROI in pixels. (default: None)
    face_landmarks: bool, optional
        Set to true if the goal is to visualize landmark mask. (default: False)
    """
    # End video stream when no more frames are available
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("End of video or cannot read frame.")
            break

        if x and y and width and height:
            cv2.rectangle(
                frame,
                (x, y),
                (x + width, y + height),
                (0, 0, 255),  # red in BGR
                2  # line thickness
            )

        # Display facial landmarks when available
        if face_landmarks:
            with mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5
            ) as face_mesh:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = face_mesh.process(rgb_frame)
                face_landmarks = result.multi_face_landmarks[0]
                frame = roi_extraction.draw_landmark_indices(frame, face_landmarks)

        cv2.imshow("Video Feed", frame)

        if cv2.waitKey(33) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def save_static_roi_video(cap: cv2.VideoCapture, output_path: str, x: int, y: int, width: int, height: int) -> None:
    """
    Save a fixed rectangular ROI from each frame of a VideoCapture to a new video file.

    Parameters
    ----------
    cap : cv2.VideoCapture
        An already-opened OpenCV VideoCapture
    output_path : str
        Path to the output video file to create
    x : int
        X coordinate (column) of the top-left corner of the ROI
    y : int
        Y coordinate (row) of the top-left corner of the ROI
    width : int
        Width of the ROI in pixels
    height : int
        Height of the ROI in pixels
    """

    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        roi = frame[y:y + height, x:x + width]
        out.write(roi)

    cap.release()
    out.release()
    cv2.destroyAllWindows()


def save_tracked_roi(cap: cv2.VideoCapture, output_path: str) -> None:
    """
    Track a face in a video and save the extracted forehead ROI as a new video.

    The function uses MediaPipe Face Mesh to detect facial landmarks in
    each frame and dynamically extracts a forehead region of interest (ROI)
    that follows the subject's head movements. The sequence of cropped
    forehead images is written to a separate video file of fixed dimensions,
    which can subsequently be used for remote photoplethysmography (rPPG)
    signal extraction and heart rate estimation.

    Parameters
    ----------
    cap : cv2.VideoCapture
        Already opened VideoCapture.

    output_path : str
        Path where the cropped ROI video will be saved.
    """

    roi_writer = None

    with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
    ) as face_mesh:

        while cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb_frame)

            if result.multi_face_landmarks:
                face_landmarks = result.multi_face_landmarks[0]

                forehead_roi, box = roi_extraction.extract_forehead_roi(frame, face_landmarks)
                x1, y1, x2, y2 = box

                # cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                # cv2.imshow("Video Feed", frame)

                if forehead_roi.size > 0:
                    if roi_writer is None:
                        roi_height, roi_width, _ = forehead_roi.shape
                        roi_writer = cv2.VideoWriter(
                            output_path,
                            cv2.VideoWriter_fourcc(*"XVID"),
                            cap.get(cv2.CAP_PROP_FPS),
                            (roi_width, roi_height)
                        )

                    forehead_roi_resized = cv2.resize(
                        forehead_roi,
                        (roi_width, roi_height)
                    )

                    roi_writer.write(forehead_roi_resized)

    cap.release()

    if roi_writer is not None:
        roi_writer.release()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    cap = cv2.VideoCapture("../data/raw/Atila.mov")
    # display_video(cap, 450, 750, 150, 150)
    display_video(cap, face_landmarks=True)
