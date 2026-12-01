from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2
from ultralytics import YOLO

from config import (
    CONFIDENCE_THRESHOLD,
    DEVICE,
    IMAGE_SIZE,
    IOU_THRESHOLD,
    MODEL_NAME,
    OUTPUT_DIR,
    OUTPUT_VIDEO_PATH,
    PERSON_CLASS_ID,
    SAVE_OUTPUT_VIDEO,
    SHOW_WINDOW,
    TRACKER_CONFIG,
    VIDEO_PATH,
    WINDOW_NAME,
)


def _get_person_count(result) -> int:
    """Return the number of person detections in one frame."""
    if result.boxes is None:
        return 0
    return len(result.boxes)


def _draw_status(frame, frame_number: int, person_count: int, elapsed: float) -> None:
    """Draw a small status panel without changing the model predictions."""
    fps = frame_number / elapsed if elapsed > 0 else 0.0
    cv2.rectangle(frame, (10, 10), (430, 92), (20, 20, 20), thickness=-1)
    cv2.putText(
        frame,
        "AquaGuard-AI | Detection + Tracking",
        (22, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"People detected: {person_count}   Processing FPS: {fps:.1f}",
        (22, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def run_tracking(
    video_path: Path = VIDEO_PATH,
    model_name: str = MODEL_NAME,
    show_window: bool = SHOW_WINDOW,
    save_output: bool = SAVE_OUTPUT_VIDEO,
) -> Optional[Path]:
    """Detect and track people in a video, then optionally save an annotated copy.

    This function performs person detection and visual tracking only. It does NOT
    diagnose drowning or determine whether a person is safe.
    """
    video_path = Path(video_path).resolve()

    if not video_path.is_file():
        raise FileNotFoundError(
            "Video file was not found. Expected it here:\n"
            f"{video_path}\n\n"
            "Copy your video to datasets/pool_videos/normal/pool_test.mp4, "
            "or update VIDEO_PATH in config.py."
        )

    print("[1/4] Loading YOLO model...")
    # YOLO11s weights are downloaded automatically by Ultralytics if missing.
    model = YOLO(model_name)

    print("[2/4] Opening video...")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            "OpenCV found the file but could not open/decode it. "
            "Try another MP4 file or check its codec."
        )

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0 or fps > 240:
        fps = 25.0

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise RuntimeError("Could not read the video's width and height.")

    writer = None
    output_path: Optional[Path] = None

    try:
        if save_output:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            output_path = OUTPUT_VIDEO_PATH
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(output_path), fourcc, fps, (width, height)
            )
            if not writer.isOpened():
                writer.release()
                writer = None
                raise RuntimeError(
                    "Could not create the output MP4. Check folder permissions "
                    "or disable SAVE_OUTPUT_VIDEO in config.py."
                )

        if show_window:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        print("[3/4] Running person detection and ByteTrack...")
        print("Press Q or ESC in the video window to stop.")
        print("The first run may take longer while model weights download.")

        frame_number = 0
        start_time = time.perf_counter()

        while True:
            success, frame = capture.read()
            if not success:
                break

            # persist=True keeps tracker state between consecutive frames.
            results = model.track(
                source=str(VIDEO_PATH),
                tracker="bytetrack.yaml",
                classes=[0],
                conf=0.20,
                imgsz=640,
                device=0,
                show=True,
                save=False,
                verbose=False
            )

            result = results[0]
            annotated = result.plot()
            person_count = _get_person_count(result)

            frame_number += 1
            elapsed = time.perf_counter() - start_time
            _draw_status(annotated, frame_number, person_count, elapsed)

            if writer is not None:
                writer.write(annotated)

            if show_window:
                cv2.imshow(WINDOW_NAME, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # Q or ESC
                    print("[INFO] Stopped by user.")
                    break

            if frame_number % 100 == 0:
                print(f"Processed {frame_number} frames...")

        print(f"[4/4] Finished. Processed {frame_number} frames.")
        if output_path is not None:
            print(f"Annotated video saved to: {output_path}")
        print(
            "NOTE: Detection/tracking output is experimental and is not a "
            "drowning diagnosis or a real-world safety system."
        )
        return output_path

    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()
