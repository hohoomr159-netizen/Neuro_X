from pathlib import Path

# Project root (the folder containing this config.py file)
PROJECT_ROOT = Path(__file__).resolve().parent

# Input video: place your file here and keep this exact filename.
VIDEO_PATH = PROJECT_ROOT / "datasets" / "pool_videos" / "normal" / "pool_test.mp4"

# YOLO11 small is a stronger starting point than YOLO11 nano for small people.
# Ultralytics downloads this model automatically the first time it is used.

MODEL_NAME = "yolo11s.pt"

PERSON_CLASS_ID = 0

CONFIDENCE_THRESHOLD = 0.20
IOU_THRESHOLD = 0.50

# Reduce inference resolution
IMAGE_SIZE = 640

TRACKER_CONFIG = "bytetrack.yaml"

# Automatic device selection for now
DEVICE = 0

SHOW_WINDOW = True

# Disable saving temporarily to test speed
SAVE_OUTPUT_VIDEO = False

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_VIDEO_PATH = OUTPUT_DIR / "pool_test_tracked.mp4"
WINDOW_NAME = "AquaGuard-AI | Person Detection and Tracking"
