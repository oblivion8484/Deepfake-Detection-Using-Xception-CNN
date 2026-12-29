"""
Central configuration for the Flask backend.

Everything marked  >>> MANUAL <<<  must be filled in by you.
Values left as None are deliberately NOT guessed: the app refuses to start
until they are set, so a wrong assumption can never silently produce wrong
predictions.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


FRONTEND_DIR = BASE_DIR
MODEL_PATH = r"C:\Users\mehar malhotra\OneDrive\ドキュメント\vs idk\MINOR PROJECT\Model and Results\training_output\deepfake_xception.keras"

# >>> MANUAL 2: TRAINING CONTRACT

CLASS_INDICES = {"fake":1 ,"real":0}

PREPROCESS = "none"

USE_FACE_CROP = False


FACE_MARGIN = 0.0


RESIZE_INTERPOLATION = "bilinear"


DECISION_THRESHOLD = 0.6


NO_FACE_POLICY = "error"

VIDEO_FRAMES = 16            
VIDEO_AGGREGATION = "mean"   
VIDEO_MAX_SIDE = 1280        

FORENSIC_MAX_SIDE_IMAGE = 640
FORENSIC_MAX_SIDE_VIDEO = 480
FORENSIC_VIDEO_FRAMES = 8

# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------
MAX_UPLOAD_BYTES = 50 * 1024 * 1024   
HOST = "127.0.0.1"
PORT = 5000
