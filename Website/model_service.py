"""Model loading, face detection, preprocessing and prediction."""
import threading
from pathlib import Path
import tensorflow as tf
import cv2
import numpy as np

import config

_model = None
_input_hw = None          # (height, width)
_fake_index = None
_single_output = False
_predict_lock = threading.Lock()
_face_lock = threading.Lock()
_face_cascade = None

_INTERP = {
    "bilinear": cv2.INTER_LINEAR,
    "nearest": cv2.INTER_NEAREST,
    "bicubic": cv2.INTER_CUBIC,
    "area": cv2.INTER_AREA,
}


class NoFaceError(Exception):
    pass


def _validate_config():
    problems = []
    if not config.MODEL_PATH:
        problems.append("MODEL_PATH is not set (config.py or env DEEPFAKE_MODEL_PATH)")
    ci = config.CLASS_INDICES
    if not isinstance(ci, dict):
        problems.append("CLASS_INDICES is not set")
    else:
        norm = {str(k).lower(): v for k, v in ci.items()}
        if set(norm) != {"fake", "real"} or sorted(norm.values()) != [0, 1]:
            problems.append('CLASS_INDICES must look like {"fake": 0, "real": 1}')
    if config.PREPROCESS not in ("xception", "rescale_255", "none"):
        problems.append('PREPROCESS must be "xception", "rescale_255" or "none"')
    if config.USE_FACE_CROP not in (True, False):
        problems.append("USE_FACE_CROP must be True or False")
    if config.USE_FACE_CROP and not isinstance(config.FACE_MARGIN, (int, float)):
        problems.append("FACE_MARGIN must be a number when USE_FACE_CROP is True")
    if config.RESIZE_INTERPOLATION not in _INTERP:
        problems.append("RESIZE_INTERPOLATION must be one of " + ", ".join(_INTERP))
    if config.NO_FACE_POLICY not in ("error", "full_frame"):
        problems.append('NO_FACE_POLICY must be "error" or "full_frame"')
    if config.VIDEO_AGGREGATION not in ("mean", "median"):
        problems.append('VIDEO_AGGREGATION must be "mean" or "median"')
    if problems:
        raise RuntimeError("Invalid configuration:\n  - " + "\n  - ".join(problems))


def load_model():
    """Called once when Flask starts. Keeps the model in memory."""
    global _model, _input_hw, _fake_index, _single_output, _face_cascade
    if _model is not None:
        return
    _validate_config()
    path = Path(config.MODEL_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    _model = tf.keras.models.load_model(str(path), compile=False)

    ishape = _model.input_shape
    if isinstance(ishape, list) or len(ishape) != 4 or ishape[1] is None or ishape[2] is None:
        raise RuntimeError(f"Unsupported model input shape: {ishape}")
    if ishape[3] != 3:
        raise RuntimeError(f"Model expects {ishape[3]} channels; this app feeds RGB (3).")
    _input_hw = (int(ishape[1]), int(ishape[2]))

    units = int(_model.output_shape[-1])
    norm = {str(k).lower(): int(v) for k, v in config.CLASS_INDICES.items()}
    _fake_index = norm["fake"]
    if units == 1:
        _single_output = True
    elif units == 2:
        _single_output = False
    else:
        raise RuntimeError(f"Unsupported model output size: {units} (expected 1 or 2).")

    if config.USE_FACE_CROP:
        _face_cascade = cv2.CascadeClassifier(
            str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
        if _face_cascade.empty():
            raise RuntimeError("Could not load OpenCV face detector.")

    # warm-up so the first request is not slow
    _model.predict(np.zeros((1, *_input_hw, 3), dtype="float32"), verbose=0)


def model_info():
    return {"input_size": list(_input_hw), "outputs": 1 if _single_output else 2}


def detect_face_box(rgb):
    """Return (x1, y1, x2, y2) of the largest face, or None."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    with _face_lock:
        faces = _face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    m = float(config.FACE_MARGIN)
    H, W = rgb.shape[:2]
    x1 = max(0, int(round(x - m * w)))
    y1 = max(0, int(round(y - m * h)))
    x2 = min(W, int(round(x + w + m * w)))
    y2 = min(H, int(round(y + h + m * h)))
    return x1, y1, x2, y2


def _resize(rgb):
    h, w = _input_hw
    return cv2.resize(rgb, (w, h), interpolation=_INTERP[config.RESIZE_INTERPOLATION])


def _scale(batch_uint8):
    x = batch_uint8.astype("float32")
    if config.PREPROCESS == "xception":
        return x / 127.5 - 1.0          # identical to keras xception preprocess_input
    if config.PREPROCESS == "rescale_255":
        return x / 255.0
    return x


def _fake_probabilities(batch):
    with _predict_lock:
        out = np.asarray(_model.predict(_scale(batch), verbose=0, batch_size=16))
    if _single_output:
        p1 = out.reshape(-1).astype("float64")          # P(class index 1)
        return p1 if _fake_index == 1 else 1.0 - p1
    return out[:, _fake_index].astype("float64")


def prepare_input(rgb, is_video_frame=False):
    """
    Returns (model_ready_uint8_or_None, face_found, crop_for_display).
    Applies face crop (if training used it) and resize.
    """
    if not config.USE_FACE_CROP:
        crop = rgb
        return _resize(crop), None, crop
    box = detect_face_box(rgb)
    if box is None:
        if is_video_frame or config.NO_FACE_POLICY == "error":
            return None, False, None
        return _resize(rgb), False, rgb
    x1, y1, x2, y2 = box
    crop = rgb[y1:y2, x1:x2]
    return _resize(crop), True, crop


def analyse_frames(frames_rgb, is_video):
    """
    frames_rgb: list of HxWx3 uint8 RGB arrays.
    Returns list of dicts: {used, face_found, fake_probability, crop}
    """
    prepared, results = [], []
    for f in frames_rgb:
        arr, found, crop = prepare_input(f, is_video_frame=is_video)
        results.append({"used": arr is not None, "face_found": found,
                        "fake_probability": None, "crop": crop})
        if arr is not None:
            prepared.append(arr)
    if prepared:
        probs = _fake_probabilities(np.stack(prepared))
        k = 0
        for r in results:
            if r["used"]:
                r["fake_probability"] = float(probs[k])
                k += 1
    return results


def decide(probabilities, is_video):
    """Aggregate fake probabilities -> final label and scores."""
    arr = np.asarray(probabilities, dtype="float64")
    if is_video and config.VIDEO_AGGREGATION == "median":
        fake_p = float(np.median(arr))
    else:
        fake_p = float(arr.mean())
    is_fake = fake_p >= config.DECISION_THRESHOLD
    label = "Fake" if is_fake else "Real"
    confidence = fake_p if is_fake else 1.0 - fake_p
    return {
        "label": label,
        "fake_probability": fake_p,
        "real_probability": 1.0 - fake_p,
        "confidence": confidence,
        "threshold": config.DECISION_THRESHOLD,
    }
