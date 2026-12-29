"""Flask backend for the Deepfake Detection website."""
import os
import tempfile

import cv2
import numpy as np
from flask import Flask, jsonify, redirect, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError

import config
import forensics
import model_service

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_BYTES

# Load the model ONCE, when the server starts.
model_service.load_model()


# ------------------------- static pages ----------------
@app.get("/")
@app.get("/homerun.html")
def home():
    return send_from_directory(config.FRONTEND_DIR, "homerun.html")


@app.get("/index.html")
def legacy_index():
    return redirect("/homerun.html", code=301)


@app.get("/project.html")
def project():
    return send_from_directory(config.FRONTEND_DIR, "project.html")


@app.get("/css/<path:name>")
def css(name):
    return send_from_directory(config.FRONTEND_DIR / "css", name)


@app.get("/js/<path:name>")
def js(name):
    return send_from_directory(config.FRONTEND_DIR / "js", name)


# ------------------------- helpers ------------------------------------------
def _kind_from_magic(head):
    if head.startswith(b"\xff\xd8\xff"):
        return "image", "jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image", "png"
    if head[4:8] == b"ftyp":
        return "video", "mp4"
    return None, None


def _err(msg, code=400):
    return jsonify({"error": msg}), code


def _extract_frames(path):
    """Evenly sample config.VIDEO_FRAMES frames. Returns (frames_rgb, times_sec)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open the video.")
    want = config.VIDEO_FRAMES
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames, times = [], []

    def shrink(bgr):
        h, w = bgr.shape[:2]
        s = min(1.0, config.VIDEO_MAX_SIDE / max(h, w))
        if s < 1.0:
            bgr = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if total > 0:
        for i in range(want):
            pos = min(total - 1, int((i + 0.5) * total / want))
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            ok, bgr = cap.read()
            if ok and bgr is not None:
                frames.append(shrink(bgr))
                times.append(pos / fps if fps else 0.0)
    if not frames:                      # fallback: sequential read
        cap.release()
        cap = cv2.VideoCapture(path)
        buf, i = [], 0
        while len(buf) < 900:
            ok, bgr = cap.read()
            if not ok:
                break
            buf.append((i, shrink(bgr)))
            i += 1
        if buf:
            pick = sorted({int((j + 0.5) * len(buf) / want) for j in range(min(want, len(buf)))})
            for j in pick:
                frames.append(buf[j][1])
                times.append(buf[j][0] / fps if fps else 0.0)
    cap.release()
    if not frames:
        raise ValueError("No frames could be read from the video.")
    return frames, times


def _crop_preview(crop):
    img = Image.fromarray(crop)
    img.thumbnail((224, 224))
    return forensics._b64(img, "JPEG", quality=85)


# ------------------------- API ----------------------------------------------
@app.post("/api/analyze")
def analyze():
    up = request.files.get("file")
    if up is None or not up.filename:
        return _err("No file was uploaded.")
    raw = up.read()
    if not raw:
        return _err("The uploaded file is empty.")

    kind, sub = _kind_from_magic(raw[:16])
    ext = os.path.splitext(up.filename.lower())[1]
    if kind is None or ext not in (".jpg", ".jpeg", ".png", ".mp4"):
        return _err("Only JPG, PNG or MP4 files are supported.", 415)

    try:
        if kind == "image":
            return _analyze_image(raw, sub == "jpeg")
        return _analyze_video(raw)
    except model_service.NoFaceError as e:
        return _err(str(e), 422)
    except (UnidentifiedImageError, ValueError, OSError) as e:
        return _err(str(e) or "That file could not be read.", 422)


def _analyze_image(raw, is_jpeg):
    import io
    img = Image.open(io.BytesIO(raw))
    img.load()
    rgb = np.asarray(ImageOps.exif_transpose(img).convert("RGB"))

    res = model_service.analyse_frames([rgb], is_video=False)[0]
    if not res["used"]:
        return _err("No face was detected in this image. The model analyses faces only.", 422)

    decision = model_service.decide([res["fake_probability"]], False)
    decision.update({
        "media_type": "image",
        "faces_found": bool(res["face_found"]) if res["face_found"] is not None else None,
        "face_crop_used": bool(config.USE_FACE_CROP),
        "model_input": _crop_preview(res["crop"]),
    })
    return jsonify({"media_type": "image", "model": decision,
                    "forensics": forensics.analyse_image(raw, rgb, is_jpeg)})


def _analyze_video(raw):
    fd, path = tempfile.mkstemp(suffix=".mp4")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
        frames, times = _extract_frames(path)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

    results = model_service.analyse_frames(frames, is_video=True)
    used = [r for r in results if r["used"]]
    if not used:
        raise model_service.NoFaceError(
            "No face was detected in any sampled frame of this video.")

    per_frame = [r["fake_probability"] for r in results]
    decision = model_service.decide([r["fake_probability"] for r in used], True)
    decision.update({
        "media_type": "video",
        "frames_sampled": len(frames),
        "frames_scored": len(used),
        "fake_frame_ratio": sum(p >= config.DECISION_THRESHOLD for p in
                                [r["fake_probability"] for r in used]) / len(used),
        "face_crop_used": bool(config.USE_FACE_CROP),
        "model_input": _crop_preview(used[len(used) // 2]["crop"]),
    })
    chunks = [raw[:300000], raw[-300000:]]
    fx = forensics.analyse_video(frames, chunks, per_frame)
    return jsonify({"media_type": "video", "model": decision, "forensics": fx})


@app.errorhandler(413)
def too_large(_e):
    return _err("That file is over 50 MB.", 413)


@app.errorhandler(500)
def server_error(_e):
    return _err("Analysis failed on the server. Check the Flask console for details.", 500)


if __name__ == "__main__":
    # use_reloader=False so the model is loaded exactly once
    app.run(host=config.HOST, port=config.PORT, debug=False, use_reloader=False, threaded=True)
