"""
Forensic analysis: noise level, noise match, compression (ELA), metadata,
ELA heat map and noise visualisation.

These are real calculations (a Python port of the reference page's
algorithms). They are supporting evidence only; the Real/Fake verdict
comes exclusively from the Xception model.
"""
import base64
import io
import re

import numpy as np
from PIL import Image

import config

GRID = 4
_TOOL_RE = re.compile(
    rb"Midjourney|DALL.?E|Stable Diffusion|Firefly|Photoshop|GIMP|Lightroom|Canva|ComfyUI|Adobe",
    re.I)


def _clamp(v):
    return float(min(1.0, max(0.0, v)))


def _b64(img, fmt="PNG", **kw):
    buf = io.BytesIO()
    img.save(buf, fmt, **kw)
    mime = "image/png" if fmt == "PNG" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _grab(rgb, max_side):
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(w, h))
    if s < 1.0:
        img = Image.fromarray(rgb).resize(
            (max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.BILINEAR)
        return np.asarray(img)
    return rgb


def _block_ids(h, w, y0=0, y1=None, x0=0, x1=None):
    y1 = h if y1 is None else y1
    x1 = w if x1 is None else x1
    by = (np.arange(y0, y1) * GRID) // h
    bx = (np.arange(x0, x1) * GRID) // w
    return (by[:, None] * GRID + bx[None, :]).ravel()


def _noise(rgb):
    """Laplacian noise statistics + residual map. Returns (mean, cv, residual)."""
    a = rgb.astype(np.float64)
    Y = 0.3 * a[..., 0] + 0.59 * a[..., 1] + 0.11 * a[..., 2]
    h, w = Y.shape
    full = np.zeros((h, w))
    if h < 3 or w < 3:
        return 0.0, 0.0, full
    lap = np.abs(4 * Y[1:-1, 1:-1] - Y[1:-1, :-2] - Y[1:-1, 2:] - Y[:-2, 1:-1] - Y[2:, 1:-1])
    full[1:-1, 1:-1] = lap
    ids = _block_ids(h, w, 1, h - 1, 1, w - 1)
    sums = np.bincount(ids, weights=lap.ravel(), minlength=GRID * GRID)
    cnt = np.bincount(ids, minlength=GRID * GRID)
    m = sums / np.maximum(1, cnt)
    mean = float(m.mean())
    sd = float(m.std())
    return mean, (sd / mean if mean else 0.0), full


def _noise_map(residual):
    scale = np.percentile(residual, 99) or 1.0
    v = np.clip(residual / scale, 0, 1) * 255
    rgb = np.stack([v * 0.15, v * 0.85, v * 0.75], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb)


def _ela(rgb):
    """Recompress at JPEG q=90 and compare. Returns (mean, cv, heat-map image)."""
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=90)
    buf.seek(0)
    re_ = np.asarray(Image.open(buf).convert("RGB")).astype(np.float64)
    df = np.abs(re_ - rgb.astype(np.float64)).mean(axis=2)
    h, w = df.shape
    ids = _block_ids(h, w)
    sums = np.bincount(ids, weights=df.ravel(), minlength=GRID * GRID)
    cnt = np.bincount(ids, minlength=GRID * GRID)
    m = sums / np.maximum(1, cnt)
    mean = float(df.mean())
    sd = float(m.std())
    v = np.minimum(255, df * 18)
    heat = np.stack([v, v * 0.45, v * 0.15], axis=-1).astype(np.uint8)
    return mean, (sd / mean if mean else 0.0), Image.fromarray(heat)


def _metadata_scan(raw_chunks, is_jpeg_without_exif_penalty):
    blob = b"".join(raw_chunks)
    hit = _TOOL_RE.search(blob)
    tool = hit.group(0).decode("latin1") if hit else None
    exif = (b"Exif\x00\x00" in blob) or (b"<x:xmpmeta" in blob)
    if tool:
        v = 1.0
    elif is_jpeg_without_exif_penalty and not exif:
        v = 0.45
    else:
        v = 0.1
    return tool, exif, v


def _signal(key, name, value, text, measure=None):
    d = {"key": key, "name": name, "value": round(_clamp(value), 4), "text": text}
    if measure:
        d["measure"] = measure
    return d


def analyse_image(raw_bytes, rgb, is_jpeg):
    g = _grab(rgb, config.FORENSIC_MAX_SIDE_IMAGE)
    n_mean, n_cv, residual = _noise(g)
    e_mean, e_cv, heat = _ela(g)
    head = raw_bytes[:300000]
    tool, exif, mt = _metadata_scan([head], is_jpeg)

    sm = _clamp((3.2 - n_mean) / 2.6)
    inc = _clamp((n_cv - 0.3) / 0.8)
    sp = _clamp((e_cv - 0.55) / 1.1)

    signals = [
        _signal("noise_level", "Noise level", sm,
                "Unusually smooth, like generated or heavily retouched images."
                if n_mean < 2 else "Sensor-style grain looks present.",
                f"mean residual {n_mean:.2f}"),
        _signal("noise_match", "Noise match", inc,
                "Grain differs a lot between regions." if inc > 0.5
                else "Grain is fairly even across the image.",
                f"block variation {n_cv:.2f}"),
        _signal("compression", "Compression", sp,
                "Some regions recompress differently from the rest." if sp > 0.5
                else "Recompression looks consistent.",
                f"ELA mean {e_mean:.2f}, variation {e_cv:.2f}"),
        _signal("metadata", "Metadata", mt,
                f"Mentions {tool} in the file data." if tool
                else ("Camera data present." if exif else "No camera data found.")),
    ]
    maps = [
        {"label": "Compression heat map (ELA). Bright = differs more", "image": _b64(heat)},
        {"label": "Noise visualisation. Bright = stronger residual", "image": _b64(_noise_map(residual))},
    ]
    return {"signals": signals, "maps": maps, "frames": []}


def analyse_video(frames_rgb, raw_chunks, frame_model_probs):
    """
    frames_rgb: all sampled frames (RGB uint8).
    frame_model_probs: per-frame model fake probability or None (same length).
    """
    n = len(frames_rgb)
    k = min(config.FORENSIC_VIDEO_FRAMES, n)
    idx = sorted({int((i + 0.5) * n / k) for i in range(k)})
    stats, elas, heats, residuals = [], [], [], []
    for i in idx:
        g = _grab(frames_rgb[i], config.FORENSIC_MAX_SIDE_VIDEO)
        nm, ncv, res = _noise(g)
        em, ecv, heat = _ela(g)
        stats.append((nm, ncv))
        elas.append(ecv)
        heats.append(heat)
        residuals.append(res)

    mean_noise = float(np.mean([s[0] for s in stats]))
    mean_cv = float(np.mean([s[1] for s in stats]))
    mu = mean_noise
    sd = float(np.sqrt(np.mean([(s[0] - mu) ** 2 for s in stats])))
    sm = _clamp((3.2 - mean_noise) / 2.6)
    inc = _clamp((mean_cv - 0.3) / 0.8)
    sp = _clamp((float(np.mean(elas)) - 0.55) / 1.1)
    tf = _clamp(((sd / mu) - 0.12) / 0.35 if mu else 0.0)
    tool, _exif, mt = _metadata_scan(raw_chunks, False)

    signals = [
        _signal("noise_level", "Noise level", sm,
                f"Average grain across {len(idx)} sampled frames.", f"mean residual {mean_noise:.2f}"),
        _signal("noise_match", "Noise match", inc,
                "Grain differs a lot between regions inside frames." if inc > 0.5
                else "Grain is fairly even inside frames.", f"block variation {mean_cv:.2f}"),
        _signal("compression", "Compression", sp,
                "Some regions recompress differently from the rest." if sp > 0.5
                else "Recompression looks consistent.", f"ELA variation {float(np.mean(elas)):.2f}"),
        _signal("metadata", "Metadata", mt,
                f"Mentions {tool} in the file data." if tool
                else "No editing-tool signature found in the file data."),
        _signal("flicker", "Frame flicker", tf,
                "Grain jumps between frames more than expected." if tf > 0.5
                else "Grain stays steady from frame to frame.",
                f"frame-to-frame variation {(sd / mu if mu else 0):.2f}"),
    ]

    mid = len(idx) // 2
    maps = [
        {"label": f"Compression heat map (ELA), sampled frame {mid + 1}", "image": _b64(heats[mid])},
        {"label": f"Noise visualisation, sampled frame {mid + 1}", "image": _b64(_noise_map(residuals[mid]))},
    ]
    thumbs = []
    for j, i in enumerate(idx):
        t = _grab(frames_rgb[i], 160)
        thumbs.append({
            "label": f"Frame {j + 1}",
            "image": _b64(Image.fromarray(t), "JPEG", quality=80),
            "fake_probability": frame_model_probs[i] if frame_model_probs else None,
        })
    return {"signals": signals, "maps": maps, "frames": thumbs}
