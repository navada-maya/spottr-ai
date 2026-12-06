"""Pose estimation on every frame with MediaPipe Pose Landmarker, plus smoothing."""
import os
import urllib.request

import cv2
import numpy as np
from scipy.signal import savgol_filter

MODEL_URLS = {
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
}
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def ensure_model(variant="full"):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, f"pose_landmarker_{variant}.task")
    if not os.path.exists(path):
        print(f"Downloading pose model ({variant})...")
        urllib.request.urlretrieve(MODEL_URLS[variant], path)
    return path


def read_video(path, max_height=1280):
    """Return frames (list of BGR arrays), fps and the scale applied."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps < 1 or fps > 480:
        fps = 30.0
    frames, scale, stamps = [], 1.0, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        stamps.append(cap.get(cv2.CAP_PROP_POS_MSEC))
        h, w = frame.shape[:2]
        if h > max_height:
            scale = max_height / h
            frame = cv2.resize(frame, (int(round(w * scale / 2) * 2), max_height), interpolation=cv2.INTER_AREA)
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError("Video has no readable frames")
    # phones record variable frame rate: use the real timestamps, not the header value
    st = np.array(stamps, dtype=float)
    if len(st) > 10 and np.all(np.isfinite(st)) and st[-1] > st[0]:
        real = (len(st) - 1) * 1000.0 / (st[-1] - st[0])
        if 1 < real < 480 and abs(real - fps) / fps > 0.03:
            fps = real
    return frames, fps, scale


def is_dark(frames, sample=10):
    idx = np.linspace(0, len(frames) - 1, min(sample, len(frames))).astype(int)
    lum = [cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY).mean() for i in idx]
    return float(np.mean(lum)) < 85


def enhance(frame):
    """Brighten dark gym footage: CLAHE on lightness + mild gamma."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    lut = np.array([((i / 255.0) ** 0.8) * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(out, lut)


def _pose_box(p):
    ok = p[:, 3] > 0.3
    if ok.sum() < 6:
        return None
    xs, ys = p[ok, 0], p[ok, 1]
    return (xs.min(), ys.min(), xs.max(), ys.max())


def _center(p):
    c = p[[11, 12, 23, 24], :2]
    return np.nanmean(c, axis=0)


def run_pose(frames, fps, variant="full", max_people=3):
    """Return landmarks (T, 33, 4): x_px, y_px, z, visibility for THE LIFTER. NaN where not found.

    Detects up to `max_people` per frame and follows one person: starts with the
    biggest, most visible person and then keeps the pose closest to where the
    lifter was, so a spotter or someone walking behind never takes over.
    """
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=ensure_model(variant)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=max_people,
        min_pose_detection_confidence=0.4,
        min_pose_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    T = len(frames)
    cands = []
    with vision.PoseLandmarker.create_from_options(options) as lm:
        for i, frame in enumerate(frames):
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = lm.detect_for_video(img, int(round(i * 1000.0 / fps)))
            people = []
            for pl in (res.pose_landmarks or []):
                arr = np.array([(p.x * w, p.y * h, p.z * w,
                                 p.visibility if p.visibility is not None else 1.0) for p in pl], dtype=np.float64)
                people.append(arr)
            cands.append(people)
    return _follow_lifter(cands, T)


def _follow_lifter(cands, T):
    out = np.full((T, 33, 4), np.nan)

    def size(p):
        b = _pose_box(p)
        return 0 if b is None else (b[3] - b[1]) * float(np.mean(p[:, 3]))

    # who is the lifter? the person who is biggest/most visible most often
    best_size = [max((size(p) for p in ps), default=0) for ps in cands]
    if not any(best_size):
        return out
    start = int(np.argmax(best_size))
    prev = max(cands[start], key=size)
    prev_c, prev_h = _center(prev), (_pose_box(prev)[3] - _pose_box(prev)[1])
    out[start] = prev
    for direction in (1, -1):
        c, hgt = prev_c.copy(), prev_h
        missing = 0
        rng = range(start + 1, T) if direction == 1 else range(start - 1, -1, -1)
        for i in rng:
            best, bd = None, 1e9
            for p in cands[i]:
                b = _pose_box(p)
                if b is None:
                    continue
                d = np.linalg.norm(_center(p) - c)
                if d < bd:
                    best, bd = p, d
            limit = 0.45 * hgt * (1 + 0.15 * missing)
            if best is not None and bd < limit:
                out[i] = best
                c = 0.7 * _center(best) + 0.3 * c
                b = _pose_box(best)
                hgt = 0.8 * hgt + 0.2 * (b[3] - b[1])
                missing = 0
            else:
                missing += 1
    return out


def smooth_landmarks(lms, fps, min_vis=0.5, max_gap_s=0.3):
    """Drop low-confidence points, fill short gaps, Savitzky-Golay smooth.

    Returns (smoothed, confident_mask) where confident_mask[t, j] says the raw
    point was detected with visibility >= min_vis.
    """
    T = lms.shape[0]
    sm = lms.copy()
    conf = (lms[:, :, 3] >= min_vis) & ~np.isnan(lms[:, :, 0])
    max_gap = max(1, int(max_gap_s * fps))
    win = max(5, int(fps * 0.2) | 1)  # odd window ~0.2 s
    t = np.arange(T)
    for j in range(33):
        for d in range(3):
            y = lms[:, j, d].copy()
            y[~conf[:, j]] = np.nan
            good = ~np.isnan(y)
            if good.sum() < 3:
                sm[:, j, d] = np.nan
                continue
            filled = np.interp(t, t[good], y[good])
            # leave long gaps empty rather than inventing values
            gap_mask = _long_gaps(good, max_gap)
            if len(filled) >= win:
                filled = savgol_filter(filled, win, 2)
            filled[gap_mask] = np.nan
            sm[:, j, d] = filled
    return sm, conf


def _long_gaps(good, max_gap):
    mask = np.zeros_like(good, dtype=bool)
    T = len(good)
    i = 0
    while i < T:
        if not good[i]:
            j = i
            while j < T and not good[j]:
                j += 1
            edge = i == 0 or j == T
            if (j - i) > max_gap or edge:
                mask[i:j] = True
            i = j
        else:
            i += 1
    return mask
