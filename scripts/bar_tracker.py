"""Bar / implement tracking and pixel-to-metre scale.

Default: the bar position is approximated from the body (hands for bench,
deadlift and bar work; shoulders for the back squat). For a true bar-path
trace, seed a point on the barbell end/plate centre with --bar-seed X,Y and an
OpenCV CSRT tracker follows it.
"""
import cv2
import numpy as np

PLATE_DIAMETER_M = 0.45  # standard 20/25 kg bumper / calibrated plate


def proxy_bar(df, proxy):
    return np.stack([df[f"{proxy}_x"].to_numpy(), df[f"{proxy}_y"].to_numpy()], axis=1)


def _make_csrt():
    for factory in (lambda: cv2.TrackerCSRT_create(),
                    lambda: cv2.TrackerCSRT.create(),
                    lambda: cv2.legacy.TrackerCSRT_create()):
        try:
            return factory()
        except Exception:
            continue
    return None


def track_seed(frames, seed_xy, box=60):
    """Track a user-seeded point (on the first frame) through the clip. NaN where lost."""
    T = len(frames)
    out = np.full((T, 2), np.nan)
    tracker = _make_csrt()
    if tracker is None:
        return None
    x, y = seed_xy
    h, w = frames[0].shape[:2]
    bx = int(np.clip(x - box / 2, 0, w - box))
    by = int(np.clip(y - box / 2, 0, h - box))
    tracker.init(frames[0], (bx, by, box, box))
    out[0] = (x, y)
    for i in range(1, T):
        ok, bb = tracker.update(frames[i])
        if ok:
            out[i] = (bb[0] + bb[2] / 2, bb[1] + bb[3] / 2)
    return out


def detect_plate_scale(frames, body_height_px=None, samples=12):
    """Find the large plate with a Hough circle search and return metres per pixel.

    Only trusted when the detected diameter is consistent across frames and
    plausibly sized relative to the lifter. Returns (m_per_px, diameter_px) or (None, None).
    """
    T = len(frames)
    idx = np.linspace(0, T - 1, min(samples, T)).astype(int)
    diam = []
    for i in idx:
        g = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        g = cv2.medianBlur(g, 5)
        h = g.shape[0]
        circles = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=h / 4,
                                   param1=120, param2=60,
                                   minRadius=int(h * 0.05), maxRadius=int(h * 0.30))
        if circles is not None:
            diam.append(2 * float(np.max(circles[0, :, 2])))
    if len(diam) < max(3, len(idx) // 2):
        return None, None
    d = float(np.median(diam))
    if np.std(diam) / d > 0.12:
        return None, None
    if body_height_px and not (0.15 < d / body_height_px < 0.45):
        return None, None
    return PLATE_DIAMETER_M / d, d


def auto_plate(frames, body_height_px=None, search_frames=8):
    """Find the biggest plate on the first frames; return ((x, y) on frame 0, diameter_px) or (None, None).

    Used to seed the bar tracker automatically and as a 45 cm ruler.
    """
    best = []
    for i in range(min(search_frames, len(frames))):
        g = cv2.medianBlur(cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY), 5)
        h = g.shape[0]
        c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=h / 4, param1=120, param2=60,
                             minRadius=int(h * 0.05), maxRadius=int(h * 0.30))
        if c is None:
            continue
        c = c[0]
        if body_height_px:
            ok = (2 * c[:, 2] / body_height_px > 0.15) & (2 * c[:, 2] / body_height_px < 0.5)
            c = c[ok]
        # plates sit low in the frame (on the floor, on the bar)
        c = c[c[:, 1] > h * 0.35]
        if len(c):
            best.append(c[np.argmax(c[:, 2])])
    if len(best) < max(2, min(search_frames, len(frames)) // 2):
        return None, None
    best = np.array(best)
    med = np.median(best, axis=0)
    if np.median(np.abs(best[:, 2] - med[2])) / med[2] > 0.1:
        return None, None
    return (float(best[0, 0]), float(best[0, 1])), float(2 * med[2])


def height_scale(lms, height_cm):
    """Metres per pixel from the lifter's height.

    Shoulder->hip->knee->ankle segment lengths sum to ~0.78 x standing height
    (Drillis & Contini anthropometry). Uses the 90th percentile of the summed
    2D lengths so frames where segments point at the camera don't shrink it.
    """
    def seg(a, b):
        return np.linalg.norm(lms[:, a, :2] - lms[:, b, :2], axis=1)
    tot = []
    for s in (0, 1):
        tot.append(seg(11 + s, 23 + s) + seg(23 + s, 25 + s) + seg(25 + s, 27 + s))
    tot = np.nanmax(np.vstack(tot), axis=0)
    if np.all(np.isnan(tot)):
        return None
    px = np.nanpercentile(tot, 90)
    return (0.78 * height_cm / 100.0) / px if px > 0 else None
