"""Joint-angle maths, camera-view detection and per-frame metrics."""
import numpy as np
import pandas as pd

from lift_rules import (ANGLE_DEFS, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE,
                        L_ANKLE, R_ANKLE, L_HEEL, R_HEEL, L_FOOT, R_FOOT, L_WRIST, R_WRIST,
                        L_ELBOW, R_ELBOW, MOUTH_L, MOUTH_R, NOSE)


def angle3(a, b, c):
    """Interior angle ABC in degrees for arrays of shape (T, 2)."""
    ba = a - b
    bc = c - b
    dot = np.sum(ba * bc, axis=-1)
    norm = np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.clip(dot / norm, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def angle_to_vertical(top, bottom):
    """Angle of the segment bottom->top from vertical, in degrees (0 = upright)."""
    v = top - bottom
    with np.errstate(invalid="ignore"):
        return np.degrees(np.arctan2(np.abs(v[..., 0]), -v[..., 1]))


def mid(lms, a, b):
    return (lms[:, a, :2] + lms[:, b, :2]) / 2.0


def detect_view(lms):
    """Classify camera view from shoulder/hip width vs torso length."""
    sw = np.linalg.norm(lms[:, L_SHOULDER, :2] - lms[:, R_SHOULDER, :2], axis=1)
    hw = np.linalg.norm(lms[:, L_HIP, :2] - lms[:, R_HIP, :2], axis=1)
    torso = np.linalg.norm(mid(lms, L_SHOULDER, R_SHOULDER) - mid(lms, L_HIP, R_HIP), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.nanmedian((sw + hw) / 2.0 / torso)
    if np.isnan(ratio):
        return "unknown", ratio
    if ratio < 0.35:
        return "side", ratio
    if ratio > 0.60:
        return "front", ratio
    return "45deg", ratio


def pick_side(raw_lms):
    """Side closer to the camera = higher mean visibility of its key joints."""
    left = [11, 13, 15, 23, 25, 27]
    vis_l = np.nanmean(raw_lms[:, left, 3])
    vis_r = np.nanmean(raw_lms[:, [i + 1 for i in left], 3])
    return "L" if (np.nan_to_num(vis_l) >= np.nan_to_num(vis_r)) else "R"


def side_idx(i, side):
    return i if side == "L" else i + 1


def compute_metrics(lms, fps, side, view):
    """Build the per-frame metrics table."""
    T = lms.shape[0]
    df = pd.DataFrame({"frame": np.arange(T), "time_s": np.arange(T) / fps})
    for name, (a, b, c) in ANGLE_DEFS.items():
        for s in ("L", "R"):
            df[f"{name}_{s}"] = angle3(lms[:, side_idx(a, s), :2], lms[:, side_idx(b, s), :2],
                                        lms[:, side_idx(c, s), :2])
        # the "main" value used for coaching: the camera-side joint in side view, mean otherwise
        if view == "side":
            df[name] = df[f"{name}_{side}"]
        else:
            df[name] = df[[f"{name}_L", f"{name}_R"]].mean(axis=1)

    sh = mid(lms, L_SHOULDER, R_SHOULDER)
    hp = mid(lms, L_HIP, R_HIP)
    if view == "side":
        sh = lms[:, side_idx(L_SHOULDER, side), :2]
        hp = lms[:, side_idx(L_HIP, side), :2]
    kn = lms[:, side_idx(L_KNEE, side), :2]
    an = lms[:, side_idx(L_ANKLE, side), :2]
    df["trunk_from_vertical"] = angle_to_vertical(sh, hp)
    df["shin_from_vertical"] = angle_to_vertical(kn, an)

    # positions used by rep detection and depth checks (pixels, y grows downward)
    for nm, (a, b) in {"shoulder": (L_SHOULDER, R_SHOULDER), "hip": (L_HIP, R_HIP),
                       "knee": (L_KNEE, R_KNEE), "ankle": (L_ANKLE, R_ANKLE),
                       "heel": (L_HEEL, R_HEEL), "foot": (L_FOOT, R_FOOT),
                       "wrist": (L_WRIST, R_WRIST), "elbow": (L_ELBOW, R_ELBOW),
                       "mouth": (MOUTH_L, MOUTH_R), "nose": (NOSE, NOSE)}.items():
        if view == "side" and nm not in ("mouth", "nose"):
            p = lms[:, side_idx(a, side), :2]
        else:
            p = mid(lms, a, b)
        df[f"{nm}_x"] = p[:, 0]
        df[f"{nm}_y"] = p[:, 1]

    # mid-foot (between heel and toe) on the camera side
    heel = lms[:, side_idx(L_HEEL, side), :2]
    toe = lms[:, side_idx(L_FOOT, side), :2]
    df["midfoot_x"] = (heel[:, 0] + toe[:, 0]) / 2

    # body-segment lengths for normalising (median over the clip)
    df.attrs["shin_len"] = float(np.nanmedian(np.linalg.norm(kn - an, axis=1)))
    df.attrs["thigh_len"] = float(np.nanmedian(np.linalg.norm(hp - kn, axis=1)))
    df.attrs["torso_len"] = float(np.nanmedian(np.linalg.norm(sh - hp, axis=1)))
    ua = lms[:, side_idx(L_SHOULDER, side), :2] - lms[:, side_idx(L_ELBOW, side), :2]
    df.attrs["upper_arm_len"] = float(np.nanmedian(np.linalg.norm(ua, axis=1)))

    # chin vs bar for pull-ups / muscle-ups: bar line through both hands, evaluated at the
    # head; chin estimated from the face (mouth + 3/4 of the eye-to-mouth distance).
    # Units: face lengths (eye->mouth). >0 chin above the bar line, <0 below.
    nose = lms[:, 0, :2]
    eye = (lms[:, 2, :2] + lms[:, 5, :2]) / 2
    mouth = (lms[:, 9, :2] + lms[:, 10, :2]) / 2
    wl, wr = lms[:, 15, :2], lms[:, 16, :2]
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(np.abs(wr[:, 0] - wl[:, 0]) > 1, (nose[:, 0] - wl[:, 0]) / (wr[:, 0] - wl[:, 0]), 0.5)
        bar_y = wl[:, 1] + (wr[:, 1] - wl[:, 1]) * np.clip(frac, -0.2, 1.2)
        chin_y = mouth[:, 1] + (mouth[:, 1] - eye[:, 1]) * 0.75
        face = np.linalg.norm(mouth - eye, axis=1)
        df["chin_over_bar"] = (bar_y - chin_y) / face
    df["bar_line_y"] = bar_y

    # reference lengths (90th percentile so foreshortened frames don't shrink them)
    def seglen(a, b):
        d = np.maximum(np.linalg.norm(lms[:, a, :2] - lms[:, b, :2], axis=1),
                       np.linalg.norm(lms[:, a + 1, :2] - lms[:, b + 1, :2], axis=1))
        return d
    arm = seglen(L_SHOULDER, L_ELBOW) + seglen(L_ELBOW, L_WRIST)
    leg = seglen(L_HIP, L_KNEE) + seglen(L_KNEE, L_ANKLE)
    trunk = np.linalg.norm(mid(lms, L_SHOULDER, R_SHOULDER) - mid(lms, L_HIP, R_HIP), axis=1)
    df.attrs["arm_ref"] = float(np.nanpercentile(arm, 90)) if np.any(~np.isnan(arm)) else np.nan
    df.attrs["leg_ref"] = float(np.nanpercentile(leg, 90)) if np.any(~np.isnan(leg)) else np.nan
    df.attrs["trunk_ref"] = float(np.nanpercentile(trunk, 90)) if np.any(~np.isnan(trunk)) else np.nan

    # symmetry (meaningful in front / 45 degree views)
    df["knee_width"] = np.abs(lms[:, L_KNEE, 0] - lms[:, R_KNEE, 0])
    df["ankle_width"] = np.abs(lms[:, L_ANKLE, 0] - lms[:, R_ANKLE, 0])
    df["hip_height_diff"] = lms[:, L_HIP, 1] - lms[:, R_HIP, 1]
    df["wrist_height_diff"] = lms[:, L_WRIST, 1] - lms[:, R_WRIST, 1]
    df["shoulder_height_diff"] = lms[:, L_SHOULDER, 1] - lms[:, R_SHOULDER, 1]
    return df
