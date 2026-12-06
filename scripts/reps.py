"""Rep and phase segmentation, per-rep metrics, standards checks and fault detection."""
import numpy as np
from scipy.signal import find_peaks, savgol_filter

from lift_rules import LIFTS, TH

FIXES = {
    "hips_shoot_up": {
        "cause": "Quads/upper back losing position out of the bottom, or setup with hips too low/high.",
        "fix": "Drive chest and hips up together; build quad and upper-back strength.",
        "cue": "Chest up, push the floor away",
        "drills": "Pause squats 3x3 @70%; paused deadlift 2 cm off the floor 3x3 @65-70%; front squats 3x5",
    },
    "heel_rise": {
        "cause": "Limited ankle dorsiflexion or weight shifting to the toes.",
        "fix": "Keep pressure on mid-foot; improve ankle mobility or use lifting shoes.",
        "cue": "Whole foot, tripod foot",
        "drills": "Knee-to-wall ankle mobilisation 2x10/side daily; goblet squat holds 3x30 s",
    },
    "bar_drift": {
        "cause": "Bar moving away from the mid-foot balance line, increasing the lever on the hips/back.",
        "fix": "Keep the bar over mid-foot through the whole rep.",
        "cue": "Bar over mid-foot / drag the bar up the legs",
        "drills": "Tempo squats 3-1-0 3x4; deadlift with lats engaged, straight-arm lat pulldowns 3x12",
    },
    "knee_valgus": {
        "cause": "Weak hip abductors/external rotators or a narrow-thinking stance.",
        "fix": "Push the knees out in line with the toes.",
        "cue": "Spread the floor",
        "drills": "Banded squats 3x8; Copenhagen planks 3x20 s; single-leg work (Bulgarian split squats 3x8)",
    },
    "hip_shift": {
        "cause": "Side-to-side strength or mobility imbalance.",
        "fix": "Film from the front regularly; add unilateral work for the weaker side.",
        "cue": "Even pressure in both feet",
        "drills": "Bulgarian split squats 3x8/side, start with the weaker side; 90/90 hip mobility",
    },
    "uneven_lockout": {
        "cause": "One arm/side stronger, or uneven grip.",
        "fix": "Check grip marks; add unilateral pressing/pulling.",
        "cue": "Push the bar level / pull both elbows down together",
        "drills": "Dumbbell bench 3x8; single-arm rows 3x10; band pull-aparts",
    },
    "early_arm_bend": {
        "cause": "Trying to pull with the arms; elbows bend and the bar loses connection.",
        "fix": "Arms are hooks, legs and hips do the work.",
        "cue": "Long arms, squeeze oranges in your armpits",
        "drills": "Straight-arm pulldowns 3x12; RDLs 3x8 focusing on long arms",
    },
    "kip": {
        "cause": "Using hip/leg swing to create momentum.",
        "fix": "Start every rep from a still dead hang/support, legs quiet.",
        "cue": "Glutes tight, legs still",
        "drills": "Slow eccentric pull-ups (5 s) 3x4; paused reps at mid-range",
    },
    "hitch": {
        "cause": "Bar stalls at the knees and is re-pulled. A no-lift in competition.",
        "fix": "Finish with a hip drive; strengthen lockout and the knee range.",
        "cue": "Hips through to the bar",
        "drills": "Block pulls from knee height 3x3; hip thrusts 3x8",
    },
    "trunk_lean": {
        "cause": "Big forward lean at the bottom. Normal for low-bar, a problem if the chest keeps falling.",
        "fix": "Hold the torso angle you have at the bottom out of the hole.",
        "cue": "Big air, upper back tight",
        "drills": "Pause squats 3x3; front squats 3x5; heavy brace holds",
    },
    "elbow_asym": {
        "cause": "One arm locking out or bending more than the other.",
        "fix": "Add unilateral work and check grip width is even.",
        "cue": "Both arms finish together",
        "drills": "Single-arm dumbbell work 3x10; pause at the weakest point",
    },
}


def _fill(x):
    x = np.asarray(x, dtype=float).copy()
    good = ~np.isnan(x)
    if good.sum() < 2:
        return x
    t = np.arange(len(x))
    x[~good] = np.interp(t[~good], t[good], x[good])
    return x


def velocity(points, fps, m_per_px=None):
    """Upward vertical velocity (positive = up) in m/s or px/s."""
    y = _fill(points[:, 1])
    win = max(5, int(fps * 0.15) | 1)
    if len(y) > win:
        y = savgol_filter(y, win, 2)
    vy = -np.gradient(y) * fps
    return vy * m_per_px if m_per_px else vy


# ---------------------------------------------------------------------------
# Robust rep detection
#
# A rep is a DIP-AND-RETURN of one body point, measured in body-size units so it
# works whatever the camera distance or angle:
#   squat     shoulders/head go down and come back      (>= 22% of standing height,
#             and the hips must drop too: >= 12%)
#   bench     hands go down and come back                (>= 30% of arm length)
#   deadlift  hands go up from low and come back down    (>= 15% of standing height)
#   pull-up   shoulders go up and come back down         (>= 35% of arm length)
#   dip       shoulders go down and come back            (>= 25% of arm length)
#   muscle-up shoulders go up past the hands             (>= 60% of arm length)
# Glitch frames are removed with a median filter, the movement must last long
# enough, and the body must be in that lift's position (bar on the back, lying
# on the bench, hanging from the bar...). Walking, stretching, unracking, ducking
# under the bar, re-racking and people in the background are not counted.
# ---------------------------------------------------------------------------
REP_RULES = {
    #          point       dir   scale     min_prom  min_s  max_s
    "squat":    ("head",     +1, "height", 0.22,     0.6,   12),
    "bench":    ("wrist",    +1, "arm",    0.30,     0.5,   12),
    "deadlift": ("wrist",    -1, "height", 0.13,     0.6,   15),
    "pullup":   ("shoulder", -1, "arm",    0.35,     0.6,   12),
    "dip":      ("shoulder", +1, "arm",    0.25,     0.5,   12),
    "muscleup": ("shoulder", -1, "arm",    0.60,     0.8,   15),
}


def _clean(x, fps, med_s=0.4, sg_s=0.25):
    from scipy.ndimage import median_filter
    x = _fill(x)
    if np.all(np.isnan(x)):
        return x
    k = max(3, int(med_s * fps) | 1)
    x = median_filter(x, size=k, mode="nearest")
    w = max(5, int(sg_s * fps) | 1)
    if len(x) > w:
        x = savgol_filter(x, w, 2)
    return x


def _rolling_pct(x, fps, win_s=4.0, q=90):
    n = len(x)
    h = int(win_s * fps)
    out = np.full(n, np.nan)
    step = max(1, int(fps / 5))
    idx = np.arange(0, n, step)
    vals = []
    for i in idx:
        seg = x[max(0, i - h): min(n, i + h + 1)]
        seg = seg[~np.isnan(seg)]
        vals.append(np.percentile(seg, q) if len(seg) else np.nan)
    vals = np.array(vals)
    good = ~np.isnan(vals)
    if good.sum() == 0:
        return out
    return np.interp(np.arange(n), idx[good], vals[good])


def rep_signal(df, lift, fps):
    """Return (x, scale) where a rep is an upward excursion of x (units: body fractions)."""
    point, direction, scale_kind, *_ = REP_RULES[lift]
    if point == "head":
        v = np.nanmean(np.vstack([df["shoulder_y"].to_numpy(), df["nose_y"].to_numpy()]), axis=0)
    else:
        v = df[f"{point}_y"].to_numpy(dtype=float, copy=True)
    if scale_kind == "height":
        height = (df["ankle_y"] - df["nose_y"]).to_numpy(dtype=float, copy=True)
        height[height <= 0] = np.nan
        scale = _rolling_pct(_clean(height, fps), fps, 4.0, 90)
    else:
        a = df.attrs.get("arm_ref", np.nan)
        scale = np.full(len(df), a)
    v = _clean(v, fps)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = direction * v / scale
    return x, scale


def _gate(df, lift, a, t, b, fps):
    """Is the body in this lift's position during the rep? Returns (ok, reason)."""
    seg = slice(a, b + 1)
    sh, hp, wr = df["shoulder_y"].iloc[seg], df["hip_y"].iloc[seg], df["wrist_y"].iloc[seg]
    nose, kn = df["nose_y"].iloc[seg], df["knee_y"].iloc[seg]
    height = float(np.nanmedian((df["ankle_y"] - df["nose_y"]).iloc[max(0, a - int(2 * fps)): a + 1])) or np.nan
    arm = df.attrs.get("arm_ref", np.nan)
    trunk = df.attrs.get("trunk_ref", np.nan)
    tracked = np.mean(~np.isnan(df["shoulder_x"].iloc[seg].to_numpy(dtype=float)))
    if tracked < 0.6:
        return False, "lifter not visible for most of the movement"
    med = lambda s: float(np.nanmedian(s)) if np.any(~np.isnan(s)) else np.nan
    if lift == "squat":
        # bar on the back/front rack: hands stay near shoulder height
        if med(np.abs(wr - sh)) > 0.22 * height:
            return False, "hands not at the shoulders (no bar on the back)"
        if med(np.abs(sh - hp)) < 0.12 * height:
            return False, "torso not upright"
        hip_drop = (np.nanmedian(df["hip_y"].iloc[max(0, t - 3):t + 4]) - np.nanmedian(df["hip_y"].iloc[max(0, a - 3):a + 4])) / height
        if hip_drop < 0.12:
            return False, f"hips barely moved ({hip_drop * 100:.0f}% of height) — bending/ducking, not squatting"
    elif lift == "bench":
        # lying down: shoulders and hips at a similar height; hands above the shoulders at the top
        if med(np.abs(sh - hp)) > 0.6 * trunk:
            return False, "lifter is not lying on the bench"
        if med(wr.iloc[:max(1, (t - a) // 3)] - sh.iloc[:max(1, (t - a) // 3)]) > 0:
            return False, "hands not above the shoulders at the start"
    elif lift == "deadlift":
        # bar starts low (hands near/below the knees) and finishes with the lifter standing tall
        lo = med(wr.iloc[:max(1, (t - a) // 4)])
        if lo < med(kn.iloc[:max(1, (t - a) // 4)]) - 0.12 * height:
            return False, "bar did not start low"
        if df["wrist_y"].iloc[t] < df["shoulder_y"].iloc[t]:
            return False, "hands above the shoulders (not a deadlift)"
    elif lift == "pullup":
        if med(wr - nose) > 0:
            return False, "hands not above the head (not hanging from a bar)"
    elif lift == "dip":
        if med(wr - sh) < 0:
            return False, "hands above the shoulders (not on dip bars)"
        if med(np.abs(sh - hp)) < 0.4 * trunk:
            return False, "torso not upright"
    elif lift == "muscleup":
        if med(wr.iloc[:max(1, (t - a) // 4)] - nose.iloc[:max(1, (t - a) // 4)]) > 0:
            return False, "did not start hanging below the bar"
        if df["shoulder_y"].iloc[t] > df["wrist_y"].iloc[t]:
            return False, "did not finish above the bar"
    return True, ""


def segment_reps(df, lift, fps):
    point, direction, scale_kind, min_prom, min_s, max_s = REP_RULES[lift]
    x, _ = rep_signal(df, lift, fps)
    rejected = []
    if np.all(np.isnan(x)) or np.nanmax(x) - np.nanmin(x) < min_prom:
        df.attrs["rejected_moves"] = rejected
        return [], x
    # pad both ends with the resting level so a rep already in progress when the
    # video starts (or still going when it ends) is still found
    P = int(1.0 * fps)
    rest = np.nanpercentile(x, 10)
    xs = np.concatenate([np.full(P, rest), np.nan_to_num(x, nan=rest), np.full(P, rest)])
    peaks, props = find_peaks(xs, prominence=min_prom, distance=max(1, int(0.8 * fps)), width=max(1, int(0.25 * fps)))
    reps = []
    n = len(x)
    x = xs
    for k, t in enumerate(peaks):
        prom = props["prominences"][k]
        # local rest points: the lowest point between this rep and its neighbours
        left_lim = peaks[k - 1] if k > 0 else 0
        right_lim = peaks[k + 1] if k + 1 < len(peaks) else len(x) - 1
        lb = left_lim + int(np.argmin(xs[left_lim:t + 1]))
        rb = t + int(np.argmin(xs[t:right_lim + 1]))
        base_l, base_r = xs[lb], xs[rb]
        prom = min(prom, x[t] - max(base_l, base_r)) if not np.isnan(x[t]) else prom
        # rep boundaries: where the signal is back near rest on each side (within 15% of the move)
        thr_l = base_l + 0.15 * (x[t] - base_l)
        thr_r = base_r + 0.15 * (x[t] - base_r)
        a = t
        while a > lb and x[a] > thr_l:
            a -= 1
        b = t
        while b < rb and x[b] > thr_r:
            b += 1
        partial = "start" if a < P else ("end" if b >= P + n else None)
        a, t, b = max(a, P) - P, t - P, min(b, P + n - 1) - P
        if t < 0 or t >= n:
            continue
        dur = (b - a) / fps
        if partial:
            min_s_here = 0.25
        else:
            min_s_here = min_s
        # a rep cut by the start/end of the video only counts if its top is actually
        # filmed (some rise/fall visible before/after it) and the visible part is rep-like
        if partial:
            tp_ = t + P
            edge_val = x[P] if partial == "start" else x[P + n - 1]
            gap = int(0.15 * fps)
            near_edge = t < gap if partial == "start" else t > n - 1 - gap
            visible = (x[tp_] - edge_val) >= 0.15 * (x[tp_] - min(base_l, base_r))
            other_side = (b - t) / fps if partial == "start" else (t - a) / fps
            if near_edge or not visible or other_side > 4.0:
                rejected.append({"time_s": round(t / fps, 2), "reason": "cut off by the start/end of the video and the top isn't visible"})
                continue
        # must come back: the return must be at least 70% of the dip (no one-way steps)
        tp = t + P
        ret = (x[tp] - base_r) / max(x[tp] - base_l, 1e-9)
        why = None
        if dur < min_s_here:
            why = f"too quick ({dur:.1f}s)"
        elif dur > max_s:
            why = f"too slow ({dur:.1f}s)"
        elif not partial and (ret < (0.4 if (lift == "deadlift" or k == len(peaks) - 1) else 0.7) or (x[tp] - base_r) < 0.5 * min_prom):
            why = "did not come back up (a step, not a rep)"
        else:
            ok, reason = _gate(df, lift, int(a), int(t), int(b), fps)
            if not ok:
                why = reason
        if why:
            rejected.append({"time_s": round(t / fps, 2), "reason": why})
            continue
        rep = {"start": int(a), "turn": int(t), "end": int(b), "size": round(float(prom), 3)}
        if partial:
            rep["partial"] = partial
        reps.append(rep)
    # overlapping reps (a wobble inside a rep): keep the bigger one
    clean = []
    for r in sorted(reps, key=lambda r: -r["size"]):
        if all(r["end"] <= c["start"] or r["start"] >= c["end"] for c in clean):
            clean.append(r)
    clean.sort(key=lambda r: r["start"])
    # tiny moves next to real reps (e.g. a half re-grip) - drop anything < 40% of the median rep size
    if clean:
        med = np.median([r["size"] for r in clean])
        for r in [r for r in clean if r["size"] < 0.4 * med]:
            rejected.append({"time_s": round(r["turn"] / fps, 2), "reason": "much smaller than your other reps"})
        clean = [r for r in clean if r["size"] >= 0.4 * med]
    df.attrs["rejected_moves"] = rejected
    return clean, x[P:P + n]


def _phases(rep, turn):
    a, t, b = rep["start"], rep["turn"], rep["end"]
    if turn == "down":
        return {"eccentric": (a, t), "concentric": (t, b)}
    return {"concentric": (a, t), "eccentric": (t, b)}


def _near_max(series, idx, fps, T, win_s=0.3):
    w = int(win_s * fps)
    lo, hi = max(0, idx - w), min(T, idx + w + 1)
    seg = series[lo:hi]
    return float(np.nanmax(seg)) if np.any(~np.isnan(seg)) else np.nan


def _sticking(v, c0, c1, y=None):
    n = c1 - c0
    if n < 6:
        return None
    if y is not None:
        # only look in the lower 80% of the bar's travel; slowing near the top is just lockout
        trav = y[c0] - y[c0:c1 + 1]
        tot = np.nanmax(trav)
        if tot > 0:
            over = np.where(trav >= 0.8 * tot)[0]
            if len(over):
                c1 = c0 + int(over[0])
                n = c1 - c0
                if n < 6:
                    return None
    seg = v[c0:c1 + 1]
    p_end = c0 + max(2, int(0.6 * n))
    p = c0 + int(np.nanargmax(v[c0:p_end + 1]))
    lo, hi = p + 1, c1 if y is not None else c0 + int(0.85 * n)
    if hi - lo < 3:
        return None
    m = lo + int(np.nanargmin(v[lo:hi]))
    after = v[m:c1 + 1]
    # a sticking point slows the bar but it keeps moving up, then speeds up again
    if 0 < v[m] < 0.8 * v[p] and np.nanmax(after) > v[m] * 1.15:
        return {"frame": int(m), "speed": float(v[m]), "peak_before": float(v[p])}
    return None


def analyze_reps(df, lift, fps, view, bar, vel_pts, m_per_px=None, bar_is_proxy=True):
    cfg = LIFTS[lift]
    reps, _ = segment_reps(df, lift, fps)
    T = len(df)
    v = velocity(vel_pts, fps, m_per_px)
    unit = "m/s" if m_per_px else "px/s"
    shin = df.attrs.get("shin_len", np.nan)
    thigh = df.attrs.get("thigh_len", np.nan)
    torso = df.attrs.get("torso_len", np.nan)
    upper_arm = df.attrs.get("upper_arm_len", np.nan)
    side_ok = view in ("side", "45deg")
    front_ok = view in ("front", "45deg")

    results = []
    for i, rep in enumerate(reps, start=1):
        a, t, b = rep["start"], rep["turn"], rep["end"]
        ph = _phases(rep, cfg["turn"])
        c0, c1 = ph["concentric"]
        yv = _fill(vel_pts[:, 1])
        travel = abs(yv[c1] - yv[c0])
        if travel > 0:
            k = c0
            while k < c1 and abs(yv[k] - yv[c0]) < 0.03 * travel:
                k += 1
            c0 = max(c0, k - 1)
            ph["concentric"] = (c0, c1)
            if cfg["turn"] == "up":
                rep_setup = (rep["start"], c0)
                ph = {"setup": rep_setup, "concentric": (c0, c1), "eccentric": ph["eccentric"]}
        e0, e1 = ph["eccentric"]
        bottom = t if cfg["turn"] == "down" else a
        top = t if cfg["turn"] == "up" else b
        r = {
            "rep": i, "start": a, "turn": t, "end": b, "bottom_frame": int(bottom), "top_frame": int(top),
            "partial": rep.get("partial"),
            "phases": {k: [int(x) for x in val] for k, val in ph.items()},
            "time": {"eccentric_s": round((e1 - e0) / fps, 2), "concentric_s": round((c1 - c0) / fps, 2),
                     "setup_s": round((c0 - a) / fps, 2) if cfg["turn"] == "up" else 0.0,
                     "total_s": round((b - a) / fps, 2)},
            "angles_bottom": {k: _r(df[k].iloc[bottom]) for k in cfg["key_angles"]},
            "angles_top": {k: _r(df[k].iloc[top]) for k in cfg["key_angles"]},
            "angle_range": {k: [_r(np.nanmin(df[k].iloc[a:b + 1])), _r(np.nanmax(df[k].iloc[a:b + 1]))]
                            for k in cfg["key_angles"]},
            "trunk_from_vertical_bottom": _r(df["trunk_from_vertical"].iloc[bottom]),
            "checks": [], "faults": [],
        }
        # VBT convention: concentric ends when the bar reaches ~97% of its travel
        # (so a slow lockout hold or lean-back doesn't drag the mean velocity down)
        trav = yv[c0] - yv[c0:c1 + 1]
        tot = np.nanmax(trav) if len(trav) else 0
        c1v = c0 + int(np.argmax(trav >= 0.97 * tot)) if tot > 0 else c1
        c1v = max(c1v, c0 + 1)
        conc_v = v[c0:c1v + 1]
        rom = tot * m_per_px if m_per_px else tot
        r["velocity"] = {"unit": unit, "mean_concentric": _r(np.nanmean(conc_v), 3),
                         "peak_concentric": _r(np.nanmax(conc_v), 3),
                         "concentric_time_s": round((c1v - c0) / fps, 2),
                         "rom": _r(rom, 3), "rom_unit": "m" if m_per_px else "px"}
        st = _sticking(v, c0, c1, _fill(vel_pts[:, 1]))
        r["sticking_point"] = ({"frame": st["frame"], "time_s": round(st["frame"] / fps, 2),
                                "speed": _r(st["speed"], 3), "unit": unit} if st else None)

        bx = bar[:, 0]
        r["bar_path"] = {"horizontal_travel_px": _r(np.nanmax(bx[c0:c1 + 1]) - np.nanmin(bx[c0:c1 + 1]))}

        def add_check(name, result, evidence, frame):
            r["checks"].append({"check": name, "result": result, "evidence": evidence,
                                "frame": int(frame), "time_s": round(frame / fps, 2)})

        def add_fault(key, severity, evidence, frame, joints):
            f = {"fault": key, "severity": severity, "evidence": evidence, "frame": int(frame),
                 "time_s": round(frame / fps, 2), "joints": joints}
            f.update(FIXES.get(key, {}))
            r["faults"].append(f)

        conf_note = "" if side_ok else " (low confidence: needs a side or 45° view)"

        # ---------- standards ----------
        if lift == "squat":
            margin = df["hip_y"].iloc[bottom] - df["knee_y"].iloc[bottom]
            frac = margin / thigh if thigh else np.nan
            res = ("borderline" if abs(frac) < TH["borderline_frac"] else ("pass" if frac > 0 else "fail"))
            dxy = (df["knee_x"].iloc[bottom] - df["hip_x"].iloc[bottom], df["hip_y"].iloc[bottom] - df["knee_y"].iloc[bottom])
            thigh_ang = np.degrees(np.arctan2(dxy[1], abs(dxy[0]) + 1e-9))
            r["thigh_below_horizontal_deg"] = _r(thigh_ang)
            add_check("Depth: hip below knee", res,
                      f"hip is {abs(frac)*100:.0f}% of thigh length {'below' if frac > 0 else 'above'} the knee "
                      f"(thigh {abs(thigh_ang):.0f}° {'below' if thigh_ang > 0 else 'above'} horizontal){conf_note}",
                      bottom)
            k_end = _near_max(df["knee"].to_numpy(), b, fps, T)
            h_end = _near_max(df["hip"].to_numpy(), b, fps, T)
            ok = k_end >= cfg["lockout"]["knee"] and h_end >= cfg["lockout"]["hip"]
            add_check("Lockout: knees and hips straight", "pass" if ok else "check",
                      f"knee {k_end:.0f}°, hip {h_end:.0f}° at the top", b)
        elif lift == "bench":
            e_top = max(_near_max(df["elbow"].to_numpy(), a, fps, T), _near_max(df["elbow"].to_numpy(), b, fps, T))
            add_check("Lockout: full elbow extension", "pass" if e_top >= cfg["lockout"]["elbow"] else "check",
                      f"elbow {e_top:.0f}° at the top", b)
            peak = np.nanmax(np.abs(v[a:b + 1])) or 1
            still = np.abs(v) < TH["pause_speed_frac"] * peak
            lo = t
            while lo > a and still[lo - 1]:
                lo -= 1
            hi = t
            while hi < b and still[hi + 1]:
                hi += 1
            pause_s = (hi - lo + 1) / fps if still[t] else 0.0
            add_check("Pause on the chest (competition bench)",
                      "pass" if pause_s >= TH["pause_min_s"] else "no clear pause",
                      f"bar motionless for ~{pause_s:.2f} s at the bottom", t)
        elif lift == "deadlift":
            k_top = _near_max(df["knee"].to_numpy(), t, fps, T)
            h_top = _near_max(df["hip"].to_numpy(), t, fps, T)
            ok = k_top >= cfg["lockout"]["knee"] and h_top >= cfg["lockout"]["hip"]
            add_check("Lockout: knees and hips locked", "pass" if ok else "check",
                      f"knee {k_top:.0f}°, hip {h_top:.0f}° at the top", t)
            by = _fill(bar[:, 1])
            seg = by[c0:c1 + 1]
            run_top = np.minimum.accumulate(seg)
            drop = np.nanmax(seg - run_top) if len(seg) else 0
            rom = np.nanmax(seg) - np.nanmin(seg) if len(seg) else 1
            if rom > 0 and drop / rom > TH["hitch_frac"]:
                fr = c0 + int(np.nanargmax(seg - run_top))
                add_check("No downward bar movement / hitching", "fail",
                          f"bar dropped {drop/rom*100:.0f}% of its travel mid-pull", fr)
                add_fault("hitch", 3, f"bar moved down {drop/rom*100:.0f}% of range before lockout", fr, ["hip", "knee"])
            else:
                add_check("No downward bar movement / hitching", "pass", "bar rose continuously", t)
        elif lift == "pullup":
            if r.get("partial") == "start":
                add_check("Start from a dead hang (straight arms)", "unknown", "video starts mid-rep", a)
            else:
                e_hang = _near_max(df["elbow"].to_numpy(), a, fps, T)
                add_check("Start from a dead hang (straight arms)", "pass" if e_hang >= cfg["lockout"]["elbow"] else "fail",
                          f"elbow {e_hang:.0f}° at the bottom", a)
            w = int(0.4 * fps)
            cob = df["chin_over_bar"].iloc[max(0, t - w): min(T, t + w + 1)].to_numpy(dtype=float)
            cob = cob[~np.isnan(cob)]
            if len(cob) >= 3:
                top = float(np.median(np.sort(cob)[-3:]))  # robust best position (ignores 1-frame glitches)
                fr = t
                res = "pass" if top >= -0.8 else ("borderline" if top >= -1.3 else "fail")
                r["chin_vs_bar"] = round(top, 2)
                add_check("Chin over the bar", res,
                          ("chin reached the bar" if top >= 0 else f"chin {abs(top):.1f} face-lengths below the bar")
                          + " (±0.5, measured at the head along both hands)", fr)
            else:
                add_check("Chin over the bar", "unknown", "face not visible at the top", t)
        elif lift == "dip":
            margin = df["shoulder_y"].iloc[t] - df["elbow_y"].iloc[t]
            frac = margin / upper_arm if upper_arm else np.nan
            res = "borderline" if abs(frac) < 0.05 else ("pass" if frac >= 0 else "fail")
            add_check("Depth: shoulder at or below elbow", res,
                      f"shoulder is {abs(frac)*100:.0f}% of upper-arm length {'below' if frac >= 0 else 'above'} the elbow{conf_note}",
                      t)
            e_top = max(_near_max(df["elbow"].to_numpy(), a, fps, T), _near_max(df["elbow"].to_numpy(), b, fps, T))
            add_check("Lockout: full elbow extension", "pass" if e_top >= cfg["lockout"]["elbow"] else "fail",
                      f"elbow {e_top:.0f}° at the top", b)
        elif lift == "muscleup":
            e_hang = _near_max(df["elbow"].to_numpy(), a, fps, T)
            add_check("Start from a dead hang", "pass" if e_hang >= cfg["lockout"]["elbow"] else "fail",
                      f"elbow {e_hang:.0f}° at the start", a)
            e_top = _near_max(df["elbow"].to_numpy(), t, fps, T)
            above = df["shoulder_y"].iloc[t] < df["wrist_y"].iloc[t]
            add_check("Finish in straight-arm support above the bar",
                      "pass" if (e_top >= cfg["lockout"]["elbow"] and above) else "fail",
                      f"elbow {e_top:.0f}°, shoulders {'above' if above else 'below'} the hands", t)

        # ---------- faults ----------
        n = c1 - c0
        if lift in ("squat", "deadlift") and side_ok and n > 4:
            e = c0 + max(2, int(0.3 * n))
            hip_rise = df["hip_y"].iloc[c0] - df["hip_y"].iloc[e]
            sh_rise = df["shoulder_y"].iloc[c0] - df["shoulder_y"].iloc[e]
            if hip_rise > 0 and hip_rise > TH["hip_rise_ratio"] * max(sh_rise, 1e-6):
                ratio = hip_rise / max(sh_rise, 1e-6)
                add_fault("hips_shoot_up", 3 if ratio > 2.5 else 2,
                          f"hips rose {min(ratio, 9.9):.1f}x faster than shoulders in the first 30% of the drive", e,
                          ["hip", "knee"])
            mf_start = df["midfoot_x"].iloc[c0:c0 + max(2, int(0.2 * n))]
            relative = (not bar_is_proxy) or mf_start.isna().all()
            if relative and np.isfinite(shin) and shin > 0:
                facing = np.sign(np.nanmedian(df["shoulder_x"].iloc[c0:c1 + 1] - df["hip_x"].iloc[c0:c1 + 1])) or 1
                fwd = (bar[c0:c1 + 1, 0] - bar[c0, 0]) * facing
                if np.any(~np.isnan(fwd)):
                    mx = np.nanmax(np.abs(fwd)) / shin
                    fr = c0 + int(np.nanargmax(np.abs(fwd)))
                    direction = "forward (away from the body)" if fwd[fr - c0] > 0 else "back (toward the body)"
                    cm = f" (~{abs(fwd[fr - c0]) * m_per_px * 100:.0f} cm)" if m_per_px else ""
                    r["bar_path"]["max_horizontal_shift_from_start_shin_lengths"] = _r(mx, 2)
                    r["bar_path"]["max_horizontal_shift_direction"] = direction
                    if m_per_px:
                        r["bar_path"]["max_horizontal_shift_cm"] = _r(abs(fwd[fr - c0]) * m_per_px * 100)
                    if mx > TH["bar_drift_frac"] and fwd[fr - c0] > 0:
                        add_fault("bar_drift", 2, f"bar moved {mx*100:.0f}% of shin length{cm} {direction} from its start position", fr,
                                  ["shoulder", "hip"])
            elif np.isfinite(shin) and shin > 0:
                dev = np.abs(bar[c0:c1 + 1, 0] - df["midfoot_x"].iloc[c0:c1 + 1].to_numpy())
                if np.any(~np.isnan(dev)):
                    mx = np.nanmax(dev) / shin
                    r["bar_path"]["max_offset_from_midfoot_shin_lengths"] = _r(mx, 2)
                    proxy_squat = bar_is_proxy and lift == "squat"
                    if mx > TH["bar_drift_frac"] * (1.5 if proxy_squat else 1):
                        fr = c0 + int(np.nanargmax(dev))
                        note = " (estimated from the shoulder; seed the bar with --bar-seed to confirm)" if proxy_squat else ""
                        add_fault("bar_drift", 1 if proxy_squat else 2,
                                  f"bar {mx*100:.0f}% of shin length away from mid-foot{note}", fr,
                                  ["shoulder", "hip"])
        if lift == "squat" and side_ok and np.isfinite(shin):
            h = df["heel_y"].iloc[a:b + 1].to_numpy()
            base = np.nanmedian(df["heel_y"].iloc[a:a + max(3, int(0.2 * fps))])
            rise = base - np.nanmin(h)
            if rise / shin > TH["heel_rise_frac"]:
                fr = a + int(np.nanargmin(h))
                add_fault("heel_rise", 2, f"heel lifted {rise/shin*100:.0f}% of shin length", fr, ["ankle"])
            tl = df["trunk_from_vertical"].iloc[bottom]
            if tl > TH["squat_trunk_lean_deg"]:
                add_fault("trunk_lean", 1, f"torso {tl:.0f}° from vertical at the bottom", bottom, ["hip"])
        if lift == "squat" and front_ok:
            kw, aw = df["knee_width"].iloc[bottom], df["ankle_width"].iloc[bottom]
            if aw > 0 and kw / aw < TH["valgus_ratio"]:
                add_fault("knee_valgus", 3, f"knees {kw/aw*100:.0f}% of ankle width at the bottom", bottom, ["knee"])
            hd = np.nanmax(np.abs(df["hip_height_diff"].iloc[c0:c1 + 1])) / torso if torso else 0
            if hd > TH["asym_height_frac"]:
                add_fault("hip_shift", 2, f"hips uneven by {hd*100:.0f}% of torso length during the drive", c0,
                          ["hip"])
        if lift in ("bench", "pullup", "dip", "muscleup", "deadlift") and front_ok and torso:
            wd = np.nanmax(np.abs(df["wrist_height_diff"].iloc[c0:c1 + 1])) / torso
            if wd > TH["asym_height_frac"]:
                fr = c0 + int(np.nanargmax(np.abs(df["wrist_height_diff"].iloc[c0:c1 + 1].to_numpy())))
                add_fault("uneven_lockout", 2, f"hands uneven by {wd*100:.0f}% of torso length", fr, ["wrist", "elbow"])
            ed = np.nanmax(np.abs(df["elbow_L"].iloc[c0:c1 + 1] - df["elbow_R"].iloc[c0:c1 + 1]))
            if ed > TH["asym_deg"] and lift != "deadlift":
                add_fault("elbow_asym", 1, f"left/right elbow differ by up to {ed:.0f}°", c0, ["elbow"])
        if lift == "deadlift" and side_ok:
            em = np.nanmin(df["elbow"].iloc[c0:c1 + 1])
            if em < TH["early_arm_bend_deg"]:
                fr = c0 + int(np.nanargmin(df["elbow"].iloc[c0:c1 + 1].to_numpy()))
                add_fault("early_arm_bend", 2, f"elbow bent to {em:.0f}° during the pull", fr, ["elbow"])
        if lift in ("pullup", "dip", "muscleup") and side_ok:
            hr = np.nanmax(df["hip"].iloc[c0:c1 + 1]) - np.nanmin(df["hip"].iloc[c0:c1 + 1])
            if hr > TH["kip_hip_range_deg"]:
                add_fault("kip", 2, f"hip angle swung {hr:.0f}° during the concentric", c0, ["hip", "knee"])

        r["faults"].sort(key=lambda f: -f["severity"])
        results.append(r)
    return results, v


def _r(x, nd=1):
    try:
        x = float(x)
    except Exception:
        return None
    return None if np.isnan(x) else round(x, nd)
