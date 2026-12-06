"""Velocity-based training, RPE / RIR per rep, form score out of 10 and form-breakdown detection.

Velocity models are generic population estimates from published load-velocity
research. They are a starting point: every lifter's numbers differ, so the
module switches to a personal load-velocity profile automatically once your
history has the same lift at two or more different loads.
"""
import numpy as np

# ---------------------------------------------------------------------------
# Load-velocity models (mean concentric velocity, m/s)
#   mvt  = minimal velocity threshold: typical speed of a true max (RPE 10) rep
#   drop = typical velocity lost per rep near failure (used when the set is too
#          short to measure your own slope)
#   pct  = %1RM from velocity
# ---------------------------------------------------------------------------
def _lin(mvt, v60):
    return lambda v: 100.0 - (v - mvt) * 40.0 / (v60 - mvt)


VBT = {
    # Sanchez-Medina et al. 2017 (full squat)
    "squat": {"mvt": 0.30, "drop": 0.05, "pct": lambda v: -5.961 * v * v - 50.71 * v + 117.0,
              "zones": [(1.0, "speed"), (0.75, "speed-strength"), (0.5, "strength-speed"), (0.35, "max strength"), (0, "grind / near max")]},
    # Gonzalez-Badillo & Sanchez-Medina 2010 (bench press)
    "bench": {"mvt": 0.17, "drop": 0.04, "pct": lambda v: 8.4326 * v * v - 73.501 * v + 112.33,
              "zones": [(0.8, "speed"), (0.6, "speed-strength"), (0.4, "strength-speed"), (0.25, "max strength"), (0, "grind / near max")]},
    # conventional deadlift, linear approximation (MVT ~0.15 m/s)
    "deadlift": {"mvt": 0.15, "drop": 0.05, "pct": _lin(0.15, 0.62),
                 "zones": [(0.75, "speed"), (0.55, "speed-strength"), (0.4, "strength-speed"), (0.25, "max strength"), (0, "grind / near max")]},
    # weighted pull-up / dip / muscle-up: system mass (bodyweight + added load), rough
    "pullup": {"mvt": 0.23, "drop": 0.05, "pct": _lin(0.23, 0.85),
               "zones": [(0.9, "speed"), (0.7, "speed-strength"), (0.5, "strength-speed"), (0.35, "max strength"), (0, "grind / near max")]},
    "dip": {"mvt": 0.22, "drop": 0.05, "pct": _lin(0.22, 0.80),
            "zones": [(0.9, "speed"), (0.7, "speed-strength"), (0.5, "strength-speed"), (0.35, "max strength"), (0, "grind / near max")]},
    "muscleup": {"mvt": 0.40, "drop": 0.07, "pct": None,
                 "zones": [(1.2, "explosive"), (0.9, "good pull"), (0.6, "slow pull"), (0, "grind")]},
}
BODYWEIGHT_LIFTS = {"pullup", "dip", "muscleup"}

# RTS / Tuchscherer RPE chart, RPE 10 column (%1RM for 1-12 reps)
_RPE10 = [100, 95.5, 92.2, 89.2, 86.3, 83.7, 81.1, 78.6, 76.2, 73.9, 70.7, 68.0]


def pct_for(reps, rpe):
    """%1RM you can lift for `reps` reps at `rpe` (reps-in-reserve shifts along the RPE-10 column)."""
    x = reps + (10 - rpe) - 1  # 0-based position in the RPE-10 column
    x = float(np.clip(x, 0, len(_RPE10) - 1))
    lo = int(np.floor(x))
    hi = min(lo + 1, len(_RPE10) - 1)
    return _RPE10[lo] + (_RPE10[hi] - _RPE10[lo]) * (x - lo)


def zone(lift, v):
    for thr, name in VBT[lift]["zones"]:
        if v >= thr:
            return name
    return VBT[lift]["zones"][-1][1]


def _round_load(x, step=2.5):
    return round(x / step) * step


# ---------------------------------------------------------------------------
# Form score
# ---------------------------------------------------------------------------
CHECK_PENALTY = {"fail": 3.0, "borderline": 1.0, "check": 1.0, "no clear pause": 0.5}
FAULT_PENALTY = {3: 2.5, 2: 1.5, 1: 0.5}


def lift_is_hinge(rep):
    return rep.get("_lift") in ("squat", "deadlift")


def form_score(rep, rep1=None):
    score = 10.0
    reasons = []
    for c in rep["checks"]:
        p = CHECK_PENALTY.get(c["result"], 0)
        if p:
            score -= p
            reasons.append(f"-{p:g} {c['check']} ({c['result']})")
    for f in rep["faults"]:
        p = FAULT_PENALTY.get(f["severity"], 1.0)
        score -= p
        reasons.append(f"-{p:g} {f['fault'].replace('_', ' ')}")
    # consistency vs the first rep: position at the bottom changing a lot = technique drifting
    if rep1 is not None and rep is not rep1 and lift_is_hinge(rep):
        d = _delta(rep, rep1, "trunk_from_vertical_bottom")
        if d is not None and d >= 10:  # only the bad direction: chest dropping / hips rising
            score -= 1.0
            reasons.append(f"-1 torso angle at the start/bottom changed {d:+.0f}° vs rep 1")
    score = float(np.clip(score, 1.0, 10.0))
    return round(score * 2) / 2, reasons


def _delta(r, r1, key):
    a, b = r.get(key), r1.get(key)
    return None if a is None or b is None else a - b


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------
def enrich(summary, lift, load_kg=None, bodyweight_kg=None, target_rpe=8.0, personal_lv=None):
    """Add VBT, RPE/RIR, form scores and set-level advice to `summary` (in place)."""
    reps = summary["reps"]
    cfg = VBT[lift]
    unit = summary["quality"]["speed_unit"]
    has_ms = unit == "m/s"
    out = {"available": has_ms, "model": "generic population model", "notes": []}
    summary["vbt"] = out

    # ---- form scores (always) ----
    for r in reps:
        r["_lift"] = lift
    ref = next((r for r in reps if r.get("partial") != "start"), reps[0] if reps else None)
    for r in reps:
        r["form_score"], r["form_deductions"] = form_score(r, ref)
    for r in reps:
        r.pop("_lift", None)

    if not reps:
        return summary
    if not has_ms:
        out["notes"].append("Speeds are in pixels/s, so RPE and %1RM can't be estimated. "
                            "Use a visible 45 cm plate (--auto-bar / --plate-px) or give your height (--height-cm).")
        summary["set"] = _set_advice(summary, lift, None, None, target_rpe, load_kg, bodyweight_kg)
        return summary

    # a rep that started before the video has only part of its concentric filmed:
    # never use its speed for RPE, velocity loss or comparisons
    v = np.array([np.nan if r.get("partial") == "start" else (r["velocity"]["mean_concentric"] or np.nan)
                  for r in reps], dtype=float)
    if np.all(np.isnan(v)):
        summary["set"] = _set_advice(summary, lift, None, None, target_rpe, load_kg, bodyweight_kg)
        return summary
    mvt = cfg["mvt"]

    # personal profile overrides the generic one
    pct_fn = cfg["pct"]
    if personal_lv:
        a, b, mvt_p = personal_lv["a"], personal_lv["b"], personal_lv.get("mvt", mvt)
        out["model"] = f"your personal load-velocity profile ({personal_lv['n']} sessions)"
        mvt = mvt_p
        e1rm_mass = (mvt - a) / b if b < 0 else None
        pct_fn = (lambda vv: 100.0 * ((vv - a) / b) / e1rm_mass) if e1rm_mass else pct_fn

    # per-rep velocity drop: measured from the set if possible, else the lift default
    drop = cfg["drop"]
    good = ~np.isnan(v)
    if good.sum() >= 3:
        slope = -np.polyfit(np.arange(len(v))[good], v[good], 1)[0]
        if slope > 0.015:
            drop = float(np.clip(slope, 0.02, 0.15))
            out["notes"].append(f"Velocity drop per rep measured from this set: {drop:.3f} m/s.")
    out["mvt"], out["drop_per_rep"] = mvt, round(drop, 3)

    best = np.nanmax(v)
    for i, r in enumerate(reps):
        vi = v[i]
        if np.isnan(vi):
            r["vbt"] = None
            continue
        rir = max(0.0, (vi - mvt) / drop)
        rpe = float(np.clip(10 - rir, 5, 10))
        rpe = round(rpe * 2) / 2
        r["vbt"] = {
            "mean_velocity": round(vi, 3),
            "velocity_loss_pct": round(100 * (best - vi) / best, 1) if best > 0 else None,
            "zone": zone(lift, vi),
            "est_rir": round(min(rir, 5.0), 1),
            "rpe": rpe,
            "rpe_label": f"{rpe:g}" if rpe > 5 else "≤5",
        }
        if pct_fn is not None:
            r["vbt"]["est_pct_1rm"] = round(float(np.clip(pct_fn(vi), 30, 105)), 1)
        r["rpe"] = rpe

    # ---- set-level VBT ----
    first, last = v[good][0], v[good][-1]
    out["first_rep_velocity"] = round(float(first), 3)
    out["last_rep_velocity"] = round(float(last), 3)
    out["velocity_loss_pct"] = round(100 * (best - last) / best, 1) if best > 0 else None
    out["set_rpe"] = reps[-1].get("rpe")

    system_load = None
    if load_kg is not None:
        system_load = (load_kg + (bodyweight_kg or 0)) if lift in BODYWEIGHT_LIFTS else load_kg
        if lift in BODYWEIGHT_LIFTS and bodyweight_kg is None:
            system_load = None
            out["notes"].append("Add your bodyweight to get e1RM for pull-ups/dips (system mass = bodyweight + added load).")
    if system_load:
        # (a) velocity-based e1RM from the fastest rep
        if pct_fn is not None:
            p = float(np.clip(pct_fn(best), 30, 105))
            out["e1rm_velocity"] = _report_mass(system_load * 100 / p, lift, bodyweight_kg)
        # (b) RPE-based e1RM from reps done + RPE of the last rep (RTS chart)
        n = len(reps)
        if out["set_rpe"] is not None:
            p = pct_for(n, out["set_rpe"])
            out["e1rm_rpe"] = _report_mass(system_load * 100 / p, lift, bodyweight_kg)
    summary["set"] = _set_advice(summary, lift, out, v, target_rpe, load_kg, bodyweight_kg, system_load)
    return summary


def _report_mass(m, lift, bw):
    """For bodyweight lifts report e1RM as added load (what goes on the belt)."""
    if lift in BODYWEIGHT_LIFTS and bw:
        return {"total_kg": round(m, 1), "added_kg": round(m - bw, 1)}
    return {"total_kg": round(m, 1)}


CHECK_FIXES = {
    "Chin over the bar": {"fix": "Finish the pull: drive the elbows down to your back pockets and bring the chest to the bar instead of reaching with the chin.",
                          "cue": "Chest to the bar", "drills": "Flexed-arm hangs chin-over-bar 3x10-15 s; 5 s negatives from the top 3x3; reduce load ~5-10% until every rep clears"},
    "Depth: hip below knee": {"fix": "Sit deeper: control the descent and open the hips/knees out until the hip crease drops below the knee.",
                              "cue": "Sit between your heels", "drills": "Pause squats 3x3 at depth; box squats to a low box 3x5; ankle mobility daily"},
    "Depth: shoulder at or below elbow": {"fix": "Go deeper on every dip: lower until the shoulder is level with or below the elbow.",
                                          "cue": "Shoulders down to the elbows", "drills": "Paused dips at the bottom 3x3; slow 3 s eccentrics; shoulder mobility"},
    "Lockout": {"fix": "Finish every rep fully: squeeze the glutes and lock knees/hips (or elbows) before starting the next rep.",
                "cue": "Squeeze and hold 1 s at the top", "drills": "Paused lockouts / block pulls 3x3; hip thrusts 3x8; pin presses for pressing"},
    "Start from a dead hang": {"fix": "Start every rep from straight arms: let the elbows fully extend at the bottom.",
                               "cue": "Long arms at the bottom", "drills": "Dead hangs 3x30 s; slow full-range reps"},
    "No downward bar movement": {"fix": "Don't let the bar dip mid-pull: drive the hips through in one motion.",
                                 "cue": "Hips through to the bar", "drills": "Block pulls from knee height 3x3; hip thrusts 3x8"},
    "Finish in straight-arm support": {"fix": "Press all the way out to straight arms above the bar.",
                                       "cue": "Press the bar to your hips", "drills": "Straight-bar dips 3x8; support holds 3x20 s"},
    "Pause on the chest": {"fix": "Hold the bar motionless on the chest until the press command.",
                           "cue": "Sink and stop", "drills": "Competition-pause bench 3x3; 2-count pause bench"},
}


def _check_fix(name):
    for k, v in CHECK_FIXES.items():
        if name.startswith(k):
            return v
    return None


# ---------------------------------------------------------------------------
# Form breakdown + suggestions
# ---------------------------------------------------------------------------
BREAKDOWN_TIPS = {
    "velocity": "Bar speed dropped {loss:.0f}% from your best rep. Past ~20% the set is getting heavy; past ~30-40% technique usually starts to slip. For strength work, stop the set around 20-25% loss.",
    "score_drop": "Form score fell from {s1:g} to {s2:g}/10 by rep {rep}. Fatigue is changing your positions — end the set one rep earlier or drop the load ~5%.",
    "new_fault": "Rep {rep} shows '{fault}' which wasn't there on your first rep — a fatigue-driven breakdown. {fix}",
    "trunk": "Your torso angle at the start/bottom changed {d:+.0f}° vs your first rep by rep {rep} ({what}). {fix}",
    "lockout": "Lockout got shorter as the set went on (rep {rep}: {ang:.0f}° vs {ang1:.0f}° on rep {r1n}). Finish every rep with glutes squeezed and a 1-second hold.",
    "slow_concentric": "Took {t:.1f}s to come up vs {t1:.1f}s on rep {r1n} — that's a grinder.",
}


def _set_advice(summary, lift, out, v, target_rpe, load_kg, bodyweight_kg, system_load=None):
    all_reps = summary["reps"]
    res = {"breakdown": [], "suggestions": [], "next_set": None}
    if not all_reps:
        return res
    reps = [r for r in all_reps if r.get("partial") != "start"] or all_reps
    r1 = reps[0]
    s1 = r1["form_score"]

    # velocity loss
    if out and out.get("velocity_loss_pct") is not None and out["velocity_loss_pct"] >= 20:
        res["breakdown"].append({"type": "velocity", "rep": reps[-1]["rep"],
                                 "text": BREAKDOWN_TIPS["velocity"].format(loss=out["velocity_loss_pct"])})
    for r in reps[1:]:
        if s1 - r["form_score"] >= 1.5:
            res["breakdown"].append({"type": "score_drop", "rep": r["rep"],
                                     "text": BREAKDOWN_TIPS["score_drop"].format(s1=s1, s2=r["form_score"], rep=r["rep"])})
            break
    seen = {f["fault"] for f in r1["faults"]}
    for r in reps[1:]:
        for f in r["faults"]:
            if f["fault"] not in seen:
                seen.add(f["fault"])
                res["breakdown"].append({"type": "new_fault", "rep": r["rep"], "text": BREAKDOWN_TIPS["new_fault"].format(
                    rep=r["rep"], fault=f["fault"].replace("_", " "), fix=f.get("fix", ""))})
    for r in reps[1:]:
        d = _delta(r, r1, "trunk_from_vertical_bottom")
        if d is not None and d >= 10 and lift in ("squat", "deadlift"):
            what = "chest dropping / hips rising first"
            fix = "Brace harder before each rep and push chest and hips up together."
            res["breakdown"].append({"type": "trunk", "rep": r["rep"], "text": BREAKDOWN_TIPS["trunk"].format(
                d=d, rep=r["rep"], what=what, fix=fix).strip()})
            break
    if lift in ("squat", "deadlift"):
        key = "hip"
        a1 = (r1["angles_top"] or {}).get(key)
        for r in reps[1:]:
            a = (r["angles_top"] or {}).get(key)
            if a1 and a and a1 - a >= 8:
                res["breakdown"].append({"type": "lockout", "rep": r["rep"],
                                         "text": BREAKDOWN_TIPS["lockout"].format(rep=r["rep"], ang=a, ang1=a1, r1n=r1["rep"])})
                break
    t1 = r1["velocity"].get("concentric_time_s")
    for r in reps[1:]:
        t = r["velocity"].get("concentric_time_s")
        if t1 and t and t >= 1.5 * t1 and t - t1 >= 0.4:
            res["breakdown"].append({"type": "slow_concentric", "rep": r["rep"],
                                     "text": BREAKDOWN_TIPS["slow_concentric"].format(rep=r["rep"], t=t, t1=t1, r1n=r1["rep"])})
            break

    res["breakdown"].sort(key=lambda b: b["rep"])

    # failed / borderline standards come first: they cost the most points
    chk = {}
    for r in all_reps:
        for c in r["checks"]:
            if c["result"] in ("fail", "borderline", "check"):
                e = chk.setdefault(c["check"], {"n": 0, "fail": 0})
                e["n"] += 1
                e["fail"] += c["result"] == "fail"
    for name, e in sorted(chk.items(), key=lambda kv: (-kv[1]["fail"], -kv[1]["n"])):
        cf = _check_fix(name)
        if cf:
            res["suggestions"].append({"fault": name, "reps": e["n"], **cf})

    # top fixes for the whole set (most frequent / severe fault)
    counts = {}
    for r in all_reps:
        for f in r["faults"]:
            c = counts.setdefault(f["fault"], {"n": 0, "sev": 0, "f": f})
            c["n"] += 1
            c["sev"] = max(c["sev"], f["severity"])
    for k, c in sorted(counts.items(), key=lambda kv: (-kv[1]["sev"], -kv[1]["n"]))[:3]:
        f = c["f"]
        res["suggestions"].append({"fault": k, "reps": c["n"], "fix": f.get("fix"), "cue": f.get("cue"), "drills": f.get("drills")})
    res["suggestions"] = res["suggestions"][:3]

    # next set
    if out and out.get("set_rpe") is not None:
        rpe = out["set_rpe"]
        n = len(all_reps)
        ns = {"target_rpe": target_rpe, "reps": n}
        e1 = (out.get("e1rm_rpe") or out.get("e1rm_velocity") or {}).get("total_kg")
        if e1 and system_load:
            tgt = e1 * pct_for(n, target_rpe) / 100
            if lift in BODYWEIGHT_LIFTS and bodyweight_kg:
                tgt -= bodyweight_kg
            ns["load_kg"] = max(0.0, _round_load(tgt))
            ns["text"] = f"For {n} reps @ RPE {target_rpe:g}: about {ns['load_kg']:g} kg" + (" added" if lift in BODYWEIGHT_LIFTS else "")
        else:
            diff = pct_for(n, target_rpe) / pct_for(n, rpe)
            ns["change_pct"] = round(100 * (diff - 1), 1)
            if abs(ns["change_pct"]) < 1:
                ns["text"] = f"That set was right on RPE {target_rpe:g}. Keep the load."
            else:
                ns["text"] = (f"Last rep was ~RPE {rpe:g}. To hit RPE {target_rpe:g} for {n} reps, "
                              f"{'add' if diff > 1 else 'take off'} about {abs(ns['change_pct']):.0f}% "
                              f"(tell me the load for an exact number).")
        res["next_set"] = ns
    return res


# ---------------------------------------------------------------------------
# Personal load-velocity profile from history
# ---------------------------------------------------------------------------
def personal_profile(history_records, lift, min_sessions=2):
    """Fit v = a + b * system_mass from past sessions of this lift (best rep per session)."""
    pts = [(h["system_load_kg"], h["best_mean_velocity"]) for h in history_records
           if h.get("lift") == lift and h.get("system_load_kg") and h.get("best_mean_velocity")]
    if len(pts) < min_sessions:
        return None
    x, y = np.array(pts, dtype=float).T
    if np.ptp(x) < 0.08 * np.mean(x):  # need loads at least ~8% apart
        return None
    b, a = np.polyfit(x, y, 1)
    if b >= 0:
        return None
    return {"a": float(a), "b": float(b), "n": len(pts), "mvt": VBT[lift]["mvt"]}
