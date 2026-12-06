#!/usr/bin/env python3
"""Lift Analyzer: frame-by-frame streetlifting & powerlifting video analysis with VBT.

Usage:
  python scripts/analyze.py VIDEO --lift {squat,bench,deadlift,pullup,dip,muscleup} [options]

Outputs (in --out, default ./output/<video-name>/):
  <name>_analyzed.mp4   annotated video (real speed + per-rep slow-mo and freeze frames)
  metrics.csv           per-frame joint angles, positions, speed
  summary.json          reps, checks, faults, VBT, RPE, form scores, advice
  report.md             measured report
  frames/*.png          annotated key frames
"""
import argparse
import datetime as dt
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lift_rules import LIFTS  # noqa: E402
from pose import read_video, run_pose, smooth_landmarks, is_dark, enhance  # noqa: E402
from angles import compute_metrics, detect_view, pick_side  # noqa: E402
from bar_tracker import proxy_bar, track_seed, detect_plate_scale, auto_plate, height_scale  # noqa: E402
from reps import analyze_reps  # noqa: E402
from overlay import Renderer, render_video  # noqa: E402
import vbt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BARBELL = ("squat", "bench", "deadlift")

VIEW_NOTES = {
    "side": "Side view: hip, knee, ankle, trunk, elbow and shoulder angles and bar path are reliable. "
            "Knee cave-in and left/right symmetry cannot be judged.",
    "front": "Front view: knee cave-in, hip shift and left/right symmetry are reliable. "
             "Depth, trunk lean, hip/knee angles and bar path are low confidence.",
    "45deg": "45° view: a compromise. Most things are visible but every angle is distorted; "
             "treat numbers as approximate.",
    "unknown": "Could not determine the camera view.",
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--lift", required=True, choices=sorted(LIFTS))
    p.add_argument("--out", default=None)
    p.add_argument("--model", default="full", choices=["lite", "full", "heavy"])
    p.add_argument("--max-height", type=int, default=1280, help="downscale tall videos for speed")
    p.add_argument("--bar-seed", default=None, help="X,Y pixel of the bar end/plate centre on the FIRST frame (original resolution)")
    p.add_argument("--bar-box", type=int, default=80, help="tracker box size in pixels (original resolution)")
    p.add_argument("--auto-bar", action="store_true", help="find the plate automatically: seeds the bar tracker and sets the m/s scale")
    p.add_argument("--plate-px", type=float, default=None, help="plate diameter in pixels (original resolution) for m/s")
    p.add_argument("--auto-scale", action="store_true", help="try to find the 45 cm plate automatically for m/s")
    p.add_argument("--height-cm", type=float, default=None, help="your height: gives m/s when no plate is visible (pull-ups, dips)")
    p.add_argument("--load", type=float, default=None, help="load on the bar / belt in kg")
    p.add_argument("--bodyweight", type=float, default=None)
    p.add_argument("--target-rpe", type=float, default=8.0, help="RPE target for the next-set suggestion")
    p.add_argument("--slowmo", type=int, default=4)
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--no-history", action="store_true")
    p.add_argument("--history-dir", default=None, help="where past sessions are stored (default: <repo>/history)")
    return p.parse_args(argv)


def log(msg, quiet=False):
    if not quiet:
        print(msg, flush=True)


def run(video, lift, out=None, model="full", max_height=1280, bar_seed=None, bar_box=80, auto_bar=False,
        plate_px=None, auto_scale=False, height_cm=None, load=None, bodyweight=None, target_rpe=8.0,
        slowmo=4, graph=True, history=True, history_dir=None, quiet=False, progress=None):
    """Run the whole pipeline. Returns (summary dict, paths dict). `progress(step, text)` is optional."""
    def step(i, text):
        log(f"{i}/6 {text}", quiet)
        if progress:
            progress(i, text)

    name = os.path.splitext(os.path.basename(video))[0]
    out = out or os.path.join(os.getcwd(), "output", name)
    frames_dir = os.path.join(out, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    hist_dir = history_dir or os.path.join(REPO, "history")

    step(1, "reading video")
    frames, fps, scale = read_video(video, max_height)
    T = len(frames)
    h, w = frames[0].shape[:2]
    log(f"    {T} frames @ {fps:.1f} fps, {w}x{h} (scale {scale:.2f})", quiet)

    dark = is_dark(frames)
    if dark:
        log("    dark video: brightening for tracking", quiet)
        frames = [enhance(f) for f in frames]
    step(2, "tracking your joints on every frame")
    raw = run_pose(frames, fps, model)
    detected = float(np.mean(~np.isnan(raw[:, 0, 0])))
    if detected < 0.2:
        raise RuntimeError("No lifter detected in most frames. Film the whole body clearly, side-on.")
    lms, conf = smooth_landmarks(raw, fps)

    step(3, "measuring angles, view and bar path")
    view, ratio = detect_view(lms)
    side = pick_side(raw)
    df = compute_metrics(lms, fps, side, view)
    cfg = LIFTS[lift]
    body_h = float(np.nanmedian(df["ankle_y"] - df["shoulder_y"]) * 1.25)

    bar = proxy_bar(df, cfg["bar_proxy"])
    bar_source = f"body proxy ({cfg['bar_proxy']})"
    m_per_px, plate_d, scale_source = None, None, None

    seed = None
    if bar_seed:
        seed = tuple(float(v) * scale for v in str(bar_seed).split(","))
    elif auto_bar and lift in BARBELL:
        c, d = auto_plate(frames, body_h)
        if c:
            seed, plate_d = c, d
            bar_box = int(max(40, d * 0.3) / scale)
            m_per_px, scale_source = 0.45 / d, "plate (auto)"
    if seed:
        tracked = track_seed(frames, seed, box=max(20, int(bar_box * scale)))
        ok, why = validate_track(tracked, bar)
        if ok:
            bar = tracked
            bar_source = "bar tracker (auto plate)" if (auto_bar and not bar_seed) else "bar tracker from seed point"
        else:
            log(f"    bar tracker rejected ({why}), using body proxy", quiet)
            if not bar_seed:
                m_per_px, plate_d, scale_source = None, None, None

    if plate_px:
        plate_d = plate_px * scale
        m_per_px, scale_source = 0.45 / plate_d, "plate (given)"
    elif auto_scale and m_per_px is None:
        m_per_px, plate_d = detect_plate_scale(frames, body_h)
        scale_source = "plate (auto)" if m_per_px else None
    if m_per_px is None and height_cm:
        m_per_px = height_scale(lms, height_cm)
        scale_source = "your height" if m_per_px else None
    unit = "m/s" if m_per_px else "px/s"

    vel_pts = bar if lift in BARBELL else np.stack([df[f"{cfg['signal']}_x"], df[f"{cfg['signal']}_y"]], axis=1)

    step(4, "finding reps, checks and faults")
    reps, vel = analyze_reps(df, lift, fps, view, bar, vel_pts, m_per_px, bar_is_proxy=bar_source.startswith("body"))
    df["bar_x"], df["bar_y"], df["vertical_speed"] = bar[:, 0], bar[:, 1], vel
    df["low_confidence"] = ~conf[:, [11, 12, 23, 24, 25, 26]].any(axis=1)
    df.round(2).to_csv(os.path.join(out, "metrics.csv"), index=False)

    quality = {
        "frames": T, "fps": round(fps, 2), "resolution": [w, h],
        "lifter_detected_frac": round(detected, 3),
        "low_confidence_frac": round(float(df["low_confidence"].mean()), 3),
        "view": view, "view_ratio": None if np.isnan(ratio) else round(float(ratio), 3),
        "camera_side": side, "bar_source": bar_source, "brightened": dark,
        "ignored_movements": df.attrs.get("rejected_moves", []),
        "speed_unit": unit, "scale_source": scale_source, "plate_diameter_px": plate_d,
        "angle_error_note": "2D single-camera estimates, roughly +/-5-10 degrees",
        "view_note": VIEW_NOTES[view],
    }
    summary = {
        "lift": lift, "lift_name": cfg["name"], "video": os.path.abspath(video),
        "analyzed_at": dt.datetime.now().isoformat(timespec="seconds"),
        "bodyweight_kg": bodyweight, "load_kg": load,
        "quality": quality, "rep_count": len(reps), "reps": reps,
    }
    records = load_history(hist_dir) if history else []
    personal = vbt.personal_profile(records, lift)
    vbt.enrich(summary, lift, load, bodyweight, target_rpe, personal)
    log(f"    {len(reps)} rep(s) found", quiet)

    step(5, "drawing the edited video")
    renderer = Renderer(frames, lms, conf, df, reps, lift, view, side, bar, vel, fps, unit, graph=graph)
    renderer.set_info = summary.get("set")
    video_out = os.path.join(out, f"{name}_analyzed.mp4")
    render_video(renderer, video_out, video, frames_dir, slowmo=slowmo)

    step(6, "writing the report")
    prev = last_of(records, lift)
    summary["comparison"] = compare(summary, prev) if prev else None
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=_json)
    report_path = os.path.join(out, "report.md")
    with open(report_path, "w") as f:
        f.write(make_report(summary))
    if history:
        save_history(summary, name, hist_dir)
    paths = {"out": out, "video": video_out, "report": report_path,
             "summary": os.path.join(out, "summary.json"), "frames": frames_dir}
    return summary, paths


def validate_track(tracked, proxy):
    """A tracked 'plate' must move WITH the lifter (hands/shoulders), otherwise it is
    probably something else (a strap on the rack, a plate on the floor, the mirror)."""
    if tracked is None:
        return False, "tracker unavailable"
    ty, py = tracked[:, 1], proxy[:, 1]
    good = ~np.isnan(ty) & ~np.isnan(py)
    if good.mean() < 0.6:
        return False, "lost the plate for most of the video"
    t, p = ty[good], py[good]
    prng = np.percentile(p, 95) - np.percentile(p, 5)
    trng = np.percentile(t, 95) - np.percentile(t, 5)
    if prng > 0 and trng < 0.35 * prng:
        return False, "plate barely moved while the lifter did"
    if np.std(t) == 0 or np.std(p) == 0:
        return False, "no movement"
    c = np.corrcoef(np.diff(t), np.diff(p))[0, 1] if len(t) > 3 else 0
    c2 = np.corrcoef(t, p)[0, 1]
    if max(c, c2) < 0.6:
        return False, f"plate moves differently from the lifter (corr {max(c, c2):.2f})"
    return True, ""


def main():
    a = parse_args()
    _, paths = run(a.video, a.lift, a.out, a.model, a.max_height, a.bar_seed, a.bar_box, a.auto_bar,
                   a.plate_px, a.auto_scale, a.height_cm, a.load, a.bodyweight, a.target_rpe,
                   a.slowmo, not a.no_graph, not a.no_history, a.history_dir)
    print(f"\nDone. Outputs in {paths['out']}\n  video:   {paths['video']}\n  report:  {paths['report']}")


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ---------- history ----------
def _rep_stats(s):
    reps = s.get("reps") or []
    if not reps:
        return {}
    vels = [r["velocity"]["mean_concentric"] for r in reps if r["velocity"].get("mean_concentric") is not None]
    out = {
        "reps": len(reps),
        "best_mean_velocity": float(np.max(vels)) if vels else None,
        "speed_unit": s["quality"]["speed_unit"],
        "avg_form_score": float(np.mean([r["form_score"] for r in reps])),
        "faults": sum(len(r["faults"]) for r in reps),
        "checks_failed": sum(1 for r in reps for c in r["checks"] if c["result"] in ("fail", "borderline")),
    }
    v = s.get("vbt") or {}
    if v.get("set_rpe") is not None:
        out["set_rpe"] = v["set_rpe"]
    if v.get("velocity_loss_pct") is not None:
        out["velocity_loss_pct"] = v["velocity_loss_pct"]
    e1 = v.get("e1rm_rpe") or v.get("e1rm_velocity")
    if e1:
        out["e1rm_kg"] = e1.get("added_kg", e1["total_kg"])
    key = LIFTS[s["lift"]]["key_angles"][0]
    b = [r["angles_bottom"].get(key) for r in reps if r["angles_bottom"].get(key) is not None]
    if b:
        out[f"bottom_{key}_angle"] = float(np.mean(b))
    return out


def save_history(summary, name, hist_dir):
    os.makedirs(hist_dir, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    st = _rep_stats(summary)
    lift = summary["lift"]
    sys_load = None
    if summary["load_kg"] is not None:
        sys_load = summary["load_kg"] + (summary["bodyweight_kg"] or 0) if lift in vbt.BODYWEIGHT_LIFTS else summary["load_kg"]
        if lift in vbt.BODYWEIGHT_LIFTS and summary["bodyweight_kg"] is None:
            sys_load = None
    rec = {"lift": lift, "video": name, "analyzed_at": summary["analyzed_at"],
           "view": summary["quality"]["view"], "load_kg": summary["load_kg"], "bodyweight_kg": summary["bodyweight_kg"],
           "system_load_kg": sys_load,
           "best_mean_velocity": st.get("best_mean_velocity") if st.get("speed_unit") == "m/s" else None,
           "stats": st}
    with open(os.path.join(hist_dir, f"{stamp}_{lift}_{name}.json"), "w") as f:
        json.dump(rec, f, indent=2, default=_json)


def load_history(hist_dir):
    recs = []
    for fp in sorted(glob.glob(os.path.join(hist_dir, "*.json"))):
        try:
            with open(fp) as f:
                recs.append(json.load(f))
        except Exception:
            pass
    return recs


def last_of(records, lift):
    same = [r for r in records if r.get("lift") == lift]
    return same[-1] if same else None


def compare(summary, prev):
    now = _rep_stats(summary)
    out = {"previous_video": prev["video"], "previous_date": prev["analyzed_at"],
           "same_view": prev.get("view") == summary["quality"]["view"],
           "previous_load_kg": prev.get("load_kg"), "changes": {}}
    for k, v in now.items():
        pv = prev["stats"].get(k)
        if isinstance(v, (int, float)) and isinstance(pv, (int, float)):
            out["changes"][k] = {"before": round(pv, 3), "now": round(v, 3), "delta": round(v - pv, 3)}
    return out


# ---------- report ----------
def make_report(s):
    q = s["quality"]
    L = [f"# {s['lift_name']} analysis", "",
         f"Video: `{os.path.basename(s['video'])}`  ",
         f"Analysed: {s['analyzed_at']}  "]
    if s["load_kg"] is not None:
        L.append(f"Load: {s['load_kg']} kg  ")
    if s["bodyweight_kg"]:
        L.append(f"Bodyweight: {s['bodyweight_kg']} kg  ")
    L += ["", "## 1. Lift, view and data quality", "",
          f"- Reps found: **{s['rep_count']}**",
          f"- Camera view: **{q['view']}** (camera-side: {q['camera_side']}). {q['view_note']}",
          f"- Lifter detected in {q['lifter_detected_frac']*100:.0f}% of frames; "
          f"{q['low_confidence_frac']*100:.0f}% of frames low-confidence.",
          f"- Bar position: {q['bar_source']}. Speed unit: {q['speed_unit']}"
          + (f" (scale from {q['scale_source']})" if q.get("scale_source") else
             " (add --auto-bar, --plate-px or --height-cm for m/s)") + ".",
          f"- Angle accuracy: {q['angle_error_note']}."]
    if q.get("ignored_movements"):
        L.append("- Movements ignored (not reps): " + "; ".join(f"{m['time_s']} s — {m['reason']}" for m in q["ignored_movements"]))
    L.append("")
    if not s["reps"]:
        L += ["No complete reps were detected. Check that the whole lift is in frame and the lift type is correct.", ""]
        return "\n".join(L)

    # ---- per-rep scorecard ----
    v = s.get("vbt") or {}
    L += ["## 2. Rep scorecard: speed, RPE and form", ""]
    L.append("| Rep | Mean speed | Velocity loss | Zone | Est. RPE (RIR) | Form /10 | Biggest issue |")
    L.append("|---|---|---|---|---|---|---|")
    for r in s["reps"]:
        rv = r.get("vbt") or {}
        sp = f"{r['velocity']['mean_concentric']} {r['velocity']['unit']}"
        loss = f"{rv['velocity_loss_pct']}%" if rv.get("velocity_loss_pct") is not None else "-"
        rpe = f"{rv['rpe_label']} ({rv['est_rir']:g})" if rv else "-"
        issue = r["form_deductions"][0] if r["form_deductions"] else "clean"
        L.append(f"| {r['rep']} | {sp} | {loss} | {rv.get('zone', '-')} | {rpe} | **{r['form_score']:g}** | {issue} |")
    L.append("")
    if v.get("available"):
        L.append(f"- Model: {v['model']}; max-effort speed (MVT) {v['mvt']} m/s; speed lost per rep {v['drop_per_rep']} m/s.")
        if v.get("velocity_loss_pct") is not None:
            L.append(f"- Set velocity loss: **{v['velocity_loss_pct']}%** (first {v['first_rep_velocity']} → last {v['last_rep_velocity']} m/s).")
        if v.get("set_rpe") is not None:
            L.append(f"- Set RPE (last rep): **{v['set_rpe']:g}**.")
        for key, label in (("e1rm_velocity", "e1RM from bar speed"), ("e1rm_rpe", "e1RM from reps × RPE")):
            if v.get(key):
                e = v[key]
                L.append(f"- {label}: **{e.get('added_kg', e['total_kg'])} kg**" + (" added" if "added_kg" in e else ""))
    for n in v.get("notes", []):
        L.append(f"- _{n}_")
    L.append("- RPE from bar speed is an estimate (±1 RPE). It gets sharper as your history builds a personal profile.")
    L.append("")

    # ---- breakdown + suggestions ----
    st = s.get("set") or {}
    L += ["## 3. Form breakdown across the set", ""]
    if st.get("breakdown"):
        for b in st["breakdown"]:
            L.append(f"- **Rep {b['rep']}:** {b['text']}")
    else:
        L.append("- No breakdown detected: positions stayed consistent from first to last rep.")
    L.append("")
    L += ["## 4. What to fix", ""]
    if st.get("suggestions"):
        for g in st["suggestions"]:
            L.append(f"- **{g['fault'].replace('_', ' ').title()}** (reps affected: {g['reps']}): {g['fix']}")
            L.append(f"  - Cue: *{g['cue']}*")
            L.append(f"  - Drills: {g['drills']}")
    else:
        L.append("- No measurable faults. Check the freeze frames for things landmarks can't measure (back rounding, bar touch point).")
    if st.get("next_set"):
        L += ["", f"**Next set:** {st['next_set']['text']}"]
    L.append("")

    # ---- standards ----
    L += ["## 5. Rep-by-rep standards", ""]
    for r in s["reps"]:
        no = any(c["result"] == "fail" for c in r["checks"])
        L.append(f"**Rep {r['rep']}** ({round(r['start']/q['fps'], 2)}–{round(r['end']/q['fps'], 2)} s), form {r['form_score']:g}/10"
                 + (" — **NO-REP**" if no else "") + (" — _started before the video_" if r.get("partial") == "start" else ""))
        L.append("")
        L.append("| Check | Result | Evidence | Time |")
        L.append("|---|---|---|---|")
        for c in r["checks"]:
            L.append(f"| {c['check']} | **{c['result'].upper()}** | {c['evidence']} | {c['time_s']} s |")
        if r["form_deductions"]:
            L.append("")
            L.append("Deductions: " + "; ".join(r["form_deductions"]))
        L.append("")

    # ---- joint numbers ----
    L += ["## 6. Joint-by-joint numbers", ""]
    keys = LIFTS[s["lift"]]["key_angles"]
    L.append("| Rep | Phase times (setup / con / ecc) | " + " | ".join(f"{k} bottom / top / range" for k in keys)
             + " | Trunk vs vertical at bottom | Peak speed | Sticking point |")
    L.append("|" + "---|" * (5 + len(keys)))
    for r in s["reps"]:
        cells = []
        for k in keys:
            b, t = r["angles_bottom"].get(k), r["angles_top"].get(k)
            lo, hi = r["angle_range"][k]
            cells.append(f"{_f(b)}° / {_f(t)}° / {_f(lo)}-{_f(hi)}°")
        sp = r["sticking_point"]
        spt = f"{sp['time_s']} s ({sp['speed']} {sp['unit']})" if sp else "none (smooth)"
        L.append(f"| {r['rep']} | {r['time'].get('setup_s', 0)} s / {r['time']['concentric_s']} s / {r['time']['eccentric_s']} s | "
                 + " | ".join(cells)
                 + f" | {_f(r['trunk_from_vertical_bottom'])}° | {r['velocity']['peak_concentric']} {r['velocity']['unit']} | {spt} |")
    L.append("")

    if s.get("comparison"):
        c = s["comparison"]
        L += ["## 7. Compared with your last session", "",
              f"Previous: `{c['previous_video']}` ({c['previous_date']}"
              + (f", {c['previous_load_kg']} kg" if c.get("previous_load_kg") is not None else "") + ")"
              + ("" if c["same_view"] else " — **different camera view, compare with care**"), ""]
        for k, d in c["changes"].items():
            L.append(f"- {k.replace('_', ' ')}: {d['before']} → {d['now']} ({d['delta']:+})")
        L.append("")

    L += ["---",
          "_Numbers are measured by the pipeline; RPE and e1RM are estimates. Not medical advice: see a qualified physio for pain or injury._", ""]
    return "\n".join(L)


def _f(x):
    return "-" if x is None else f"{x:.0f}"


if __name__ == "__main__":
    main()
