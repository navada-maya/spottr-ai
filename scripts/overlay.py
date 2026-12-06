"""Draw the analysis overlay and render the edited video."""
import os
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

from lift_rules import SKELETON, ANGLE_DEFS, LIFTS

GREEN = (80, 220, 100)
YELLOW = (40, 210, 240)
RED = (60, 60, 235)
WHITE = (255, 255, 255)
CYAN = (230, 200, 60)
GREY = (150, 150, 150)
BLACK = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX
RESULT_COLOR = {"pass": GREEN, "fail": RED, "borderline": YELLOW}


def _p(pt):
    return None if pt is None or np.any(np.isnan(pt)) else (int(pt[0]), int(pt[1]))


def text(img, s, org, scale, color=WHITE, thick=None, bg=True):
    thick = thick or max(1, int(scale * 2))
    s = s.replace("°", " deg").encode("ascii", "replace").decode()
    (tw, th), base = cv2.getTextSize(s, FONT, scale, thick)
    x, y = int(org[0]), int(org[1])
    if bg:
        pad = int(4 * scale) + 2
        ov = img.copy()
        cv2.rectangle(ov, (x - pad, y - th - pad), (x + tw + pad, y + base + pad), BLACK, -1)
        cv2.addWeighted(ov, 0.6, img, 0.4, 0, img)
    cv2.putText(img, s, (x, y), FONT, scale, color, thick, cv2.LINE_AA)
    return th + base + int(10 * scale)


class Renderer:
    def __init__(self, frames, lms, conf, df, reps, lift, view, side, bar, vel, fps, unit, graph=True):
        self.frames, self.lms, self.conf, self.df = frames, lms, conf, df
        self.reps, self.lift, self.view, self.side = reps, lift, view, side
        self.bar, self.vel, self.fps, self.unit = bar, vel, fps, unit
        self.cfg = LIFTS[lift]
        h, w = frames[0].shape[:2]
        self.h, self.w = h, w
        self.fs = max(0.45, h / 1300.0)  # font scale
        self.lw = max(2, int(h / 360))
        self.graph = graph
        self.panel_w = max(320, int(w * 0.5)) if graph else 0
        if graph:
            self._build_graph()
        self.fault_frames = {}
        for r in reps:
            for f in r["faults"]:
                lo, hi = f["frame"] - int(0.4 * fps), f["frame"] + int(0.4 * fps)
                for fr in range(max(0, lo), min(len(frames), hi + 1)):
                    self.fault_frames.setdefault(fr, set()).update(f["joints"])

    # ---------- helpers ----------
    def rep_at(self, i):
        for r in self.reps:
            if r["start"] <= i <= r["end"]:
                return r
        return None

    def phase_at(self, i):
        r = self.rep_at(i)
        if not r:
            return "setup / rest"
        for name, (a, b) in r["phases"].items():
            if a <= i <= b:
                if abs(i - r["turn"]) <= max(1, int(0.08 * self.fps)):
                    return "bottom" if self.cfg["turn"] == "down" else "top"
                return name
        return "-"

    def _sides(self):
        return [self.side] if self.view == "side" else ["L", "R"]

    # ---------- drawing ----------
    def draw_frame(self, i, callouts=None, banner=None):
        img = self.frames[i].copy()
        lm = self.lms[i]
        bad_joints = self.fault_frames.get(i, set())

        # reference lines
        if self.lift in ("squat", "deadlift") and self.view != "front":
            mx = self.df["midfoot_x"].iloc[i]
            if not np.isnan(mx):
                cv2.line(img, (int(mx), 0), (int(mx), self.h), GREY, 1, cv2.LINE_AA)
        if self.lift == "squat":
            ky = self.df["knee_y"].iloc[i]
            hy = self.df["hip_y"].iloc[i]
            if not np.isnan(ky):
                c = GREEN if hy > ky else YELLOW
                cv2.line(img, (0, int(ky)), (self.w, int(ky)), c, 1, cv2.LINE_AA)
        if self.lift == "dip":
            ey = self.df["elbow_y"].iloc[i]
            if not np.isnan(ey):
                c = GREEN if self.df["shoulder_y"].iloc[i] >= ey else YELLOW
                cv2.line(img, (0, int(ey)), (self.w, int(ey)), c, 1, cv2.LINE_AA)
        if self.lift in ("pullup", "muscleup"):
            wy = self.df["wrist_y"].iloc[i]
            if not np.isnan(wy):
                cv2.line(img, (0, int(wy)), (self.w, int(wy)), GREY, 1, cv2.LINE_AA)

        # bar path trail (current rep, fading)
        r = self.rep_at(i)
        start = r["start"] if r else max(0, i - int(2 * self.fps))
        pts = [(_p(self.bar[k]), k) for k in range(start, i + 1)]
        pts = [(p, k) for p, k in pts if p]
        for (p1, _), (p2, k) in zip(pts, pts[1:]):
            alpha = 0.3 + 0.7 * (k - start) / max(1, i - start)
            col = tuple(int(c * alpha) for c in CYAN)
            cv2.line(img, p1, p2, col, self.lw, cv2.LINE_AA)
        bp = _p(self.bar[i])
        if bp:
            cv2.circle(img, bp, self.lw * 3, CYAN, -1, cv2.LINE_AA)

        # skeleton
        for a, b in SKELETON:
            pa, pb = _p(lm[a, :2]), _p(lm[b, :2])
            if pa and pb:
                cv2.line(img, pa, pb, WHITE, self.lw, cv2.LINE_AA)

        # joints + angle arcs
        for s in self._sides():
            for name in self.cfg["key_angles"]:
                a, v, c = ANGLE_DEFS[name]
                off = 0 if s == "L" else 1
                a, v, c = a + off, v + off, c + off
                pa, pv, pc = lm[a, :2], lm[v, :2], lm[c, :2]
                if np.any(np.isnan([*pa, *pv, *pc])):
                    continue
                col = RED if name in bad_joints else (GREEN if self.conf[i, v] else YELLOW)
                ang = self.df[f"{name}_{s}"].iloc[i]
                self._arc(img, pv, pa, pc, col)
                cv2.circle(img, _p(pv), self.lw * 3, col, -1, cv2.LINE_AA)
                lbl = f"{name.upper()} {ang:.0f}" if not np.isnan(ang) else name
                dx = 12 if (s == "L") == (self.view != "front") else -int(110 * self.fs)
                text(img, lbl, (pv[0] + dx, pv[1] - 8), self.fs * 0.8, col)

        # HUD
        y = int(40 * self.fs) + 10
        x = 15
        y += text(img, f"{self.cfg['name']}  |  view: {self.view}", (x, y), self.fs)
        nrep = len(self.reps)
        rn = self.reps.index(r) + 1 if r else 0
        y += text(img, f"Rep {rn}/{nrep}  |  {self.phase_at(i)}", (x, y), self.fs)
        if r and r.get("form_score") is not None:
            fs_ = r["form_score"]
            col = GREEN if fs_ >= 8 else (YELLOW if fs_ >= 6 else RED)
            rv = r.get("vbt") or {}
            extra = f"  |  RPE {rv['rpe_label']}" if rv.get("rpe_label") else ""
            y += text(img, f"Form {fs_:g}/10{extra}", (x, y), self.fs, col)
        vv = self.vel[i]
        if not np.isnan(vv):
            fmt = f"{vv:+.2f} {self.unit}" if self.unit == "m/s" else f"{vv:+.0f} {self.unit}"
            y += text(img, f"vertical speed {fmt}", (x, y), self.fs)
        y += text(img, f"t = {i / self.fps:.2f} s", (x, y), self.fs * 0.8, GREY)

        if banner:
            text(img, banner, (x, self.h - int(30 * self.fs)), self.fs * 1.1, YELLOW)
        if callouts:
            yy = y + 10
            for s, col in callouts:
                yy += text(img, s, (x, yy), self.fs * 0.85, col)

        if self.graph:
            img = np.hstack([img, self._graph_frame(i)])
        return img

    def _arc(self, img, v, a, c, col):
        r = int(self.h / 22)
        a1 = np.degrees(np.arctan2(a[1] - v[1], a[0] - v[0]))
        a2 = np.degrees(np.arctan2(c[1] - v[1], c[0] - v[0]))
        d = (a2 - a1) % 360
        if d > 180:
            a1, a2 = a2, a1
            d = 360 - d
        cv2.ellipse(img, _p(v), (r, r), 0, a1, a1 + d, col, max(1, self.lw - 1), cv2.LINE_AA)

    # ---------- graph panel ----------
    def _build_graph(self):
        W, H = self.panel_w, self.h
        bg = np.full((H, W, 3), 25, np.uint8)
        T = len(self.frames)
        self.gx = lambda k: int(20 + (W - 40) * k / max(1, T - 1))
        names = self.cfg["graph_angles"]
        colors = [(80, 180, 255), (120, 255, 160), (255, 160, 120)]
        rows = len(names) + 1
        top = int(60 * self.fs)
        rh = (H - top - 20) // rows
        text(bg, "Joint angles & speed over time", (20, int(35 * self.fs)), self.fs * 0.8, WHITE, bg=False)
        for r in self.reps:
            x0, x1 = self.gx(r["start"]), self.gx(r["end"])
            cv2.rectangle(bg, (x0, top), (x1, H - 20), (45, 45, 45), -1)
            cv2.putText(bg, f"R{r['rep']}", (x0 + 3, H - 26), FONT, 0.5, GREY, 1, cv2.LINE_AA)
        series = [(n, self.df[n].to_numpy(), 0, 180, "") for n in names]
        vmax = np.nanmax(np.abs(self.vel)) if np.any(~np.isnan(self.vel)) else 1
        series.append(("speed", self.vel, -vmax, vmax, ""))
        for k, (n, ys, lo, hi, u) in enumerate(series):
            y0 = top + k * rh + 10
            y1 = y0 + rh - 20
            cv2.line(bg, (20, y1), (W - 20, y1), (70, 70, 70), 1)
            text(bg, f"{n}", (24, y0 + 16), self.fs * 0.6, colors[k % 3], bg=False)
            pts = []
            for t in range(len(ys)):
                if np.isnan(ys[t]):
                    if len(pts) > 1:
                        cv2.polylines(bg, [np.array(pts)], False, colors[k % 3], 2, cv2.LINE_AA)
                    pts = []
                    continue
                yy = int(y1 - (ys[t] - lo) / (hi - lo + 1e-9) * (y1 - y0))
                pts.append((self.gx(t), yy))
            if len(pts) > 1:
                cv2.polylines(bg, [np.array(pts)], False, colors[k % 3], 2, cv2.LINE_AA)
        self.graph_bg = bg
        self.graph_series = series
        self.graph_top, self.graph_rh = top, rh

    def _graph_frame(self, i):
        g = self.graph_bg.copy()
        x = self.gx(i)
        cv2.line(g, (x, self.graph_top), (x, self.h - 20), WHITE, 1)
        for k, (n, ys, lo, hi, u) in enumerate(self.graph_series):
            if not np.isnan(ys[i]):
                y0 = self.graph_top + k * self.graph_rh + 10
                val = f"{ys[i]:.0f}{u}" if n != "speed" else (f"{ys[i]:+.2f}" if self.unit == "m/s" else f"{ys[i]:+.0f}")
                text(g, val, (self.panel_w - int(110 * self.fs), y0 + 16), self.fs * 0.6, WHITE, bg=False)
        return g


def _callouts_for(r, kind, renderer=None, fr=None):
    out = []
    if kind == "bottom":
        for k in renderer.cfg["key_angles"]:
            v = renderer.df[k].iloc[fr]
            if not np.isnan(v):
                out.append((f"{k}: {v:.0f} deg", WHITE))
        for c in r["checks"]:
            out.append((f"{c['check']}: {c['result'].upper()}", RESULT_COLOR.get(c["result"], YELLOW)))
    elif kind == "sticking":
        sp = r["sticking_point"]
        out.append((f"Sticking point: speed drops to {sp['speed']} {sp['unit']}", YELLOW))
    elif kind == "fault":
        f = r["faults"][0]
        out.append((f"FAULT: {f['fault'].replace('_', ' ')}", RED))
        out.append((f["evidence"], WHITE))
        if f.get("cue"):
            out.append((f"Cue: {f['cue']}", GREEN))
    return out


def render_video(renderer, out_path, src_video, frames_dir, slowmo=4, freeze_s=2.0):
    fps = renderer.fps
    T = len(renderer.frames)
    os.makedirs(frames_dir, exist_ok=True)
    tmp = tempfile.mkdtemp()
    raw = os.path.join(tmp, "raw.mp4")
    first = renderer.draw_frame(0)
    H, W = first.shape[:2]
    vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    # pass 1: full clip, real speed
    for i in range(T):
        vw.write(renderer.draw_frame(i))

    # pass 2: per-rep breakdown with slow motion and freeze frames
    for r in renderer.reps:
        n = r["rep"]
        card = np.zeros((H, W, 3), np.uint8)
        text(card, f"Rep {n} breakdown", (W // 2 - int(200 * renderer.fs), H // 2), renderer.fs * 1.6, WHITE, bg=False)
        for _ in range(int(fps)):
            vw.write(card)
        bottom = r["bottom_frame"] if renderer.cfg["turn"] == "down" else r["turn"]
        lo = max(r["start"], bottom - int(0.8 * fps))
        hi = min(r["end"], bottom + int(0.8 * fps))
        for i in range(lo, hi + 1):
            f = renderer.draw_frame(i, banner=f"{slowmo}x slow motion")
            for _ in range(slowmo):
                vw.write(f)
        events = [("bottom" if renderer.cfg["turn"] == "down" else "top", bottom, "bottom")]
        if r["sticking_point"]:
            events.append(("sticking point", r["sticking_point"]["frame"], "sticking"))
        if r["faults"]:
            events.append(("fault", r["faults"][0]["frame"], "fault"))
        for label, fr, kind in events:
            img = renderer.draw_frame(fr, callouts=_callouts_for(r, kind, renderer, fr), banner=f"FREEZE: {label}")
            cv2.imwrite(os.path.join(frames_dir, f"rep{n}_{label.replace(' ', '_')}.png"), img)
            for _ in range(int(freeze_s * fps)):
                vw.write(img)
        cv2.imwrite(os.path.join(frames_dir, f"rep{n}_setup.png"), renderer.draw_frame(r["start"]))
        cv2.imwrite(os.path.join(frames_dir, f"rep{n}_lockout.png"), renderer.draw_frame(r["end"] if renderer.cfg["turn"] == "down" else r["turn"]))
    # final card: set summary
    card = summary_card(renderer, W, H)
    for _ in range(int(5 * fps)):
        vw.write(card)
    cv2.imwrite(os.path.join(frames_dir, "set_summary.png"), card)
    vw.release()

    ff = find_ffmpeg()
    if ff:
        cmd = [ff, "-y", "-loglevel", "error", "-i", raw, "-i", src_video,
               "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
               "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:a", "aac",
               "-movflags", "+faststart", out_path]
        subprocess.run(cmd, check=True)
    else:
        shutil.copy(raw, out_path)
    shutil.rmtree(tmp, ignore_errors=True)
    return out_path


def find_ffmpeg():
    """System ffmpeg, else the one bundled with imageio-ffmpeg (handy on Windows)."""
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def summary_card(renderer, W, H, summary=None):
    fs = renderer.fs
    card = np.full((H, W, 3), 18, np.uint8)
    y = int(70 * fs)
    x = int(30 * fs)
    y += text(card, f"{renderer.cfg['name']} - set summary", (x, y), fs * 1.4, WHITE, bg=False) + int(10 * fs)
    head = "Rep   Speed      RPE    Form"
    y += text(card, head, (x, y), fs * 1.0, GREY, bg=False)
    for r in renderer.reps:
        rv = r.get("vbt") or {}
        v = r["velocity"]["mean_concentric"]
        sp = (f"{v:.2f} m/s" if renderer.unit == "m/s" else f"{v:.0f} px/s") if v is not None else "-"
        rpe = rv.get("rpe_label", "-")
        fs_ = r.get("form_score", 0)
        col = GREEN if fs_ >= 8 else (YELLOW if fs_ >= 6 else RED)
        y += text(card, f" {r['rep']:<4} {sp:<10} {rpe:<6} {fs_:g}/10", (x, y), fs * 1.0, col, bg=False)
    st = getattr(renderer, "set_info", None) or {}
    y += int(20 * fs)
    for b in (st.get("breakdown") or [])[:3]:
        for line in _wrap(f"Rep {b['rep']}: {b['text']}", 46):
            y += text(card, line, (x, y), fs * 0.75, YELLOW, bg=False)
        y += int(6 * fs)
    ns = st.get("next_set")
    if ns:
        y += int(10 * fs)
        for line in _wrap("Next set: " + ns["text"], 46):
            y += text(card, line, (x, y), fs * 0.8, GREEN, bg=False)
    return card


def _wrap(s, n):
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return lines
