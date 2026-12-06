#!/usr/bin/env python3
"""Spottr AI: macOS menu bar app.

Controls the Telegram bot running on this Mac:
  • start / stop / restart the bot (auto-restarts if it crashes)
  • keep the Mac awake while the bot runs
  • your own profile: bodyweight, height, target RPE
  • bot settings: token, invite code, daily limit, pose model
  • live status: running, videos today, users, queue
  • start at login
"""
import json
import os
import plistlib
import re
import signal
import subprocess
import sys
import time
import webbrowser
from datetime import date

import rumps

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ENV = os.path.join(REPO, ".env")
DATA = os.path.join(REPO, "data")
LOGS = os.path.join(REPO, "logs")
BOT = os.path.join(REPO, "bot", "spottr_bot.py")
PY = os.path.join(REPO, ".venv", "bin", "python")
if not os.path.exists(PY):
    PY = sys.executable
AGENT = os.path.expanduser("~/Library/LaunchAgents/ai.spottr.menubar.plist")
APP_PATH = os.path.expanduser("~/Applications/Spottr AI.app")
ICON = os.path.join(HERE, "icon.png")


# ---------------------------------------------------------------- helpers
def read_env():
    env = {}
    if os.path.exists(ENV):
        for line in open(ENV, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def write_env(key, value):
    lines, found = [], False
    if os.path.exists(ENV):
        lines = open(ENV, encoding="utf-8").read().splitlines()
    for i, line in enumerate(lines):
        if re.match(rf"\s*{re.escape(key)}\s*=", line):
            lines[i] = f"{key}={value}"
            found = True
    if not found:
        lines.append(f"{key}={value}")
    with open(ENV, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.chmod(ENV, 0o600)


def jload(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def owner():
    return jload(os.path.join(DATA, "owner.json"), {})


def profile_path(uid):
    d = os.path.join(DATA, "users", str(uid))
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "profile.json")


def ask(title, message, default="", secure=False):
    w = rumps.Window(message=message, title=title, default_text=str(default or ""),
                     ok="Save", cancel="Cancel", dimensions=(320, 24), secure=secure)
    r = w.run()
    return r.text.strip() if r.clicked else None


# ---------------------------------------------------------------- app
class Spottr(rumps.App):
    def __init__(self):
        super().__init__("Spottr AI", title="🏋️", quit_button=None)
        self.proc = None
        self.caff = None
        self.want_running = False
        self.restarts = []
        os.makedirs(LOGS, exist_ok=True)
        os.makedirs(DATA, exist_ok=True)

        self.i_status = rumps.MenuItem("Spottr AI: stopped")
        self.i_stats = rumps.MenuItem("—")
        self.i_start = rumps.MenuItem("▶︎ Start bot", callback=self.start_bot)
        self.i_stop = rumps.MenuItem("■ Stop bot", callback=self.stop_bot)
        self.i_restart = rumps.MenuItem("↻ Restart bot", callback=self.restart_bot)

        self.m_profile = rumps.MenuItem("👤 My profile")
        self.i_bw = rumps.MenuItem("Bodyweight…", callback=lambda _: self.set_profile("bodyweight", "Bodyweight (kg)", 30, 250))
        self.i_h = rumps.MenuItem("Height…", callback=lambda _: self.set_profile("height_cm", "Height (cm)", 120, 230))
        self.i_rpe = rumps.MenuItem("Target RPE…", callback=lambda _: self.set_profile("target_rpe", "Target RPE (5-10)", 5, 10))
        self.m_profile.update([self.i_bw, self.i_h, self.i_rpe])

        self.m_bot = rumps.MenuItem("⚙️ Bot settings")
        self.i_token = rumps.MenuItem("Bot token…", callback=self.set_token)
        self.i_invite = rumps.MenuItem("Invite code…", callback=self.set_invite)
        self.i_limit = rumps.MenuItem("Daily video limit per friend…", callback=self.set_limit)
        self.m_model = rumps.MenuItem("Pose model")
        for m in ("lite", "full", "heavy"):
            self.m_model.add(rumps.MenuItem(m, callback=self.set_model))
        self.m_bot.update([self.i_token, self.i_invite, self.i_limit, self.m_model])

        self.i_open_tg = rumps.MenuItem("Open bot in Telegram", callback=self.open_tg)
        self.i_logs = rumps.MenuItem("Open log", callback=lambda _: subprocess.run(["open", "-a", "Console", self.logfile()]))
        self.i_data = rumps.MenuItem("Open Spottr folder", callback=lambda _: subprocess.run(["open", REPO]))
        self.i_awake = rumps.MenuItem("Keep Mac awake while running", callback=self.toggle_awake)
        self.i_login = rumps.MenuItem("Start at login", callback=self.toggle_login)
        self.i_quit = rumps.MenuItem("Quit Spottr AI", callback=self.quit)

        self.menu = [self.i_status, self.i_stats, None, self.i_start, self.i_stop, self.i_restart, None,
                     self.m_profile, self.m_bot, None, self.i_open_tg, self.i_logs, self.i_data, None,
                     self.i_awake, self.i_login, None, self.i_quit]

        st = jload(os.path.join(DATA, "menubar.json"), {"awake": True})
        self.i_awake.state = 1 if st.get("awake", True) else 0
        self.i_login.state = 1 if os.path.exists(AGENT) else 0
        self.refresh()
        if read_env().get("TELEGRAM_BOT_TOKEN"):
            self.start_bot(None)
        else:
            rumps.Timer(lambda t: (t.stop(), self.first_run()), 1).start()
        rumps.Timer(self.tick, 3).start()

    # ---- bot process
    def logfile(self):
        return os.path.join(LOGS, "bot.log")

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start_bot(self, _):
        if self.running():
            return
        if not read_env().get("TELEGRAM_BOT_TOKEN"):
            rumps.alert("Spottr AI", "Add your bot token first (⚙️ Bot settings → Bot token…).")
            return
        log = open(self.logfile(), "a")
        log.write(f"\n===== start {time.ctime()} =====\n")
        log.flush()
        self.proc = subprocess.Popen([PY, BOT], cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                                     env={**os.environ, "PYTHONUNBUFFERED": "1"})
        self.want_running = True
        self.apply_awake()
        self.refresh()

    def stop_bot(self, _):
        self.want_running = False
        if self.running():
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        self.apply_awake()
        self.refresh()

    def restart_bot(self, _):
        self.stop_bot(None)
        time.sleep(0.5)
        self.start_bot(None)

    def tick(self, _):
        # auto-restart if it crashed (max 5 restarts per 10 min)
        if self.want_running and not self.running():
            now = time.time()
            self.restarts = [t for t in self.restarts if now - t < 600] + [now]
            if len(self.restarts) <= 5:
                self.proc = None
                self.start_bot(None)
            else:
                self.want_running = False
                rumps.notification("Spottr AI", "Bot keeps crashing", "Open the log from the menu to see why.")
        self.refresh()

    # ---- keep awake
    def apply_awake(self):
        if self.caff and self.caff.poll() is None:
            self.caff.terminate()
        self.caff = None
        if self.i_awake.state and self.running():
            self.caff = subprocess.Popen(["caffeinate", "-i", "-w", str(self.proc.pid)])

    def toggle_awake(self, item):
        item.state = 0 if item.state else 1
        with open(os.path.join(DATA, "menubar.json"), "w") as f:
            json.dump({"awake": bool(item.state)}, f)
        self.apply_awake()

    # ---- login item
    def toggle_login(self, item):
        if item.state:
            subprocess.run(["launchctl", "unload", AGENT], capture_output=True)
            if os.path.exists(AGENT):
                os.remove(AGENT)
            item.state = 0
        else:
            os.makedirs(os.path.dirname(AGENT), exist_ok=True)
            args = ["/usr/bin/open", "-a", APP_PATH] if os.path.exists(APP_PATH) else [PY, os.path.abspath(__file__)]
            with open(AGENT, "wb") as f:
                plistlib.dump({"Label": "ai.spottr.menubar", "ProgramArguments": args, "RunAtLoad": True}, f)
            item.state = 1

    # ---- settings
    def set_profile(self, key, label, lo, hi):
        o = owner()
        if not o.get("id"):
            rumps.alert("Spottr AI", "Open your bot in Telegram and send /start first.\n"
                                     "The first person to /start becomes the owner (you).")
            return
        path = profile_path(o["id"])
        prof = jload(path, {})
        val = ask("My profile", f"{label}:", prof.get(key) or "")
        if val is None:
            return
        try:
            v = float(val)
            assert lo <= v <= hi
        except Exception:
            rumps.alert("Spottr AI", f"Enter a number between {lo} and {hi}.")
            return
        prof[key] = v
        with open(path, "w") as f:
            json.dump(prof, f, indent=2)
        self.refresh()

    def set_token(self, _):
        cur = read_env().get("TELEGRAM_BOT_TOKEN", "")
        val = ask("Bot token", "Paste the token from @BotFather:", cur)
        if val:
            if not re.match(r"^\d+:[\w-]{20,}$", val):
                rumps.alert("Spottr AI", "That doesn't look like a bot token (it looks like 123456:ABC-xyz…).")
                return
            write_env("TELEGRAM_BOT_TOKEN", val)
            self.restart_bot(None)

    def set_invite(self, _):
        cur = read_env().get("INVITE_CODE", "")
        val = ask("Invite code", "Friends send /join CODE once to use the bot.\nLeave empty to let anyone use it.", cur)
        if val is not None:
            write_env("INVITE_CODE", val)
            self.restart_bot(None)

    def set_limit(self, _):
        cur = read_env().get("DAILY_LIMIT", "15")
        val = ask("Daily limit", "Max videos per friend per day (you are unlimited):", cur)
        if val and val.isdigit():
            write_env("DAILY_LIMIT", val)
            self.restart_bot(None)

    def set_model(self, item):
        write_env("POSE_MODEL", item.title)
        self.restart_bot(None)

    def open_tg(self, _):
        u = jload(os.path.join(DATA, "status.json"), {}).get("username")
        if u:
            webbrowser.open(f"https://t.me/{u}")
        else:
            rumps.alert("Spottr AI", "Start the bot first.")

    def first_run(self):
        rumps.alert("Welcome to Spottr AI 🏋️",
                    "1. In Telegram, open @BotFather → /newbot → copy the token.\n"
                    "2. Paste it in the next box.\n"
                    "3. Open your bot and send /start (you become the owner).")
        self.set_token(None)

    # ---- status
    def refresh(self):
        env = read_env()
        st = jload(os.path.join(DATA, "status.json"), {})
        o = owner()
        prof = jload(profile_path(o["id"]), {}) if o.get("id") else {}
        run = self.running()
        name = f" @{st['username']}" if st.get("username") and run else ""
        if run and st.get("busy"):
            self.i_status.title, self.title = f"🟡 Analysing a video{name}", "🏋️⏳"
        elif run:
            self.i_status.title, self.title = f"🟢 Running{name}", "🏋️"
        else:
            self.i_status.title, self.title = "🔴 Stopped", "🏋️💤"
        usage = jload(os.path.join(DATA, "usage.json"), {})
        today = sum(r.get("n", 0) for r in usage.values() if r.get("day") == date.today().isoformat())
        users = len(os.listdir(os.path.join(DATA, "users"))) if os.path.isdir(os.path.join(DATA, "users")) else 0
        self.i_stats.title = f"Videos today: {today} · Users: {users} · Queue: {st.get('queue', 0) if run else 0}"
        self.i_start.set_callback(None if run else self.start_bot)
        self.i_stop.set_callback(self.stop_bot if run else None)
        self.i_bw.title = f"Bodyweight: {prof['bodyweight']:g} kg…" if prof.get("bodyweight") else "Bodyweight…"
        self.i_h.title = f"Height: {prof['height_cm']:g} cm…" if prof.get("height_cm") else "Height…"
        self.i_rpe.title = f"Target RPE: {prof.get('target_rpe', 8):g}…"
        self.i_token.title = "Bot token ✓…" if env.get("TELEGRAM_BOT_TOKEN") else "Bot token… (needed)"
        self.i_invite.title = f"Invite code: {env['INVITE_CODE']}…" if env.get("INVITE_CODE") else "Invite code: off…"
        self.i_limit.title = f"Daily video limit per friend: {env.get('DAILY_LIMIT', '15')}…"
        model = env.get("POSE_MODEL", "full")
        for k in ("lite", "full", "heavy"):
            self.m_model[k].state = 1 if k == model else 0

    def quit(self, _):
        self.stop_bot(None)
        rumps.quit_application()


if __name__ == "__main__":
    Spottr().run()
