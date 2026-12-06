#!/usr/bin/env python3
"""Spottr AI: powerlifting & streetlifting video analyser for Telegram.

Send a lift video -> get back the edited video (skeleton, angles, bar path,
slow-mo, freeze frames), bar speed, RPE and a form score /10 for every rep,
form-breakdown warnings, fixes and a next-set suggestion.

Free: runs on your own Mac with long polling. No AI, no server, no subscription.
"""
import asyncio
import html
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from telegram import (BotCommand, InlineKeyboardButton, InlineKeyboardMarkup,  # noqa: E402
                      KeyboardButton, ReplyKeyboardMarkup, Update)
from telegram.constants import ParseMode  # noqa: E402
from telegram.ext import (Application, CallbackQueryHandler, CommandHandler, ContextTypes,  # noqa: E402
                          MessageHandler, filters)

BOT_NAME = "Spottr AI"
logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("spottr")


# ================================================================ config
def load_env(path=os.path.join(REPO, ".env")):
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env()
TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
INVITE_CODE = os.environ.get("INVITE_CODE", "").strip()
ALLOWED_ENV = {int(x) for x in re.findall(r"\d+", os.environ.get("ALLOWED_USER_IDS", ""))}
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(REPO, "data"))
BOT_API_URL = os.environ.get("BOT_API_URL", "")
MODEL = os.environ.get("POSE_MODEL", "full")
DAILY_LIMIT = int(os.environ.get("DAILY_LIMIT", "15"))
MAX_DOWNLOAD = 2000 if BOT_API_URL else 20
MAX_UPLOAD = 2000 if BOT_API_URL else 49

LIFTS = {
    "squat": ["squat", "sq", "backsquat", "bs"],
    "bench": ["bench", "bp", "benchpress"],
    "deadlift": ["deadlift", "dl", "dead", "deads", "conv", "sumo"],
    "pullup": ["pullup", "pull-up", "pullups", "pu", "chinup", "wpu"],
    "dip": ["dip", "dips", "wd"],
    "muscleup": ["muscleup", "muscle-up", "mu", "muscleups"],
}
LIFT_NAMES = {"squat": "Squat", "bench": "Bench", "deadlift": "Deadlift",
              "pullup": "Weighted pull-up", "dip": "Weighted dip", "muscleup": "Muscle-up"}
BODYWEIGHT = {"pullup", "dip", "muscleup"}
SETTINGS = {  # key: (label, unit, lo, hi, example)
    "bodyweight": ("Bodyweight", "kg", 30, 250, "80"),
    "height_cm": ("Height", "cm", 120, 230, "171"),
    "target_rpe": ("Target RPE", "", 5, 10, "8"),
}

# menu buttons (persistent keyboard)
BTN_ANALYSE, BTN_SETTINGS, BTN_HISTORY, BTN_HELP = "🎥 Analyse a lift", "⚙️ Settings", "📊 History", "❓ Help"
MAIN_KB = ReplyKeyboardMarkup([[KeyboardButton(BTN_ANALYSE), KeyboardButton(BTN_SETTINGS)],
                               [KeyboardButton(BTN_HISTORY), KeyboardButton(BTN_HELP)]],
                              resize_keyboard=True, is_persistent=True,
                              input_field_placeholder="Send a lift video 🎥")

JOB_LOCK = asyncio.Semaphore(1)
WAITING = {"n": 0}


# ================================================================ storage
def _p(*a):
    p = os.path.join(DATA_DIR, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def _load(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def _save(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def user_dir(uid):
    d = os.path.join(DATA_DIR, "users", str(uid))
    os.makedirs(d, exist_ok=True)
    return d


def get_profile(uid):
    prof = {"bodyweight": None, "height_cm": None, "target_rpe": 8.0, "name": None}
    prof.update(_load(os.path.join(user_dir(uid), "profile.json"), {}))
    return prof


def save_profile(uid, prof):
    _save(os.path.join(user_dir(uid), "profile.json"), prof)


def owner_id():
    return _load(_p("owner.json"), {}).get("id")


def set_owner_if_none(uid, name):
    if not owner_id():
        _save(_p("owner.json"), {"id": uid, "name": name})
        log.info("owner set to %s (%s)", uid, name)


def members():
    return set(_load(_p("members.json"), []))


def add_member(uid):
    m = members()
    m.add(uid)
    _save(_p("members.json"), sorted(m))


def is_allowed(uid):
    if uid == owner_id() or uid in ALLOWED_ENV:
        return True
    if not INVITE_CODE and not ALLOWED_ENV:
        return True  # open bot
    return uid in members()


def bump_usage(uid):
    u = _load(_p("usage.json"), {})
    today = date.today().isoformat()
    rec = u.get(str(uid), {})
    if rec.get("day") != today:
        rec = {"day": today, "n": 0, "total": rec.get("total", 0)}
    rec["n"] += 1
    rec["total"] = rec.get("total", 0) + 1
    u[str(uid)] = rec
    _save(_p("usage.json"), u)
    return rec["n"]


def usage_today(uid):
    rec = _load(_p("usage.json"), {}).get(str(uid), {})
    return rec.get("n", 0) if rec.get("day") == date.today().isoformat() else 0


def write_status(**kw):
    st = _load(_p("status.json"), {})
    st.update(kw, updated=time.time())
    _save(_p("status.json"), st)


# ================================================================ parsing / formatting
def parse_caption(text):
    if not text:
        return None, None
    t = text.lower().replace(",", " ")
    lift = None
    for key, aliases in LIFTS.items():
        if any(re.search(rf"(^|[^a-z]){re.escape(a)}([^a-z]|$)", t) for a in aliases):
            lift = key
            break
    m = re.search(r"[+]?(\d+(?:\.\d+)?)\s*(kg|kgs|lb|lbs)?", t)
    load = None
    if m:
        load = float(m.group(1))
        if m.group(2) and m.group(2).startswith("lb"):
            load = round(load * 0.4536, 1)
    return lift, load


def esc(s):
    return html.escape(str(s), quote=False)


def emoji_score(x):
    return "🟢" if x >= 8 else ("🟡" if x >= 6 else "🔴")


def format_summary(s):
    lift = s["lift"]
    v = s.get("vbt") or {}
    st = s.get("set") or {}
    reps = s["reps"]
    no_reps = [r for r in reps if any(c["result"] == "fail" for c in r["checks"])]
    good = len(reps) - len(no_reps)
    head = f"🏋️ <b>{esc(LIFT_NAMES.get(lift, lift))}</b>: {len(reps)} rep{'s' if len(reps) != 1 else ''}"
    if no_reps:
        head += f" ({good} good, {len(no_reps)} no-rep)"
    if s.get("load_kg") is not None:
        head += f" @ {s['load_kg']:g} kg" + (" added" if lift in BODYWEIGHT else "")
    L = [head, ""]
    if not reps:
        L.append("I couldn't find a complete rep. Film side-on with your whole body and the bar in frame, then try again. Tips: /tips")
        return "\n".join(L)
    unit = s["quality"]["speed_unit"]
    rows = ["Rep Speed     RPE  Form"]
    for r in reps:
        rv = r.get("vbt") or {}
        sp = r["velocity"]["mean_concentric"]
        sp_s = (f"{sp:.2f}m/s" if unit == "m/s" else f"{sp:.0f}px/s") if (sp is not None and r.get("partial") != "start") else "-"
        mark = " ❌" if r in no_reps else ""
        rows.append(f"{r['rep']:<3} {sp_s:<9} {rv.get('rpe_label', '-'):<4} {r['form_score']:g}/10 {emoji_score(r['form_score'])}{mark}")
    L.append("<pre>" + esc("\n".join(rows)) + "</pre>")
    for r in no_reps:
        why = "; ".join(c["evidence"] for c in r["checks"] if c["result"] == "fail")
        L.append(f"❌ <b>Rep {r['rep']}: no-rep</b> ({esc(why)})")
    if any(r.get("partial") == "start" for r in reps):
        L.append("<i>Rep 1 started before the video did, so only its top half was checked.</i>")
    if v.get("available"):
        bits = []
        if v.get("velocity_loss_pct") is not None:
            bits.append(f"velocity loss <b>{v['velocity_loss_pct']:g}%</b>")
        if v.get("set_rpe") is not None:
            bits.append(f"set RPE <b>{v['set_rpe']:g}</b>")
        if bits:
            L.append("⚡ " + ", ".join(bits))
        e = [x.get("added_kg", x["total_kg"]) for x in (v.get("e1rm_velocity"), v.get("e1rm_rpe")) if x]
        if e:
            lo, hi = min(e), max(e)
            rng = f"{lo:g}" if abs(hi - lo) < 2.5 else f"{lo:g}–{hi:g}"
            L.append(f"🎯 e1RM ≈ <b>{rng} kg</b>" + (" added" if lift in BODYWEIGHT else ""))
    else:
        L.append("ℹ️ No m/s scale: RPE needs a visible plate (barbell lifts) or your height (⚙️ Settings).")
    worst = min(reversed(reps), key=lambda r: r["form_score"])
    if worst["form_deductions"]:
        L += ["", f"📉 <b>Rep {worst['rep']} lost points for:</b>"]
        L += [f"• {esc(d)}" for d in worst["form_deductions"][:3]]
    if st.get("breakdown"):
        L += ["", "⚠️ <b>Form breakdown</b>"]
        L += [f"• Rep {b['rep']}: {esc(b['text'])}" for b in st["breakdown"][:3]]
    if st.get("suggestions"):
        L += ["", "🔧 <b>Fix this</b>"]
        for g in st["suggestions"][:2]:
            name = g["fault"] if (" " in g["fault"] or ":" in g["fault"]) else g["fault"].replace("_", " ").title()
            L.append(f"• <b>{esc(name)}</b> ({g['reps']} rep{'s' if g['reps'] != 1 else ''}): {esc(g['fix'])}")
            L.append(f"  Cue: <i>{esc(g['cue'])}</i>")
            L.append(f"  Drills: {esc(g['drills'])}")
    elif not st.get("breakdown"):
        L += ["", "✅ No measurable faults and no breakdown across the set."]
    if st.get("next_set"):
        L += ["", f"➡️ <b>Next set:</b> {esc(st['next_set']['text'])}"]
    c = s.get("comparison")
    if c and c.get("changes"):
        ch, parts = c["changes"], []
        if "best_mean_velocity" in ch:
            parts.append(f"best speed {ch['best_mean_velocity']['delta']:+.2f}")
        if "avg_form_score" in ch:
            parts.append(f"form {ch['avg_form_score']['delta']:+.1f}")
        if "e1rm_kg" in ch:
            parts.append(f"e1RM {ch['e1rm_kg']['delta']:+.1f} kg")
        if parts:
            L += ["", "📈 vs last session: " + ", ".join(parts)]
    L += ["", f"<i>{BOT_NAME} · view: {esc(s['quality']['view'])} · angles ±5–10°, RPE ±1</i>"]
    return "\n".join(L)[:4000]


# ================================================================ texts
HELP = (
    f"<b>{BOT_NAME}</b>: powerlifting & streetlifting analyser 🏋️\n\n"
    "Send a lift video 🎥 and get back:\n"
    "• the edited video: skeleton, joint angles, bar path, slow-mo, freeze frames\n"
    "• bar speed, <b>RPE</b> and a <b>form score /10</b> for every rep\n"
    "• where your form broke down, fixes and drills, your next-set load\n\n"
    "<b>Fastest:</b> caption the video with the lift + weight:\n"
    "<code>deadlift 140</code> · <code>squat 120</code> · <code>bench 90</code> · <code>pullup +20</code> · <code>dip 30</code> · <code>muscleup</code>\n\n"
    "Set your bodyweight & height once in ⚙️ <b>Settings</b>."
)
TIPS = (
    "🎬 <b>How to film</b>\n"
    "• Side-on, camera at hip height, 3–5 m away\n"
    "• Phone on a tripod or stand, not hand-held\n"
    "• Whole body + whole plate in frame for the full set\n"
    "• Good light, fitted clothes, 60 fps if possible\n"
    "• Send as a normal video (under 20 MB)"
)
PRIVACY = "🔒 Videos are deleted right after analysis. Only your numbers are kept, on the owner's Mac. /deletemydata wipes them."


# ================================================================ keyboards
def settings_kb(prof):
    def val(k):
        v = prof.get(k)
        lab, unit, *_ = SETTINGS[k]
        return f"{lab}: {v:g} {unit}".strip() if v is not None else f"{lab}: not set"
    rows = [[InlineKeyboardButton(f"⚖️ {val('bodyweight')}", callback_data="set:bodyweight")],
            [InlineKeyboardButton(f"📏 {val('height_cm')}", callback_data="set:height_cm")],
            [InlineKeyboardButton(f"🎯 {val('target_rpe')}", callback_data="set:target_rpe")],
            [InlineKeyboardButton("🗑 Delete my data", callback_data="del:ask")]]
    return InlineKeyboardMarkup(rows)


def lift_keyboard():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("Squat", callback_data="lift:squat"), InlineKeyboardButton("Bench", callback_data="lift:bench"),
         InlineKeyboardButton("Deadlift", callback_data="lift:deadlift")],
        [InlineKeyboardButton("Pull-up", callback_data="lift:pullup"), InlineKeyboardButton("Dip", callback_data="lift:dip"),
         InlineKeyboardButton("Muscle-up", callback_data="lift:muscleup")]])


SKIP_KB = InlineKeyboardMarkup([[InlineKeyboardButton("Skip (bodyweight / unknown)", callback_data="load:skip")]])


def settings_text(prof):
    return ("⚙️ <b>Your settings</b>\nTap one to change it.\n\n"
            "• <b>Bodyweight</b>: needed for pull-up/dip e1RM\n"
            "• <b>Height</b>: gives m/s + RPE on pull-ups/dips\n"
            "• <b>Target RPE</b>: used for your next-set suggestion")


# ================================================================ access
async def gate(update: Update, ctx) -> bool:
    u = update.effective_user
    if not u:
        return False
    if is_allowed(u.id):
        return True
    msg = update.effective_message
    if msg:
        await msg.reply_text(f"🔒 {BOT_NAME} is invite-only. Send: /join <code>")
    return False


# ================================================================ commands
async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    u = update.effective_user
    set_owner_if_none(u.id, u.full_name)
    if not is_allowed(u.id):
        await update.message.reply_html(f"👋 Welcome to <b>{BOT_NAME}</b>.\n🔒 This bot is invite-only. Send <code>/join CODE</code> with the code from the owner.")
        return
    prof = get_profile(u.id)
    if not prof.get("name"):
        prof["name"] = u.first_name
        save_profile(u.id, prof)
    await update.message.reply_html(f"👋 Hey {esc(u.first_name)}! " + HELP + "\n\n" + PRIVACY, reply_markup=MAIN_KB)
    if prof.get("bodyweight") is None:
        ctx.user_data["awaiting_setting"] = "bodyweight"
        ctx.user_data["onboarding"] = True
        await update.message.reply_html("Quick setup (2 questions). What's your <b>bodyweight in kg</b>? (e.g. 80)",
                                        reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("Skip setup", callback_data="onb:skip")]]))


async def join(update: Update, ctx):
    u = update.effective_user
    if is_allowed(u.id):
        await update.message.reply_text("You're already in ✅", reply_markup=MAIN_KB)
        return
    code = (ctx.args[0] if ctx.args else "").strip()
    if INVITE_CODE and code.lower() == INVITE_CODE.lower():
        add_member(u.id)
        await update.message.reply_text("✅ You're in! Tap /start")
    else:
        await update.message.reply_text("❌ Wrong code. Ask the owner for the invite code.")


async def help_cmd(update: Update, ctx):
    if await gate(update, ctx):
        await update.message.reply_html(HELP, reply_markup=MAIN_KB)


async def tips(update: Update, ctx):
    if await gate(update, ctx):
        await update.message.reply_html(TIPS)


async def settings(update: Update, ctx):
    if not await gate(update, ctx):
        return
    prof = get_profile(update.effective_user.id)
    await update.effective_message.reply_html(settings_text(prof), reply_markup=settings_kb(prof))


async def quick_set(update: Update, ctx, key):
    if not await gate(update, ctx):
        return
    lab, unit, lo, hi, ex = SETTINGS[key]
    if ctx.args:
        await apply_setting(update, ctx, key, ctx.args[0])
    else:
        ctx.user_data["awaiting_setting"] = key
        await update.message.reply_text(f"Send your {lab if 'RPE' in lab else lab.lower()}{' in ' + unit if unit else ''} (e.g. {ex})")


async def bw(update, ctx):
    await quick_set(update, ctx, "bodyweight")


async def height(update, ctx):
    await quick_set(update, ctx, "height_cm")


async def rpe(update, ctx):
    await quick_set(update, ctx, "target_rpe")


async def apply_setting(update, ctx, key, text):
    lab, unit, lo, hi, ex = SETTINGS[key]
    m = re.search(r"\d+(?:\.\d+)?", str(text))
    if not m or not (lo <= float(m.group()) <= hi):
        await update.effective_message.reply_text(f"Please send a number between {lo} and {hi} (e.g. {ex}).")
        return False
    uid = update.effective_user.id
    prof = get_profile(uid)
    prof[key] = float(m.group())
    save_profile(uid, prof)
    ctx.user_data.pop("awaiting_setting", None)
    await update.effective_message.reply_text(f"✅ {lab} set to {prof[key]:g} {unit}".strip(), reply_markup=MAIN_KB)
    # onboarding: bodyweight -> height -> done
    if ctx.user_data.get("onboarding"):
        if key == "bodyweight" and prof.get("height_cm") is None:
            ctx.user_data["awaiting_setting"] = "height_cm"
            await update.effective_message.reply_html("And your <b>height in cm</b>? (e.g. 171)")
        else:
            ctx.user_data.pop("onboarding", None)
            await update.effective_message.reply_html("🎉 All set! Now send me a lift video 🎥\nChange these any time in ⚙️ <b>Settings</b>.")
    return True


async def profile_cmd(update: Update, ctx):
    await settings(update, ctx)


async def history(update: Update, ctx):
    if not await gate(update, ctx):
        return
    hd = os.path.join(user_dir(update.effective_user.id), "history")
    files = sorted(os.listdir(hd))[-8:] if os.path.isdir(hd) else []
    if not files:
        await update.effective_message.reply_text("No sessions yet. Send me a lift video 🎥")
        return
    lines = ["📊 <b>Your last sessions</b>"]
    for fn in reversed(files):
        h = _load(os.path.join(hd, fn), {})
        st = h.get("stats", {})
        bits = [h.get("analyzed_at", "")[:10], LIFT_NAMES.get(h.get("lift"), h.get("lift"))]
        if h.get("load_kg") is not None:
            bits.append(f"{h['load_kg']:g} kg")
        bits.append(f"{st.get('reps', 0)} reps")
        if st.get("set_rpe") is not None:
            bits.append(f"RPE {st['set_rpe']:g}")
        if st.get("avg_form_score") is not None:
            bits.append(f"form {st['avg_form_score']:.1f}")
        if st.get("e1rm_kg"):
            bits.append(f"e1RM {st['e1rm_kg']:g}")
        lines.append("• " + " | ".join(esc(b) for b in bits))
    await update.effective_message.reply_html("\n".join(lines))


async def deletemydata(update: Update, ctx):
    if not await gate(update, ctx):
        return
    await update.effective_message.reply_text(
        "Delete all your sessions and settings? This can't be undone.",
        reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("Yes, delete", callback_data="del:yes"),
                                            InlineKeyboardButton("Cancel", callback_data="del:no")]]))


async def selftest(update: Update, ctx):
    """Owner only: analyse a video from test_videos/ on this Mac to check the install."""
    if update.effective_user.id != owner_id():
        return
    folder = os.path.join(REPO, "test_videos")
    vids = sorted(f for f in os.listdir(folder) if f.lower().endswith((".mp4", ".mov"))) if os.path.isdir(folder) else []
    if not vids:
        await update.message.reply_text("Put a video in SpottrAI/test_videos first (name it like pullup_test.mp4).")
        return
    name = vids[0]
    lift, _ = parse_caption(name.replace("_", " "))
    ctx.user_data["pending"] = {"local_path": os.path.join(folder, name), "lift": lift or "deadlift", "load": None,
                                "has_load": True, "chat_id": update.effective_chat.id}
    await update.message.reply_text(f"🧪 Self-test: analysing {name} on this Mac…")
    await enqueue(ctx, update.effective_chat.id, update.effective_user.id)


async def stats(update: Update, ctx):
    if update.effective_user.id != owner_id():
        return
    u = _load(_p("usage.json"), {})
    users = os.listdir(os.path.join(DATA_DIR, "users")) if os.path.isdir(os.path.join(DATA_DIR, "users")) else []
    today = sum(r.get("n", 0) for r in u.values() if r.get("day") == date.today().isoformat())
    total = sum(r.get("total", 0) for r in u.values())
    lines = [f"👑 <b>{BOT_NAME} stats</b>", f"Users: {len(users)}", f"Videos today: {today}", f"Videos total: {total}",
             f"Invite code: <code>{esc(INVITE_CODE) or 'off (open bot)'}</code>", ""]
    for uid in users:
        p = get_profile(int(uid))
        r = u.get(uid, {})
        lines.append(f"• {esc(p.get('name') or uid)}: {r.get('total', 0)} videos")
    await update.message.reply_html("\n".join(lines))


# ================================================================ video flow
async def on_video(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await gate(update, ctx):
        return
    msg = update.message
    media = msg.video or msg.document
    if msg.document and not (msg.document.mime_type or "").startswith("video"):
        return
    uid = update.effective_user.id
    if uid != owner_id() and usage_today(uid) >= DAILY_LIMIT:
        await msg.reply_text(f"Daily limit reached ({DAILY_LIMIT} videos). Try again tomorrow 💪")
        return
    size_mb = (media.file_size or 0) / 1e6
    if size_mb > MAX_DOWNLOAD:
        await msg.reply_html(f"That file is {size_mb:.0f} MB; bots can only download up to {MAX_DOWNLOAD} MB. "
                             "Send it as a normal (compressed) video or trim it to just the set.")
        return
    lift, load = parse_caption(msg.caption)
    ctx.user_data["pending"] = {"file_id": media.file_id, "lift": lift, "load": load,
                                "has_load": load is not None, "chat_id": msg.chat_id}
    if not lift:
        await msg.reply_text("Which lift is this?", reply_markup=lift_keyboard())
        return
    await ask_load_or_go(update, ctx)


async def ask_load_or_go(update, ctx):
    p = ctx.user_data["pending"]
    if not p["has_load"]:
        q = ("Added weight on the belt in kg? (e.g. 20)" if p["lift"] in BODYWEIGHT
             else "Weight on the bar in kg? (e.g. 140) — gives you e1RM and the next-set load.")
        p["awaiting_load"] = True
        await ctx.bot.send_message(p["chat_id"], q, reply_markup=SKIP_KB)
        return
    await enqueue(ctx, p["chat_id"], update.effective_user.id)


async def on_button(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    if not is_allowed(update.effective_user.id):
        await q.answer("Invite-only bot")
        return
    await q.answer()
    kind, val = q.data.split(":", 1)
    uid = update.effective_user.id
    if kind == "set":
        lab, unit, lo, hi, ex = SETTINGS[val]
        ctx.user_data["awaiting_setting"] = val
        await q.message.reply_text(f"Send your {lab if 'RPE' in lab else lab.lower()}{' in ' + unit if unit else ''} (e.g. {ex})")
        return
    if kind == "onb":
        ctx.user_data.pop("awaiting_setting", None)
        ctx.user_data.pop("onboarding", None)
        await q.edit_message_text("OK! Send me a lift video any time 🎥 (⚙️ Settings to add bodyweight/height later)")
        return
    if kind == "del":
        if val == "ask":
            await deletemydata(update, ctx)
        elif val == "yes":
            shutil.rmtree(user_dir(uid), ignore_errors=True)
            await q.edit_message_text("🗑 Your data was deleted.")
        else:
            await q.edit_message_text("Cancelled.")
        return
    p = ctx.user_data.get("pending")
    if not p:
        await q.edit_message_text("Send the video again please 🙂")
        return
    if kind == "lift":
        p["lift"] = val
        await q.edit_message_text(f"Lift: {LIFT_NAMES[val]}")
        await ask_load_or_go(update, ctx)
    elif kind == "load":
        p.update(awaiting_load=False, has_load=True, load=None)
        await q.edit_message_text("OK, no load.")
        await enqueue(ctx, p["chat_id"], uid)


async def on_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not await gate(update, ctx):
        return
    text = (update.message.text or "").strip()
    if text == BTN_SETTINGS:
        return await settings(update, ctx)
    if text == BTN_HISTORY:
        return await history(update, ctx)
    if text == BTN_HELP:
        return await update.message.reply_html(HELP + "\n\n" + TIPS, reply_markup=MAIN_KB)
    if text == BTN_ANALYSE:
        return await update.message.reply_html(
            "Send your lift video 🎥 — add a caption like <code>deadlift 140</code> or <code>pullup +20</code> to skip the questions.\n\n" + TIPS)
    key = ctx.user_data.get("awaiting_setting")
    if key:
        await apply_setting(update, ctx, key, text)
        return
    p = ctx.user_data.get("pending")
    if p and p.get("awaiting_load"):
        m = re.search(r"\d+(?:\.\d+)?", text)
        if not m:
            await update.message.reply_text("Just the number in kg please, e.g. 140", reply_markup=SKIP_KB)
            return
        p.update(load=float(m.group()), has_load=True, awaiting_load=False)
        await enqueue(ctx, p["chat_id"], update.effective_user.id)
        return
    lift, _ = parse_caption(text)
    await update.message.reply_html("Send the video with that as its caption 🎥" if lift else "Send me a lift video 🎥 (❓ Help for options)",
                                    reply_markup=MAIN_KB)


async def enqueue(ctx, chat_id, uid):
    p = ctx.user_data.pop("pending")
    ahead = WAITING["n"] + (1 if JOB_LOCK.locked() else 0)
    WAITING["n"] += 1
    status = await ctx.bot.send_message(chat_id, f"⏳ In queue — {ahead} ahead of you (~{ahead}–{ahead*2} min)" if ahead else "⏳ Downloading…")
    try:
        async with JOB_LOCK:
            WAITING["n"] -= 1
            write_status(busy=True, queue=WAITING["n"])
            await process(ctx, chat_id, uid, p, status)
    finally:
        write_status(busy=JOB_LOCK.locked(), queue=WAITING["n"])


async def process(ctx, chat_id, uid, p, status):
    loop = asyncio.get_running_loop()
    prof = get_profile(uid)
    work = tempfile.mkdtemp(prefix="spottr_")
    last = [0.0]

    async def edit(text):
        try:
            await status.edit_text(text)
        except Exception:
            pass

    def progress(i, text):
        now = time.time()
        if now - last[0] > 1.5 or i in (1, 6):
            last[0] = now
            asyncio.run_coroutine_threadsafe(edit(f"⏳ {i}/6 {text}…"), loop)

    try:
        src = os.path.join(work, f"set_{int(time.time())}.mp4")
        if p.get("local_path"):
            shutil.copy(p["local_path"], src)
        else:
            await edit("⏳ Downloading…")
            f = await ctx.bot.get_file(p["file_id"])
            await f.download_to_drive(src)
        import analyze
        lift = p["lift"]
        kwargs = dict(video=src, lift=lift, out=os.path.join(work, "out"), model=MODEL,
                      auto_bar=lift in ("squat", "bench", "deadlift"), height_cm=prof.get("height_cm"),
                      load=p.get("load"), bodyweight=prof.get("bodyweight"), target_rpe=prof.get("target_rpe") or 8.0,
                      history=True, history_dir=os.path.join(user_dir(uid), "history"), quiet=True, progress=progress)
        summary, paths = await asyncio.to_thread(analyze.run, **kwargs)
        bump_usage(uid)
        await edit("📤 Sending results…")
        await ctx.bot.send_message(chat_id, format_summary(summary), parse_mode=ParseMode.HTML, reply_markup=MAIN_KB)
        vid = fit_for_telegram(paths["video"], MAX_UPLOAD)
        card = os.path.join(paths["frames"], "set_summary.png")
        if vid:
            with open(vid, "rb") as fh:
                await ctx.bot.send_video(chat_id, fh, caption=f"{BOT_NAME} · edited video: real speed, then slow-mo + freeze frames per rep",
                                         supports_streaming=True, read_timeout=300, write_timeout=300)
        elif os.path.exists(card):
            with open(card, "rb") as fh:
                await ctx.bot.send_photo(chat_id, fh, caption="Video too big to send — here's the set summary")
        with open(paths["report"], "rb") as fh:
            await ctx.bot.send_document(chat_id, fh, filename=f"spottr_{lift}_report.md", caption="Full report with every angle")
        await status.delete()
    except Exception as e:
        log.exception("analysis failed")
        await edit(f"❌ Couldn't analyse that video: {e}\n\nTips: /tips")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def fit_for_telegram(path, max_mb):
    if os.path.getsize(path) / 1e6 <= max_mb:
        return path
    from overlay import find_ffmpeg
    ff = find_ffmpeg()
    if not ff:
        return None
    for crf, h in ((28, 960), (32, 720), (35, 540)):
        out = path.replace(".mp4", f"_tg{crf}.mp4")
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", path, "-vf", f"scale=-2:{h}", "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", str(crf), "-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart", out], check=False)
        if os.path.exists(out) and os.path.getsize(out) / 1e6 <= max_mb:
            return out
    return None


# ================================================================ app
async def post_init(app: Application):
    """Telegram 'Menu' button + bot profile texts, set automatically on start."""
    await app.bot.set_my_commands([
        BotCommand("start", "Start / main menu"),
        BotCommand("settings", "Bodyweight, height, target RPE"),
        BotCommand("history", "Your last sessions"),
        BotCommand("tips", "How to film your lift"),
        BotCommand("help", "What Spottr AI does"),
        BotCommand("join", "Join with an invite code"),
        BotCommand("deletemydata", "Delete your data"),
    ])
    try:
        await app.bot.set_my_short_description("Powerlifting & streetlifting video analyser: form score, RPE, bar speed, edited video.")
        await app.bot.set_my_description(
            "🏋️ Spottr AI analyses your powerlifting & streetlifting videos frame by frame.\n\n"
            "Send a squat, bench, deadlift, pull-up, dip or muscle-up video and get: an edited video with "
            "skeleton, angles, bar path and slow-mo, plus bar speed, RPE and a form score /10 for every rep, "
            "form-breakdown warnings, fixes and your next-set load.")
    except Exception as e:
        log.warning("could not set description: %s", e)
    me = await app.bot.get_me()
    write_status(running=True, pid=os.getpid(), username=me.username, started=time.time(), busy=False, queue=0)
    log.info("%s running as @%s", BOT_NAME, me.username)


async def post_shutdown(app: Application):
    write_status(running=False, busy=False, queue=0)


def build_app():
    if not TOKEN:
        sys.exit("No TELEGRAM_BOT_TOKEN. Set it from the Spottr menu bar (Bot token…) or in .env")
    b = Application.builder().token(TOKEN).concurrent_updates(True).post_init(post_init).post_shutdown(post_shutdown)
    if BOT_API_URL:
        b = b.base_url(BOT_API_URL.rstrip("/") + "/bot").base_file_url(BOT_API_URL.rstrip("/") + "/file/bot").local_mode(True)
    app = b.read_timeout(60).write_timeout(300).build()
    for name, fn in [("start", start), ("help", help_cmd), ("tips", tips), ("settings", settings), ("profile", profile_cmd),
                     ("bw", bw), ("height", height), ("rpe", rpe), ("history", history), ("join", join),
                     ("deletemydata", deletemydata), ("stats", stats), ("selftest", selftest)]:
        app.add_handler(CommandHandler(name, fn))
    app.add_handler(MessageHandler(filters.VIDEO | filters.Document.VIDEO, on_video))
    app.add_handler(CallbackQueryHandler(on_button))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    return app


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    log.info("%s starting (Ctrl+C to stop)", BOT_NAME)
    build_app().run_polling(drop_pending_updates=False)
