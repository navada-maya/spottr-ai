<p align="center"><img src="assets/spottr_logo.svg" width="140" alt="Spottr AI logo"></p>

# Spottr AI 🏋️

**Powerlifting & streetlifting video analyser for Telegram. Free, runs on your Mac.**

Send a lift video to the bot. You get back:

- an **edited video**: skeleton, joint angles, bar path, live graph, then slow-mo and freeze frames for every rep, and a set-summary card
- **bar speed, RPE and a form score out of 10** for every rep
- **form-breakdown warnings**, fixes with cues and drills, and your **next-set load** and e1RM
- a full report with every angle and check

Lifts: squat, bench, deadlift, weighted pull-up, weighted dip, muscle-up.
No AI, no tokens, no server, no subscription. Your Mac does the work.

## Install (Mac)

1. Download this repo (green **Code** button → Download ZIP) and unzip it, for example into `~/Developer/SpottrAI`.
2. Open Terminal and run:
   ```bash
   cd ~/Developer/SpottrAI
   ./install.sh YOUR_BOT_TOKEN      # or just ./install.sh and paste the token in the menu bar app
   ```
   This installs Python packages and the pose model, creates **Spottr AI.app** in `~/Applications`, and starts it. Look for 🏋️ in the menu bar.
3. Open your bot in Telegram and send `/start`. **The first person to /start becomes the owner (you).**

Create your `.env` from `.env.example` (or paste the token in the menu bar app). Get a token: in Telegram, open **@BotFather** → `/newbot` → name `Spottr AI` → pick a username ending in `bot` → copy the token.

## Menu bar app (🏋️)

| Menu | What it does |
|---|---|
| 🟢 Running / 🟡 Analysing / 🔴 Stopped | live status, plus videos today, users and queue |
| Start / Stop / Restart bot | controls the bot (it auto-restarts if it crashes) |
| 👤 My profile | your bodyweight, height and target RPE |
| ⚙️ Bot settings | bot token, invite code, daily video limit per friend, pose model (lite/full/heavy) |
| Open bot in Telegram / Open log / Open Spottr folder | shortcuts |
| Keep Mac awake while running | stops the Mac sleeping while the bot is on |
| Start at login | starts Spottr AI automatically when you log in |

## In Telegram

- **Menu button** (bottom left): /start, /settings, /history, /tips, /help, /join, /deletemydata
- **Keyboard:** 🎥 Analyse a lift · ⚙️ Settings · 📊 History · ❓ Help
- **⚙️ Settings:** tap Bodyweight, Height or Target RPE and type the number. New users get a 2-question setup.
- **Captions skip the questions:** `deadlift 140`, `squat 120`, `bench 90`, `pullup +20`, `dip 30`, `muscleup`
- **Friends:** set an **Invite code** in the menu bar, and friends send `/join CODE` once. Leave it empty to make the bot open to anyone.
- **Owner:** `/stats` shows users and videos.

## Notes

- Telegram bots can download videos up to **20 MB**. A normal (compressed) video of a set is fine.
- One video is analysed at a time, and friends see their queue position.
- Videos are deleted after analysis. Only the numbers are kept, in `data/`.
- Angles are about ±5–10° (single 2D camera) and RPE is about ±1. Film side-on at hip height.
