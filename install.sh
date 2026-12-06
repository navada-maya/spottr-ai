#!/bin/bash
# Spottr AI installer for macOS (Apple Silicon or Intel).
# Usage:  ./install.sh            (asks for the bot token in the menu bar app)
#         ./install.sh <TOKEN>    (saves the token now)
set -e
cd "$(dirname "$0")"
ROOT="$(pwd)"
echo "🏋️  Installing Spottr AI in $ROOT"

# ---------- Python (3.12 preferred; MediaPipe supports 3.9-3.12 best)
PY=""
for c in python3.12 python3.11 /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12 "$HOME/.homebrew/bin/python3.12" python3.13 python3; do
  if command -v "$c" >/dev/null 2>&1; then
    v=$("$c" -c 'import sys;print(sys.version_info[0]*100+sys.version_info[1])' 2>/dev/null || echo 0)
    if [ "$v" -ge 309 ] && [ "$v" -le 313 ]; then PY="$c"; break; fi
  fi
done
if [ -z "$PY" ]; then
  BREW="$(command -v brew || true)"
  [ -z "$BREW" ] && [ -x /opt/homebrew/bin/brew ] && BREW=/opt/homebrew/bin/brew
  [ -z "$BREW" ] && [ -x "$HOME/.homebrew/bin/brew" ] && BREW="$HOME/.homebrew/bin/brew"
  if [ -n "$BREW" ]; then
    echo "→ Installing Python 3.12 with Homebrew…"
    "$BREW" install python@3.12
    PY="$("$BREW" --prefix)/bin/python3.12"
  else
    echo "❌ Python 3.9–3.13 not found. Install Python 3.12 from https://www.python.org/downloads/macos/ and run ./install.sh again."
    exit 1
  fi
fi
echo "→ Using $($PY --version) ($PY)"

# ---------- virtualenv + packages
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip -q
echo "→ Installing packages (first time takes a few minutes)…"
.venv/bin/pip install -q -r requirements.txt -r bot/requirements.txt rumps
echo "→ Downloading the pose model…"
.venv/bin/python -c "import sys; sys.path.insert(0,'scripts'); from pose import ensure_model; ensure_model('full')"

# ---------- token (optional now; the menu bar app can ask)
touch .env && chmod 600 .env
if [ -n "$1" ]; then
  grep -v '^TELEGRAM_BOT_TOKEN=' .env > .env.tmp || true; mv .env.tmp .env
  echo "TELEGRAM_BOT_TOKEN=$1" >> .env
  echo "→ Bot token saved"
fi
grep -q '^DAILY_LIMIT=' .env || echo "DAILY_LIMIT=15" >> .env
grep -q '^POSE_MODEL=' .env || echo "POSE_MODEL=full" >> .env
mkdir -p data logs

# ---------- "Spottr AI.app" (menu bar only, no Dock icon)
APP="$HOME/Applications/Spottr AI.app"
mkdir -p "$APP/Contents/MacOS"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Spottr AI</string>
  <key>CFBundleDisplayName</key><string>Spottr AI</string>
  <key>CFBundleIdentifier</key><string>ai.spottr.menubar</string>
  <key>CFBundleExecutable</key><string>spottr</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleVersion</key><string>1.0</string>
  <key>LSUIElement</key><true/>
</dict></plist>
PLIST
cat > "$APP/Contents/MacOS/spottr" <<SH
#!/bin/bash
exec "$ROOT/.venv/bin/python" "$ROOT/menubar/spottr_menubar.py" >> "$ROOT/logs/menubar.log" 2>&1
SH
chmod +x "$APP/Contents/MacOS/spottr"

# ---------- start at login (LaunchAgent opens the app when you log in)
AGENT="$HOME/Library/LaunchAgents/ai.spottr.menubar.plist"
mkdir -p "$HOME/Library/LaunchAgents"
cat > "$AGENT" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>ai.spottr.menubar</string>
  <key>ProgramArguments</key><array><string>/usr/bin/open</string><string>-a</string><string>$APP</string></array>
  <key>RunAtLoad</key><true/>
</dict></plist>
PL
# keep the Mac awake while the bot runs (default on)
[ -f data/menubar.json ] || echo '{"awake": true}' > data/menubar.json

echo ""
echo "✅ Spottr AI installed."
echo "   • Starts automatically when you log in"
echo "   • Keeps the Mac awake while the bot is running"
echo "   Launching the menu bar app (look for 🏋️ at the top right)…"
pkill -f "menubar/spottr_menubar.py" 2>/dev/null || true
pkill -INT -f "bot/spottr_bot.py" 2>/dev/null || true; sleep 2
open "$APP"
