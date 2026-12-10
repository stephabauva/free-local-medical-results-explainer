#!/bin/zsh
# Double-click to start. Everything runs locally on this Mac.
cd "$(dirname "$0")"
~/.lmstudio/bin/lms server start >/dev/null 2>&1
if lsof -ti tcp:8765 >/dev/null; then
  echo "The app is already running."
  open "http://127.0.0.1:8765"
  exit 0
fi
(sleep 1.5; open "http://127.0.0.1:8765") &
echo "App running. To stop: press Ctrl+C in this window, or double-click stop.command."
.venv/bin/python server.py
