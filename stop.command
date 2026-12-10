#!/bin/zsh
# Double-click to stop the app and free the memory used by the AI models.
lsof -ti tcp:8765 | xargs kill 2>/dev/null && echo "App stopped." || echo "The app was not running."
~/.lmstudio/bin/lms unload --all >/dev/null 2>&1 && echo "AI models unloaded."
