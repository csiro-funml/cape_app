#!/usr/bin/env bash
# Restart the multi-workspace app in the background: ./restart.sh [number of workspaces, default 3]
# All in-memory sessions are lost; workspace links stay the same.
set -u
cd "$(dirname "$0")"

APP_PROCESSES="start_app.sh|uvicorn cape_app|node_modules/.bin/vite"

pkill -f start_app.sh
pkill -f "uvicorn cape_app"
pkill -f "node_modules/.bin/vite"   # also a dev server left over from an older start_app.sh

# Wait for the old run to exit; starting earlier makes the new run think the old one is still up.
for _ in $(seq 20); do
  pgrep -f "${APP_PROCESSES}" >/dev/null || break
  sleep 1
done
if pgrep -af "${APP_PROCESSES}"; then
  echo "Old app processes (above) are still running; not starting a new run." >&2
  exit 1
fi

nohup ./start_multi_app.sh "${1:-3}" > nohup.out 2>&1 &
sleep 5
cat nohup.out
