#!/usr/bin/env bash
# Restart the multi-workspace demo in the background: ./restart.sh [number of workspaces, default 3]
# All in-memory sessions are lost; workspace links stay the same.
set -u
cd "$(dirname "$0")"

DEMO_PROCESSES="start_demo.sh|uvicorn demo_app_backend|node_modules/.bin/vite"

pkill -f start_demo.sh
pkill -f "uvicorn demo_app_backend"
pkill -f "node_modules/.bin/vite"   # also a dev server left over from an older start_demo.sh

# Wait for the old run to exit; starting earlier makes the new run think the old one is still up.
for _ in $(seq 20); do
  pgrep -f "${DEMO_PROCESSES}" >/dev/null || break
  sleep 1
done
if pgrep -af "${DEMO_PROCESSES}"; then
  echo "Old demo processes (above) are still running; not starting a new run." >&2
  exit 1
fi

nohup ./start_multi_demo.sh "${1:-3}" > nohup.out 2>&1 &
sleep 5
cat nohup.out
