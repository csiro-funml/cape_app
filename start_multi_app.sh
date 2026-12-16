#!/usr/bin/env bash
# Run a separate copy of the app backend for each user, behind one frontend. Each user gets their own workspace
# ID and link, http://<host>:5173/w/<id>/setup, and their runs never affect anyone else's.
#
#   ./start_multi_app.sh [number of workspaces, default 5]
#
# Backends use ports 8000, 8001, ... (from CAPE_APP_BACKEND_PORT). All other settings and environment variables
# are the same as for start_app.sh.
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COUNT="${1:-5}"

if [[ ! "${COUNT}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Usage: $0 [number of workspaces, at least 1]" >&2
  exit 1
fi

CAPE_APP_WORKSPACES="${COUNT}" exec "${ROOT_DIR}/start_app.sh"
