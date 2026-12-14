#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRONTEND_DIR="${ROOT_DIR}/frontend"

BACKEND_HOST="${CAPE_DEMO_BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${CAPE_DEMO_BACKEND_PORT:-8000}"
FRONTEND_HOST="${CAPE_DEMO_FRONTEND_HOST:-0.0.0.0}"
FRONTEND_PORT="${CAPE_DEMO_FRONTEND_PORT:-5173}"

USER_NAME="${USER:-$(id -un 2>/dev/null || echo cape)}"
RUN_DIR="${CAPE_DEMO_RUN_DIR:-/tmp/cape-demo-${USER_NAME}}"
LOG_DIR="${RUN_DIR}/logs"
PID_FILE="${RUN_DIR}/demo.pid"
URLS_FILE="${RUN_DIR}/urls.txt"
# CAPE_DEMO_WORKSPACES=N (set by start_multi_demo.sh) runs N separate backends behind one frontend, one per user.
# Each gets a random workspace ID and is served under /w/<id>/. The IDs are saved in WORKSPACE_IDS_FILE (below) and
# reused on the next start, so links handed out earlier keep working.
WORKSPACE_COUNT="${CAPE_DEMO_WORKSPACES:-0}"

if [[ ! "${WORKSPACE_COUNT}" =~ ^[0-9]+$ ]]; then
  echo "CAPE_DEMO_WORKSPACES must be a whole number, got '${WORKSPACE_COUNT}'." >&2
  exit 1
fi

mkdir -p "${LOG_DIR}" "${RUN_DIR}/vite-cache"

pid_is_running() {
  local pid="$1"
  [[ "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2>/dev/null
}

print_running_demo() {
  echo "CaPE demo is already running."
  echo
  cat "${URLS_FILE}" 2>/dev/null || true
  echo
  echo "Logs:     ${LOG_DIR}"
}

if [[ -r "${PID_FILE}" ]]; then
  EXISTING_BACKEND_PID=""
  EXISTING_FRONTEND_PID=""
  while IFS="=" read -r key value; do
    case "${key}" in
      backend_pid) EXISTING_BACKEND_PID="${value}" ;;
      frontend_pid) EXISTING_FRONTEND_PID="${value}" ;;
    esac
  done <"${PID_FILE}"

  if pid_is_running "${EXISTING_BACKEND_PID}" && pid_is_running "${EXISTING_FRONTEND_PID}"; then
    print_running_demo
    exit 0
  fi

  rm -f "${PID_FILE}"
fi

if [[ ! -d "${FRONTEND_DIR}/node_modules" ]]; then
  echo "Frontend dependencies are missing at ${FRONTEND_DIR}/node_modules." >&2
  echo "Ask the repository owner to run: cd frontend && npm ci" >&2
  exit 1
fi

if [[ -n "${CAPE_DEMO_VENV:-}" ]]; then
  if [[ ! -r "${CAPE_DEMO_VENV}/bin/activate" ]]; then
    echo "CAPE_DEMO_VENV is set, but ${CAPE_DEMO_VENV}/bin/activate is not readable." >&2
    exit 1
  fi
  # shellcheck disable=SC1091
  source "${CAPE_DEMO_VENV}/bin/activate"
elif [[ -r "${ROOT_DIR}/.venv/bin/activate" && -x "${ROOT_DIR}/.venv/bin/python" ]]; then
  # Use this folder's venv only when the current user can actually access it.
  # On shared installs it may be intentionally private to the owner.
  # shellcheck disable=SC1091
  source "${ROOT_DIR}/.venv/bin/activate"
fi

if ! command -v python3 >/dev/null 2>&1 && ! command -v python >/dev/null 2>&1; then
  echo "Could not find python3 or python on PATH." >&2
  exit 1
fi

PYTHON_BIN="$(command -v python3 || command -v python)"

if ! "${PYTHON_BIN}" -c 'import demo_app_backend, uvicorn' >/dev/null 2>&1; then
  echo "Could not import the demo backend with ${PYTHON_BIN}." >&2
  echo "Install it (see INSTALL.md), for example:" >&2
  echo "  python3 -m venv /tmp/cape-demo-venv-${USER_NAME}" >&2
  echo "  source /tmp/cape-demo-venv-${USER_NAME}/bin/activate" >&2
  echo "  pip install -e ./backend" >&2
  echo "Then rerun with CAPE_DEMO_VENV=/tmp/cape-demo-venv-${USER_NAME} ./start_demo.sh" >&2
  exit 1
fi

if ! command -v node >/dev/null 2>&1; then
  echo "Could not find node on PATH." >&2
  exit 1
fi

# Passwords can be kept in the git-ignored demo_passwords.env in this folder, one KEY=value per line (no quotes).
# Environment variables of the same name take precedence.
PASSWORDS_FILE="${ROOT_DIR}/demo_passwords.env"
if [[ -r "${PASSWORDS_FILE}" ]]; then
  while IFS="=" read -r key value; do
    case "${key}" in
      CAPE_DEMO_PASSWORD | CAPE_DEMO_ADMIN_PASSWORD)
        [[ -n "${!key:-}" ]] || export "${key}=${value}"
        ;;
    esac
  done <"${PASSWORDS_FILE}"
fi

export CAPE_DEMO_PASSWORD="${CAPE_DEMO_PASSWORD:-cape-demo}"  # The backend's own default.
# Admin is for the demo team. Without a configured admin password, use a fresh random one per start
# rather than a guessable default.
if [[ -z "${CAPE_DEMO_ADMIN_PASSWORD:-}" ]]; then
  CAPE_DEMO_ADMIN_PASSWORD="$("${PYTHON_BIN}" -c 'import secrets; print(secrets.token_urlsafe(9))')"
fi
export CAPE_DEMO_ADMIN_PASSWORD
# Each backend appends the expert feedback given in its workspace to <workspace id>.jsonl here
# (default.jsonl for a single backend). Unlike RUN_DIR under /tmp, it is kept across restarts and reboots, so the
# workspace IDs are saved here too.
export CAPE_DEMO_EVENT_LOG_DIR="${CAPE_DEMO_EVENT_LOG_DIR:-${ROOT_DIR}/event_logs}"
WORKSPACE_IDS_FILE="${CAPE_DEMO_EVENT_LOG_DIR}/workspace_ids"
export CAPE_DEMO_BACKEND_PORT="${BACKEND_PORT}"
export PYTHONDONTWRITEBYTECODE=1
export VITE_CACHE_DIR="${VITE_CACHE_DIR:-${RUN_DIR}/vite-cache}"

FRONTEND_LOG="${LOG_DIR}/frontend.log"
# Space-separated lists of PIDs (which never contain spaces).
BACKEND_PIDS=""
BACKEND_LOGS=()
FRONTEND_PID=""

cleanup() {
  trap - INT TERM EXIT
  rm -f "${PID_FILE}"
  local pid
  for pid in ${FRONTEND_PID} ${BACKEND_PIDS}; do
    kill "${pid}" 2>/dev/null || true
  done
  # shellcheck disable=SC2086
  wait ${FRONTEND_PID} ${BACKEND_PIDS} 2>/dev/null || true
}

trap cleanup INT TERM EXIT

start_backend() {
  local port="$1" log="$2" workspace_id="${3:-}"
  CAPE_DEMO_WORKSPACE_ID="${workspace_id}" "${PYTHON_BIN}" -m uvicorn demo_app_backend.main:app \
    --host "${BACKEND_HOST}" \
    --port "${port}" \
    >"${log}" 2>&1 &
  BACKEND_PIDS="${BACKEND_PIDS} $!"
  BACKEND_LOGS+=("${log}")
}

cd "${ROOT_DIR}"
# Read by vite.config.js: empty proxies /api to the single backend, otherwise "id=port,..." per workspace.
CAPE_DEMO_WORKSPACE_PORTS=""
if ((WORKSPACE_COUNT == 0)); then
  start_backend "${BACKEND_PORT}" "${LOG_DIR}/backend.log"
  cat >"${URLS_FILE}" <<EOF
Setup:            http://127.0.0.1:${FRONTEND_PORT}/setup
Expert dashboard: http://127.0.0.1:${FRONTEND_PORT}/expert
Admin dashboard:  http://127.0.0.1:${FRONTEND_PORT}/admin
Backend API:      http://${BACKEND_HOST}:${BACKEND_PORT}/api/health
EOF
else
  mkdir -p -m 700 "${CAPE_DEMO_EVENT_LOG_DIR}"
  touch "${WORKSPACE_IDS_FILE}"
  MISSING_IDS=$((WORKSPACE_COUNT - $(wc -l <"${WORKSPACE_IDS_FILE}")))
  if ((MISSING_IDS > 0)); then
    "${PYTHON_BIN}" -c 'import secrets, sys; print(*(secrets.token_hex(4) for _ in range(int(sys.argv[1]))), sep="\n")' \
      "${MISSING_IDS}" >>"${WORKSPACE_IDS_FILE}"
  fi
  echo "Workspaces, one backend each (Expert and Admin are at /w/<id>/expert and /w/<id>/admin):" >"${URLS_FILE}"
  port="${BACKEND_PORT}"
  for id in $(head -n "${WORKSPACE_COUNT}" "${WORKSPACE_IDS_FILE}"); do
    start_backend "${port}" "${LOG_DIR}/backend-${id}.log" "${id}"
    CAPE_DEMO_WORKSPACE_PORTS="${CAPE_DEMO_WORKSPACE_PORTS:+${CAPE_DEMO_WORKSPACE_PORTS},}${id}=${port}"
    echo "  http://127.0.0.1:${FRONTEND_PORT}/w/${id}/setup   (backend port ${port})" >>"${URLS_FILE}"
    port=$((port + 1))
  done
fi
export CAPE_DEMO_WORKSPACE_PORTS

cd "${FRONTEND_DIR}"
# Run Vite itself rather than through npm, so that stopping FRONTEND_PID stops the dev server.
./node_modules/.bin/vite \
  --host "${FRONTEND_HOST}" \
  --port "${FRONTEND_PORT}" \
  --configLoader runner \
  >"${FRONTEND_LOG}" 2>&1 &
FRONTEND_PID=$!

{
  for pid in ${BACKEND_PIDS}; do echo "backend_pid=${pid}"; done
  echo "frontend_pid=${FRONTEND_PID}"
} >"${PID_FILE}"

echo "CaPE demo is starting."
echo
cat "${URLS_FILE}"
cat <<EOF

Password: ${CAPE_DEMO_PASSWORD}
Admin password (for /admin only): ${CAPE_DEMO_ADMIN_PASSWORD}
Logs:     ${LOG_DIR}
Feedback: ${CAPE_DEMO_EVENT_LOG_DIR} (expert feedback, one file per workspace)

Press Ctrl+C to stop all servers.
EOF

all_running() {
  local pid
  for pid in ${FRONTEND_PID} ${BACKEND_PIDS}; do
    pid_is_running "${pid}" || return 1
  done
}

# macOS ships Bash 3.2, which does not support `wait -n`.
while all_running; do
  sleep 1
done
echo "One of the demo servers stopped. Recent logs:" >&2
for log in "${BACKEND_LOGS[@]}" "${FRONTEND_LOG}"; do
  echo "--- $(basename "${log}") ---" >&2
  tail -n 20 "${log}" >&2 || true
done
exit 1
