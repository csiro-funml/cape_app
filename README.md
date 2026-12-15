# CaPE Web Demo

An interactive tool for causal discovery with an expert in the loop (CaPE). It learns a distribution over causal
graphs from observational data that you upload as a CSV, using the pretrained ArrowFM model, then refines it with an
expert's answers about which variables directly affect which. It has three tabs: Setup, Expert and Admin.

| Document | What it covers |
| --- | --- |
| [USER_GUIDE.md](USER_GUIDE.md) | Using the demo in a browser, with screenshots: preparing data, Setup, answering questions, results and Admin |
| [INSTALL.md](INSTALL.md) | Requirements, installation, dependencies, updating and troubleshooting |
| [docs/reference.md](docs/reference.md) | How the demo works, for developers: configuration, API, data preprocessing, inference, event log and frontend |
| [AGENTS.md](AGENTS.md) | Coding principles, for people and coding agents |

## Quick start

You need Python 3.11 or newer, Node.js 18, 20 or 22+ with npm, and network access. From this folder:

```bash
python3.12 -m venv .venv
# Linux without an NVIDIA GPU only: CPU-only PyTorch, a much smaller download. Skip this line on macOS or to use a GPU.
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e './backend[dev]'
(cd frontend && npm ci)
./start_demo.sh
```

[INSTALL.md](INSTALL.md) has the details: the smaller CPU-only PyTorch, what every dependency is for, updating an
older install, and troubleshooting.

## Running the demo

`./start_demo.sh` starts the backend (port 8000) and the frontend (port 5173), and prints the tab links and the
passwords:

- Setup: http://127.0.0.1:5173/setup
- Expert: http://127.0.0.1:5173/expert
- Admin: http://127.0.0.1:5173/admin

The demo starts without data: upload a CSV in Setup to start a run. Until then, Expert shows a waiting screen.

The demo password defaults to `cape-demo`. Set `CAPE_DEMO_PASSWORD` to choose your own. Admin is for the demo team
and has its own password, `CAPE_DEMO_ADMIN_PASSWORD`. Without one, the script makes a new random admin password
each time it starts. Regular users don't see the Admin link: open `/admin` directly and enter the admin password to
unlock it for that browser tab.

**Change the demo password before anyone else can reach the demo.** `cape-demo` is published in this repository,
and the frontend listens on every network interface by default (`CAPE_DEMO_FRONTEND_HOST=0.0.0.0`), so anyone who can
reach this machine on port 5173 can open it. Set `CAPE_DEMO_PASSWORD`, or set `CAPE_DEMO_FRONTEND_HOST=127.0.0.1` to
accept connections from this machine only. Browsers send the password with every request, so serve the demo over
HTTPS when it is reachable from the internet, for example with the Caddy setup under
[Access check page](#access-check-page).

To keep both passwords in one place, put them in `demo_passwords.env` in this folder, one `KEY=value` per line
without quotes. The file is git-ignored; never commit it. Environment variables of the same name override it.

```bash
CAPE_DEMO_PASSWORD=your-password
CAPE_DEMO_ADMIN_PASSWORD=your-admin-password
```

Each backend logs the expert feedback given in its workspace to `event_logs/<workspace id>.jsonl` in this folder
(`default.jsonl` for a single backend). The directory is git-ignored and kept across restarts. Set
`CAPE_DEMO_EVENT_LOG_DIR` to log elsewhere. See [Event log](docs/reference.md#event-log) for what is recorded.

To stop the demo, press Ctrl+C in the terminal running `./start_demo.sh`. If it runs in the background, kill the
processes in its PID file; the script then stops the rest and removes the file:

```bash
kill $(cut -d= -f2 /tmp/cape-demo-$USER/demo.pid)
```

### Several users at once

`./start_demo.sh` runs one shared session: everyone with the password sees and changes the same run. To give each
user their own, run:

```bash
./start_multi_demo.sh 5
```

This starts five backends (ports 8000–8004) behind one frontend on port 5173 and prints one link per workspace,
such as `http://127.0.0.1:5173/w/3f9a1c2b/setup`. Give each user their own link; Expert and Admin for that
workspace are at `/w/<id>/expert` and `/w/<id>/admin`. Workspace IDs are random. They are saved in
`event_logs/workspace_ids` and reused on the next start, so links stay valid across restarts and reboots (runs
don't, as each backend keeps its session in memory). Each workspace's expert feedback goes to its own event log
file. Passwords, environment variables and stopping work as for `start_demo.sh`. Without a workspace ID in the
URL, or with an unknown one, the page can't connect.

`./restart.sh [N]` stops any running demo and starts `./start_multi_demo.sh` with N workspaces (3 by default) in
the background, writing its output to `nohup.out`.

### Access check page

`welcome/index.html` is a self-contained static page that users can open before a session to check that they can
reach the server. It also says whether their browser is recent enough. It doesn't load anything from the demo, so
serve it from the web server itself; it then loads even when the demo isn't running. With Caddy in front of the
demo, copy it somewhere Caddy can read and serve it at the site root:

```bash
sudo install -D -m 644 welcome/index.html /srv/cape-welcome/index.html
```

```caddyfile
your.host.name {
	handle / {
		root * /srv/cape-welcome
		header Cache-Control no-store
		file_server
	}
	handle {
		reverse_proxy localhost:5173 {
			header_up Host localhost:5173
		}
	}
}
```

Only the exact path `/` shows this page; `/setup`, `/expert`, `/admin` and `/w/<id>/...` still reach the demo. Copy
the file again after editing it. A proxy that passes on the public host name instead of rewriting it, as above,
needs that name in `CAPE_DEMO_ALLOWED_HOSTS` (comma-separated).

## Configuration

The backend's settings are in `backend/src/cape_wellbeing/config.json`, which is installed with it: the demo
password, CORS origins, the session defaults that Setup starts from, and Expert's graph highlighting. To use different
settings, point `CAPE_DEMO_CONFIG` at another JSON file with the same layout.

The start scripts and the backend read these environment variables:

| Variable | Default | What it sets |
| --- | --- | --- |
| `CAPE_DEMO_PASSWORD` | `cape-demo` | The demo password for all three tabs |
| `CAPE_DEMO_ADMIN_PASSWORD` | random, printed at start | The Admin password |
| `CAPE_DEMO_CONFIG` | the installed `config.json` | The backend's settings file |
| `CAPE_DEMO_EVENT_LOG_DIR` | `event_logs/` in this folder | Where expert feedback is logged |
| `CAPE_DEMO_RUN_DIR` | `/tmp/cape-demo-$USER` | Runtime files: the PID file and Vite's cache |
| `CAPE_DEMO_VENV` | `.venv` in this folder | The Python environment with the backend installed |
| `CAPE_DEMO_BACKEND_HOST`, `CAPE_DEMO_BACKEND_PORT` | `127.0.0.1`, `8000` | Where the backend listens; extra workspaces use the following ports |
| `CAPE_DEMO_FRONTEND_HOST`, `CAPE_DEMO_FRONTEND_PORT` | `0.0.0.0`, `5173` | Where the frontend listens |
| `CAPE_DEMO_ALLOWED_HOSTS` | none | Extra host names Vite accepts, comma-separated, for a proxy that passes on the public name |

[docs/reference.md](docs/reference.md#backend) describes the passwords, the API and starting the backend by hand.

## Layout

- `start_demo.sh`, `start_multi_demo.sh`, `restart.sh` – start the demo for one shared session or one per user, and
  restart a multi-workspace demo in the background
- `backend/` – the FastAPI backend (`src/cape_wellbeing/`), with its settings in `src/cape_wellbeing/config.json`
- `backend/src/cape_wellbeing/cape/` – the inference core: the posterior over causal graphs, the expert answer model
  and question selection
- `frontend/` – the React + Vite frontend (`src/main.jsx`, `src/styles.css`, testable helpers with matching `*.test.js`)
- `welcome/` – the access check page
- `USER_GUIDE.md` – how to use the demo, with screenshots in `docs/images/`
- `INSTALL.md` – requirements, installation and dependencies
- `docs/reference.md` – how the demo works, for developers
- `AGENTS.md` – coding principles, for people and coding agents

## Testing

Run the checks for each area you change, from this folder:

| Area | Command | Notes |
| --- | --- | --- |
| Backend | `cd backend && python -m pytest -q` | Under a minute |
| Frontend unit tests | `cd frontend && npm test` | Uses `node --test`, not vitest |
| Frontend build | `cd frontend && npx vite build` | Catches JSX and import errors the unit tests miss |

Tests and builds don't show layout or interaction problems. For UI changes, also run `./start_demo.sh` and check the
change in a browser at desktop and narrow widths.

## Contributing

- Follow the coding principles in [AGENTS.md](AGENTS.md). They apply to people as well as coding agents.
- Branch from `main` and open a pull request. Don't commit directly to `main`.
- Keep each pull request to one concern, and use imperative commit subjects (e.g. "Add CSV uploads with
  preprocessing").
- Update the docs in the same pull request: [USER_GUIDE.md](USER_GUIDE.md) and its screenshots when what users see
  or do changes, [docs/reference.md](docs/reference.md) for behaviour, config keys or API routes, and
  [INSTALL.md](INSTALL.md) when setup changes.
- Don't commit generated artefacts (`dist/`, `node_modules/`, `.venv/`, caches) or secrets.
- Before opening a pull request, check that the relevant [tests](#testing) pass, the frontend builds, and the diff
  contains only what the task needs.
