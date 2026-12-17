# CaPE app

An interactive tool for causal discovery with an expert in the loop (CaPE). It learns a distribution over causal
graphs from observational data that you upload as a CSV, using the pretrained ArrowFM model, then refines it with an
expert's answers about which variables directly affect which. It has three tabs: Setup, Expert and Admin.

The CaPE method, its paper (*Causal Preference Elicitation*, ICML 2026) and its research code are on the
[CaPE project page](https://csiro-funml.github.io/CaPE/). The app uses the paper's expert answer model, with
constants and default settings chosen for the 0/1 graphs it samples from ArrowFM.
[Expert answer model](docs/reference.md#expert-answer-model) explains how this and other parts of the app differ
from the paper's code.

| Document | What it covers |
| --- | --- |
| [USER_GUIDE.md](USER_GUIDE.md) | Using the app in a browser, with screenshots: preparing data, Setup, answering questions, results and Admin |
| [INSTALL.md](INSTALL.md) | Requirements, installation, dependencies, updating and troubleshooting |
| [docs/reference.md](docs/reference.md) | How the app works, for developers: configuration, API, data preprocessing, inference, event log and frontend |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to propose changes: pull requests, tests and docs |
| [AGENTS.md](AGENTS.md) | Coding principles, for people and coding agents |

## Quick start

You need Python 3.11 or newer, Node.js 18, 20 or 22+ with npm, and network access. From this folder:

```bash
python3.12 -m venv .venv
# Linux only: CPU-only PyTorch, a much smaller download. The app runs ArrowFM on the CPU. Skip this line on macOS.
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e './backend[dev]'
(cd frontend && npm ci)
./start_app.sh
```

[INSTALL.md](INSTALL.md) has the details: the smaller CPU-only PyTorch, what every dependency is for, updating an
older install, and troubleshooting.

### Example data

To try the app without data of your own, make some from a network in the
[bnlearn repository](https://www.bnlearn.com/bnrepository/):

```bash
.venv/bin/python examples/bnlearn_data.py asia
```

This downloads ASIA, a made-up chest clinic of 8 yes/no variables (smoking, lung cancer, an abnormal X-ray and so
on; Lauritzen and Spiegelhalter, 1988), draws 5,000 patients from it and writes three files to `examples/data/`:
`asia.csv` and `asia_metadata.csv`, to upload together in Setup, and `asia_true_graph.csv`, the network's real graph,
to compare with the app's **DAG adjacency · CSV** export. The metadata gives each variable a readable name and
description. Discovery from the data alone finds some real links but points several the wrong way, such as
Breathlessness → Bronchitis, which is just what the expert's answers are for.

Other discrete networks with up to 50 variables work too; run the script with `--help` for its options. States are
coded 0, 1, ... in the order the network lists them (yes/no and True/False as 0 = no, 1 = yes), and the metadata
descriptions say which code is which. Only ASIA gets readable names: the others use the network's own, often
technical ones. Of those, `sachs` (11 protein-signalling variables, also used in the CaPE paper) gives ArrowFM its
best start, and `child` (20) or `alarm` (37) make larger sessions.

## Running the app

`./start_app.sh` starts the backend (port 8000) and the frontend (port 5173), and prints the tab links and the
passwords:

- Setup: http://127.0.0.1:5173/setup
- Expert: http://127.0.0.1:5173/expert
- Admin: http://127.0.0.1:5173/admin

The app starts without data: upload a CSV in Setup to start a run. Until then, Expert shows a waiting screen.

The app password defaults to `cape-app`. Set `CAPE_APP_PASSWORD` to choose your own. Admin is for the CaPE team
and has its own password, `CAPE_APP_ADMIN_PASSWORD`. Without one, the script makes a new random admin password
each time it starts. Regular users don't see the Admin link: open `/admin` directly and enter the admin password to
unlock it for that browser tab.

**Give the app password only to people you trust with the run.** Besides answering questions, anyone with it can use
Setup to upload new data, restart discovery or change the settings, and each of these clears every answer given in
that workspace. To keep experts' runs apart, give each one their own workspace link (see
[Several users at once](#several-users-at-once)).

The frontend accepts connections from this machine only, by default. To let other people use the app, put a web
server such as Caddy in front of it (see [Access check page](#access-check-page)), or set
`CAPE_APP_FRONTEND_HOST=0.0.0.0` to listen on every network interface. **Change the app password first:** `cape-app`
is published in this repository. Browsers send the password with every request, so serve the app over HTTPS when it
is reachable from the internet.

The frontend runs on Vite's development server, which Vite doesn't support for production use. That suits what the
app is for: short sessions with a small group of people you trust, behind a password. Don't run it as a public,
long-lived service.

To keep both passwords in one place, put them in `app_passwords.env` in this folder, one `KEY=value` per line
without quotes. The file is git-ignored; never commit it. Environment variables of the same name override it.

```bash
CAPE_APP_PASSWORD=your-password
CAPE_APP_ADMIN_PASSWORD=your-admin-password
```

Each backend logs the expert feedback given in its workspace to `event_logs/<workspace id>.jsonl` in this folder
(`default.jsonl` for a single backend). The directory is git-ignored and kept across restarts. Set
`CAPE_APP_EVENT_LOG_DIR` to log elsewhere. See [Event log](docs/reference.md#event-log) for what is recorded.

To stop the app, press Ctrl+C in the terminal running `./start_app.sh`. If it runs in the background, kill the
processes in its PID file; the script then stops the rest and removes the file:

```bash
kill $(cut -d= -f2 /tmp/cape-app-$USER/app.pid)
```

### Several users at once

`./start_app.sh` runs one shared session: everyone with the password sees and changes the same run. To give each
user their own, run:

```bash
./start_multi_app.sh 5
```

This starts five backends (ports 8000–8004) behind one frontend on port 5173 and prints one link per workspace,
such as `http://127.0.0.1:5173/w/3f9a1c2b/setup`. Give each user their own link; Expert and Admin for that
workspace are at `/w/<id>/expert` and `/w/<id>/admin`. Workspace IDs are random. They are saved in
`event_logs/workspace_ids` and reused on the next start, so links stay valid across restarts and reboots (runs
don't, as each backend keeps its session in memory). Each workspace's expert feedback goes to its own event log
file. Passwords, environment variables and stopping work as for `start_app.sh`. Without a workspace ID in the
URL, or with an unknown one, the page can't connect.

`./restart.sh [N]` stops any running app and starts `./start_multi_app.sh` with N workspaces (3 by default) in
the background, writing its output to `nohup.out`.

### Access check page

`welcome/index.html` is a self-contained static page that users can open before a session to check that they can
reach the server. It also says whether their browser is recent enough. It doesn't load anything from the app, so
serve it from the web server itself; it then loads even when the app isn't running. With Caddy in front of the
app, copy it somewhere Caddy can read and serve it at the site root:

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
		reverse_proxy 127.0.0.1:5173 {
			header_up Host localhost:5173
		}
	}
}
```

Only the exact path `/` shows this page; `/setup`, `/expert`, `/admin` and `/w/<id>/...` still reach the app. Copy
the file again after editing it. A proxy that passes on the public host name instead of rewriting it, as above,
needs that name in `CAPE_APP_ALLOWED_HOSTS` (comma-separated).

## Configuration

The backend's settings are in `backend/src/cape_app/config.json`, which is installed with it: the app
password, CORS origins, the session defaults that Setup starts from, the most particles a run may use
(`max_particles`, 2000), and Expert's graph highlighting. To use different settings, point `CAPE_APP_CONFIG` at
another JSON file with the same layout.

The start scripts and the backend read these environment variables:

| Variable | Default | What it sets |
| --- | --- | --- |
| `CAPE_APP_PASSWORD` | `cape-app` | The app password for all three tabs |
| `CAPE_APP_ADMIN_PASSWORD` | random, printed at start | The Admin password |
| `CAPE_APP_CONFIG` | the installed `config.json` | The backend's settings file |
| `CAPE_APP_EVENT_LOG_DIR` | `event_logs/` in this folder | Where expert feedback is logged |
| `CAPE_APP_RUN_DIR` | `/tmp/cape-app-$USER` | Runtime files: the PID file and Vite's cache |
| `CAPE_APP_VENV` | `.venv` in this folder | The Python environment with the backend installed |
| `CAPE_APP_BACKEND_HOST`, `CAPE_APP_BACKEND_PORT` | `127.0.0.1`, `8000` | Where the backend listens; extra workspaces use the following ports |
| `CAPE_APP_FRONTEND_HOST`, `CAPE_APP_FRONTEND_PORT` | `127.0.0.1`, `5173` | Where the frontend listens; `0.0.0.0` accepts connections from other machines |
| `CAPE_APP_ALLOWED_HOSTS` | none | Extra host names Vite accepts, comma-separated, for a proxy that passes on the public name |

[docs/reference.md](docs/reference.md#backend) describes the passwords, the API and starting the backend by hand.

## Layout

- `start_app.sh`, `start_multi_app.sh`, `restart.sh` – start the app for one shared session or one per user, and
  restart a multi-workspace app in the background
- `backend/` – the FastAPI backend (`src/cape_app/`), with its settings in `src/cape_app/config.json`
- `backend/src/cape_app/cape/` – the inference core: the posterior over causal graphs, the expert answer model
  and question selection
- `frontend/` – the React + Vite frontend (`src/main.jsx`, `src/styles.css`, testable helpers with matching `*.test.js`)
- `welcome/` – the access check page
- `examples/bnlearn_data.py` – makes example data from a bnlearn network
- `USER_GUIDE.md` – how to use the app, with screenshots in `docs/images/`
- `INSTALL.md` – requirements, installation and dependencies
- `docs/reference.md` – how the app works, for developers
- `CONTRIBUTING.md` – how to propose changes
- `AGENTS.md` – coding principles, for people and coding agents

## Testing

Run the checks for each area you change, from this folder:

| Area | Command | Notes |
| --- | --- | --- |
| Backend | `cd backend && python -m pytest -q` | Under a minute |
| Frontend unit tests | `cd frontend && npm test` | Uses `node --test`, not vitest |
| Frontend build | `cd frontend && npx vite build` | Catches JSX and import errors the unit tests miss |

Tests and builds don't show layout or interaction problems. For UI changes, also run `./start_app.sh` and check the
change in a browser at desktop and narrow widths.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Citing CaPE

If you use the CaPE app in your research, please cite the paper:

```bibtex
@InProceedings{pmlr-v306-bonilla26a,
  title     = {Causal Preference Elicitation},
  author    = {Bonilla, Edwin V. and Zhao, He and Steinberg, Daniel M.},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  pages     = {9094--9128},
  year      = {2026},
  volume    = {306},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/bonilla26a.html}
}
```

## License

Copyright 2026 CSIRO. Licensed under the Apache License 2.0; see [LICENSE](LICENSE).
