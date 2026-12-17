# Installing the CaPE app

The app has two parts:

| Part | Directory | Install with | Package names |
| --- | --- | --- | --- |
| Backend: FastAPI server that runs CaPE and the ArrowFM discovery model | `backend` | pip | distribution `cape-app`, import `cape_app` |
| Frontend: React app served by Vite | `frontend` | npm | `cape-app-frontend` (private) |

The backend's settings (`config.json`) are installed with it. Run the commands below from the folder that contains
this file.

## Requirements

- **Linux or macOS.** The start scripts are Bash. Windows is untested; WSL is the likeliest route.
- **Python 3.11 or newer.** The app is tested on 3.11 to 3.14.
- **Node.js 18, 20 or 22+, with npm.** This is what Vite 6 supports. On macOS: `brew install node`.
- **git and network access.** The ArrowFM discovery model installs from GitHub, and downloads its weights (about
  140 MB) from Hugging Face the first time it runs. Both are pinned to the versions the app is tested with; see
  [ArrowFM version](#arrowfm-version).
- **About 1.2 GB of disk** for the Python environment with the CPU-only PyTorch build (see below), or about 4.5 GB
  with the default Linux build and its CUDA libraries, plus 100 MB for the frontend's packages. The app doesn't
  need a GPU.

## Install

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Linux only: CPU-only PyTorch, a much smaller download. The app runs ArrowFM on the CPU. Skip this line on macOS.
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e './backend[dev]'

cd frontend
npm ci
cd ..
```

Some notes on these commands:

- **PyTorch** comes in with ArrowFM. On Linux the default build includes CUDA libraries for NVIDIA GPUs, which the app
  doesn't use (it runs ArrowFM on the CPU), so install the CPU-only build first. On macOS the default build is already small, so
  skip that line.
- **`-e`** installs the backend in editable mode, so code changes take effect without reinstalling.
- **`[dev]`** adds `pytest` and `httpx` for the backend tests. Leave it out on a server that only runs the app.
- **`npm ci`** installs the exact versions locked in `package-lock.json`. Use `npm install` only when you are
  changing the frontend's dependencies.
- **Which Python the start scripts use.** `./start_app.sh` uses the venv named by `CAPE_APP_VENV` if that's
  set. Otherwise it uses `.venv` in this folder if you can read it, and otherwise the `python3` on your `PATH`.
  On a shared machine where that `.venv` belongs to someone else, make your own venv and set `CAPE_APP_VENV` to it.

### Updating an existing installation

After pulling a new version, run these from this folder with the venv active:

```bash
pip uninstall -y demo-app-backend cape-wellbeing   # the backend's old names; pip skips any that aren't installed
rm -rf backend/src/demo_app_backend.egg-info backend/src/cape_wellbeing.egg-info   # leftovers pip can't remove
pip install -e './backend[dev]'
pip install --force-reinstall --no-deps "arrowfm @ git+https://github.com/ryan-thompson/arrowfm.git@3f9a22ce667ab7fe3a8cb982637831f94ce8dfbd"
(cd frontend && npm ci)
```

- **ArrowFM is reinstalled at its pinned commit.** pip keeps an ArrowFM that is already installed, even when the
  backend asks for a different commit, so the `--force-reinstall` line makes sure you have the tested one. Use the
  commit from [ArrowFM version](#arrowfm-version).
- **Stop the running app before you pull** an update that renames it (see the next point), with Ctrl+C or the
  `kill` line in [Running the app](README.md#running-the-app). The new `restart.sh` and PID file look for the new
  names, so they can't find or stop an instance started under the old ones.
- **Restart the app after `npm ci`.** A running app keeps the Vite it started with. Vite 6.4.6 fixes a critical
  flaw (CVE-2026-140097) that lets anyone who can reach the app run code on its machine; it affects Vite 6.4.5 and
  earlier whenever the app is reachable from other machines, for example behind Caddy.
- **The demo is now the CaPE app.** The scripts, settings and package were renamed, and the old names are no longer
  read. **Rename your passwords file and settings**, or the app starts with the published default password:

  | Old | New |
  | --- | --- |
  | `demo_passwords.env` | `app_passwords.env` |
  | `CAPE_DEMO_*` environment variables, e.g. `CAPE_DEMO_PASSWORD` | `CAPE_APP_*`, e.g. `CAPE_APP_PASSWORD` |
  | `start_demo.sh`, `start_multi_demo.sh` | `start_app.sh`, `start_multi_app.sh` |
  | `demo_password` in your own config file (`CAPE_APP_CONFIG`) | `app_password` |
  | `"password_header": "x-demo-password"` in your own config file | `"x-app-password"`, or leave it out |
  | `X-Demo-Password` request header | `X-App-Password` |
  | Default password `cape-demo` | `cape-app` |
  | Runtime files in `/tmp/cape-demo-$USER` | `/tmp/cape-app-$USER` |
  | Python package `cape-wellbeing` (import `cape_wellbeing`) | `cape-app` (import `cape_app`) |
- **The frontend now accepts connections from this machine only.** A proxy on the same machine, such as the Caddy
  setup in the README, keeps working. If people opened port 5173 directly, set `CAPE_APP_FRONTEND_HOST=0.0.0.0`.
- **Remove the old packages first.** The backend was called `demo-app-backend`, then `cape-wellbeing`. An editable
  install of an old name also left a `.egg-info` folder in `backend/src`, and pip keeps listing the old package while
  that folder exists, even after `pip uninstall`. Until both are gone, every `pip install` prints a
  dependency-conflict `ERROR` about it. The install still succeeds, but the message looks like a failure. Both lines
  do nothing on a fresh clone.
- **On Linux, run the CPU-only PyTorch line from [Install](#install) first.** Versions before ArrowFM became the only
  discovery model installed it only as an option, so an older venv may not have PyTorch yet. Without that line, pip
  fetches the default build with its CUDA libraries.
- **If you point `CAPE_APP_CONFIG` at your own config file,** remove any session fields the backend reports as
  unknown when it starts, such as `discovery_method` or `max_parents`.

## Check the installation

```bash
(cd backend && python -m pytest -q)   # under a minute
(cd frontend && npm test)
./start_app.sh
```

Most backend tests replace ArrowFM's network with a fast stand-in. One test runs the real model, so the first run
downloads ArrowFM's weights.

`./start_app.sh` prints the Setup, Expert and Admin links and the passwords. Open the Setup link, or check the
backend with `curl http://127.0.0.1:8000/api/health`, which returns `{"ok":true}`. The other checks are in
[Testing](README.md#testing), and running the app is covered in [Running the app](README.md#running-the-app).

## Dependencies

Version ranges are declared in `backend/pyproject.toml` and `frontend/package.json`. This section says what each
dependency is for and why some are pinned.

### Backend

| Package | Version | Used for |
| --- | --- | --- |
| `fastapi` | `>=0.168` | The HTTP API. It brings in Starlette, the web framework underneath |
| `pydantic` | `>=2.14` | Validating API requests |
| `uvicorn[standard]` | any | The server process that runs the backend |
| `python-multipart` | `>=0.0.18` | CSV uploads, which arrive as multipart forms |
| `numpy` | `>=1.24` | All the numerical work, including the inference core in `cape_app.cape` |
| `networkx` | `>=3.0` | Laying out the graph |
| `scipy` | `>=1.10` | networkx's Kamada–Kawai graph layout |
| `arrowfm` | from https://github.com/ryan-thompson/arrowfm, pinned to a commit (see [ArrowFM version](#arrowfm-version)) | Causal discovery. It brings in PyTorch and the Hugging Face client that fetches its weights |

The lower bounds of `fastapi` and `pydantic` are the versions the app is tested with.

Optional extra:

| Extra | Adds | Used for |
| --- | --- | --- |
| `dev` | `pytest>=8`, `httpx>=0.28` | The backend tests. FastAPI's `TestClient` needs httpx |

### Frontend

`package-lock.json` locks the exact versions.

| Package | Version | Used for |
| --- | --- | --- |
| `react`, `react-dom` | `^19.0.0` | The user interface |
| `vite` | `^6.4.6` | The dev server that serves the app and proxies `/api` to the backends, and the production build |
| `@vitejs/plugin-react` | `^4.7.0` | JSX support in Vite |
| `lucide-react` | `^0.468.0` | Icons |

The unit tests use Node's built-in test runner (`node --test`), so they need no extra packages. npm is only needed
to install these: the start scripts run Vite with Node directly.

## ArrowFM version

The app asks for one version of ArrowFM's code and one version of its weights, the ones it is tested with. Every
installation then finds the same graphs from the same data, settings and seed, and an update to ArrowFM can't
change results or break discovery unnoticed.

| Part | Where it comes from | Tested version, and where it is pinned |
| --- | --- | --- |
| Code | https://github.com/ryan-thompson/arrowfm, installed by pip with the backend | Commit `3f9a22ce667ab7fe3a8cb982637831f94ce8dfbd` (4 November 2026), in `backend/pyproject.toml` |
| Weights | Hugging Face repository `ryan-thompson/arrowfm-base`, file `arrowfm-base.pt` (about 140 MB), downloaded the first time discovery runs | Revision `49a256f80fd38e2df85b974fd00bdc202322dae8`, as `ARROWFM_WEIGHTS_REVISION` in `backend/src/cape_app/arrowfm_prior.py` |

The weights are kept in the Hugging Face cache, `~/.cache/huggingface/hub` unless `HF_HOME` points elsewhere, and
loaded from there on later runs without a network connection. To run the app on a machine that can't reach Hugging
Face, run discovery once on a machine that can, then copy its `models--ryan-thompson--arrowfm-base` folder into the
same cache folder on the other machine.

To move to a newer ArrowFM:

1. Change the commit in `backend/pyproject.toml` and `ARROWFM_WEIGHTS_REVISION` in `arrowfm_prior.py`. The weights'
   revisions are listed under **Files and versions** on the repository's Hugging Face page.
2. Reinstall ArrowFM at the new commit with the `--force-reinstall` line from
   [Updating an existing installation](#updating-an-existing-installation).
3. Run the real-model test, `cd backend && python -m pytest -q -m real_arrowfm`, and run discovery on a data set you
   know to check that the results still make sense.
4. Update the table above.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| The backend stops at startup with `Unknown session config field(s): ...` | Your config file (`CAPE_APP_CONFIG`) has fields this version doesn't use. Remove the fields it names |
| `start_app.sh` says `Could not import the app backend` | The Python it found doesn't have the backend installed. Activate the right venv, or set `CAPE_APP_VENV` |
| `start_app.sh` says `Frontend dependencies are missing` | Run `npm ci` in `frontend` |
| The browser shows `Blocked request. This host (...) is not allowed` | Your proxy passes on the public host name. Set `CAPE_APP_ALLOWED_HOSTS` to it, or make the proxy rewrite the Host header to `localhost:5173` |
| Discovery fails with `ArrowFM is not installed` | The venv predates ArrowFM becoming required. Rerun `pip install -e './backend[dev]'` (see [Updating an existing installation](#updating-an-existing-installation)) |
| Discovery fails with `Failed to initialize ArrowFM` | It downloads its weights from Hugging Face on first use. Check that the backend's machine can reach `huggingface.co` |
| pip reports `demo-app-backend 0.1.0 requires fastapi==0.108.0, but you have ...`, or a similar error about `cape-wellbeing` | Leftovers of the backend's old name. Run the `pip uninstall` and `rm -rf` lines from [Updating an existing installation](#updating-an-existing-installation); this works after the update too |
| `pip install` downloads several GB of `nvidia-*` packages | That is the default Linux PyTorch build. Install the CPU-only build first, as shown in [Install](#install) |
