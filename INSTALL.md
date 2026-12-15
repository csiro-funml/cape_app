# Installing the CaPE demo

The demo has two parts:

| Part | Directory | Install with | Package names |
| --- | --- | --- | --- |
| Backend: FastAPI server that runs CaPE and the ArrowFM discovery model | `backend` | pip | distribution `cape-wellbeing`, import `cape_wellbeing` |
| Frontend: React app served by Vite | `frontend` | npm | `cape-wellbeing-frontend` (private) |

The backend's settings (`config.json`) are installed with it. Run the commands below from the folder that contains
this file.

## Requirements

- **Linux or macOS.** The start scripts are Bash. Windows is untested; WSL is the likeliest route.
- **Python 3.11 or newer.** The demo is tested on 3.11 to 3.14.
- **Node.js 18, 20 or 22+, with npm.** This is what Vite 6 supports. On macOS: `brew install node`.
- **git and network access.** The ArrowFM discovery model installs from GitHub, and downloads its weights (about
  140 MB) from Hugging Face the first time it runs.
- **About 1.2 GB of disk** for the Python environment with the CPU-only PyTorch build (see below), or about 4.5 GB
  with the default Linux build and its CUDA libraries, plus 100 MB for the frontend's packages. The demo doesn't
  need a GPU.

## Install

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Linux without an NVIDIA GPU only: CPU-only PyTorch, a much smaller download. Skip this line on macOS or to use a GPU.
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e './backend[dev]'

cd frontend
npm ci
cd ..
```

Some notes on these commands:

- **PyTorch** comes in with ArrowFM. On Linux the default build includes CUDA libraries for NVIDIA GPUs, which most
  demo machines don't need, so install the CPU-only build first. On macOS the default build is already small, so
  skip that line.
- **`-e`** installs the backend in editable mode, so code changes take effect without reinstalling.
- **`[dev]`** adds `pytest` and `httpx` for the backend tests. Leave it out on a server that only runs the demo.
- **`npm ci`** installs the exact versions locked in `package-lock.json`. Use `npm install` only when you are
  changing the frontend's dependencies.
- **Which Python the start scripts use.** `./start_demo.sh` uses the venv named by `CAPE_DEMO_VENV` if that's
  set. Otherwise it uses `.venv` in this folder if you can read it, and otherwise the `python3` on your `PATH`.
  On a shared machine where that `.venv` belongs to someone else, make your own venv and set `CAPE_DEMO_VENV` to it.

### Updating an existing installation

After pulling a new version, run these from this folder with the venv active:

```bash
pip uninstall -y demo-app-backend              # the backend's old name; pip skips it if it isn't installed
rm -rf backend/src/demo_app_backend.egg-info   # its leftover metadata, which pip can't remove
pip install -e './backend[dev]'
(cd frontend && npm ci)
```

- **Remove the old package first.** The backend was renamed from `demo-app-backend` to `cape-wellbeing`. An editable
  install of the old name also left a `demo_app_backend.egg-info` folder in `backend/src`, and pip keeps listing the
  old package while that folder exists, even after `pip uninstall`. Until both are gone, every `pip install` prints a
  dependency-conflict `ERROR` about it. The install still succeeds, but the message looks like a failure. Both lines
  do nothing on a fresh clone.
- **On Linux, run the CPU-only PyTorch line from [Install](#install) first.** Versions before ArrowFM became the only
  discovery model installed it only as an option, so an older venv may not have PyTorch yet. Without that line, pip
  fetches the default build with its CUDA libraries.
- **If you point `CAPE_DEMO_CONFIG` at your own config file,** remove any session fields the backend reports as
  unknown when it starts, such as `discovery_method` or `max_parents`.

## Check the installation

```bash
(cd backend && python -m pytest -q)   # under a minute
(cd frontend && npm test)
./start_demo.sh
```

Most backend tests replace ArrowFM's network with a fast stand-in. One test runs the real model, so the first run
downloads ArrowFM's weights.

`./start_demo.sh` prints the Setup, Expert and Admin links and the passwords. Open the Setup link, or check the
backend with `curl http://127.0.0.1:8000/api/health`, which returns `{"ok":true}`. The other checks are in
[Testing](README.md#testing), and running the demo is covered in [Running the demo](README.md#running-the-demo).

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
| `numpy` | `>=1.24` | All the numerical work, including the inference core in `cape_wellbeing.cape` |
| `networkx` | `>=3.0` | Laying out the graph |
| `scipy` | `>=1.10` | networkx's Kamada–Kawai graph layout |
| `arrowfm` | from https://github.com/ryan-thompson/arrowfm | Causal discovery. It brings in PyTorch and the Hugging Face client that fetches its weights |

The lower bounds of `fastapi` and `pydantic` are the versions the demo is tested with.

Optional extra:

| Extra | Adds | Used for |
| --- | --- | --- |
| `dev` | `pytest>=8`, `httpx>=0.28` | The backend tests. FastAPI's `TestClient` needs httpx |

### Frontend

`package-lock.json` locks the exact versions.

| Package | Version | Used for |
| --- | --- | --- |
| `react`, `react-dom` | `^19.0.0` | The user interface |
| `vite` | `^6.4.3` | The dev server that serves the app and proxies `/api` to the backends, and the production build |
| `@vitejs/plugin-react` | `^4.7.0` | JSX support in Vite |
| `lucide-react` | `^0.468.0` | Icons |

The unit tests use Node's built-in test runner (`node --test`), so they need no extra packages. npm is only needed
to install these: the start scripts run Vite with Node directly.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| The backend stops at startup with `Unknown session config field(s): ...` | Your config file (`CAPE_DEMO_CONFIG`) has fields this version doesn't use. Remove the fields it names |
| `start_demo.sh` says `Could not import the demo backend` | The Python it found doesn't have the backend installed. Activate the right venv, or set `CAPE_DEMO_VENV` |
| `start_demo.sh` says `Frontend dependencies are missing` | Run `npm ci` in `frontend` |
| The browser shows `Blocked request. This host (...) is not allowed` | Your proxy passes on the public host name. Set `CAPE_DEMO_ALLOWED_HOSTS` to it, or make the proxy rewrite the Host header to `localhost:5173` |
| Discovery fails with `ArrowFM is not installed` | The venv predates ArrowFM becoming required. Rerun `pip install -e './backend[dev]'` (see [Updating an existing installation](#updating-an-existing-installation)) |
| Discovery fails with `Failed to initialize ArrowFM` | It downloads its weights from Hugging Face on first use. Check that the backend's machine can reach `huggingface.co` |
| pip reports `demo-app-backend 0.1.0 requires fastapi==0.108.0, but you have ...` | Leftovers of the backend's old name. Run the `pip uninstall` and `rm -rf` lines from [Updating an existing installation](#updating-an-existing-installation); this works after the update too |
| `pip install` downloads several GB of `nvidia-*` packages | That is the default Linux PyTorch build. Install the CPU-only build first, as shown in [Install](#install) |
