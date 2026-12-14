# Installing the CaPE demo

The demo has two parts:

| Part | Directory | Install with | Package names |
| --- | --- | --- | --- |
| Backend: FastAPI server that runs CaPE | `backend` | pip | distribution `demo-app-backend`, import `demo_app_backend` |
| Frontend: React app served by Vite | `frontend` | npm | `cape-demo` (private) |

The backend's settings (`config.json`) are installed with it. Run the commands below from the folder that contains
this file.

## Requirements

- **Linux or macOS.** The start scripts are Bash. Windows is untested; WSL is the likeliest route.
- **Python 3.11, 3.12 or 3.13.** Python 3.14 doesn't work. The pinned `pydantic` 2.8.2 needs `pydantic-core`
  2.20, which has no wheels for 3.14, and building it from source fails there. See [Backend](#backend) below.
- **Node.js 18, 20 or 22+, with npm.** This is what Vite 6 supports. On macOS: `brew install node`.
- **About 300 MB of disk** for the Python environment and 100 MB for the frontend's packages. The demo doesn't need
  a GPU.
- **For the optional ArrowFM model only:** git and network access, because it installs from GitHub and downloads
  its weights from Hugging Face the first time it runs. It also brings in PyTorch, which adds about 800 MB with the
  CPU-only build, or about 4 GB with the default Linux build and its CUDA libraries.

## Install

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e './backend[dev]'

cd frontend
npm ci
cd ..
```

Some notes on these commands:

- **`-e`** installs the backend in editable mode, so code changes take effect without reinstalling.
- **`[dev]`** adds `pytest` and `httpx` for the backend tests. Leave it out on a server that only runs the demo.
- **`npm ci`** installs the exact versions locked in `package-lock.json`. Use `npm install` only when you are
  changing the frontend's dependencies.
- **Which Python the start scripts use.** `./start_demo.sh` uses the venv named by `CAPE_DEMO_VENV` if that's
  set. Otherwise it uses `.venv` in this folder if you can read it, and otherwise the `python3` on your `PATH`.
  On a shared machine where that `.venv` belongs to someone else, make your own venv and set `CAPE_DEMO_VENV` to it.

### Optional: ArrowFM

ArrowFM is a pretrained causal-discovery model and an alternative to the default bootstrap model. Install it
after the main install:

```bash
# Optional, on Linux: CPU-only PyTorch, a much smaller download. Skip this line for the default build.
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -e './backend[arrowfm]'
```

Without it, choosing ArrowFM in Setup shows an error that says how to install it. To hide the option instead, set
`discovery_method_options` to `["linear"]` in `backend/src/demo_app_backend/config.json`.

## Check the installation

```bash
(cd backend && python -m pytest -q)   # under a minute
(cd frontend && npm test)
./start_demo.sh
```

`./start_demo.sh` prints the Setup, Expert and Admin links and the passwords. Open the Setup link, or check the
backend with `curl http://127.0.0.1:8000/api/health`, which returns `{"ok":true}`. The other checks are in
[Testing](README.md#testing), and running the demo is covered in [Running the demo](README.md#running-the-demo).

## Dependencies

Version ranges are declared in `backend/pyproject.toml` and `frontend/package.json`. This section says what each
dependency is for and why some are pinned.

### Backend

| Package | Version | Used for |
| --- | --- | --- |
| `fastapi` | `==0.108.0` | The HTTP API |
| `starlette` | `>=0.29.0,<0.33.0` | The web framework under FastAPI; this is the range FastAPI 0.108 accepts |
| `pydantic` | `==2.8.2` | Validating API requests |
| `uvicorn[standard]` | any | The server process that runs the backend |
| `python-multipart` | `>=0.0.18` | CSV uploads, which arrive as multipart forms |
| `numpy` | `>=1.24` | All the numerical work, including the inference core in `demo_app_backend.cape` |
| `networkx` | `>=3.0` | Laying out the graph |
| `scipy` | `>=1.10` | networkx's Kamada–Kawai graph layout |

`fastapi` and `pydantic` are pinned to the versions the demo is developed and tested with. The pinned
`pydantic-core` is also why the backend requires Python below 3.14. Newer pydantic releases support Python 3.14,
so lifting that limit means upgrading `fastapi`, `starlette` and `pydantic` together and rerunning the tests.

Optional extras:

| Extra | Adds | Used for |
| --- | --- | --- |
| `dev` | `pytest>=7`, `httpx>=0.24,<0.28` | The backend tests. httpx 0.28 removed the `app` argument that this starlette's `TestClient` passes, so newer httpx breaks the tests |
| `arrowfm` | `arrowfm` from https://github.com/ryan-thompson/arrowfm, with its own dependencies, including PyTorch | ArrowFM discovery |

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
| pip tries to build `pydantic-core` from source, and the build fails | You are on Python 3.14. Make the venv with Python 3.11–3.13 |
| The backend stops at startup with `Unknown session config field(s): ...` | Your config file (`CAPE_DEMO_CONFIG`) has fields this version doesn't use. Remove the fields it names |
| `start_demo.sh` says `Could not import the demo backend` | The Python it found doesn't have the backend installed. Activate the right venv, or set `CAPE_DEMO_VENV` |
| `start_demo.sh` says `Frontend dependencies are missing` | Run `npm ci` in `frontend` |
| The browser shows `Blocked request. This host (...) is not allowed` | Your proxy passes on the public host name. Set `CAPE_DEMO_ALLOWED_HOSTS` to it, or make the proxy rewrite the Host header to `localhost:5173` |
| Tests fail with `Client.__init__() got an unexpected keyword argument 'app'` | httpx 0.28 or newer is installed. Reinstall with `[dev]` to get httpx below 0.28 |
| Choosing ArrowFM fails with `requires the optional ArrowFM package` | Install the [ArrowFM extra](#optional-arrowfm) |
| ArrowFM fails to initialise | It downloads its weights from Hugging Face on first use. Check that the backend's machine can reach `huggingface.co` |
