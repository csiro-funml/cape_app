import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const backendPort = process.env.CAPE_DEMO_BACKEND_PORT || "8000";
// start_multi_demo.sh runs one backend per workspace and sets this to "id=port,id=port". Each workspace is then
// served under /w/<id>/ and its API calls reach only its own backend.
const workspacePorts = (process.env.CAPE_DEMO_WORKSPACE_PORTS || "").split(",").filter(Boolean).map((entry) => entry.split("="));
// Host names the dev server answers to besides localhost, comma-separated: needed behind a proxy that passes on the
// public host name. A proxy that rewrites the Host header to localhost needs none.
const allowedHosts = (process.env.CAPE_DEMO_ALLOWED_HOSTS || "").split(",").filter(Boolean);

const proxy = workspacePorts.length
  ? Object.fromEntries([
    ...workspacePorts.map(([id, port]) => [`/w/${id}/api`, {
      target: `http://127.0.0.1:${port}`,
      rewrite: (path) => path.slice(`/w/${id}`.length),
    }]),
    // Any other API path, such as an unknown workspace, gets a 404 instead of falling through to the app.
    ["^(/w/[^/]+)?/api", { bypass: () => false }],
  ])
  : { "/api": `http://127.0.0.1:${backendPort}` };

export default defineConfig({
  plugins: [react()],
  cacheDir: process.env.VITE_CACHE_DIR || "node_modules/.vite",
  server: {
    allowedHosts,
    port: 5173,
    proxy,
  }
});
