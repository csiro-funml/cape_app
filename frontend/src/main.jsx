import React, { useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Activity, ArrowRight, BarChart3, BrainCircuit, CircleHelp, Download, Info, RefreshCw, Settings, X } from "lucide-react";
import { buildGraphExport, downloadGraphFile, graphExportCsv, graphExportFilename, LINKED_ANSWER, representativeDagCsv, reverseAnswer } from "./graphExport.js";
import MetricCharts from "./MetricCharts.jsx";
import useWorkspaceNavigation from "./useWorkspaceNavigation.js";
import { contextSliderNote, contextThresholdRange, defaultContextThreshold, DEFAULT_MIN_LINK_PROBABILITY, edgeProbability, graphDisplay, isQueryPair, sliderValueToThreshold, thresholdToSliderValue } from "./questionContext.js";
import { SETTING_GROUPS, visibleSessionFields, reviewLink, readReviewLink, workspaceBase, runStatus, ACTIVITY_FILTERS, matchesActivity, sessionReviews, graphBounds, discoveryProgressText, uncertaintyChange, uncertaintySinceDiscovery, formatPercent, budgetSummary, twoStepAnswer, revealedEdges, REVEAL_FRAMES, shortLabel } from "./workspace.js";
import "./styles.css";

// Empty for a single demo; /w/<id> when start_multi_demo.sh gives each user their own backend.
const BASE = workspaceBase(window.location.pathname);
const PASSWORD_STORAGE_KEY = "cape_demo_password";
const ADMIN_PASSWORD_STORAGE_KEY = "cape_demo_admin_password";
const THRESHOLD_SLIDER_STEP = 0.001;
// Graph nodes and labels are drawn at NODE_SCREEN_SCALE screen pixels per node unit (capped for tiny canvases).
const NODE_SCREEN_SCALE = 0.9;
const MAX_NODE_SCALE = 2;
const ARROW_SIZE = 11;

const DEFAULT_HIGHLIGHTING = {
  min_link_probability: DEFAULT_MIN_LINK_PROBABILITY,
};

const SESSION_FIELDS = [
  { key: "particles", type: "int", min: 1, help: "Number of candidate graphs that represent the model’s uncertainty. More gives smoother probabilities but slows discovery and every update." },
  { key: "budget", type: "int", min: 0, help: "Maximum number of system-chosen questions (answers and skips). Manual reviews never use it." },
  { key: "screen_k", type: "int", min: 1, help: "How many of the most uncertain unreviewed pairs the system compares when choosing its next question." },
  { key: "beta_edge", type: "float", min: 0, help: "How strongly an answer about whether a link exists moves the model. Higher treats the expert as more reliable." },
  { key: "beta_dir", type: "float", min: 0, help: "How strongly an answer about a link’s direction moves the model. Higher treats the expert as more reliable." },
  { key: "ess_threshold", type: "float", min: 0, max: 1, help: "Resample the candidate graphs when their effective number falls below this fraction of all of them. 0 never resamples." },
  { key: "rejuvenate_steps", type: "int", min: 0, help: "Exploration sweeps after each answer, proposing new candidate graphs that fit the answers so far. 0 turns exploration off." },
  { key: "max_parents", type: "int", min: 0, help: "Most direct causes any variable can have in a candidate graph." },
  { key: "corr_screen_k", type: "int", min: 1, help: "How many of the most correlated earlier variables are considered as possible causes of each variable." },
  { key: "ridge", type: "float", min: 0, help: "Regularization for the regression that fits each variable’s causes. Larger values shrink weak links towards zero." },
  { key: "bootstrap_n", type: "nullableInt", min: 1, help: "Rows resampled (with replacement) to fit each candidate graph. Leave blank to use the number of observations." },
  { key: "seed", type: "int", help: "Random seed for discovery and inference. The same seed and settings reproduce a run." },
];

const HIGHLIGHTING_FIELDS = [
  { key: "min_link_probability", type: "float", min: 0, max: 1, help: "Lowest link probability the Expert question context highlights by default. Experts can still show more or less context." },
];

async function request(path, options = {}) {
  const { password, adminPassword, headers, timeoutMs, ...fetchOptions } = options;
  const response = await fetch(`${BASE}${path}`, {
    headers: {
      ...(fetchOptions.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(password ? { "X-Demo-Password": password } : {}),
      ...(adminPassword ? { "X-Admin-Password": adminPassword } : {}),
      ...headers,
    },
    ...fetchOptions,
    ...(timeoutMs ? { signal: AbortSignal.timeout(timeoutMs) } : {}),
  });
  if (!response.ok) {
    const body = await response.text();
    let conflict = null;
    let message = body || `Request failed with status ${response.status}`;
    try {
      const parsed = JSON.parse(body);
      conflict = parsed.conflict || null;
      message = Array.isArray(parsed.detail)
        ? parsed.detail.map((item) => item.msg).join("; ")
        : parsed.detail || message;
    } catch {
      // Keep the raw response text when the server did not return JSON.
    }
    const error = new Error(message);
    error.status = response.status;
    error.conflict = conflict;
    throw error;
  }
  return response.json();
}

function useCapeState(password, onUnauthorized, adminPassword, onAdminRejected) {
  const [state, setState] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [processingFeedback, setProcessingFeedback] = useState(false);
  const [connection, setConnection] = useState({ status: "connecting", lastSuccess: null });
  const [operation, setOperation] = useState(null);
  const pollPending = useRef(null);
  const mutationPending = useRef(false);
  // Discovery runs outside the session lock, so keep polling for its progress.
  const discoveryPending = useRef(false);
  const refreshEpoch = useRef(0);
  const refreshSequence = useRef(0);
  const guidedRequest = useRef(null);

  function handleRequestError(err) {
    if (err.status === 401) onUnauthorized();
    else setError(err.message);
  }

  function acceptState(nextState) {
    setConnection({ status: "connected", lastSuccess: Date.now() });
    setState((previous) => (
      previous?.run_id === nextState.run_id && previous.revision > nextState.revision
        ? previous : nextState
    ));
  }

  async function refresh({ force = false, keepError = false } = {}) {
    if (!password || (mutationPending.current && !discoveryPending.current && !force) || (pollPending.current && !force)) return;
    const epoch = refreshEpoch.current;
    const sequence = ++refreshSequence.current;
    pollPending.current = sequence;
    try {
      const nextState = await request("/api/state", { password, timeoutMs: 12000, cache: "no-store" });
      if (epoch !== refreshEpoch.current || sequence !== refreshSequence.current) return;
      acceptState(nextState);
      if (!keepError) setError("");
    } catch (err) {
      if (epoch !== refreshEpoch.current || sequence !== refreshSequence.current) return;
      if (err.status === 401) onUnauthorized();
      else setConnection((previous) => ({ ...previous, status: "disconnected" }));
    } finally {
      if (pollPending.current === sequence) pollPending.current = null;
    }
  }

  async function mutate(path, body, { feedback = false, reset = false, admin = false } = {}) {
    if (mutationPending.current) throw new Error("An update is already in progress.");
    mutationPending.current = true;
    discoveryPending.current = reset;
    refreshEpoch.current += 1;
    setBusy(true);
    setProcessingFeedback(feedback);
    setResetting(reset);
    setOperation({ label: reset ? "Running causal discovery" : feedback ? "Updating the graph" : "Saving settings", started: Date.now() });
    setError("");
    try {
      const nextState = await request(path, {
        password, adminPassword: admin ? adminPassword : undefined, method: "POST",
        ...(body === undefined ? {} : { body: body instanceof FormData ? body : JSON.stringify(body) }),
      });
      acceptState(nextState);
      return nextState;
    } catch (err) {
      if (admin && err.status === 403) onAdminRejected(err.message);
      else handleRequestError(err);
      if (err.status === 409) await refresh({ force: true, keepError: true });
      throw err;
    } finally {
      refreshEpoch.current += 1;
      mutationPending.current = false;
      discoveryPending.current = false;
      setBusy(false);
      setProcessingFeedback(false);
      setResetting(false);
      setOperation(null);
    }
  }

  async function startDiscovery({ file, metadataFile, session }) {
    // Without a new file, rerun the active upload with the new settings.
    if (!file) return mutate("/api/config", { session }, { reset: true });
    const body = new FormData();
    body.append("file", file);
    body.append("session", JSON.stringify(session));
    if (metadataFile) body.append("metadata", metadataFile);
    return mutate("/api/datasets/upload", body, { reset: true });
  }

  async function previewDataset(file, metadataFile) {
    const body = new FormData();
    body.append("file", file);
    if (metadataFile) body.append("metadata", metadataFile);
    try {
      return await request("/api/datasets/preview", { password, method: "POST", body, cache: "no-store" });
    } catch (err) {
      if (err.status === 401) onUnauthorized();
      throw err;
    }
  }

  async function guidedAnswer(value) {
    const key = JSON.stringify([state.run_id, state.revision, value]);
    if (guidedRequest.current?.key !== key) {
      guidedRequest.current = {
        key, body: { run_id: state.run_id, revision: state.revision, request_id: crypto.randomUUID(), answer: value },
      };
    }
    try {
      const next = await mutate("/api/answer", guidedRequest.current.body, { feedback: true });
      guidedRequest.current = null;
      return next;
    } catch (err) {
      if (err.status) guidedRequest.current = null;
    }
  }

  async function reset() {
    try { return await mutate("/api/reset", undefined, { reset: true }); } catch { /* shown above */ }
  }

  async function updateConfig(configPatch) {
    try { await mutate("/api/config", configPatch, { reset: Boolean(configPatch.session), admin: Boolean(configPatch.highlighting) }); } catch { /* shown above */ }
  }

  async function loadRepresentativeDag(runId, revision) {
    try {
      return await request(`/api/export/representative-dag?${new URLSearchParams({ run_id: runId, revision })}`, { password, cache: "no-store" });
    } catch (err) {
      if (err.status === 401) onUnauthorized();
      if (err.status === 409) await refresh({ force: true });
      throw err;
    }
  }

  useEffect(() => {
    refreshEpoch.current += 1;
    if (!password) {
      setState(null);
      return undefined;
    }
    refresh();
    const id = window.setInterval(() => refresh(), 2500);
    return () => {
      window.clearInterval(id);
      refreshEpoch.current += 1;
    };
  }, [password]);

  return {
    state, error, busy, resetting, processingFeedback, connection, operation,
    answer: guidedAnswer,
    submitFeedback: (body) => mutate("/api/feedback", body, { feedback: true }),
    reset, updateConfig, refresh, startDiscovery, previewDataset, loadRepresentativeDag,
  };
}

function App() {
  const { route, visited } = useWorkspaceNavigation();
  const view = route.view;
  const [password, setPassword] = useState(() => window.sessionStorage.getItem(PASSWORD_STORAGE_KEY) || "");
  const [authError, setAuthError] = useState("");
  // Admin is for the demo team: it needs its own password, and its link stays hidden until unlocked.
  const [adminPassword, setAdminPassword] = useState(() => window.sessionStorage.getItem(ADMIN_PASSWORD_STORAGE_KEY) || "");
  const [adminError, setAdminError] = useState("");

  function handlePasswordSubmit(value) {
    const trimmed = value.trim();
    window.sessionStorage.setItem(PASSWORD_STORAGE_KEY, trimmed);
    setPassword(trimmed);
    setAuthError("");
  }

  function handleUnauthorized() {
    window.sessionStorage.removeItem(PASSWORD_STORAGE_KEY);
    setPassword("");
    setAuthError("That password did not unlock the demo.");
  }

  function handleAdminRejected(message) {
    window.sessionStorage.removeItem(ADMIN_PASSWORD_STORAGE_KEY);
    setAdminPassword("");
    setAdminError(message);
  }

  async function unlockAdmin(value) {
    const trimmed = value.trim();
    try {
      await request("/api/admin", { password, adminPassword: trimmed, cache: "no-store" });
      window.sessionStorage.setItem(ADMIN_PASSWORD_STORAGE_KEY, trimmed);
      setAdminPassword(trimmed);
      setAdminError("");
    } catch (err) {
      if (err.status === 401) handleUnauthorized();
      else setAdminError(err.message);
    }
  }

  const cape = useCapeState(password, handleUnauthorized, adminPassword, handleAdminRejected);

  if (!password) {
    return <Shell view={view} adminUnlocked={Boolean(adminPassword)}><PasswordGate error={authError} onSubmit={handlePasswordSubmit} /></Shell>;
  }
  if (!cape.state) {
    return <Shell view={view} adminUnlocked={Boolean(adminPassword)}><ConnectionStatus connection={cape.connection} busy={cape.busy} refresh={cape.refresh} /><div className="loading">Loading CaPE session...</div></Shell>;
  }
  return (
    <Shell view={view} adminUnlocked={Boolean(adminPassword)} state={cape.state} resetting={cape.resetting} processingFeedback={cape.processingFeedback}>
      <ConnectionStatus connection={cape.connection} operation={cape.operation} progress={cape.state.discovery_progress} busy={cape.busy} refresh={cape.refresh} />
      {cape.error && (view !== "expert" || !cape.state.run_started) ? <div className="error" role="alert">{cape.error}</div> : null}
      {visited.has("setup") ? <div hidden={view !== "setup"} data-workspace="setup"><SetupDashboard {...cape} /></div> : null}
      {visited.has("admin") ? <div hidden={view !== "admin"} data-workspace="admin">
        {adminPassword ? <AdminDashboard key={cape.state.run_id} {...cape} active={view === "admin"} /> : <AdminGate error={adminError} onSubmit={unlockAdmin} />}
      </div> : null}
      {visited.has("expert") ? <div hidden={view !== "expert"} data-workspace="expert">
        {cape.state.run_started ? <ExpertDashboard key={cape.state.run_id} {...cape} active={view === "expert"} route={route} /> : <WaitingForRun />}
      </div> : null}
    </Shell>
  );
}

function ElapsedTime({ started }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => { const id = window.setInterval(() => setNow(Date.now()), 1000); return () => window.clearInterval(id); }, []);
  const seconds = Math.max(0, Math.floor((now - started) / 1000));
  return <span className="elapsed-time">{seconds < 60 ? `${seconds}s` : `${Math.floor(seconds / 60)}m ${seconds % 60}s`} elapsed</span>;
}

function ConnectionStatus({ connection, operation, progress = null, busy, refresh }) {
  const disconnected = connection.status === "disconnected";
  // Another browser may be running discovery; show its reported progress too.
  const shown = operation || (progress ? { label: "Causal discovery is running" } : null);
  return <div className={`connection-status${disconnected ? " disconnected" : ""}`}>
    <span role="status">{disconnected ? connection.lastSuccess ? "Connection interrupted. Showing the last received state." : "Unable to connect to the session." : connection.status === "connecting" ? "Connecting…" : "Connected"}</span>
    {disconnected ? <>
      {connection.lastSuccess ? <span>Last received {new Date(connection.lastSuccess).toLocaleTimeString()}</span> : null}
      <button type="button" disabled={busy} onClick={() => refresh({ force: true, keepError: true })}>Retry connection</button>
    </> : null}
    {shown ? <div className="operation-progress"><span className="spinner" aria-hidden="true" /><span role="status">{shown.label}…</span>
      {progress ? <span className="operation-detail">{discoveryProgressText(progress)}</span> : null}
      {shown.started ? <ElapsedTime started={shown.started} /> : null}</div> : null}
  </div>;
}

function DiscoveryProgress({ progress }) {
  if (!progress) return null;
  return <div className="discovery-progress">
    <p>{discoveryProgressText(progress)}</p>
    {progress.total ? <div className="bar" role="progressbar" aria-label={progress.stage} aria-valuemin={0} aria-valuemax={progress.total} aria-valuenow={progress.completed}>
      <div style={{ width: `${(100 * progress.completed) / progress.total}%` }} />
    </div> : null}
  </div>;
}

function Shell({ view, adminUnlocked = false, state, resetting, processingFeedback, children }) {
  const [helpOpen, setHelpOpen] = useState(false);
  return (
    <div className={`app-shell${view === "expert" ? " fit-viewport" : ""}`}>
      <header className="topbar">
        <div className="brand-line">
          <span className="brand">CaPE</span>
          <span className="subtitle">Expert-in-the-loop causal discovery platform</span>
        </div>
        <nav className="nav" aria-label="Main navigation">
          {view === "expert" ? (
            <button type="button" className="nav-help" onClick={() => setHelpOpen(true)} aria-haspopup="dialog" aria-expanded={helpOpen}><Info size={16} /> Help</button>
          ) : null}
          <a className={view === "setup" ? "active" : ""} aria-current={view === "setup" ? "page" : undefined} href={`${BASE}/setup`}><Settings size={16} /> Setup</a>
          <a className={view === "expert" ? "active" : ""} aria-current={view === "expert" ? "page" : undefined} href={`${BASE}/expert`}><BrainCircuit size={16} /> Expert</a>
          {adminUnlocked || view === "admin" ? <a className={view === "admin" ? "active" : ""} aria-current={view === "admin" ? "page" : undefined} href={`${BASE}/admin`}><BarChart3 size={16} /> Admin</a> : null}
        </nav>
      </header>
      {state ? <RunContext state={state} resetting={resetting} processingFeedback={processingFeedback} /> : null}
      <main className="page">{children}</main>
      {helpOpen ? <HelpDialog onClose={() => setHelpOpen(false)} /> : null}
    </div>
  );
}

function RunContext({ state, resetting, processingFeedback }) {
  const model = DISCOVERY_METHOD_LABELS[state.discovery?.method]?.title || state.discovery?.method;
  const reviews = state.active_feedback.length;
  return <section className="run-context" aria-label="Shared run">
    <span className="run-status">{runStatus(state, { resetting, processingFeedback })}</span>
    <div><span>Active dataset</span><strong>{state.run_started ? state.dataset.name : "No active run"}</strong></div>
    <div><span>Discovery model</span><strong>{state.run_started ? model : "Choose in Setup"}</strong></div>
    {state.run_started ? <>
      <div><span>Shared progress</span><strong>Question budget {budgetSummary(state).used} / {state.budget} used · {reviews} active {reviews === 1 ? "review" : "reviews"}</strong></div>
      <small title={`Run ${state.run_id}`}>Run {state.run_id.slice(0, 8)} · revision {state.revision}</small>
    </> : null}
  </section>;
}

function ModalDialog({ title, children, onClose, busy = false, className = "", initialFocus = "heading" }) {
  const dialog = useRef(null);
  const heading = useRef(null);
  const titleId = useId();
  useEffect(() => {
    const previousFocus = document.activeElement;
    const element = dialog.current;
    element.showModal();
    if (initialFocus === "cancel") element.querySelector('[data-cancel]')?.focus();
    else heading.current?.focus();
    return () => {
      element.close();
      if (previousFocus?.isConnected) previousFocus.focus({ preventScroll: true });
    };
  }, []);
  function handleDialogKey(event) {
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      if (!busy) onClose();
      return;
    }
    if (event.key !== "Tab") return;
    const focusable = [...dialog.current.querySelectorAll('button, a[href], input, select, textarea, [tabindex]')]
      .filter((element) => !element.disabled && element.tabIndex >= 0 && element.getClientRects().length);
    const first = focusable[0], last = focusable.at(-1);
    if (!first) { event.preventDefault(); heading.current?.focus(); return; }
    if (event.shiftKey && (document.activeElement === first || !focusable.includes(document.activeElement))) {
      event.preventDefault(); last.focus();
    } else if (!event.shiftKey && (document.activeElement === last || !focusable.includes(document.activeElement))) {
      event.preventDefault(); first.focus();
    }
  }
  return <dialog ref={dialog} className={`modal-panel accessible-dialog ${className}`} aria-labelledby={titleId}
    onKeyDown={handleDialogKey}
    onCancel={(event) => { event.preventDefault(); if (!busy) onClose(); }}>
    <div className="modal-header"><h2 ref={heading} id={titleId} tabIndex="-1">{title}</h2>
      <button type="button" className="icon-button" disabled={busy} onClick={onClose} aria-label={`Close ${title}`}><X size={18} /></button>
    </div>
    {children}
  </dialog>;
}

function HelpDialog({ onClose }) {
  return <ModalDialog title="About this tool" onClose={onClose}>
    <div className="modal-body">
      <p>CaPE combines observational data with your expertise to build a causal model: a diagram of what directly influences what.</p>
      <h3>Answering system questions</h3>
      <p>An arrow (A → B) means A has a direct effect on B. First say whether there is a direct link: “Yes”, “No direct link”, or “Not sure · skip”. If yes, choose the direction, or “Not sure of the direction” to record only that a link exists. System answers and skips use the question budget. Answers are suggestions: the model may retain alternatives.</p>
      <h3>Reviewing any relationship</h3>
      <p>Click a link or two variables on the graph, or use “Search by name”. The review opens beside the graph; on a small screen, expand or collapse the panel at the bottom. A visible link is not required. Manual reviews and revisions do not use system questions. “Return to system question” takes you back.</p>
      <h3>Suggestion or Must hold</h3>
      <p>“Suggestion” adds evidence. “Must hold” requires the model to satisfy your choice. Under “Block a direction”, you can exclude one direction while allowing the reverse or no direct link. Conflicting constraints cannot be saved. “Required by expert” indicates a constraint, not independent model evidence.</p>
      <h3>Revisiting answers</h3>
      <p>Open “Session reviews” to edit suggestions, constraints, or skipped pairs. Reviews are shared across browsers; an edit replaces the session’s earlier answer. You can remove an active review. Earlier answers stay in the session’s history.</p>
      <h3>Reading the graph</h3>
      <p>“Question context” highlights the question variables and the variables that may directly affect them or be directly affected by them. Use “Less context / More context” to adjust this view, or “Whole graph” to see all displayed links. The graph is a model estimate. A hidden link or a 0% sample estimate does not establish that a relationship is impossible.</p>
      <h3>After saving</h3>
      <p>After you save a system answer, its effect on the model appears under the question and the changed links stay highlighted on the graph; choose “Continue to next question” when you are ready. For manual reviews the confirmation appears under the review. Expand “See belief changes” for a comparison. You can keep reviewing links after the guided questions are complete.</p>
    </div>
  </ModalDialog>;
}

function WaitingForRun() {
  return (
    <div className="onboarding">
      <div className="panel onboarding-discovering" role="status" aria-live="polite">
        <div className="spinner spinner-lg" />
        <h1>Waiting for a run to start</h1>
        <p>Use <a href={`${BASE}/setup`}>Setup</a> to load data and run causal discovery.</p>
        <p>Questions will appear here automatically once a run has started.</p>
      </div>
    </div>
  );
}

function AdminGate({ error, onSubmit }) {
  const [value, setValue] = useState("");
  return (
    <form className="auth-panel" onSubmit={(event) => { event.preventDefault(); if (value.trim()) onSubmit(value); }}>
      <div className="panel-title"><BarChart3 size={16} /> Admin access</div>
      <p>Admin is for the demo team: run monitoring, the activity log, display defaults and demo tools. Enter the admin password to continue.</p>
      <input type="password" value={value} onChange={(event) => setValue(event.target.value)} autoComplete="off" autoFocus aria-label="Admin password" />
      {error ? <div className="auth-error" role="alert">{error}</div> : null}
      <button type="submit">Unlock Admin</button>
    </form>
  );
}

function PasswordGate({ error, onSubmit }) {
  const [value, setValue] = useState("");

  function submit(event) {
    event.preventDefault();
    if (value.trim()) onSubmit(value);
  }

  return (
    <form className="auth-panel" onSubmit={submit}>
      <div className="panel-title"><BrainCircuit size={16} /> Demo access</div>
      <p>Enter the demo password to continue.</p>
      <input type="password" value={value} onChange={(event) => setValue(event.target.value)} autoComplete="current-password" autoFocus aria-label="Demo password" />
      {error ? <div className="auth-error">{error}</div> : null}
      <button type="submit">Unlock demo</button>
    </form>
  );
}

const DISCOVERY_METHOD_LABELS = {
  linear: {
    title: "Bootstrap Linear DAGs",
    description: "Random topological order + correlation-screened ridge regression, resampled into an ensemble of particles.",
  },
  arrowfm: {
    title: "ArrowFM (foundation model)",
    description: "A pretrained, zero-shot neural causal-discovery model; particles are sampled from its predicted edge and order probabilities.",
  },
};

function SetupDashboard({ state, busy, startDiscovery, previewDataset }) {
  return <div className="setup-layout">
    <header className="section-head setup-heading">
      <div><h1>Setup</h1><p>Load data, choose a discovery model, and configure a new run.</p></div>
    </header>
    <section className="setup-main" aria-label="Run setup">
      <RunSettings state={state} busy={busy} startDiscovery={startDiscovery} previewDataset={previewDataset} />
    </section>
    <aside className="setup-summary" aria-label="Run overview">
      <SetupInfo state={state} showPreprocessing={false} />
    </aside>
  </div>;
}

function RunSettings({ state, busy, startDiscovery, previewDataset }) {
  const sessionConfig = state.config?.session || state.settings || {};
  const fields = SESSION_FIELDS;
  const [step, setStep] = useState("select");
  const [stage, setStage] = useState("data");
  const form = useRef(null);
  const dataInput = useRef(null);
  const [selectionError, setSelectionError] = useState("");
  const [dirty, setDirty] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);
  const [draft, setDraft] = useState(() => draftFromValues(fields, sessionConfig));
  const [file, setFile] = useState(null);
  const [metadataFile, setMetadataFile] = useState(null);
  const metadataInput = useRef(null);
  const [runError, setRunError] = useState("");
  const [completedRun, setCompletedRun] = useState(null);
  const [discoveryMethod, setDiscoveryMethod] = useState(sessionConfig.discovery_method || "linear");
  const discoveryMethodOptions = state.config?.discovery_method_options || ["linear"];
  const applicableFields = visibleSessionFields(fields, discoveryMethod);
  const [preview, setPreview] = useState(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState("");
  const previewEpoch = useRef(0);
  // An active upload can be rerun with new settings without selecting the file again.
  const reusesUpload = !file && Boolean(state.dataset);
  const missingFile = !file && !reusesUpload;
  const currentPreview = preview?.file === file && preview?.metadataFile === metadataFile ? preview.data : null;
  const needsPreview = Boolean(file) && !currentPreview;
  const runData = currentPreview?.dataset || state.dataset;
  const blockedReason = busy ? "Wait for the current update to finish."
    : selectionError ? selectionError
    : missingFile ? "Select a data CSV to continue."
    : previewLoading ? "Wait for the upload check to finish."
    : needsPreview ? previewError ? "Fix the file problem shown above, or choose another file." : "Upload the selected files to continue." : "";

  function discardDraft() {
    setDirty(false); setDraft(draftFromValues(fields, sessionConfig));
    setDiscoveryMethod(sessionConfig.discovery_method || "linear");
    setFile(null); setMetadataFile(null); setRunError(""); setSelectionError("");
    setPreview(null); setPreviewError(""); setPreviewLoading(false); previewEpoch.current += 1;
    if (dataInput.current) dataInput.current.value = "";
    if (metadataInput.current) metadataInput.current.value = "";
    setStage("data");
  }

  function checkSettings() {
    const invalid = [...form.current.querySelectorAll('.setting-groups input, .setting-groups select')].find((input) => !input.checkValidity());
    if (!invalid) return true;
    setStage("model");
    invalid.closest("details").open = true;
    window.requestAnimationFrame(() => invalid.reportValidity());
    return false;
  }

  function advance(next) {
    if (next !== "data" && blockedReason) return;
    if (next === "launch" && !checkSettings()) return;
    setStage(next);
    window.requestAnimationFrame(() => form.current.querySelector('.setup-stepper [aria-current="step"]')?.focus());
  }

  // Selecting files uploads and checks them straight away; the preview never changes the active run.
  useEffect(() => {
    previewEpoch.current += 1;
    setPreview(null); setPreviewLoading(false); setPreviewError("");
    if (file) inspectData();
    return () => { previewEpoch.current += 1; };
  }, [file, metadataFile]);

  useEffect(() => {
    if (dirty) return;
    setDraft(draftFromValues(fields, sessionConfig));
    setDiscoveryMethod(sessionConfig.discovery_method || "linear");
  }, [dirty, fields, state.config?.session, state.settings]);

  function edit(setter) {
    return (value) => {
      setDirty(true);
      setter(value);
    };
  }

  function selectUploadFiles(event) {
    const selected = Array.from(event.target.files || []);
    const dataFiles = selected.filter((item) => !item.name.endsWith("_metadata.csv"));
    setDirty(true);
    setFile(null);
    setMetadataFile(null);
    if (metadataInput.current) metadataInput.current.value = "";
    setRunError(""); setSelectionError("");
    if (!selected.length) return;
    if (dataFiles.length !== 1 || selected.length > 2) {
      setSelectionError("Select one data CSV and, optionally, its matching _metadata.csv file.");
      return;
    }
    const data = dataFiles[0];
    const companion = selected.find((item) => item !== data);
    if (companion && companion.name !== metadataFilename(data.name)) {
      setSelectionError(`Expected metadata file ${metadataFilename(data.name)}.`);
      return;
    }
    setFile(data);
    setMetadataFile(companion || null);
  }

  async function inspectData() {
    if (!file || busy) return;
    const epoch = ++previewEpoch.current;
    setPreviewLoading(true); setPreview(null); setPreviewError(""); setRunError("");
    try {
      const data = await previewDataset(file, metadataFile);
      if (epoch === previewEpoch.current) setPreview({ file, metadataFile, data });
    } catch (err) {
      if (epoch === previewEpoch.current) setPreviewError(err.message || "Could not preview this dataset.");
    } finally {
      if (epoch === previewEpoch.current) setPreviewLoading(false);
    }
  }

  function submit(event) {
    event.preventDefault();
    if (blockedReason) return;
    if (stage !== "launch") { advance(stage === "data" ? "model" : "launch"); return; }
    if (!checkSettings()) return;
    setRunError("");
    if (file && file.size > 10 * 1024 * 1024) {
      setRunError("CSV files must be at most 10 MiB.");
      return;
    }
    if (file && metadataFile) {
      if (metadataFile.name !== metadataFilename(file.name)) {
        setRunError(`Expected metadata file ${metadataFilename(file.name)}.`);
        return;
      }
      if (metadataFile.size > 10 * 1024 * 1024) {
        setRunError("Metadata CSV files must be at most 10 MiB.");
        return;
      }
    }
    if (state.run_started) setShowConfirm(true);
    else runDiscovery();
  }

  async function runDiscovery() {
    setShowConfirm(false);
    setStep("discovering");
    try {
      const nextState = await startDiscovery({
        file,
        metadataFile: file ? metadataFile : null,
        session: {
          ...sessionConfig,
          ...valuesFromDraft(applicableFields, draft),
          discovery_method: discoveryMethod,
        },
      });
      setCompletedRun(nextState);
      setFile(null);
      setMetadataFile(null);
      setDirty(false);
      setStep("review");
    } catch (err) {
      setRunError(err.message);
      setStep("select");
    }
  }

  // A different user may replace this shared run while its prior is being reviewed.
  useEffect(() => {
    if (step === "review" && completedRun && state.run_id !== completedRun.run_id) {
      setRunError("The shared run changed. Check the settings and run discovery again.");
      setStep("select");
    }
  }, [step, state.run_id, completedRun]);

  if (step === "discovering") {
    return (
      <div className="panel onboarding-discovering" role="status" aria-live="polite">
        <div className="spinner spinner-lg" />
        <h1>Running causal discovery…</h1>
        <p>Estimating an initial distribution over possible causal structures from the data.</p>
        <DiscoveryProgress progress={state.discovery_progress} />
      </div>
    );
  }

  if (step === "review") {
    return <DiscoveryReview run={completedRun} onBack={() => { setStage("data"); setStep("select"); }} />;
  }

  return (
    <form ref={form} className="panel config-form run-settings" onSubmit={submit} noValidate>
      <div className="panel-title"><Settings size={16} /> Next run</div>
      <div className={`setup-draft${dirty ? " edited" : ""}`} role="status">
        <strong>{dirty ? "Draft changes" : "Run configuration"}</strong>
        <span>These settings apply when you start discovery. Drafts and selected files stay here while you switch tabs.</span>
        {dirty ? <button type="button" className="text-button" disabled={busy} onClick={discardDraft}>Discard draft</button> : null}
      </div>
      {state.run_started ? null : <p className="inference-notice">No run has started yet. Experts are waiting until you run causal discovery.</p>}

      <nav className="setup-stepper" aria-label="Setup steps">
        {[["data", "Data"], ["model", "Model and settings"], ["launch", "Review and run"]].map(([key, label], index) =>
          <button key={key} type="button" aria-current={stage === key ? "step" : undefined} disabled={busy || (key !== "data" && Boolean(blockedReason))} onClick={() => advance(key)}><b>{index + 1}</b>{label}</button>)}
      </nav>
      <fieldset className="setup-step" hidden={stage !== "data"} disabled={busy}>
      <legend className="sr-only">Data</legend>
      <h2 className="onboarding-subheading">Observational data</h2>
        <div className="csv-upload">
          {reusesUpload ? <p className="selected-file">Current: {state.dataset.name}. Select a file below only to replace it.</p> : null}
          <label className="config-field">
            <span>Observational CSV file</span>
            <input ref={dataInput} type="file" accept=".csv,text/csv" multiple onChange={selectUploadFiles} />
          </label>
          {file ? <p className="selected-file">Selected: {file.name}</p> : null}
          <p>Select your data CSV and its matching _metadata.csv together, or add the metadata below.</p>
          <label className="config-field">
            <span>Metadata CSV (optional)</span>
            <input ref={metadataInput} type="file" accept=".csv,text/csv" disabled={!file} onChange={(event) => { edit(setMetadataFile)(event.target.files?.[0] || null); setRunError(""); }} />
          </label>
          <p>If metadata is provided, only data columns listed in its Column field are included. All other columns are discarded.</p>
          {metadataFile ? <p className="selected-file">Metadata: {metadataFile.name} <button type="button" onClick={() => { edit(setMetadataFile)(null); if (metadataInput.current) metadataInput.current.value = ""; }}>Remove metadata</button></p> : null}
          <details className="csv-requirements"><summary>CSV format and preprocessing</summary>
            <p>{file ? `Expected metadata: ${metadataFilename(file.name)}. ` : ""}Metadata headers: Column, DAG node, Source sweep, Description.</p>
            <p>UTF-8, comma-delimited CSV with a header, 3–10,000 observations and 2–50 columns. Maximum 10 MiB per file.</p>
            <p>We drop nonnumeric, entirely missing and constant columns, fill missing numeric values with the median, and standardize the retained columns. Infinite values count as missing. At least two usable numeric columns must remain.</p>
            <p>Remove numeric identifiers and unwanted columns before uploading. No rows are dropped.</p>
            <p>Uploads stay available until replaced or the server restarts.</p>
          </details>
          {selectionError ? <div className="error" role="alert">{selectionError}</div> : null}
          {file ? <div className="data-preview-actions">
            {!previewLoading && !currentPreview ? <button type="button" onClick={inspectData} disabled={busy}>{previewError ? "Try again" : "Upload"}</button> : null}
            <p role="status">{previewLoading ? <><span className="spinner" aria-hidden="true" /> Uploading and checking the selected files…</>
              : currentPreview ? "Upload checked. The active run is unchanged until you run discovery."
              : previewError ? "The upload could not be used." : "Upload the selected files to check them before discovery."}</p>
          </div> : null}
          {previewError ? <div className="error" role="alert">{previewError}</div> : null}
          {currentPreview ? <DataPreview preview={currentPreview} /> : reusesUpload ? <PreprocessingReport dataset={state.dataset} /> : null}
        </div>
      </fieldset>
      <fieldset className="setup-step" hidden={stage !== "model"} disabled={busy}>
      <legend className="sr-only">Model and settings</legend>
      <h2 className="onboarding-subheading">Discovery model</h2>
      <div className="onboarding-methods">
        {discoveryMethodOptions.map((option) => {
          const label = DISCOVERY_METHOD_LABELS[option] || { title: option, description: "" };
          const selected = discoveryMethod === option;
          return (
            <button type="button" key={option} className={selected ? "onboarding-method-card selected" : "onboarding-method-card"} aria-pressed={selected} onClick={() => edit(setDiscoveryMethod)(option)}>
              <strong>{label.title}</strong>
              <span>{label.description}</span>
            </button>
          );
        })}
      </div>

      <div className="setting-groups">{SETTING_GROUPS.map((group) => {
        const groupFields = applicableFields.filter((field) => group.fields.includes(field.key));
        return <details className="advanced-settings" key={group.id} data-settings-group={group.id} open={group.id === "questions"}>
          <summary>{group.label}</summary><p>{group.description}</p>
          {groupFields.length ? <ConfigFields fields={groupFields} draft={draft} setValue={(key, value) => edit(setDraft)((current) => ({ ...current, [key]: value }))} />
            : <p>ArrowFM uses its learned edge and order probabilities. Particle and exploration controls are under Posterior inference.</p>}
        </details>;
      })}</div>

      </fieldset>
      <section className="setup-launch" hidden={stage !== "launch"} aria-label="Review run configuration">
        <h2>Ready to run</h2>
        <dl className="launch-summary">
          <div><dt>Data</dt><dd>{file?.name || state.dataset?.name}</dd></div>
          {runData ? <div><dt>Preprocessed data</dt><dd>{runData.samples} observations · {runData.variables} variables</dd></div> : null}
          <div><dt>Discovery model</dt><dd>{DISCOVERY_METHOD_LABELS[discoveryMethod]?.title || discoveryMethod}</dd></div>
          <div><dt>System question budget</dt><dd>{draft.budget} · manual reviews remain available</dd></div>
          <div><dt>Particles</dt><dd>{draft.particles}</dd></div>
        </dl>
        <p>Check the data and settings above. Discovery prepares the initial graph for Expert review.</p>
      </section>
      {runError ? <div className="error" role="alert">{runError}</div> : null}
      <div className="setup-actions">
        <p id="setup-action-reason" role="status">{blockedReason || (stage === "launch" ? "Starting a run clears expert feedback for everyone connected." : "Continue when you are ready. The active run is unchanged.")}</p>
        <div>
          {stage !== "data" ? <button type="button" disabled={busy} onClick={() => advance(stage === "launch" ? "model" : "data")}>Back</button> : null}
          {stage === "launch" ? <button type="submit" className="primary-button" disabled={Boolean(blockedReason)} aria-describedby="setup-action-reason">Run causal discovery</button>
            : <button type="submit" className="primary-button" disabled={Boolean(blockedReason)} aria-describedby="setup-action-reason">{stage === "data" ? "Continue to model" : "Review run"}</button>}
        </div>
      </div>
      {showConfirm ? (
        <ConfirmDialog
          title="Restart with these settings?"
          message={restartMessage(state)}
          busy={busy}
          onCancel={() => setShowConfirm(false)}
          onConfirm={runDiscovery}
        />
      ) : null}
    </form>
  );
}

const REVEAL_FRAME_MS = 110;

// Build the initial discovery graph up from empty, so it reads as learned from the data rather than given.
function DiscoveryReview({ run, onBack }) {
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const [frame, setFrame] = useState(reducedMotion ? REVEAL_FRAMES : 0);
  const edges = run.map_edges || [];
  const shown = revealedEdges(edges, frame);
  const building = frame < REVEAL_FRAMES;
  useEffect(() => {
    if (!building) return undefined;
    const timer = window.setTimeout(() => setFrame(frame + 1), REVEAL_FRAME_MS);
    return () => window.clearTimeout(timer);
  }, [frame]);
  const reviewState = { nodes: run.nodes, graph: run.graph, edges: shown, current_query: null, dataset: run.dataset };
  const particles = run.settings?.particles;
  const method = run.discovery?.method === "arrowfm"
    ? `${particles} candidate graphs sampled from ArrowFM’s predictions for this data`
    : `${particles} candidate graphs, each fitted to a resample of the data`;
  return (
    <div className="onboarding run-review">
      <div className="panel onboarding-review-intro">
        <div>
          <h1>Initial discovery</h1>
          <p>{run.dataset.name} · {run.dataset.samples.toLocaleString()} samples · {run.dataset.variables} variables</p>
          <p>Learned from the data alone: {method}, summarized as the most likely acyclic graph before any expert evidence. Expert shows the current distribution as reviews are added.</p>
          <p className="reveal-status" role="status">{building ? `Adding links, strongest evidence first: ${shown.length} of ${edges.length}`
            : `${edges.length} links learned from the data.`}
            {!building && !reducedMotion ? <button type="button" className="text-button" onClick={() => setFrame(0)}>Replay</button> : null}</p>
        </div>
        <div className="onboarding-actions">
          <button type="button" onClick={onBack}>Back to setup</button>
          <a className="button-link primary" href={`${BASE}/expert`}>Continue to Expert <ArrowRight size={16} /></a>
        </div>
      </div>
      <section className="graph-section onboarding-review-graph">
        <Graph state={reviewState} mode="admin" />
      </section>
      <PreprocessingReport dataset={run.dataset} />
    </div>
  );
}

function metadataFilename(filename) {
  return `${filename.replace(/\.[^.]+$/, "")}_metadata.csv`;
}

function nodeLabel(state, name) {
  const node = state.nodes.find((item) => item.name === name);
  const label = node?.label || name;
  const duplicate = state.nodes.some((item) => item.name !== name && (item.label || item.name) === label);
  return duplicate ? `${label} (${name})` : label;
}

function ExpertDashboard({ state, answer, submitFeedback, busy, processingFeedback, error, loadRepresentativeDag, active = true, route }) {
  const [linkedReview, setLinkedReview] = useState(() => readReviewLink(route?.view === "expert" ? route.search : "", state));
  const [reviewPair, setReviewPair] = useState(linkedReview.pair);
  const [selectingLink, setSelectingLink] = useState(Boolean(linkedReview.pair));
  const [selectedNodes, setSelectedNodes] = useState(linkedReview.pair || []);
  const [panelExpanded, setPanelExpanded] = useState(() => Boolean(linkedReview.pair) || !window.matchMedia("(max-width: 960px)").matches);
  const [reviewsOpen, setReviewsOpen] = useState(false);
  const [reviewsFilter, setReviewsFilter] = useState("all");
  const [conflict, setConflict] = useState(null);
  const [reviewVisit, setReviewVisit] = useState(0);
  const [acknowledgment, setAcknowledgment] = useState(null);
  const [recentChanges, setRecentChanges] = useState(null);
  const [exportSnapshot, setExportSnapshot] = useState(null);
  // Finish shows this browser the run's final output; the shared session is unchanged.
  const [finished, setFinished] = useState(false);
  const [resultsDag, setResultsDag] = useState(null);
  const [resultsError, setResultsError] = useState("");
  const [resultsRetry, setResultsRetry] = useState(0);
  const reviewButton = useRef(null);
  const reviewsRef = useRef(null);
  const workspaceHeading = useRef(null);
  const workspace = useRef(null);
  const graphArea = useRef(null);
  // After Save, the answered question stays on screen with its effect until the expert continues.
  // The backend has already chosen the next question; it is shown on Continue.
  const [savedGuided, setSavedGuided] = useState(null);
  const query = savedGuided?.query ?? state.current_query;
  const viewState = useMemo(() => savedGuided ? { ...state, current_query: savedGuided.query } : state, [state, savedGuided]);
  const source = nodeLabel(state, query?.source);
  const target = nodeLabel(state, query?.target);
  const dataset = state.dataset || {};
  const contextRange = useMemo(() => contextThresholdRange(viewState), [viewState]);
  const [graphView, setGraphView] = useState("context");
  const [contextThreshold, setContextThreshold] = useState(() => defaultContextThreshold(state));
  const contextSliderValue = thresholdToSliderValue(contextThreshold, contextRange);
  const contextNote = contextSliderNote(contextRange);

  useEffect(() => {
    if (query) setContextThreshold(defaultContextThreshold(viewState));
  }, [query?.i, query?.j]);

  useEffect(() => {
    // Changes from a saved system answer stay highlighted until the expert continues.
    if (!recentChanges || savedGuided?.done) return;
    const timer = window.setTimeout(() => setRecentChanges(null), 3500);
    return () => window.clearTimeout(timer);
  }, [recentChanges, savedGuided]);

  useEffect(() => {
    if (active && reviewPair !== null) workspaceHeading.current?.focus({ preventScroll: true });
  }, [reviewPair]);

  useEffect(() => {
    if (active && panelExpanded && window.matchMedia("(max-width: 960px)").matches) {
      const frame = window.requestAnimationFrame(() => graphArea.current?.scrollIntoView({ block: "start" }));
      return () => window.cancelAnimationFrame(frame);
    }
  }, [panelExpanded, reviewPair]);

  useEffect(() => {
    if (!active || !route) return;
    const linked = readReviewLink(route.search, state);
    setLinkedReview(linked);
    if (route.navigation === "history" && linked.pair && reviewPair
        && pairKey(...linked.pair) === pairKey(...reviewPair)) return;
    if (linked.pair || linked.error) {
      setReviewVisit((visit) => visit + 1);
      setAcknowledgment(null);
      setReviewPair(linked.pair); setSelectingLink(Boolean(linked.pair));
      setSelectedNodes(linked.pair || []); setPanelExpanded(Boolean(linked.pair));
      setConflict(null);
    }
  }, [route]);

  useEffect(() => { setConflict(null); }, [state.revision]);

  useEffect(() => {
    if (!finished) return undefined;
    let cancelled = false;
    setResultsError("");
    loadRepresentativeDag(state.run_id, state.revision).then((dag) => { if (!cancelled) setResultsDag(dag); })
      // A stale revision refreshes state, which reruns this effect for the new revision.
      .catch((err) => { if (!cancelled && err.status !== 409) setResultsError(err.message || "Could not select the learned graph."); });
    return () => { cancelled = true; };
  }, [finished, state.run_id, state.revision, resultsRetry]);

  function closeReview() {
    setConflict(null);
    setReviewPair(null);
    setSelectingLink(false);
    setSelectedNodes([]);
    reviewButton.current?.focus({ preventScroll: true });
  }

  function startSelection() {
    setAcknowledgment(null); setConflict(null);
    setReviewPair(null);
    setSelectedNodes([]);
    setSelectingLink(true);
    if (window.matchMedia("(max-width: 960px)").matches) setPanelExpanded(false);
    reviewButton.current?.focus({ preventScroll: true });
  }

  function selectLink(sourceName, targetName) {
    if (busy) return;
    setAcknowledgment(null); setConflict(null);
    const pair = [sourceName, targetName];
    setSelectingLink(true);
    setSelectedNodes(pair);
    setReviewPair(pair);
    setPanelExpanded(true);
  }

  function selectNode(name) {
    if (busy) return;
    setAcknowledgment(null); setConflict(null);
    setSelectingLink(true);
    if (selectedNodes.length === 1 && selectedNodes[0] !== name) selectLink(selectedNodes[0], name);
    else {
      setSelectedNodes(selectedNodes[0] === name ? [] : [name]);
      setReviewPair(null);
      if (window.matchMedia("(max-width: 960px)").matches) setPanelExpanded(false);
    }
  }

  function searchForPair() {
    setAcknowledgment(null); setConflict(null);
    setReviewPair(selectedNodes.slice(0, 1));
    setSelectingLink(true);
    setPanelExpanded(true);
  }

  function showReviews(filter = "all") {
    setReviewsFilter(filter);
    setReviewsOpen(true);
    setPanelExpanded(true);
    window.requestAnimationFrame(() => {
      reviewsRef.current?.scrollIntoView({ block: "nearest" });
      reviewsRef.current?.querySelector("summary")?.focus();
    });
  }

  function recordUpdate(before, next, item, origin = "manual") {
    setAcknowledgment({ ...feedbackSummary(before, next, item), origin });
    window.requestAnimationFrame(() => workspace.current?.querySelector(".feedback-acknowledgment")?.scrollIntoView({ block: "nearest" }));
    if (item.answer === -1 || next.feedback_result?.changed === false) return;
    const pairs = new Set();
    for (const a of next.nodes) for (const b of next.nodes) {
      if (a.id < b.id && (Math.abs(edgeProbability(before.marginals, a.id, b.id) - edgeProbability(next.marginals, a.id, b.id)) > 0.01
        || Math.abs(edgeProbability(before.marginals, b.id, a.id) - edgeProbability(next.marginals, b.id, a.id)) > 0.01)) pairs.add(pairKey(a.name, b.name));
    }
    setRecentChanges({ pairs, nodes: new Set([item.source, item.target]) });
  }

  async function submitGuided(value) {
    const before = state;
    const asked = state.current_query;
    // Hold the answered question on screen from the start, so it doesn't flash to the next one.
    setSavedGuided({ query: asked, done: false });
    const next = await answer(value);
    if (!next) { setSavedGuided(null); return; }
    setSavedGuided({ query: asked, done: true });
    const event = next.history.find((entry) => entry.event_id === next.feedback_result?.event_id) || next.history.at(-1);
    if (event) recordUpdate(before, next, event, "guided");
  }

  function continueGuided() {
    setSavedGuided(null);
    setAcknowledgment(null);
    setRecentChanges(null);
    window.requestAnimationFrame(() => {
      workspace.current?.scrollTo({ top: 0 });
      workspaceHeading.current?.focus({ preventScroll: true });
    });
  }

  function captureExport() {
    const displayed = graphDisplay(viewState, selectingLink ? "full" : graphView, contextThreshold);
    setExportSnapshot(buildGraphExport(viewState, displayed, { contextThreshold, questionGuide: !selectingLink }));
  }

  const skippedCount = sessionReviews(state).filter((item) => item.answer === -1).length;
  const budget = budgetSummary(state);
  const resultsDagCurrent = resultsDag?.run_id === state.run_id && resultsDag?.revision === state.revision ? resultsDag : null;
  const sidebarResults = finished && reviewPair === null;
  const graphResults = finished && !selectingLink;
  const title = reviewPair !== null ? "Manual review" : sidebarResults ? "Results" : query ? "System question" : "Guided review complete";
  return (
    <div className={`expert-layout${panelExpanded ? " panel-expanded" : ""}`}>
      <section className="graph-section expert-graph-section">
        <div className="section-head">
          {graphResults ? <div><h1>Learned graph</h1><p>One complete causal graph that agrees best with the data and your reviews. Pairs that are still uncertain are listed beside it.</p></div>
            : <div><h1>Current graph probability distribution</h1><p>{dataset.summary}</p></div>}
          {query && !selectingLink && !graphResults ? <div className="expert-graph-controls">
            <div className="threshold-control-wrap">
              <label className="threshold-control" aria-label="Amount of question context">
                <span>Less context</span>
                <input type="range" min="0" max="1" step={THRESHOLD_SLIDER_STEP} value={contextSliderValue} disabled={!contextRange.variable}
                  aria-describedby={contextNote ? "context-slider-note" : undefined}
                  onChange={(event) => setContextThreshold(sliderValueToThreshold(Number.parseFloat(event.target.value), contextRange))} />
                <span>More context</span>
              </label>
              {contextNote ? <span className="threshold-note" id="context-slider-note">{contextNote}</span> : null}
            </div>
            <div className="segmented-control" aria-label="Graph view">
              <button type="button" className={graphView === "context" ? "active" : ""} onClick={() => setGraphView("context")} aria-pressed={graphView === "context"}>Question context</button>
              <button type="button" className={graphView === "full" ? "active" : ""} onClick={() => setGraphView("full")} aria-pressed={graphView === "full"}>Whole graph</button>
            </div>
          </div> : null}
        </div>
        {linkedReview.error ? <div className="error" role="status">{linkedReview.error}</div> : null}
        {linkedReview.pair && reviewPair && pairKey(...linkedReview.pair) === pairKey(...reviewPair)
          ? <p className="activity-review-notice">Opened from Admin. This panel shows the relationship’s current review; saving will update the shared session.</p> : null}
        <div className={`graph-review-toolbar${selectingLink ? " selecting" : ""}`}>
          <div className="graph-review-instructions" id="graph-review-instructions" role="status">
            {selectingLink ? <>
              <strong>{selectedNodes.length === 2 ? "Review the selected relationship" : selectedNodes.length ? "Choose the other variable" : "Choose two variables"}</strong>
              <span>{selectedNodes.length === 2 ? "Your review is open beside the graph. Select another pair to continue."
                : selectedNodes.length ? `Selected: ${nodeLabel(state, selectedNodes[0])}. Select it again to start over.`
                : "Select two variables or an existing link. A visible link is not required."}</span>
            </> : <span>Select a link or two variables to review their relationship.</span>}
          </div>
          <div className="graph-review-actions">
            <button ref={reviewButton} type="button" className="review-on-graph" disabled={busy} aria-pressed={selectingLink}
              onClick={() => selectingLink ? closeReview() : startSelection()}>{selectingLink ? "Cancel selection" : "Review another link"}</button>
            <button type="button" disabled={busy} aria-controls="review-workspace" onClick={searchForPair}>Search by name</button>
            <button type="button" className="export-graph-button" disabled={busy} aria-haspopup="dialog" onClick={captureExport}><Download size={16} />Export graph</button>
          </div>
        </div>
        {conflict ? <ConstraintConflict state={state} conflict={conflict} busy={busy} onReview={selectLink} onDismiss={() => setConflict(null)} /> : null}
        <div ref={graphArea} className="expert-graph-area" onKeyDown={(event) => { if (event.key === "Escape" && selectingLink && !busy) closeReview(); }}>
          {graphResults && resultsDagCurrent ? <Graph key="results" state={learnedGraphState(state, resultsDagCurrent)} mode="admin" />
            : <Graph state={viewState} mode="expert" view={graphView} contextThreshold={contextThreshold} recentChanges={recentChanges} conflict={conflict}
              reviewing={selectingLink} selectedNodes={selectedNodes} selectionDisabled={busy}
              onSelectNode={selectNode} onSelectEdge={selectLink} />}
        </div>
      </section>
      <aside ref={workspace} className={`side-panel review-workspace${panelExpanded ? " expanded" : " collapsed"}`} id="review-workspace" aria-label="Expert review workspace">
        <button type="button" className="mobile-panel-toggle" aria-expanded={panelExpanded} aria-controls="review-workspace-body"
          onClick={() => setPanelExpanded(!panelExpanded)}>{title}<span>{panelExpanded ? "Collapse" : "Expand"}</span></button>
        <div className="review-workspace-body" id="review-workspace-body">
          <div className="panel review-card" aria-busy={processingFeedback}>
            <div className="review-card-header">
              <h2 ref={workspaceHeading} tabIndex="-1"><CircleHelp size={17} />{title}</h2>
              {reviewPair !== null ? <button type="button" className="text-button" disabled={busy} onClick={closeReview}>{finished ? "Return to results" : query ? "Return to system question" : "Close review"}</button> : null}
            </div>
            <div className="review-status" role="status" aria-live="polite" aria-atomic="true">{processingFeedback ? "Saving your answer and updating the graph…" : ""}</div>
            {error && reviewPair === null ? <div className="error" role="alert">{error}</div> : null}
            {reviewPair !== null ? <>
              <LinkReviewPanel key={`${reviewVisit}-${JSON.stringify(reviewPair)}`} state={state} busy={busy} submitFeedback={submitFeedback} initialPair={reviewPair}
                onPairChange={(pair) => setSelectedNodes(pair.filter(Boolean))} onSaved={recordUpdate}
                onConflict={(detail) => setConflict(detail?.run_id === state.run_id && detail.revision === state.revision ? detail : null)} />
              {acknowledgment?.origin === "manual" ? <FeedbackAcknowledgment key={acknowledgment.id} result={acknowledgment} /> : null}
            </>
            : sidebarResults ? <ResultsPanel state={state} dag={resultsDagCurrent} error={resultsError} busy={busy} onRetry={() => setResultsRetry((value) => value + 1)}
              onReview={selectLink} onExport={captureExport} onContinue={() => setFinished(false)} />
            : query ? <>
              <GuidedQuestion key={JSON.stringify([query.source, query.target])} source={source} target={target} busy={busy} saved={Boolean(savedGuided)}
                descriptions={<PairDescriptions state={state} names={[query.source, query.target]} />}
                onSave={submitGuided} />
              {savedGuided ? <div className="guided-saved">
                {acknowledgment?.origin === "guided" ? <FeedbackAcknowledgment key={acknowledgment.id} result={acknowledgment} /> : null}
                <div className="review-actions">
                  <button type="button" className="primary-button" disabled={busy || !savedGuided.done} onClick={continueGuided}>
                    {!savedGuided.done ? "Updating…" : state.current_query ? "Continue to next question" : "Continue"}</button>
                </div>
              </div> : <>
                <button type="button" className="text-button guided-manual-link" disabled={busy} onClick={() => selectLink(query.source, query.target)}>Open manual review for this pair</button>
                <p className="review-hint">Manual review includes Must hold options and does not use a system question.</p>
              </>}
              <div className="finish-row">
                <button type="button" disabled={busy} onClick={() => setFinished(true)}>Finish and see results</button>
                <p className="review-hint">You don’t need to use the whole budget. You can return and keep reviewing.</p>
              </div>
            </> : <div className="completion-panel">
              <p role="status">{budget.exhausted ? `You’ve used the question budget (${budget.used} of ${budget.budget} system questions). That does not mean every pair has been reviewed: ${budget.unreviewed} of ${budget.pairs} pairs have no review.`
                : "There are no remaining system questions for this run."} You can still review any relationship.</p>
              <div className="completion-counts"><strong>{budget.used} system questions completed</strong><span>{state.active_feedback?.length || 0} active session reviews · {state.hard_constraints?.length || 0} must hold</span></div>
              <div className="completion-actions">
                <button type="button" disabled={!skippedCount} onClick={() => showReviews("skipped")}>Revisit skipped pairs ({skippedCount})</button>
                <button type="button" onClick={startSelection}>Review more links</button>
                <button type="button" className="primary-button" onClick={() => setFinished(true)}>See final results</button>
              </div>
              <button type="button" className="text-button" onClick={() => showReviews()}>View all session reviews</button>
            </div>}
          </div>
          <Progress state={state} />
          <UncertaintySummary state={state} />
          <SessionReviews state={state} busy={busy} onReview={selectLink} open={reviewsOpen} setOpen={setReviewsOpen} panelRef={reviewsRef} filter={reviewsFilter} setFilter={setReviewsFilter} />
        </div>
      </aside>
      {exportSnapshot && active ? <GraphExportDialog snapshot={exportSnapshot} state={state} busy={busy} loadRepresentativeDag={loadRepresentativeDag} onRefresh={captureExport} onClose={() => setExportSnapshot(null)} /> : null}
    </div>
  );
}

const RESULTS_UNCERTAIN_PREVIEW = 8;

function learnedGraphState(state, dag) {
  return { ...state, current_query: null,
    edges: dag.graph.edges.map((edge) => ({ source: edge.source, target: edge.target, probability: edge.posterior_probability })) };
}

function ResultsPanel({ state, dag, error, busy, onRetry, onReview, onExport, onContinue }) {
  const [showAll, setShowAll] = useState(false);
  const budget = budgetSummary(state);
  const uncertain = state.uncertain_pairs || [];
  const shown = showAll ? uncertain : uncertain.slice(0, RESULTS_UNCERTAIN_PREVIEW);
  return <div className="results-panel">
    <p role="status">The model’s current result, from the data and {budget.reviewed === 1 ? "1 review" : `${budget.reviewed} reviews`}. Reviews are shared, so this updates if anyone keeps reviewing.</p>
    <div className="completion-counts"><strong>{budget.used} of {budget.budget} system questions used</strong>
      <span>{budget.reviewed} of {budget.pairs} pairs reviewed · {state.hard_constraints?.length || 0} must hold</span></div>
    <h3>Learned graph</h3>
    {error ? <div className="error" role="alert">{error} <button type="button" onClick={onRetry}>Try again</button></div>
      : <p className="review-hint" role="status">{dag ? `${dag.graph.edges.length} direct links, shown on the graph. Of all the model’s candidate graphs, this is the one that agrees best with the rest; it satisfies every Must hold review.` : "Selecting the learned graph…"}</p>}
    <h3>Still uncertain ({uncertain.length})</h3>
    <p className="review-hint">{uncertain.length ? `No relationship has reached ${formatPercent(state.uncertain_link_confidence)} belief for these pairs, most uncertain first. Reviewing them is the most direct way to settle the graph.`
      : "Every pair has one relationship the model believes at " + formatPercent(state.uncertain_link_confidence) + " or more."}</p>
    {shown.length ? <ul className="uncertain-list">{shown.map((pair) => {
      const a = nodeLabel(state, pair.source), b = nodeLabel(state, pair.target);
      return <li key={pairKey(pair.source, pair.target)}>
        <div><strong>{a} / {b}</strong>
          <span className="pair-split">{[`${a} → ${b} ${formatPercent(pair.p_source_to_target)}`, `${b} → ${a} ${formatPercent(pair.p_target_to_source)}`,
            `no direct link ${formatPercent(pair.p_no_direct_link)}`].map((text) => <RelationshipText key={text} text={text} />)}</span></div>
        <button type="button" disabled={busy} onClick={() => onReview(pair.source, pair.target)} aria-label={`Review ${a} and ${b}`}>Review</button>
      </li>;
    })}</ul> : null}
    {uncertain.length > RESULTS_UNCERTAIN_PREVIEW ? <button type="button" className="text-button" onClick={() => setShowAll(!showAll)}>{showAll ? "Show fewer" : `Show all ${uncertain.length}`}</button> : null}
    <div className="completion-actions">
      <button type="button" className="primary-button" onClick={onExport}><Download size={16} />Export results</button>
      <button type="button" onClick={onContinue}>Continue reviewing</button>
    </div>
  </div>;
}

function GuidedQuestion({ source, target, descriptions, busy, saved = false, onSave }) {
  const [link, setLink] = useState(null);
  const [direction, setDirection] = useState(null);
  const choice = twoStepAnswer(link, direction);
  return <form className="guided-question" onSubmit={(event) => {
    event.preventDefault();
    if (choice !== null && !busy && !saved) onSave(choice);
  }}>
    <p className="question" role="status" aria-live="polite">Does one directly affect the other?<br /><strong>{source}</strong> and <strong>{target}</strong></p>
    {descriptions}
    <p className="review-hint">Answer, then save. Saving an answer or skip uses one system question. Suggestions allow the model to retain alternatives.</p>
    <fieldset className="feedback-choices" disabled={busy || saved}>
      <legend>1. Is there a direct link between them?</legend>
      {[["yes", "Yes, one directly affects the other", "You’ll be asked which way next."],
        ["no", "No direct link", "Neither directly affects the other."],
        ["unsure", "Not sure · skip", "Add no evidence; revisit this pair later."]].map(([value, label, detail]) => <label key={value}>
        <input type="radio" name="guided-link" value={value} checked={link === value} onChange={() => setLink(value)} />
        <span>{label}<small className="choice-detail">{detail}</small></span>
      </label>)}
    </fieldset>
    {link === "yes" ? <fieldset className="feedback-choices guided-direction" disabled={busy || saved}>
      <legend>2. Which way does it go?</legend>
      {[0, 1].map((value) => <label key={value}>
        <input type="radio" name="guided-direction" value={value} checked={direction === value} onChange={() => setDirection(value)} />
        <RelationshipChoice source={value === 0 ? source : target} target={value === 0 ? target : source} />
      </label>)}
      <label>
        <input type="radio" name="guided-direction" value="unsure" checked={direction === "unsure"} onChange={() => setDirection("unsure")} />
        <span>Not sure of the direction<small className="choice-detail">Records that a direct link exists and leaves its direction open.</small></span>
      </label>
    </fieldset> : null}
    {saved ? null : <div className="review-actions">
      <button type="submit" className="primary-button" disabled={busy || choice === null}>{choice === -1 ? "Save skip" : "Save answer"}</button>
    </div>}
  </form>;
}

function ConstraintConflict({ state, conflict, busy, onReview, onDismiss }) {
  const edges = conflict.path.slice(1).map((target, i) => ({ source: conflict.path[i], target }));
  const related = state.hard_constraints.filter((item) => item.answer < 2 && edges.some((edge) =>
    edge.source === (item.answer === 0 ? item.source : item.target) && edge.target === (item.answer === 0 ? item.target : item.source)));
  return <section className="constraint-conflict" role="alert">
    <strong>This constraint would create a cycle</strong>
    <p><RelationshipText text={conflict.path.map((name) => nodeLabel(state, name)).join(" → ")} /></p>
    <p>The highlighted path includes your proposed link. Nothing was saved. Existing constraints on this path:</p>
    <ul>{related.map((item) => <li key={item.event_id}><button type="button" disabled={busy} onClick={() => onReview(item.source, item.target)}>
      <RelationshipText text={formatAnswer({ ...item, source: nodeLabel(state, item.source), target: nodeLabel(state, item.target) })} />
      <span>Open existing review</span></button></li>)}</ul>
    <button type="button" className="text-button" onClick={onDismiss}>Dismiss highlight</button>
  </section>;
}

function GraphExportDialog({ snapshot, state, busy, loadRepresentativeDag, onRefresh, onClose }) {
  const [dag, setDag] = useState(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState("");
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [retry, setRetry] = useState(0);
  const content = useRef(null);
  const mounted = useRef(false);
  const stale = state.run_id !== snapshot.run_id || state.revision !== snapshot.revision;
  const capturedDag = dag?.run_id === snapshot.run_id && dag?.revision === snapshot.revision ? dag : null;

  useEffect(() => {
    let cancelled = false;
    setDag(null); setLoading(true); setLoadError(""); setMessage(""); setError("");
    if (mounted.current) content.current?.focus({ preventScroll: true });
    mounted.current = true;
    loadRepresentativeDag(snapshot.run_id, snapshot.revision).then((result) => {
      if (cancelled) return;
      if (result.run_id !== snapshot.run_id || result.revision !== snapshot.revision) {
        setLoadError("The returned DAG belongs to a different revision. Refresh the export snapshot.");
      } else setDag(result);
    }).catch((err) => { if (!cancelled) setLoadError(err.message || "Could not select a representative DAG."); })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [snapshot, retry]);

  function download(kind, format) {
    setError(""); setMessage("");
    try {
      const data = kind === "dag" ? capturedDag : snapshot;
      if (!data) throw new Error("Wait for the representative DAG to finish loading.");
      const blob = format === "csv"
        ? new Blob([kind === "dag" ? representativeDagCsv(data) : graphExportCsv(data)], { type: "text/csv;charset=utf-8" })
        : new Blob([JSON.stringify(data, null, 2) + "\n"], { type: "application/json;charset=utf-8" });
      downloadGraphFile(blob, graphExportFilename(data, format));
      setMessage(`${kind === "dag" ? "Representative DAG" : "Link probabilities"} ${format.toUpperCase()} download started for revision ${snapshot.revision}.`);
    } catch (err) { setError(err.message || "Could not export. Please try again."); }
  }

  return <ModalDialog title="Export current graph" onClose={onClose} className="graph-export-dialog">
    <div ref={content} tabIndex="-1" className="export-content">
      <p className="export-provenance">Captured revision {snapshot.revision} · {new Date(snapshot.exported_at).toLocaleString()}</p>
      {stale ? <div className="export-stale" role="status">The session has changed since this snapshot.
        <button type="button" disabled={busy} onClick={onRefresh}>Refresh export snapshot</button>
      </div> : null}
      <h3>Representative DAG</h3>
      <p className="export-description">One of the model’s candidate graphs: the one that agrees best, on average, with all candidate graphs weighted by how well they fit the data and your answers. It is acyclic and satisfies every active “Must hold” review.</p>
      <div role="status" aria-live="polite">{loading ? "Selecting a representative DAG…" : capturedDag ? `${capturedDag.graph.nodes.length} variables · ${capturedDag.graph.edges.length} directed links · ${capturedDag.active_reviews.filter((item) => item.mode === "hard").length} must-hold reviews` : ""}</div>
      {loadError ? <div className="error" role="alert">{loadError}{!stale ? <button type="button" onClick={() => setRetry((value) => value + 1)}>Retry selection</button> : null}</div> : null}
      <div className="export-formats" aria-label="Representative DAG formats">
        <button type="button" disabled={!capturedDag || loading} onClick={() => download("dag", "csv")}><strong>DAG adjacency · CSV</strong><span>Binary matrix: rows are causes, columns are affected variables. Includes isolated variables.</span></button>
        <button type="button" disabled={!capturedDag || loading} onClick={() => download("dag", "json")}><strong>Representative DAG · JSON</strong><span>Nodes, links, adjacency, edge probabilities, reviews and selection method</span></button>
      </div>
      <details className="export-method"><summary>How the DAG is selected</summary><p>Each added or missing directed edge counts as one disagreement; reversing an arrow counts as two. We compare complete graphs using their weights and resolve ties deterministically. Display thresholds and question highlighting do not affect the selection. This is a representative summary, not a MAP estimate or a claim of ground truth.</p></details>
      <h3>Link probabilities</h3>
      <p className="export-description">All pair probabilities, including relationships missing from the selected DAG. These summarize uncertainty across graphs.</p>
      <div className="export-formats" aria-label="Link probability formats">
        <button type="button" onClick={() => download("beliefs", "csv")}><strong>Probabilities · CSV</strong><span>All {snapshot.probabilities.pairs.length} variable pairs and current reviews</span></button>
        <button type="button" onClick={() => download("beliefs", "json")}><strong>Beliefs and reviews · JSON</strong><span>Displayed probability overview, all pair probabilities, labels and provenance</span></button>
      </div>
      <p className="export-description">Probabilities show how strongly the model currently believes each direct link exists, not effect sizes. Each pair is summarized separately, so these files do not describe whole graphs. JSON retains exact identifiers; these files are analysis exports, not resumable sessions.</p>
      <div role="status" aria-live="polite">{message}</div>
      {error ? <div className="error" role="alert">{error}</div> : null}
    </div>
  </ModalDialog>;
}

function pairKey(source, target) { return JSON.stringify([source, target].sort()); }

function PairDescriptions({ state, names }) {
  const nodes = names.map((name) => state.nodes.find((node) => node.name === name)).filter((node) => node?.description);
  if (!nodes.length) return null;
  return <dl className="pair-descriptions">
    {nodes.map((node) => <div key={node.name}><dt>{nodeLabel(state, node.name)}</dt><dd>{node.description}</dd></div>)}
  </dl>;
}

function RelationshipChoice({ source, target }) {
  return <span className="relationship-choice relationship-text"><span>{source}</span><DirectionArrow /><span>{target}</span></span>;
}

function SessionReviews({ state, busy, onReview, open, setOpen, panelRef, filter, setFilter }) {
  const [search, setSearch] = useState("");
  const active = state.active_feedback || [];
  const reviews = sessionReviews(state);
  const filtered = reviews.filter((item) => (filter !== "skipped" || item.answer === -1)
    && `${nodeLabel(state, item.source)} ${nodeLabel(state, item.target)} ${item.source} ${item.target}`.toLowerCase().includes(search.toLowerCase()));
  return <details ref={panelRef} className="panel session-reviews" open={open} onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary>Session reviews <span>{active.length} active</span></summary>
    <p>Shared across all browsers. Editing replaces the session’s earlier answer.</p>
    <label className="config-field">Show<select value={filter} onChange={(event) => setFilter(event.target.value)}><option value="all">All session reviews</option><option value="skipped">Skipped pairs</option></select></label>
    {reviews.length ? <label className="config-field">Find a reviewed pair<input type="search" value={search} onChange={(event) => setSearch(event.target.value)} /></label> : <p>No answers recorded yet.</p>}
    <ul>{filtered.map((item) => <li key={item.event_id}>
      <div><span className={`review-badge ${item.mode === "hard" ? "hard" : ""}`}>{item.answer === -1 ? "Skipped" : item.mode === "hard" ? "Must hold" : "Suggestion"}</span>
        <div><RelationshipText text={[-1, 2, LINKED_ANSWER].includes(item.answer) ? `${nodeLabel(state, item.source)} / ${nodeLabel(state, item.target)}: ${item.answer === -1 ? "not sure" : formatAnswer(item)}`
          : formatAnswer({ ...item, source: nodeLabel(state, item.source), target: nodeLabel(state, item.target) })} /></div>
      </div>
      <button type="button" disabled={busy} aria-label={`Edit review for ${nodeLabel(state, item.source)} and ${nodeLabel(state, item.target)}`} onClick={() => onReview(item.source, item.target)}>{item.answer === -1 ? "Review" : "Edit"}</button>
    </li>)}</ul>
    {reviews.length && !filtered.length ? <p>No matching reviews.</p> : null}
  </details>;
}

function feedbackSummary(before, next, item) {
  const { source, target, answer, mode = "soft", action = "set" } = item;
  const a = nodeLabel(next, source), b = nodeLabel(next, target);
  const changed = next.feedback_result?.changed !== false;
  const prefix = changed ? "Saved" : "Already saved";
  const relationship = answer === 2 || answer === LINKED_ANSWER ? `${a} / ${b}: ${formatAnswer(item)}` : formatAnswer({ ...item, source: a, target: b });
  const message = action === "remove" ? `Removed review: ${a} / ${b}.` : answer === -1 ? `Skipped: ${a} / ${b}. You can revisit this pair in Session reviews.` : `${prefix}: ${relationship}.`;
  const directed = answer === 0 ? [source, target] : answer === 1 ? [target, source] : null;
  const belief = pairBeliefs(next, source, target)[answer];
  const threshold = next.config?.highlighting?.min_link_probability ?? next.highlighting?.min_link_probability ?? DEFAULT_HIGHLIGHTING.min_link_probability;
  const hidden = action !== "remove" && mode === "soft" && directed && !(next.edges || []).some((edge) => edge.source === directed[0] && edge.target === directed[1]);
  const visibility = !hidden ? "" : belief < threshold ? "Your answer is saved. This link remains below the graph’s display threshold."
    : "Your answer is saved. This link is not shown in the current graph view.";
  const unsupported = action !== "remove" && answer >= 0 && next.feedback_result?.inference?.unrepresented;
  return { id: `${next.run_id}-${next.revision}-${source}-${target}`, message, source: a, target: b, mode, answer, action,
    before: pairBeliefs(before, source, target).slice(0, 3), after: pairBeliefs(next, source, target).slice(0, 3), visibility,
    note: mode === "hard" && action !== "remove" ? "Required by expert. The model must satisfy this review." : action === "remove" ? "Beliefs were recalculated using the remaining reviews." : "",
    effect: changed && answer !== -1 ? uncertaintyChange(before.metrics, next.metrics) : null,
    unsupported: unsupported ? "No sampled graph currently represents this answer. This does not establish that the relationship is impossible." : "" };
}

function FeedbackAcknowledgment({ result }) {
  const labels = [`${result.source} → ${result.target}`, `${result.target} → ${result.source}`, "No direct link"];
  return <div className="feedback-acknowledgment">
    <div role="status" aria-live="polite" aria-atomic="true"><RelationshipText text={result.message} />
      {result.note ? <p>{result.note}</p> : null}{result.visibility ? <p>{result.visibility}</p> : null}{result.unsupported ? <p>{result.unsupported}</p> : null}
      {result.effect ? <p className="answer-effect">{answerEffectText(result.effect)}</p> : null}
    </div>
    {result.answer !== -1 ? <details className="belief-comparison"><summary>See belief changes</summary>
      <table><caption>Model belief before and after this review{result.mode === "hard" && result.action !== "remove" ? "; after includes the expert constraint" : ""}</caption>
        <thead><tr><th scope="col">Relationship</th><th scope="col">Before</th><th scope="col">After</th></tr></thead>
        <tbody>{labels.map((label, i) => <tr key={i}><th scope="row"><RelationshipText text={label} /></th><td>{(100 * result.before[i]).toFixed(1)}%</td><td>{(100 * result.after[i]).toFixed(1)}%</td></tr>)}</tbody>
      </table>
    </details> : null}
  </div>;
}

function answerEffectText({ links: [linksBefore, linksAfter], level: [levelBefore, levelAfter] }) {
  const links = linksBefore === linksAfter ? `Uncertain links stayed at ${linksAfter}` : `Uncertain links went from ${linksBefore} to ${linksAfter}`;
  const level = formatPercent(levelBefore) === formatPercent(levelAfter) ? `overall uncertainty stayed at ${formatPercent(levelAfter)}`
    : `overall uncertainty went from ${formatPercent(levelBefore)} to ${formatPercent(levelAfter)}`;
  return `Effect on the model: ${links}; ${level}.`;
}

function UncertaintySummary({ state }) {
  const change = uncertaintySinceDiscovery(state);
  if (!change) return null;
  const pairs = state.nodes.length * (state.nodes.length - 1) / 2;
  const reduction = Math.round(100 * change.reduction);
  return <div className="progress-panel uncertainty-panel">
    <div className="progress-label"><span>Still uncertain</span><span>{change.current.uncertain_links} of {pairs} variable pairs</span></div>
    <p className="manual-count">{change.baseline.uncertain_links} after discovery · overall uncertainty {reduction === 0 ? "unchanged" : `${Math.abs(reduction)}% ${reduction > 0 ? "lower" : "higher"}`} since discovery</p>
    <p className="review-hint">A pair is uncertain until one relationship (either direction or no direct link) reaches {formatPercent(state.uncertain_link_confidence)} model belief.</p>
  </div>;
}

function pairBeliefs(state, source, target) {
  const i = state.nodes.find((node) => node.name === source)?.id;
  const j = state.nodes.find((node) => node.name === target)?.id;
  const forward = edgeProbability(state.marginals, i, j);
  const reverse = edgeProbability(state.marginals, j, i);
  return [forward, reverse, Math.max(0, 1 - forward - reverse), Math.max(0, 1 - forward), Math.max(0, 1 - reverse)];
}

function DirectionArrow({ blocked = false }) {
  return <span className={`relationship-arrow${blocked ? " blocked" : ""}`} role="img"
    aria-label={blocked ? "must not directly affect" : "directly affects"}>
    {blocked ? <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M4 12h16m-6-6 6 6-6 6" />
      <path d="m9 19 6-14" stroke="var(--blocked-arrow-bg)" strokeWidth="6" />
      <path d="m9 19 6-14" />
    </svg> : <ArrowRight size={24} strokeWidth={3} aria-hidden="true" />}
  </span>;
}

function RelationshipText({ text }) {
  return <span className="relationship-text">{text.split(/(→|↛)/).map((part, index) =>
    part === "→" || part === "↛" ? <DirectionArrow key={index} blocked={part === "↛"} /> : part
  )}</span>;
}

function BlockedDirection({ source, target }) {
  return <span className="blocked-direction-option">
    <span className="blocked-direction-title">Block this direction</span>
    <span className="blocked-direction-pair relationship-text">
      <span>{source}</span><DirectionArrow blocked /><span>{target}</span>
    </span>
    <span className="blocked-direction-note">Reverse direction or no link allowed.</span>
  </span>;
}

function HardConstraints({ state, busy, onReview }) {
  const constraints = state.hard_constraints || [];
  if (!constraints.length) return null;
  return <div className="panel hard-constraints-panel">
    <div className="panel-title">Must hold <span className="constraint-badge">{constraints.length}</span></div>
    <p>Every candidate graph satisfies these constraints.</p>
    <ul>{constraints.map((item) => <li key={item.event_id}>
      <RelationshipText text={item.answer === 2 ? `${nodeLabel(state, item.source)} / ${nodeLabel(state, item.target)}: no direct link`
        : formatAnswer({ ...item, source: nodeLabel(state, item.source), target: nodeLabel(state, item.target) })} />
      {onReview ? <button type="button" disabled={busy} onClick={() => onReview(item.source, item.target)} aria-label={`Edit constraint for ${nodeLabel(state, item.source)} and ${nodeLabel(state, item.target)}`}>Edit</button> : null}
    </li>)}</ul>
  </div>;
}

function LinkReviewPanel({ state, busy, submitFeedback, onSaved, onPairChange, onConflict, initialPair = [] }) {
  const pendingRequest = useRef(null);
  const [source, setSource] = useState(initialPair[0] || "");
  const [target, setTarget] = useState(initialPair[1] || "");
  const [sourceSearch, setSourceSearch] = useState("");
  const [targetSearch, setTargetSearch] = useState("");
  const [draftAnswer, setDraftAnswer] = useState(null);
  const [draftMode, setDraftMode] = useState(null);
  const [error, setError] = useState("");
  const existing = state.active_feedback?.find((item) => pairKey(item.source, item.target) === pairKey(source, target));
  const previousAnswer = existing ? (existing.source === source ? existing.answer : reverseAnswer(existing.answer)) : null;
  const blocksDirection = previousAnswer === 3 || previousAnswer === 4;
  const [blockOpen, setBlockOpen] = useState(blocksDirection);
  const mode = draftMode ?? existing?.mode ?? "soft";
  const candidateAnswer = draftAnswer ?? previousAnswer;
  // Blocking one direction needs Must hold; an unknown direction can only be a suggestion.
  const answer = (mode === "soft" && (candidateAnswer === 3 || candidateAnswer === 4)) || (mode === "hard" && candidateAnswer === LINKED_ANSWER) ? null : candidateAnswer;
  const validPair = source && target && source !== target;
  const probabilities = validPair ? pairBeliefs(state, source, target) : [];
  const sourceLabel = nodeLabel(state, source), targetLabel = nodeLabel(state, target);
  const choices = [`${sourceLabel} → ${targetLabel}`, `${targetLabel} → ${sourceLabel}`, "No direct link",
    `${sourceLabel} ↛ ${targetLabel}`, `${targetLabel} ↛ ${sourceLabel}`, "Linked, direction unsure"];

  useEffect(() => { onPairChange([source, target]); }, [source, target]);
  useEffect(() => { if (blocksDirection) setBlockOpen(true); }, [previousAnswer]);

  function selectPair(setter, value) {
    setter(value);
    setDraftAnswer(null);
    setDraftMode(null);
    setBlockOpen(false);
    setError("");
    onConflict?.(null);
    pendingRequest.current = null;
  }

  function variableSelector(label, value, setter, search, setSearch, excluded) {
    const options = state.nodes.filter((node) => node.name !== excluded && (node.name === value ||
      `${node.label || ""} ${node.name}`.toLowerCase().includes(search.toLowerCase())));
    return <div className="variable-selector">
      <label className="config-field">Search {label.toLowerCase()}<input type="search" value={search} disabled={busy} onChange={(event) => setSearch(event.target.value)} /></label>
      <label className="config-field">{label}<select size="4" value={value} disabled={busy} onChange={(event) => selectPair(setter, event.target.value)}>
        <option value="" disabled>Choose a variable</option>
        {options.map((node) => <option key={node.name} value={node.name}>{nodeLabel(state, node.name)}</option>)}
      </select></label>
      {options.length === 0 ? <p role="status">No matching variables.</p> : null}
    </div>;
  }

  async function submit(event, action = "set") {
    event.preventDefault();
    if (!validPair || (action === "set" && answer === null) || busy) return;
    setError("");
    onConflict?.(null);
    const submittedAnswer = action === "remove" ? null : answer;
    const key = JSON.stringify([source, target, submittedAnswer, mode, action]);
    if (pendingRequest.current?.key !== key) {
      pendingRequest.current = { key, body: { source, target, answer: submittedAnswer, mode, action, run_id: state.run_id,
        revision: state.revision, request_id: crypto.randomUUID() } };
    }
    try {
      const next = await submitFeedback(pendingRequest.current.body);
      onSaved(state, next, { source, target, answer: submittedAnswer, mode, action });
      pendingRequest.current = null;
      setDraftAnswer(null);
      setDraftMode(null);
      if (action === "remove") setBlockOpen(false);
    } catch (err) {
      setError(err.conflict ? "Constraint conflict: see the highlighted path in the graph." : err.message);
      onConflict?.(err.conflict);
      if (err.status) pendingRequest.current = null;
    }
  }

  function beliefLabel(index) {
    if (existing?.mode !== "hard") return `${(100 * probabilities[index]).toFixed(1)}%`;
    if (previousAnswer === index) return "Required by expert";
    if (previousAnswer < 3 || (previousAnswer === 3 && index === 0) || (previousAnswer === 4 && index === 1)) return "Blocked by expert";
    return `${(100 * probabilities[index]).toFixed(1)}%`;
  }

  return <form className="link-review-panel" onSubmit={submit} aria-label="Review selected relationship">
    <p className="review-hint">Manual reviews do not use a system question.</p>
    {validPair ? <>
      <div className="review-pair-heading"><strong>{sourceLabel}</strong><span>and</span><strong>{targetLabel}</strong></div>
      <PairDescriptions state={state} names={[source, target]} />
    </> : null}
    <details className="review-pair-selectors" open={initialPair.length < 2 ? true : undefined}>
      <summary>{validPair ? "Choose different variables" : "Choose variables"}</summary>
      <div className="variable-selectors">
        {variableSelector("First variable", source, setSource, sourceSearch, setSourceSearch, target)}
        {variableSelector("Second variable", target, setTarget, targetSearch, setTargetSearch, source)}
      </div>
    </details>
    {validPair ? <>
      {existing ? <p className="previous-answer"><RelationshipText text={`Saved ${existing.mode === "hard" ? "constraint" : "suggestion"}: ${choices[previousAnswer]}. Changes replace this session’s earlier answer.`} /></p> : null}
      <fieldset className="feedback-choices" disabled={busy}>
        <legend>Which relationship fits?</legend>
        {[0, 1, 2, ...(mode === "soft" ? [LINKED_ANSWER] : [])].map((index) => <label key={index}>
          <input type="radio" name="link-answer" value={index} checked={answer === index} onChange={() => { setDraftAnswer(index); setError(""); onConflict?.(null); }} />
          {index < 2 ? <RelationshipChoice source={index === 0 ? sourceLabel : targetLabel} target={index === 0 ? targetLabel : sourceLabel} />
            : <span>{choices[index]}<small className="choice-detail">{index === 2 ? "Neither direction has a direct effect." : "A direct link exists; its direction is left open. Suggestion only."}</small></span>}
        </label>)}
      </fieldset>
      <fieldset className="feedback-mode" disabled={busy}>
        <legend>How should this review be used?</legend>
        <label><input type="radio" name="feedback-mode" value="soft" checked={mode === "soft"} onChange={() => { setDraftMode("soft"); setError(""); onConflict?.(null); }} />Suggestion</label>
        <label><input type="radio" name="feedback-mode" value="hard" checked={mode === "hard"} onChange={() => { setDraftMode("hard"); setError(""); onConflict?.(null); }} />Must hold</label>
        <p>{mode === "hard" ? "The model must satisfy this choice. You can revise or remove it later. Conflicting constraints cannot be saved."
          : "Add evidence while allowing the model to retain alternative relationships."}</p>
      </fieldset>
      {mode === "hard" ? <details className="block-direction" open={blockOpen} onToggle={(event) => setBlockOpen(event.currentTarget.open)}>
        <summary>Block a direction</summary>
        <p>Exclude only one direction, allowing the reverse or no direct link.</p>
        <fieldset className="feedback-choices" disabled={busy}><legend className="sr-only">Direction to block</legend>
          {[3, 4].map((index) => <label key={index} className="blocked-choice">
            <input type="radio" name="link-answer" value={index} checked={answer === index} onChange={() => { setDraftAnswer(index); setError(""); onConflict?.(null); }} />
            <BlockedDirection source={index === 3 ? sourceLabel : targetLabel} target={index === 3 ? targetLabel : sourceLabel} />
          </label>)}
        </fieldset>
      </details> : null}
      <details className="pair-beliefs"><summary>Current model belief</summary>
        {choices.slice(0, 3).map((label, index) => <div key={index}><RelationshipText text={label} /><b>{beliefLabel(index)}</b></div>)}
        {state.hard_constraints?.length ? <p>Beliefs include active expert constraints; a required relationship is not independent model evidence.</p> : null}
        <p>Percentages are rounded sample estimates. A 0% estimate does not establish impossibility.</p>
      </details>
    </> : null}
    {error ? <div className="error" role="alert">{error}</div> : null}
    <div className="review-actions">
      {existing ? <button type="button" className="remove-constraint" disabled={busy} onClick={(event) => submit(event, "remove")}>Remove {existing.mode === "hard" ? "constraint" : "suggestion"}</button> : null}
      <button type="submit" className="primary-button" disabled={!validPair || answer === null || busy}>{busy ? "Updating…" : existing && (answer !== previousAnswer || mode !== (existing.mode || "soft")) ? "Replace earlier answer" : mode === "hard" ? "Save constraint" : "Save suggestion"}</button>
    </div>
  </form>;
}

function InferenceDiagnostics({ state }) {
  const info = state.inference;
  if (!info) return <p className="control-description">Diagnostics appear after feedback is saved.</p>;
  return <div className="panel">
    <div className="panel-title">Feedback inference</div>
    <div className="setup-facts">
      <div><span>Fresh proposals accepted</span><strong>{info.fresh_accepted}/{info.fresh_proposals}</strong></div>
      <div><span>Fresh acceptance rate</span><strong>{info.fresh_acceptance_rate == null ? "n/a" : `${(100 * info.fresh_acceptance_rate).toFixed(1)}%`}</strong></div>
      <div><span>Conditional updates changed</span><strong>{info.block_changed}/{info.block_updates}</strong></div>
      <div><span>Resampling rounds</span><strong>{info.resamples}</strong></div>
      <div><span>Hard constraints</span><strong>{info.hard_constraints ?? 0}</strong></div>
      {info.constraint_sampler ? <>
        <div><span>Constraint initialization</span><strong>{info.constraint_sampler === "arrow_importance" ? "Arrow importance sampling" : "Bootstrap rejection sampling"}</strong></div>
        <div><span>Valid graphs / proposals</span><strong>{info.constraint_particles}/{info.constraint_proposals}</strong></div>
        <div><span>Initial constrained ESS</span><strong>{info.constraint_initial_ess.toFixed(1)}</strong></div>
      </> : null}
      <div><span>Supporting particles</span><strong>{info.support_before?.particles ?? "n/a"} → {info.support_after?.particles ?? "n/a"}</strong></div>
      <div><span>Belief in answer</span><strong>{info.support_before ? `${(100 * info.support_before.probability).toFixed(1)}% → ${(100 * info.support_after.probability).toFixed(1)}%` : "skipped"}</strong></div>
      <div><span>Elapsed</span><strong>{info.elapsed_ms} ms</strong></div>
      {info.replayed ? <p>Rebuilt from current answers.</p> : null}
      {!info.exploration_enabled ? <p>Exploration is disabled in run settings.</p> : null}
      {info.unrepresented ? <p>The selected relationship is still unrepresented in the candidate graphs.</p> : null}
    </div>
  </div>;
}

function AdminDashboard({ state, reset, updateConfig, busy, resetting, error, active = true }) {
  const [confirmRestart, setConfirmRestart] = useState(false);
  const [selectedActivity, setSelectedActivity] = useState(null);
  return (
    <div className="admin-layout">
      <header className="section-head admin-heading">
        <div><h1>Admin</h1><p>Monitor the shared run, inspect activity, and manage live controls.</p></div>
        <div className="admin-actions">
          <a className="button-link" href={`${BASE}/setup`}>Change setup</a>
          <button type="button" className="restart-run" disabled={busy || resetting || !state.run_started} onClick={() => setConfirmRestart(true)}><RefreshCw size={16} />Restart run</button>
        </div>
      </header>
      {state.run_started ? <MetricCharts key={state.run_id} state={state} onSelectSnapshot={(snapshot) => setSelectedActivity({ eventId: snapshot.event_id })} /> : null}
      <section className="graph-section admin-graph-section">
        <div className="section-head">
          <div>
            <h2>Current graph probability distribution</h2>
            <p>Directed edges show posterior marginal probability P(edge).</p>
          </div>
        </div>
        {state.run_started ? <Graph state={state} mode="admin" /> : <p className="empty">Start discovery in Setup to begin monitoring a run.</p>}
        {resetting ? <ResetOverlay progress={state.discovery_progress} /> : null}
      </section>
      <aside className="admin-monitor-panel">
        <SetupInfo state={state} />
        <HardConstraints state={state} />
      </aside>
      <section className="admin-activity" aria-label="Run activity"><History state={state} selected={selectedActivity} active={active} /></section>
      <details className="panel admin-diagnostics">
        <summary>Inference diagnostics</summary>
        <InferenceDiagnostics state={state} />
      </details>
      <section className="admin-config-row">
        <ConfigEditor state={state} busy={busy} updateConfig={updateConfig} />
      </section>
      {confirmRestart && active ? <ConfirmDialog title="Restart this run?" message={restartMessage(state)} busy={busy || resetting} error={error}
        onCancel={() => setConfirmRestart(false)} onConfirm={async () => { const next = await reset(); if (next) setConfirmRestart(false); }} /> : null}
    </div>
  );
}

function ResetOverlay({ progress }) {
  return (
    <div className="reset-overlay" role="status" aria-live="polite">
      <div className="spinner" />
      <span>Resetting session...</span>
      <DiscoveryProgress progress={progress} />
    </div>
  );
}

function ConfigEditor({ state, busy, updateConfig }) {
  const highlighting = state.config?.highlighting || state.highlighting || DEFAULT_HIGHLIGHTING;
  return (
    <ConfigForm title="Display defaults" fields={HIGHLIGHTING_FIELDS} values={highlighting} busy={busy} onSave={(values) => updateConfig({ highlighting: values })}>
      <p className="control-description">Shared defaults for the Expert graph’s context view. Experts can adjust their own view locally.</p>
    </ConfigForm>
  );
}

function ConfigForm({
  title,
  fields,
  values,
  busy,
  onSave,
  children,
  confirmOnSave = false,
  confirmTitle = "Confirm save",
  confirmMessage = "Save these settings?",
}) {
  const [draft, setDraft] = useState(() => draftFromValues(fields, values));
  const [dirty, setDirty] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);

  useEffect(() => {
    if (!dirty) setDraft(draftFromValues(fields, values));
  }, [dirty, fields, values]);

  function setValue(key, value) {
    setDirty(true);
    setDraft((current) => ({ ...current, [key]: value }));
  }

  function submit(event) {
    event.preventDefault();
    if (confirmOnSave) {
      setShowConfirm(true);
      return;
    }
    saveDraft();
  }

  function saveDraft() {
    onSave(valuesFromDraft(fields, draft));
    setDirty(false);
    setShowConfirm(false);
  }

  return (
    <form className="panel config-form" onSubmit={submit}>
      <div className="panel-title"><Settings size={16} /> {title}</div>
      {children}
      <ConfigFields fields={fields} draft={draft} setValue={setValue} />
      <button type="submit" disabled={busy || !dirty}>Save</button>
      {showConfirm ? (
        <ConfirmDialog
          title={confirmTitle}
          message={confirmMessage}
          busy={busy}
          onCancel={() => setShowConfirm(false)}
          onConfirm={saveDraft}
        />
      ) : null}
    </form>
  );
}

function ConfigFields({ fields, draft, setValue }) {
  const helpId = useId();
  return (
    <div className="config-grid">
      {fields.map((field) => {
        const describedBy = field.help ? `${helpId}-${field.key}` : undefined;
        return (
        <label key={field.key} data-field={field.key} className="config-field">
          <span>{formatConfigLabel(field.key)}</span>
          <input
            type="number"
            min={field.min}
            max={field.max}
            step={field.type === "int" || field.type === "nullableInt" ? 1 : "any"}
            required={field.type !== "nullableInt"}
            value={draft[field.key] ?? ""}
            aria-describedby={describedBy}
            onChange={(event) => setValue(field.key, event.target.value)}
          />
          {field.help ? <small className="config-help" id={describedBy}>{field.help}</small> : null}
        </label>
        );
      })}
    </div>
  );
}

function ConfirmDialog({ title, message, busy, onCancel, onConfirm, confirmLabel = "Restart run", error }) {
  return <ModalDialog title={title} onClose={onCancel} busy={busy} className="confirm-dialog" initialFocus="cancel">
    <p>{message}</p>
    {error ? <div className="error" role="alert">{error}</div> : null}
    <div className="modal-actions">
      <button type="button" data-cancel className="secondary" disabled={busy} onClick={onCancel}>Cancel</button>
      <button type="button" className="primary-button" disabled={busy} onClick={onConfirm}>{busy ? "Restarting…" : confirmLabel}</button>
    </div>
  </ModalDialog>;
}

function restartMessage(state) {
  const count = state.active_feedback?.length || 0;
  return `This clears ${count} active session ${count === 1 ? "review" : "reviews"}, including ${state.hard_constraints?.length || 0} must-hold constraints, and the question history for everyone connected. The run starts again with no expert feedback.`;
}

function draftFromValues(fields, values) {
  return Object.fromEntries(fields.map((field) => [field.key, values[field.key] ?? ""]));
}

function valuesFromDraft(fields, draft) {
  return Object.fromEntries(fields.map((field) => [field.key, parseConfigValue(field, draft[field.key])]));
}

function parseConfigValue(field, value) {
  if (field.type === "nullableInt" && String(value).trim() === "") return null;
  if (field.type === "int" || field.type === "nullableInt") return Number.parseInt(value, 10);
  return Number.parseFloat(value);
}

function formatConfigLabel(key) {
  return key.replaceAll("_", " ");
}

function Graph({ state, mode, view = "full", contextThreshold = null, reviewing = false, selectedNodes = [],
  selectionDisabled = false, onSelectNode, onSelectEdge, recentChanges = null, conflict = null }) {
  const graphId = useId().replaceAll(":", "");
  const interactive = Boolean(onSelectNode);
  const positions = useRef(new Map(state.nodes.map((node) => [node.name, { x: node.x, y: node.y }])));
  const layoutState = useMemo(() => interactive ? { ...state, nodes: state.nodes.map((node) => ({ ...node, ...positions.current.get(node.name) })) } : state, [state, interactive]);
  const nodesByName = useMemo(() => new Map(layoutState.nodes.map((node) => [node.name, node])), [layoutState.nodes]);
  const [describedNode, setDescribedNode] = useState(null);
  const [focusedViewport, setFocusedViewport] = useState(null);
  const [hoveredNode, setHoveredNode] = useState(null);
  const [zoom, setZoom] = useState(1);
  const scrollFrame = useRef(null);
  const zoomCenter = useRef(null);
  const [frameSize, setFrameSize] = useState(null);
  const query = reviewing ? null : state.current_query;
  const graph = state.graph || { width: 500, height: 420 };
  const fullViewport = useMemo(() => interactive ? graphBounds(layoutState.nodes, 90) : { x: 0, y: 0, ...graph },
    [interactive, layoutState.nodes, graph.width, graph.height]);
  const viewport = focusedViewport || fullViewport;
  // Draw nodes, labels, arrowheads and badges at a constant on-screen size, whatever the
  // canvas size or zoom: the inverse of how many screen pixels one graph unit covers.
  const nodeScale = useMemo(() => {
    if (!frameSize?.width || !frameSize?.height) return 1;
    const pixelsPerUnit = Math.min(frameSize.width * zoom / viewport.width, frameSize.height * zoom / viewport.height);
    return Math.min(MAX_NODE_SCALE, NODE_SCREEN_SCALE / pixelsPerUnit);
  }, [frameSize, viewport, zoom]);
  const arrowSize = ARROW_SIZE * nodeScale;
  const edgePath = (a, b, curvature = 12) => curvedPath(a, b, curvature, nodeScale);
  const displayGraph = useMemo(() => graphDisplay(layoutState, mode === "expert" && !reviewing ? view : "full", contextThreshold,
    (name) => nodeLabel(state, name)), [layoutState, mode, view, contextThreshold, reviewing]);
  const contextMode = displayGraph.type === "context";
  const queryNodes = query ? [nodesByName.get(query.source), nodesByName.get(query.target)] : [null, null];
  const mutedNodes = contextMode ? displayGraph.nodes.filter((node) => !displayGraph.highlightedNodeIds.has(Number(node.id))) : [];
  const foregroundNodes = contextMode ? displayGraph.nodes.filter((node) => displayGraph.highlightedNodeIds.has(Number(node.id))) : displayGraph.nodes;
  const answeredEdges = displayGraph.edges.filter((edge) => recentChanges?.nodes.has(edge.source) && recentChanges.nodes.has(edge.target)
    && !isQueryPair(edge, query));
  const selectedPair = selectedNodes.map((name) => nodesByName.get(name));
  const hardConstraints = state.hard_constraints || [];
  const focusNames = reviewing ? selectedNodes : query ? [query.source, query.target] : [];
  const focusNodes = focusNames.map((name) => nodesByName.get(name)).filter(Boolean);
  const focusKey = JSON.stringify(focusNames);
  const detailNode = nodesByName.get(describedNode);
  useEffect(() => {
    if (focusedViewport && focusNodes.length === 2) setFocusedViewport(graphBounds(focusNodes, 100));
  }, [focusKey]);

  function fitPair() {
    setFocusedViewport(graphBounds(focusNodes, 100));
    setZoom(1); scrollFrame.current?.scrollTo(0, 0);
  }

  function fitGraph() {
    setFocusedViewport(null); setZoom(1); scrollFrame.current?.scrollTo(0, 0);
  }
  const pickableEdges = [...new Map([
    ...[...displayGraph.edges, ...displayGraph.highlightEdges].filter((edge) => !isQueryPair(edge, query)),
    ...(query ? [query] : []),
    ...hardConstraints,
  ].map((edge) => [JSON.stringify([edge.source, edge.target]), edge])).values()];

  function changeZoom(next) {
    const frame = scrollFrame.current;
    zoomCenter.current = {
      x: (frame.scrollLeft + frame.clientWidth / 2) / frame.scrollWidth,
      y: (frame.scrollTop + frame.clientHeight / 2) / frame.scrollHeight,
    };
    setZoom(next);
  }

  useLayoutEffect(() => {
    const frame = scrollFrame.current;
    if (!frame || typeof ResizeObserver === "undefined") return undefined;
    const observer = new ResizeObserver(() => setFrameSize({ width: frame.clientWidth, height: frame.clientHeight }));
    observer.observe(frame);
    return () => observer.disconnect();
  }, []);

  useLayoutEffect(() => {
    const frame = scrollFrame.current;
    if (frame && zoomCenter.current) {
      frame.scrollLeft = zoomCenter.current.x * frame.scrollWidth - frame.clientWidth / 2;
      frame.scrollTop = zoomCenter.current.y * frame.scrollHeight - frame.clientHeight / 2;
      zoomCenter.current = null;
    }
  }, [zoom]);

  function activateWithKeyboard(event, action) {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      if (!selectionDisabled && !event.repeat) action();
    }
  }

  function labelWithIdentifier(node) {
    return node.label && node.label !== node.name ? `${node.label} (${node.name})` : node.name;
  }

  function renderEdge(edge, className, keyPrefix, styleOverride = null) {
    const a = nodesByName.get(edge.source);
    const b = nodesByName.get(edge.target);
    if (!a || !b) return null;
    const recent = recentChanges?.pairs.has(pairKey(edge.source, edge.target));
    const markerId = recent ? "arrow-recent" : className.includes("highlighted") ? "arrow-highlighted" : className.includes("muted") ? "arrow-muted" : "arrow";
    const style = styleOverride || { opacity: Math.max(0.12, Math.min(0.95, edge.probability)), strokeWidth: 0.8 + edge.probability * 3.4 };
    return (
      <path
        key={`${keyPrefix}-${edge.source}-${edge.target}`}
        d={edgePath(a, b)}
        className={`${className}${recent ? " recently-updated" : ""}`}
        markerEnd={`url(#${graphId}-${markerId})`}
        style={{ ...style, strokeWidth: style.strokeWidth * nodeScale }}
      />
    );
  }

  function renderNode(node) {
    const active = query && (query.source === node.name || query.target === node.name);
    const highlighted = contextMode && displayGraph.highlightedNodeIds.has(Number(node.id));
    const nodeClass = active ? "node active" : highlighted ? "node highlighted" : contextMode ? "node muted" : "node";
    const selectedIndex = selectedNodes.indexOf(node.name);
    const duplicateLabel = state.nodes.some((other) => other.name !== node.name && (other.label || other.name) === (node.label || node.name));
    const pick = () => { setDescribedNode(node.name); setHoveredNode(null); onSelectNode?.(node.name); };
    return (
      <g key={node.name} transform={`translate(${node.x},${node.y}) scale(${nodeScale})`} className={`${nodeClass}${interactive ? " selectable" : ""}${selectedIndex >= 0 ? " selected" : ""}${recentChanges?.nodes.has(node.name) ? " recently-updated" : ""}`}
        data-node-name={node.name} role={interactive ? "button" : undefined}
        aria-label={interactive ? `${selectedIndex >= 0 ? "Deselect" : "Select"} ${labelWithIdentifier(node)} for link review. ${node.description || ""}` : `${labelWithIdentifier(node)}. ${node.description || ""}`}
        aria-pressed={interactive ? selectedIndex >= 0 : undefined} aria-disabled={interactive ? selectionDisabled : undefined}
        aria-describedby={interactive ? "graph-review-instructions" : undefined}
        onClick={!selectionDisabled ? pick : undefined}
        onKeyDown={(event) => activateWithKeyboard(event, pick)}
        onMouseEnter={() => setHoveredNode(node)} onFocus={() => { setHoveredNode(node); setDescribedNode(node.name); }} onMouseLeave={() => setHoveredNode(null)} onBlur={() => setHoveredNode(null)} tabIndex={interactive && selectionDisabled ? -1 : 0}>
        <title>{labelWithIdentifier(node)}{"\n"}{node.description}</title>
        {interactive ? <circle className="node-hitarea" r="27" /> : null}
        <circle r={selectedIndex >= 0 ? 19 : active ? 18 : highlighted ? 16 : 15} />
        {selectedIndex >= 0 ? <text className="selection-number" y="5" aria-hidden="true">{selectedIndex + 1}</text> : null}
        <text y={34}>{shortLabel(node.label || node.name)}</text>
        {duplicateLabel ? <text className="node-identifier" y="49">({node.name})</text> : null}
      </g>
    );
  }

  return (
    <div className={`graph-frame${reviewing ? " reviewing" : ""}`}>
      <div className="graph-meta">
        {displayGraph.summary ? <div className="graph-context-label">{displayGraph.summary}</div> : null}
        <GraphLegend contextMode={contextMode} hasQuery={Boolean(query)} reviewing={reviewing} recent={Boolean(recentChanges)} />
      </div>
      <div className="graph-canvas">
      {interactive ? <div className="graph-zoom-controls" role="group" aria-label="Graph zoom">
        <button type="button" aria-label="Zoom out" disabled={zoom <= 1} onClick={() => changeZoom(Math.max(1, zoom - 0.5))}>−</button>
        <button type="button" aria-label="Fit graph to canvas" onClick={fitGraph}>Fit</button>
        <button type="button" disabled={focusNodes.length !== 2} onClick={fitPair}>Fit selected pair</button>
        <button type="button" aria-label="Zoom in" disabled={zoom >= 3} onClick={() => changeZoom(Math.min(3, zoom + 0.5))}>+</button>
        {zoom > 1 ? <span>Scroll to move around</span> : null}
      </div> : null}
      <div ref={scrollFrame} className={`graph-scroll${interactive ? " interactive" : ""}`}>
        <div className="graph-surface" style={{ width: `${zoom * 100}%`, height: `${zoom * 100}%` }}>
        <svg className="graph" viewBox={`${viewport.x} ${viewport.y} ${viewport.width} ${viewport.height}`} style={{ "--edge-scale": nodeScale }} role={interactive ? "group" : "img"} aria-label={`${state.dataset?.name || "Causal"} causal graph`} onMouseLeave={() => setHoveredNode(null)}>
          <defs>
            {[["arrow", "arrow-marker"], ["arrow-muted", "arrow-marker muted"], ["arrow-highlighted", "arrow-marker highlighted"],
              ["arrow-recent", "arrow-marker recent"], ["conflict", "arrow-marker conflict"]].map(([id, className]) =>
              <marker key={id} id={`${graphId}-${id}`} viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse"
                markerWidth={arrowSize} markerHeight={arrowSize} orient="auto-start-reverse">
                <path className={className} d="M1 1.2L9 5L1 8.8z" />
              </marker>)}
          </defs>
          <g>{displayGraph.edges.filter((edge) => !isQueryPair(edge, query)).map((edge) => renderEdge(edge, contextMode ? "edge muted" : "edge", contextMode ? "background" : "edge", contextMode ? { opacity: Math.max(0.05, Math.min(0.2, edge.probability * 0.32)), strokeWidth: 0.7 + edge.probability * 1.3 } : null))}</g>
          {contextMode ? <g>{displayGraph.highlightEdges.filter((edge) => !isQueryPair(edge, query)).map((edge) => renderEdge(edge, "edge highlighted", "highlight"))}</g> : null}
          {/* The pair just answered stays at full strength while it is highlighted, even when it is outside the question context. */}
          {contextMode ? <g>{answeredEdges.map((edge) => renderEdge(edge, "edge", "answered"))}</g> : null}
          {queryNodes[0] && queryNodes[1] ? <path className="query-edge" d={edgePath(queryNodes[0], queryNodes[1])} /> : null}
          {hardConstraints.map((item) => {
            const a = nodesByName.get(item.answer === 1 ? item.target : item.source);
            const b = nodesByName.get(item.answer === 1 ? item.source : item.target);
            if (!a || !b) return null;
            return <path key={`constraint-${item.event_id}`} className={`constraint-edge${item.answer < 2 ? " required" : " excluded"}`}
              d={edgePath(a, b, item.answer < 2 ? 12 : 140)} markerEnd={item.answer < 2 ? `url(#${graphId}-arrow)` : undefined} />;
          })}
          {selectedPair.length === 2 && selectedPair.every(Boolean) ? <path className="selected-pair-edge" d={edgePath(...selectedPair)} /> : null}
          {onSelectEdge ? <g>{pickableEdges.map((edge) => {
            const a = nodesByName.get(edge.source);
            const b = nodesByName.get(edge.target);
            if (!a || !b) return null;
            const pick = () => { setHoveredNode(null); onSelectEdge(a.name, b.name); };
            return <path key={JSON.stringify([a.name, b.name])} className="edge-hitarea" d={edgePath(a, b, edge.mode === "hard" && edge.answer >= 2 ? 140 : 12)}
              data-source={a.name} data-target={b.name} role="button" tabIndex={selectionDisabled ? -1 : 0}
              aria-label={`Review link between ${labelWithIdentifier(a)} and ${labelWithIdentifier(b)}`}
              aria-controls="review-workspace" aria-disabled={selectionDisabled}
              onClick={selectionDisabled ? undefined : pick} onKeyDown={(event) => activateWithKeyboard(event, pick)}>
              <title>Review {labelWithIdentifier(a)} and {labelWithIdentifier(b)}</title>
            </path>;
          })}</g> : null}
          {hardConstraints.map((item) => {
            const a = nodesByName.get(item.source), b = nodesByName.get(item.target);
            if (!a || !b) return null;
            const label = item.answer < 2 ? "Required by expert" : item.answer === 2 ? "No link · expert" : "Blocked · expert";
            const length = Math.max(1, Math.hypot(b.x - a.x, b.y - a.y));
            const offset = ((a.name.charCodeAt(0) + b.name.charCodeAt(0)) % 2 === 0 ? 1 : -1) * (item.answer < 2 ? 6 : 70);
            const x = (a.x + b.x) / 2 - (b.y - a.y) / length * offset;
            const y = (a.y + b.y) / 2 + (b.x - a.x) / length * offset;
            const description = `Must hold: ${formatAnswer({ ...item, source: labelWithIdentifier(a), target: labelWithIdentifier(b) })}`;
            const pick = () => { setHoveredNode(null); onSelectEdge?.(a.name, b.name); };
            return <g key={`badge-${item.event_id}`} className="graph-constraint-badge"
              transform={`translate(${x},${y}) scale(${nodeScale})`}
              role={interactive ? "button" : undefined} tabIndex={interactive && !selectionDisabled ? 0 : undefined}
              aria-label={description} aria-disabled={interactive ? selectionDisabled : undefined}
              onClick={interactive && !selectionDisabled ? pick : undefined}
              onKeyDown={interactive ? (event) => activateWithKeyboard(event, pick) : undefined}>
              <title>{description}</title><rect x="-64" y="-12" width="128" height="24" rx="6" />
              <text y="4">{label}</text>
            </g>;
          })}
          {conflict ? <g aria-label="Conflicting constraint path">{conflict.path.slice(1).map((target, index) => {
            const source = conflict.path[index], a = nodesByName.get(source), b = nodesByName.get(target);
            return a && b ? <path key={JSON.stringify([source, target])} className="conflict-edge" d={edgePath(a, b)} markerEnd={`url(#${graphId}-conflict)`}><title>Conflicting path: {labelWithIdentifier(a)} → {labelWithIdentifier(b)}</title></path> : null;
          })}</g> : null}
          <g>{[...mutedNodes, ...foregroundNodes].map(renderNode)}</g>
          {hoveredNode ? <NodeTooltip node={hoveredNode} graph={viewport} scale={nodeScale} /> : null}
        </svg>
        </div>
      </div>
      </div>
      {detailNode ? <aside className="variable-details" aria-label="Variable details">
        <div><strong>{detailNode.label || detailNode.name}</strong>{detailNode.label !== detailNode.name ? <small>{detailNode.name}</small> : null}
          <p>{detailNode.description || "No description supplied."}</p></div>
        <button type="button" className="text-button" aria-label="Close variable details" onClick={() => setDescribedNode(null)}><X size={16} /></button>
      </aside> : null}
    </div>
  );
}

function GraphLegend({ contextMode, hasQuery, reviewing, recent }) {
  return (
    <div className="graph-legend" aria-label="Graph legend">
      {recent ? <div className="legend-item"><span className="legend-line recent" /><span>Changed by last answer</span></div> : null}
      {reviewing ? <div className="legend-item"><span className="legend-node selected" /><span>Your selection</span></div> : null}
      {hasQuery ? <div className="legend-item"><span className="legend-node query" /><span>Question variables</span></div> : null}
      {contextMode ? (
        <>
          <div className="legend-item"><span className="legend-node context" /><span>Linked variables</span></div>
          <div className="legend-item"><span className="legend-line context" /><span>Possible direct link</span></div>
          <div className="legend-item"><span className="legend-node muted" /><span>Background graph</span></div>
        </>
      ) : (
        <>
          <div className="legend-item"><span className="legend-line full" /><span>Likely link</span></div>
          {hasQuery ? <div className="legend-item"><span className="legend-line query" /><span>Current question</span></div> : null}
        </>
      )}
    </div>
  );
}

function NodeTooltip({ node, graph, scale = 1 }) {
  // width/height are in unscaled tooltip units; the group is scaled by `scale` to match the nodes.
  const width = Math.min(320, graph.width / scale - 16);
  const content = useRef(null);
  const [height, setHeight] = useState(64);
  useLayoutEffect(() => {
    if (content.current) setHeight(content.current.scrollHeight + 20);
  }, [node.label, node.name, node.description, width]);
  const left = graph.x || 0;
  const top = graph.y || 0;
  const margin = 8 * scale;
  const x = Math.max(left + margin, Math.min(left + graph.width - (width + 8) * scale, node.x - width * scale / 2));
  const above = node.y - (height + 30) * scale;
  const y = above >= top + margin ? above : Math.min(top + graph.height - (height + 8) * scale, node.y + 44 * scale);
  return (
    <g className="node-tooltip" transform={`translate(${x},${y}) scale(${scale})`} pointerEvents="none">
      <rect width={width} height={height} rx="8" />
      <foreignObject x="10" y="10" width={width - 20} height={height - 20}>
        <div ref={content} className="node-tooltip-desc">
          <strong className="node-tooltip-heading">{node.label || node.name}</strong>
          <div>{node.description}</div>
        </div>
      </foreignObject>
    </g>
  );
}

function curvedPath(a, b, curvature = 12, scale = 1) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len = Math.max(1, Math.hypot(dx, dy));
  const ux = dx / len;
  const uy = dy / len;
  const sx = a.x + ux * 18 * scale;
  const sy = a.y + uy * 18 * scale;
  const ex = b.x - ux * 19 * scale;
  const ey = b.y - uy * 19 * scale;
  const bend = ((a.name.charCodeAt(0) + b.name.charCodeAt(0)) % 2 === 0 ? 1 : -1) * curvature * scale;
  const cx = (sx + ex) / 2 - uy * bend;
  const cy = (sy + ey) / 2 + ux * bend;
  return `M${sx},${sy} Q${cx},${cy} ${ex},${ey}`;
}

function formatNumber(value, digits) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "n/a";
}

function Progress({ state }) {
  const budget = budgetSummary(state);
  const pct = budget.budget > 0 ? (100 * budget.used) / budget.budget : 100;
  return <div className="progress-panel">
    <div className="progress-label"><span>Question budget</span><span>{budget.used} of {budget.budget} used · {budget.left} left</span></div>
    <div className="bar" role="progressbar" aria-label="Question budget used" aria-valuemin={0} aria-valuemax={budget.budget || 1} aria-valuenow={budget.budget ? budget.used : 1}
      aria-valuetext={`${budget.used} of ${budget.budget} system questions used; ${budget.left} left`}><div style={{ width: `${pct}%` }} /></div>
    <p className="manual-count">{budget.reviewed} of {budget.pairs} variable pairs reviewed · {state.manual_count ?? 0} manual updates</p>
    <p className="review-hint">{budget.exhausted
      ? `The budget is used up, but ${budget.unreviewed} pairs have no review. You can still review any pair manually.`
      : "The budget limits system-chosen questions (answers and skips), not the number of pairs. Manual reviews never use it."}</p>
  </div>;
}

function DataPreview({ preview }) {
  return <section className="data-preview" aria-label="Data preview">
    <h3>Data preview</h3>
    <p>{preview.dataset.name} · {preview.dataset.samples.toLocaleString()} observations · {preview.columns.length} retained variables</p>
    <div className="preview-table-scroll" tabIndex="0" role="region" aria-label="Retained variables and metadata">
      <table><thead><tr><th>Column identifier</th><th>Display label</th><th>Missing values filled</th><th>Description</th></tr></thead>
        <tbody>{preview.columns.map((column) => <tr key={column.id}><td>{column.id}</td><td>{column.label}</td><td>{column.missing_count}</td><td>{column.description}</td></tr>)}</tbody>
      </table>
    </div>
    <PreprocessingReport dataset={preview.dataset} expanded proposed />
    <details className="sample-preview"><summary>Sample rows after preprocessing</summary>
      <p>First {preview.sample_rows.length} rows, standardized to zero mean and unit population standard deviation.</p>
      <div className="preview-table-scroll" tabIndex="0" role="region" aria-label="Standardized sample rows">
        <table><thead><tr>{preview.columns.map((column) => <th key={column.id}>{column.label}<small>{column.id}</small></th>)}</tr></thead>
          <tbody>{preview.sample_rows.map((row, index) => <tr key={index}>{row.map((value, column) => <td key={column}>{formatNumber(value, 3)}</td>)}</tr>)}</tbody>
        </table>
      </div>
    </details>
  </section>;
}

function PreprocessingReport({ dataset, expanded = false, proposed = false }) {
  const report = dataset?.preprocessing;
  if (!report) return null;
  const reasons = {
    non_numeric: "contains nonnumeric values",
    all_missing: "no finite numeric values",
    constant: "all observed values are the same",
    insufficient_variation: "too little numeric variation to standardize",
    not_in_metadata: "not listed in the metadata",
  };
  const filledCount = report.imputed_columns.reduce((total, column) => total + column.count, 0);
  return (
    <details className="panel preprocessing-report" open={expanded}>
      <summary>{proposed ? "Proposed preprocessing" : "Data preprocessing"} · {report.output_columns} of {report.input_columns} columns kept · {filledCount} values filled</summary>
      <p>{report.input_rows.toLocaleString()} observations retained. No rows dropped.</p>
      {dataset.metadata_file ? <p>Column metadata: {dataset.metadata_file}. All {report.output_columns} retained columns are listed in the metadata. Columns without a metadata entry were discarded.</p> : null}
      <h3>Dropped columns</h3>
      {report.dropped_columns.length ? (
        <ul>{report.dropped_columns.map((column) => <li key={column.name}><strong>{column.name}</strong>: {reasons[column.reason] || column.reason}.</li>)}</ul>
      ) : <p>None. All columns were numeric and had variation.</p>}
      <h3>Missing values filled</h3>
      {report.imputed_columns.length ? (
        <ul>{report.imputed_columns.map((column) => (
          <li key={column.name}><strong>{column.name}</strong>: {column.count} {column.count === 1 ? "value" : "values"} filled with median {String(column.median)} (before standardization).
            {column.non_finite_count > 0 ? ` Includes ${column.non_finite_count} non-finite ${column.non_finite_count === 1 ? "value" : "values"}.` : ""}
          </li>
        ))}</ul>
      ) : <p>None. Retained columns had no missing values.</p>}
      <h3>Standardization</h3>
      <p>Scaled each retained column to zero mean and unit population standard deviation: {report.standardized_columns.join(", ")}.</p>
      {report.renamed_columns.length > 0 ? (
        <><h3>Column names trimmed</h3><ul>{report.renamed_columns.map((column) => <li key={column.to}>{JSON.stringify(column.from)} → {JSON.stringify(column.to)}</li>)}</ul></>
      ) : null}
    </details>
  );
}

function SetupInfo({ state, showPreprocessing = true }) {
  const dataset = state.dataset;
  const discovery = state.discovery || {};
  const session = state.config?.session || state.settings || {};
  const discoveryLabel = DISCOVERY_METHOD_LABELS[discovery.method]?.title || discovery.method;
  if (!dataset) {
    return <div className="panel">
      <div className="panel-title"><Info size={16} /> Current run</div>
      <p className="control-description">No data yet. Upload a CSV in Setup to start a run.</p>
    </div>;
  }

  return (
    <>
    <div className="panel">
      <div className="panel-title"><Info size={16} /> Current run</div>
      <div className="setup-facts">
        <div><span>Dataset</span><strong>{dataset.name}</strong></div>
        <div><span>Samples / variables</span><strong>{dataset.samples?.toLocaleString()} / {dataset.variables}</strong></div>
        <div><span>Discovery method</span><strong>{discoveryLabel}</strong></div>
        <div><span>Particles</span><strong>{session.particles}</strong></div>
      </div>
    </div>
    {showPreprocessing ? <PreprocessingReport dataset={dataset} /> : null}
    </>
  );
}

function History({ state, selected, active }) {
  const [filter, setFilter] = useState("all");
  const [search, setSearch] = useState("");
  const log = useRef(null);
  const selectedId = selected?.eventId;
  const label = (item) => `${nodeLabel(state, item.source)} ${nodeLabel(state, item.target)} ${item.source} ${item.target}`;
  const entries = state.history.slice().reverse().filter((item) => matchesActivity(item, filter) && label(item).toLowerCase().includes(search.toLowerCase()));
  useEffect(() => {
    if (!selected || !active) return;
    setFilter("all"); setSearch("");
    const frame = window.requestAnimationFrame(() => {
      const target = log.current.querySelector(`[data-event-id="${selectedId}"]`) || log.current;
      target.scrollIntoView({ block: "center" }); target.focus({ preventScroll: true });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [selected]);
  return (
    <div ref={log} className="panel activity-log" tabIndex="-1">
      <div className="panel-title"><Activity size={16} /> Activity log</div>
      <p className="control-description">Answers, skips, revisions, and removals. Review links open the pair’s current judgment in Expert.</p>
      <div className="activity-filters">
        <label className="config-field">Activity type<select value={filter} onChange={(event) => setFilter(event.target.value)}>{ACTIVITY_FILTERS.map(([value, text]) => <option key={value} value={value}>{text}</option>)}</select></label>
        <label className="config-field">Find a relationship<input type="search" value={search} onChange={(event) => setSearch(event.target.value)} /></label>
      </div>
      {selectedId === 0 ? <p className="activity-selection" role="status">Discovery baseline — before any expert feedback. There is no activity entry for this point.</p>
        : selectedId != null ? <p className="activity-selection" role="status">Chart selection: activity #{selectedId}{!entries.some((item) => item.event_id === selectedId) ? " · hidden by the current filter" : ""}.</p> : null}
      <div className="history">
        {!entries.length ? <div className="empty">{state.history.length ? "No activity matches these filters." : "No expert answers yet."}</div> : null}
        {entries.map((item) => <div key={item.event_id} data-event-id={item.event_id} tabIndex="-1" className={`history-row${selectedId === item.event_id ? " selected-activity" : ""}`}><span>#{item.round}</span><strong>{nodeLabel(state, item.source)} / {nodeLabel(state, item.target)}</strong><em><RelationshipText text={formatAnswer({ ...item, source: nodeLabel(state, item.source), target: nodeLabel(state, item.target) })} /></em><small>{item.selection_source === "manual" ? "Manual update" : "System question"}{item.mode === "hard" ? " · Must hold" : ""}{item.supersedes ? ` · replaces #${item.supersedes}` : ""}{state.history.some((later) => later.supersedes === item.event_id) ? " · superseded" : ""}</small>
          <a className="history-review-link" href={BASE + reviewLink(state.run_id, item.source, item.target)} aria-label={`Review ${nodeLabel(state, item.source)} and ${nodeLabel(state, item.target)} in Expert`}>Review this relationship <ArrowRight size={14} /></a>
        </div>)}
      </div>
    </div>
  );
}

function formatAnswer(item) {
  if (item.action === "remove") return "review removed";
  if (item.answer === -1) return "skipped";
  if (item.answer === 0) return `${item.source} → ${item.target}`;
  if (item.answer === 1) return `${item.target} → ${item.source}`;
  if (item.answer === 3) return `${item.source} ↛ ${item.target} (direction blocked)`;
  if (item.answer === 4) return `${item.target} ↛ ${item.source} (direction blocked)`;
  if (item.answer === LINKED_ANSWER) return "linked, direction unsure";
  return "no direct link";
}

createRoot(document.getElementById("root")).render(<App />);
