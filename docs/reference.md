# CaPE demo technical reference

How the demo works, for people changing or deploying it. To use the demo, see [USER_GUIDE.md](../USER_GUIDE.md); to
install it, [INSTALL.md](../INSTALL.md); to run it, [README.md](../README.md#running-the-demo).

Contents: [Backend](#backend) · [Data upload](#data-upload) · [Expert feedback and revisions](#expert-feedback-and-revisions)
· [Inference](#inference) · [Admin metric charts](#admin-metric-charts) · [Event log](#event-log) ·
[Frontend](#frontend) · [Expert context graph](#expert-context-graph)

## Backend

`./start_demo.sh` (see [Running the demo](../README.md#running-the-demo)) is the easiest way to start both servers. It keeps
per-user runtime files under `/tmp/cape-demo-$USER` by default, so users do not need write permission in this
folder. The exception is the [event log](#event-log), which goes to `event_logs/` here so that it is kept; set
`CAPE_DEMO_EVENT_LOG_DIR` to log somewhere else you can write to. If this folder's `.venv` is not readable, set
`CAPE_DEMO_VENV` to a venv that has the backend installed (see [INSTALL.md](../INSTALL.md)).

To start the backend by hand instead:

```bash
source .venv/bin/activate
export CAPE_DEMO_PASSWORD="choose-a-password"
uvicorn cape_wellbeing.main:app --host 127.0.0.1 --port 8000
```

The backend's settings are in `backend/src/cape_wellbeing/config.json`, which is installed with it. To use
different settings, point `CAPE_DEMO_CONFIG` at another JSON file with the same layout. `CAPE_DEMO_PASSWORD`
overrides the configured password for deployment/secrets.

The backend requires `X-Demo-Password` on all `/api/*` routes except `/api/health`. Admin-only controls also
require the admin password in `X-Admin-Password`: `GET /api/admin` (checks it) and
`POST /api/config` when it changes `highlighting`. Set it with `CAPE_DEMO_ADMIN_PASSWORD` (or `admin_password` in
the config file; keep it out of version control). Without one, Admin is disabled. A missing or wrong admin password
returns 403, not 401, so it never signs anyone out of the demo. Setup's discovery routes, Expert's routes and
`/api/state` need only the demo password, so regular users can still load data and run discovery. The header name, CORS origins, session parameters, and expert graph highlighting rules are configurable in `config.json`. If no password override is set, local development uses `cape-demo`.

### ArrowFM

Discovery uses ArrowFM, a pretrained zero-shot foundation model for causal discovery
(https://github.com/ryan-thompson/arrowfm). It is installed with the backend and brings in PyTorch. It downloads
its pretrained weights from Hugging Face the first time it runs, so the backend's machine needs network access
then. If the package is missing or the weights can't be fetched, discovery fails with an actionable error and the
previous run stays intact. The model runs on the CPU unless PyTorch finds a GPU. On a 4-core CPU, a run takes
under a second for 600 rows of 8 variables and about 50 seconds at the upload limits (10,000 rows, 50 variables).

ArrowFM has no native ensemble output and its predictions barely change when it is run on resamples of
the same dataset (verified empirically), so `arrowfm_prior.py` runs it exactly **once**
on the full dataset rather than once per particle. All S particles are then drawn cheaply from that
single model call's own probabilistic outputs, with no further model calls needed:

- a topological order, sampled per particle from the Plackett-Luce distribution ArrowFM's own order
  scores parameterize (via the Gumbel-max trick, an exact sample) — not ArrowFM's own single
  deterministic MAP order;
- a Bernoulli draw per order-consistent pair against its raw edge probability (`p_hat`), rather than a
  hard yes/no decision.

This intentionally skips ArrowFM's own `predict_adjacency` decode (`p > 0.5` intersected with the MAP
order). On synthetic data with a known graph, it recovered far fewer true edges (23% recall) than sampling the raw
probabilities directly. Intersecting with a sampled order
guarantees every particle is acyclic by construction, with no separate check needed. Because
generating a particle is pure sampling (no model call), it's cheap enough that hundreds of
particles take about a second in total, so a large ensemble is practical.

ArrowFM retains the skeleton probabilities, ordering scores, and each particle's latent order.
Probabilities are clipped to `[1e-12, 1-1e-12]` consistently for sampling and scoring; no hard cutoff
excludes possible edges. Graph display and context-highlighting thresholds only control what is shown.

### API

The backend exposes:

- `GET /api/state`
- `POST /api/answer` with `{ "answer": -1 | 0 | 1 | 2 | 5 }`
- `POST /api/feedback` with an explicit pair, answer, and concurrency tokens (see below)
- `POST /api/config` with `{ "session": { ... }, "highlighting": { ... } }`
- `POST /api/reset` with no body
- `POST /api/datasets/preview` and `POST /api/datasets/upload` (multipart CSV; see above)

Answer labels: `0 = source -> target`, `1 = target -> source`, `2 = no direct edge`, `-1 = not sure`.
The demo adds `5 = linked, direction unsure` (label `linked`), a suggestion that a direct link exists without
saying which way. The expert model is hierarchical (whether there is a link, then its direction given a link), so
this answer's likelihood is the model's own link level, `p(i -> j) + p(j -> i) = sigmoid(beta_edge * max(s_ij, s_ji))`:
it is evidence for a link and says nothing about direction. `exploration.answer_log_likelihoods` computes it, and
the backend reweights the candidate graphs with it like any other answer (`ParticlePosterior.reweight`). Question
selection still scores the three-way answer.

Causal discovery runs without holding the session lock, so polling, display-default saves and feedback
on the current run keep working while a new run is built. `GET /api/state` reports the run being built as
`discovery_progress`: `{stage}`, or `null` when no discovery is running.
Every connected browser shows this progress. Only one discovery runs at a time: starting another
(`/api/reset`, `/api/config` with session settings, or `/api/datasets/upload`) returns HTTP 409 until it finishes.

## Data upload

On `/setup`, in **Next run**, select a CSV file
and optional metadata in the **Data** step. The files are uploaded and checked straight away;
inspect the retained column identifiers, display labels, missing-value counts, proposed
preprocessing, and up to five standardized sample rows. This does not change the active run or
call a discovery model. Changing either file uploads and checks the new selection; after an
error, fix the file or use **Try again**. Continue to **Model and settings**, adjust the settings if needed,
then check **Review and run** before clicking **Run causal discovery**. The action bar at the end
of each step explains what is needed before continuing, including missing files or an unfinished upload check. Review the initial discovery graph, then give expert feedback on `/expert`.
Use the same panel to upload another file. While an upload
is active, changing parameters and rerunning without selecting a file reuses it and its
preprocessing report; it is not uploaded again.

CSV requirements:

- UTF-8 (an optional byte-order mark is accepted), comma-delimited, with one header row.
- 3–10,000 observations, 2–50 variables, and at most 10 MiB.
- Nonempty, unique column names after surrounding whitespace is trimmed.
- At least two usable numeric columns must remain after preprocessing. Malformed rows
  are rejected with an error; rows are never silently dropped. Blank lines at the end of
  the file are ignored; blank lines between rows are rejected.
- Every retained column becomes a graph variable. If metadata is provided, only columns
  listed in its `Column` field are included. Without metadata, remove numeric identifiers
  and unwanted columns first; identifier detection is not automatic.

Preprocessing runs in this order:

1. Trim column names and surrounding whitespace in values. Treat blank cells and
   `NA`, `N/A`, `NaN`, `null`, `none`, and `?` (case-insensitive) as missing.
2. Drop columns containing any other nonnumeric value. Numeric strings are accepted;
   categorical columns are not encoded. Treat infinity and numeric overflow as missing.
3. Drop columns with no finite observations or with identical observed values.
4. Fill missing entries in each remaining column with its observed median.
5. Standardize retained columns to zero mean and unit population standard deviation.
   Drop any column whose variation is too small to standardize numerically.
6. If a metadata file is supplied, discard the remaining columns not listed in its `Column`
   field. The report records these with reason `not_in_metadata`; fill counts and standardized
   column lists describe only the final selection.

The **Data preprocessing** report appears collapsed below the discovered graph and remains
available under **Current run** on the Admin dashboard. It lists input/output dimensions,
dropped column names and reasons, fill counts and median values before standardization,
standardized columns, and trimmed names. It persists when the active dataset is reset.
If fewer than two usable columns remain, the error lists the dropped columns and the
previous session stays intact.

### Optional column metadata

For `observations.csv`, provide a companion named `observations_metadata.csv`:

```csv
Column,DAG node,Source sweep,Description
rain,Rainfall,Wave 1,"Total rain, measured in millimetres."
yield,Crop yield,Wave 2,Harvested crop weight.
```

Select both files together in the data file picker, or attach the companion using
**Metadata CSV (optional)**. Browsers cannot automatically read neighboring files.
`Column` matches the original CSV header after trimming whitespace. `DAG node` becomes
the display name in the graph, expert questions, and activity log. Hover or focus a graph
node to see its `Description`; clicking or focusing a node also opens a persistent variable-details panel.
System questions and manual reviews list both variables' descriptions under the pair. `Source sweep` is retained as metadata and is optional.

Supplying metadata also selects the variables: data columns without a matching `Column`
entry are discarded from the preview and discovery input. Matching is case-sensitive after
whitespace trimming and uses original column identifiers, never display labels. Retained
variables stay in data-file order, regardless of metadata row order. Blank `DAG node` or
`Description` values still keep the original name/default description for listed columns.
Rows for columns removed by preprocessing, or absent from the data, are ignored. At least
two usable numeric columns must remain after metadata selection; otherwise preview/upload
fails without replacing the active run. Without metadata, all usable numeric columns remain.
Duplicate `Column` entries, malformed files, and mismatched filenames produce an error
without replacing the active run. Display labels may repeat: original column names
remain the internal identifiers, so labels never merge distinct variables.
The metadata stays with the active in-memory dataset through reset and configuration changes.

The app has **one shared active session**: a successful new run replaces the dataset
and clears feedback for everyone connected. Failed uploads or discovery attempts leave
the previous run intact. Uploads are held in memory; resetting or changing run settings
reuses the active data. Replacing the upload discards it, and restarting the backend
discards all data: Setup then waits for a new upload. No uploaded dataset library is saved on disk.
Uploads come without a reference graph, so the demo reports how settled the model is (entropy, effective sample
size, uncertain links), not its accuracy against a known graph.
To give each user a separate session, start the demo with `./start_multi_demo.sh` (see [Several users at once](../README.md#several-users-at-once));
each workspace then has its own backend process.

### Upload API

`POST /api/datasets/preview` accepts multipart `file` and optional `metadata` with the
same authentication, validation, and size limits as upload. It returns dataset dimensions,
the preprocessing report, retained columns with original identifiers and metadata labels,
and at most five standardized `sample_rows` (`sample_kind: "standardized"`). It neither
replaces the session nor calls discovery, and responds with `Cache-Control: no-store`.

`POST /api/datasets/upload` uses the same password header as other protected routes.
Send multipart fields `file` (CSV file), `session` (a JSON object of session settings,
using the same fields as `/api/config`), and optionally `metadata` (the matching companion
CSV, limited to 10 MiB separately). A successful response contains the full session
state, including a new `run_id`, dataset filename, dimensions and `source_type: "upload"`.
`dataset.preprocessing` contains input/output dimensions,
`rows_dropped`, `dropped_columns` (name/reason), `imputed_columns` (name/count/median/
non-finite count), standardization details, and renamed columns. Validation errors return HTTP 400, files exceeding the
size limit return 413, and missing multipart fields return 422.

When supplied, `dataset.metadata_file` and `dataset.column_metadata` report the companion
filename and matched retained columns. Each graph node exposes `label` for display and
`description` for hover text; `name` and all edge/query identifiers remain original column names.

`POST /api/reset` with no body restarts the active dataset. An optional `session` object applies discovery settings
in the same transaction. Before the first upload there is nothing to restart: `POST /api/reset`, `POST /api/answer`,
`POST /api/feedback` and session changes through `POST /api/config` return 400, and `GET /api/state` reports
`run_started: false` with `dataset: null` and no graph.

## Expert feedback and revisions

On the expert dashboard, click an existing link or select two variables directly on the main graph
to review their relationship. **Review another link** starts a guided selection: the full graph
appears, and the first variable is highlighted and numbered. Select it again to clear it, or use
**Cancel selection** / Escape to return to the question. Selecting the second variable opens the
review sidebar with the pair filled in; a visible edge is not required. Nodes and links also support
keyboard selection with Tab and Enter / Space.
Use **+** / **−** to zoom and scroll around a crowded graph; **Fit selected pair** frames the
manual selection or current system question, and **Fit** shows all variables again. Expert node
positions stay fixed within the displayed run while beliefs update; zoom and the fitted view persist.
Click or keyboard-focus a variable to open its description below the graph.

The graph layout (`layout.py`) places variables the model believes are linked close together: a spring layout
refined with Kamada–Kawai (about 17% fewer edge crossings on synthetic data, averaged over seeds), stretched to fill
the wide canvas, then nodes whose labels would collide are pushed apart (`LABEL_CLEARANCE`, sized for a label's width and a node-plus-label's height). Nodes, labels and arrowheads are drawn at a constant on-screen size
in every graph and at every zoom level. Arrowheads are fixed-size filled triangles, so faint links still show their
direction, and labels have a halo so they stay legible over links. Labels longer than 18 characters are shortened
with "…"; the full label stays in the node's tooltip.
On desktop widths the expert dashboard fills the window: the graph takes the remaining height and
the sidebar scrolls on its own, with **Save answer** (then **Continue to next question**) kept in view. On short windows the graph
keeps a minimum height and the area below the header scrolls.

The same sidebar holds system questions and manual reviews. Guided questions use selectable
answers followed by **Save answer**, including an explicit **Save skip**. Saving and moving on are separate
steps: after a save the answered question stays on screen, read-only, with the
confirmation and its effect on the model underneath, and the graph keeps showing that pair with its changed links
highlighted. **Continue to next question** (or **Continue** after the last one) then shows the question the backend
has already selected.
Selecting an answer alone does not alter inference. **Open manual review for this pair** provides
Must hold options and explicitly states that it does not use the system question budget. **Return to system question**
leaves a manual review without consuming a question. On mobile, it becomes an expandable bottom
panel so the graph remains available. **Question context / Whole graph** changes the graph view;
**Less context / More context** adjusts the highlighted variables.

**Search by name** remains available for crowded graphs, and the sidebar lets you change the pair.
Search uses display labels and original column names;
identifiers remain the original names even when labels repeat. The sidebar shows any recorded answer
and expandable current structural probabilities. Saving a different judgment replaces that pair's earlier
evidence. Saving the same judgment does nothing. “No direct link” means neither direction.

**Suggestion** is the default and contributes probabilistic evidence. **Must hold** enforces
a hard constraint on every candidate graph: require either direction, exclude both directions, or
exclude one direction while allowing the reverse or no link under **Block a direction**.
**Session reviews** lists suggestions, constraints, and skipped pairs and supports searching and editing.
Click a graph constraint marker or **Edit** to revise, change mode, or remove an active review.
Current probabilities include enforced constraints; **Required by expert** distinguishes a requirement
from independent model evidence.

The acknowledgment appears under the question or review it belongs to, and remains visible even when a soft judgment does not make
the selected edge appear. **See belief changes** compares probabilities before and after saving;
visible links whose probability moved by more than 5 percentage points (`CHANGED_LINK_THRESHOLD` in `workspace.js`)
highlight in orange (for system answers, until **Continue**; for manual reviews, briefly), labelled **Changed by last
answer** in the legend (without animation when reduced motion is requested). The link for the pair just answered is drawn at
full strength during the highlight, even when it falls outside the next question's context.
**Guided review complete** groups the review counts with **Revisit skipped pairs**,
**Review more links**, and **Export results**. Skipped-pair review opens a filtered list;
**View all session reviews** restores the complete list.
Volunteered answers, constraints, revisions, and removals have their own
count and remain available after the system question budget is exhausted. Only answers and skips
to system-selected questions consume that budget. The sidebar's **Question budget** panel shows questions used and left,
next to how many of all variable pairs have a review, because the budget is usually far smaller than the
number of pairs. When it runs out, the panel and the completion message say how many pairs still have no
review and that manual reviews remain available. Volunteering an answer to the current question
replaces that question without charging a guided slot.

The **Setup** tab groups settings into **Posterior inference**, **Expert evidence** and **Question selection**.
Each setting (and Admin's display default) has a short description beneath it, linked to
the input for screen readers. Draft changes apply
when discovery starts; the shared run summary always describes the active run. Both Admin's **Restart run** and restarting with new
settings confirm the number of active reviews and constraints that will be cleared for everyone.
Help and confirmation dialogs contain keyboard focus, support Escape, and restore focus when closed.

There is one active answer per unordered pair in the shared session. Any connected expert can revise
it. Changing mode or answer replaces that pair's previous review. A revision rebuilds the posterior
and replays each pair's latest soft answer once, in first-answer order, with a deterministic inference
RNG. With no hard constraints it starts again from the run's initial particles; with constraints it starts from
the run's discovery distribution restricted to valid graphs (details below). It does not rerun ArrowFM.
The audit history retains earlier answers and marks replacements. All feedback updates are atomic:
failed inference or replay leaves the live state intact. Dataset replacement and reset clear feedback.

### Finishing and results

Experts do not need to review every pair or use the whole budget. **Finish and see results**, under every
system question, and **See final results**, when guided questions are complete, open the run's final output
in this browser:

- **Learned graph:** the representative DAG (below) replaces the probability graph, with its link count.
- **Still uncertain:** the `uncertain_pairs` from `/api/state` (see "How settled the model is"), most uncertain
  first, each with its three probabilities and a **Review** button. Closing that review returns to the results.
- Questions used, pairs reviewed, must-hold count, **Export results** and **Continue reviewing**.

Finishing does not end or lock the shared session. The learned graph is fetched again whenever the run's
revision changes, so it stays current if anyone keeps reviewing.

### Exporting the current graph

Experts can use **Export graph** beside the canvas controls, including after the question budget ends.
The dialog captures the currently displayed revision and offers:

- **DAG adjacency · CSV:** a binary adjacency matrix for one representative DAG. Rows are sources
  and columns are targets, using original variable identifiers. All variables, including isolated
  ones, remain in the matrix.
- **Representative DAG · JSON:** the same DAG with variable labels/descriptions, edge posterior
  probabilities, required-link annotations, active reviews, and the selection method and score.
- **Probabilities · CSV:** one row per unordered pair, with original identifiers, display labels, both directional
  posterior probabilities, the probability of neither direct link, and the current review. Hidden
  and zero-probability relationships remain included. Spreadsheet-formula-like text gets a protective
  apostrophe; JSON retains identifiers exactly.
- **Beliefs and reviews · JSON:** a versioned analysis snapshot with the displayed graph, all pair probabilities, active
  reviews, labels/descriptions, layout, dataset identity, counts, run ID, revision, and export time.
  This is not a resumable inference checkpoint. It excludes raw observations and credentials.

The **representative DAG** is a weighted posterior medoid: an existing, positive-weight particle
minimizing average directed-edge disagreement with the current posterior. For candidate adjacency
`A` and posterior edge marginals `P`, its score is `sum(A * (1 - P) + (1 - A) * P)`.
A reversed edge counts as two disagreements. Ties within `1e-12` use lexicographic row-major
adjacency order. The result is deterministic, acyclic, and satisfies all active hard constraints.
It summarizes the particle approximation; it is not a MAP estimate or a claim of ground truth.
The full variable set is retained independently of canvas view and display thresholds.

The separate **link probabilities** export contains marginal probabilities, not the full joint posterior;
its displayed overview can contain competing directions or cycles. All exported probabilities
incorporate active expert evidence and constraints and are not causal effect sizes.
Exporting changes neither inference nor its RNG state, question counts, or the shared session.
It does not use the original discovery `map_edges` snapshot. SVG and PNG downloads are not offered.
If another browser updates the run while the dialog is open, the captured export stays consistent;
**Refresh export snapshot** explicitly replaces it with the latest displayed revision.

The authenticated `GET /api/export/representative-dag?run_id=...&revision=...` endpoint selects and
serializes the DAG under the session lock. Both parameters are required; stale snapshots receive
HTTP 409, and successful responses use `Cache-Control: no-store`. Both JSON formats include dataset
identity, run ID, revision, and export time, and exclude raw observations and credentials.

Run `npm test` from `frontend` for export schema and CSV checks. Backend selection/API
tests are in `backend/tests/test_representative_dag.py`.

### Feedback API

Read `run_id` and `revision` from `GET /api/state`, then submit:

```json
{
  "source": "rain",
  "target": "yield",
  "answer": 0,
  "run_id": "the-current-run-id",
  "revision": 3,
  "request_id": "a-unique-id-for-this-submission"
}
```

`POST /api/feedback` requires authentication and these fields for setting a review. Optional `mode`
is `"soft"` (default) or `"hard"`; optional `action` is `"set"` (default) or `"remove"`.
Soft answers use 0, 1, 2, or 5 (linked, direction unsure; suggestions only). Hard answers also accept `3 = forbid source -> target` and
`4 = forbid target -> source`. Only one active review exists per unordered pair, so use answer 2
to exclude both directions. To remove a review, send the pair and concurrency tokens with
`"action": "remove"` and omit `answer` (or set it to null). Removal releases the pair for future
questions unless it was previously skipped; it does not refund earlier question counts. Cancel the
dialog to abstain. Self-pairs, unknown identifiers, invalid mode/answer combinations, and conflicting
constraints return 400; malformed bodies return 422; and
stale run/revision tokens or reuse of a request ID for different feedback return 409. Retry a failed
transport request with exactly the same ID and body: successful duplicates return the current state
and the original operation's `feedback_result`, without applying evidence or incrementing counts again.

Responses include the full state and `feedback_result` (`changed`, `event_id`, the normalized pair
and answer, and inference diagnostics when changed). State also exposes `revision`, `guided_round`,
`manual_count`, `active_feedback`, `hard_constraints`, and the latest `inference` diagnostics. `round` remains the audit
history length. History entries add `selection_source` (`guided` or `manual`), `event_id`, and
`supersedes` (the event replaced), `mode`, and `action`. Removal events have a null answer and
`answer_label: "removed"`. `answer_source` is `human`.

`POST /api/answer` optionally accepts `run_id`, `revision`, and `request_id` alongside `answer`.
Existing unguarded clients still work;
the frontend sends guards and suppresses polling responses from before a submission.

## Inference

The posterior over graphs is a weighted set of particles (candidate DAGs) sampled from ArrowFM's discovery
distribution and updated by expert feedback. The inference core is in `backend/src/cape_wellbeing/cape/`.

### How settled the model is

For every unordered pair the model's belief is split between source → target, target → source and no direct
link (candidate graphs are DAGs, so these sum to one). `uncertainty.py` summarizes this from the edge marginals:

- `metrics.uncertain_links`: pairs where no relationship has reached `UNCERTAIN_LINK_CONFIDENCE` (80%).
- `metrics.link_uncertainty`: the mean over all pairs of that three-way entropy, normalized to 0 (every pair
  settled) to 1 (every pair evenly split).
- `uncertain_pairs` in `/api/state`: the uncertain pairs with their three probabilities, most uncertain first,
  alongside `uncertain_link_confidence`.

Both metrics are recorded in `metric_history`, so the discovery baseline is available. After each saved answer,
Expert's confirmation states the effect, e.g. "Uncertain links went from 116 to 112; overall uncertainty went
from 35% to 34%", and the sidebar's **Still uncertain** panel compares the current count and level with discovery.
Uncertainty can rise as well as fall: an answer that contradicts the model spreads belief across alternatives.

Snapshots record the actual posterior at that time, including the next question's EIG after
selection. Earlier values remain unchanged after revisions; a new run starts a new chart history.
EIG is left empty when no question remains.
Duplicate requests and unchanged answers do not add points. Recording history uses no additional
inference or query-selection steps.

### Posterior exploration

The demo uses stable log likelihoods for weighting and exploration. ESS controls resampling;
exploration runs after every non-skipped answer, including the newest evidence. `rejuvenate_steps` sets the
number of sweeps (10 by default); zero disables exploration. Each sweep makes two kinds of move:

- **Fresh proposals:** each particle has a 10% chance per sweep of receiving an independent
  proposal from ArrowFM's discovery distribution. Accept with probability
  `min(1, L_history(new) / L_history(old))`; the discovery factors cancel because the proposal is
  exactly that distribution. Proposals reuse the outputs of the run's one model call.
- **Conditional updates:** each sweep also performs a four-state conditional update on the latest answered pair
  and another uniformly selected pair. The states cross edge absent/present with the original order
  or an order swapping those nodes' positions. Their weights use the joint skeleton/order probability
  and all active evidence incorporated so far. Orienting every skeleton using its order guarantees
  acyclicity. Resampling copies orders along with graph matrices.

The kernels preserve their intended target distribution, but finite particle sets and finite sweeps
remain approximations, and rare graphs may remain unsampled. The UI reports when an answer remains unrepresented;
this is not a claim that the relationship is impossible. Contradictory soft judgments remain
probabilistic evidence and never authorize cyclic candidate graphs.

### Hard constraint inference

With active constraints C and soft answers H, the target is
`q0(skeleton, order | data) * L_H(graph) * indicator(graph satisfies C)`, where `q0` is ArrowFM's discovery
distribution. Hard reviews contribute only the
indicator; they are not also counted as soft likelihoods. Each conditional candidate and fresh
proposal is checked against all constraints, including links whose orientation changes when an
order is swapped. Violating proposals have zero probability. Required-edge cycles are identified
before inference; failures leave the live session and its RNG unchanged.

Whenever a constraint is added, revised, removed, or converted to soft evidence, rebuild from
current constraints and replay current soft evidence. This also handles constraints absent from
every original particle and works with `rejuvenate_steps=0`.

Sample an order sequentially from ArrowFM's Plackett–Luce scores, restricting each position to nodes eligible
under the required-edge partial order. Sample free skeleton edges from their Bernoulli probabilities and force the
constrained ones. A one-direction exclusion forces absence only for orders that would point that edge in the
forbidden direction. Correct every particle's weight by `q0 / proposal`: the product of eligible/remaining
score-mass ratios at each ordering position, multiplied by the original Bernoulli probabilities of forced skeleton
outcomes. Restricted sequential sampling alone is not exact conditioning of the order model; omitting this
importance correction would change the target. Resample if needed, apply constrained prior exploration, and replay
each soft answer once. No new neural calls are needed, and only a cycle among required links can stop a constraint
from being saved.

Finite-particle importance sampling and a finite number of moves still approximate the constrained
posterior. The admin diagnostics include the active constraint count, initialization method,
proposal/valid-graph counts, and initial constrained ESS, in addition to the existing timing and
exploration statistics. Shared-session revisions, duplicate-request handling, and stale-state checks
apply to constraints and removals as well.

The admin **Feedback inference** panel and each history entry report fresh proposal/acceptance
counts, conditional updates and changes, resampling counts, support before/after, replay status,
and elapsed time. The setup review graph remains the original discovery snapshot.

## Admin metric charts

The admin dashboard shows a compact responsive grid with one figure per metric: ESS, uncertain links,
predictive entropy, current EIG, manual updates, and active judgments.
The query-round counter appears above the grid.
`GET /api/state` includes `metric_history`: the discovery baseline at query round zero and one
snapshot after each saved feedback event. System answers and skips advance the horizontal axis;
manual submissions, revisions, and removals stay at the current query round and use diamond markers.
Hover, tap, or focus a chart and use the arrow keys to inspect the same update across all figures.
Click a point or press Enter/Space to open and highlight its activity entry; selecting the discovery
baseline explains that it precedes expert feedback. This clears activity filters so the event is visible.
The Activity log also supports pair search and filters for suggestions, constraints, skips, revisions,
and removals. Revision entries also appear under their corresponding evidence type.

## Event log

Each backend appends the expert feedback given in its workspace to `<workspace id>.jsonl` in
`CAPE_DEMO_EVENT_LOG_DIR`, one JSON object per line. The file is kept across restarts, unlike the in-memory run.
`start_demo.sh` and `start_multi_demo.sh` set the directory to `event_logs/` in this folder (git-ignored) unless you
set it yourself; a single backend writes `default.jsonl`. Without `CAPE_DEMO_EVENT_LOG_DIR`, for example when you start
`uvicorn` by hand or run the tests, nothing is logged. The backend creates the directory readable only by its own
user. If a write fails, for example because the disk is full, the answer is still saved and the backend's own log
reports the failure. Nothing about how people use the pages, their connections or their addresses is recorded.

Every line has `ts` (server time, UTC), `workspace`, `event` and `run_id`. There are two events:

| Event | When | Fields |
| --- | --- | --- |
| `feedback` | An answer is saved: a system question, a manual review or a removal | `submitted` (the request body), `changed`, `duplicate` (a retried request), `entry`, `revision`, `next_query` |
| `run_started` | Setup starts a run on uploaded data, or with new settings | `dataset`, `settings`, `metrics`, `first_query` |

A `feedback` line's `entry` is the history entry from `GET /api/state`: the pair, answer, mode, where the question and
answer came from, what it replaced, EIG, predictive probabilities, ESS, metrics and inference diagnostics. It is
`null` when nothing changed, such as a repeated answer. Match a `feedback` line to its `run_started` line by `run_id`
to see which data and settings it was given for.

To read a log, load it with `pandas.read_json(path, lines=True)`, or use `jq`, for example:

```bash
jq -c 'select(.event == "feedback" and .entry) | {ts, run_id, source: .entry.source, target: .entry.target, answer: .entry.answer_label}' event_logs/<id>.jsonl
```

## Frontend

After installing the frontend's dependencies (see [INSTALL.md](../INSTALL.md)):

```bash
cd frontend
npm run dev
```

Open the dashboard and enter the same password configured in `CAPE_DEMO_PASSWORD`.

- Setup: `http://127.0.0.1:5173/setup`
- Expert dashboard: `http://127.0.0.1:5173/expert`
- Admin dashboard: `http://127.0.0.1:5173/admin`

The Vite dev server proxies `/api` to `http://127.0.0.1:8000`. Under `./start_multi_demo.sh`, the app is served
under `/w/<workspace id>/` instead, and Vite proxies `/w/<id>/api` to that workspace's own backend (from
`CAPE_DEMO_WORKSPACE_PORTS`, which the script sets); any other API path returns 404.

The demo uses a single shared session. Setup loads data and configures
session parameters; starting discovery replaces the shared run. A summary across all three tabs
shows the active dataset, model, run status, question progress, review count, and run/revision identifier.
Setup drafts are labelled separately. Tab links and browser Back/Forward switch workspaces without
reloading the page. Visited workspaces retain draft settings, selected File objects and their data
preview, unfinished answers, graph zoom, and tab scroll positions in memory. **Discard draft** in
Setup restores the active configuration without changing the shared session. Browser refresh still
starts a fresh page; files and drafts are not persisted to disk. Explicit activity links open the
current review for that pair, while plain tab navigation preserves an unfinished review.
All three tabs use the same demo password; Admin also needs the admin password, entered at `/admin` and kept for
the browser tab. The Admin link appears in the navigation only after it is unlocked.

A connection indicator distinguishes a current response from interrupted polling. **Retry connection**
fetches fresh state without reloading or discarding drafts. Overlapping background polls are suppressed,
and timed-out polls leave the last received state visible. Discovery and feedback updates show a shared
elapsed-time indicator across tabs. No estimated percentage or unreported backend stage is invented.


Admin groups metrics, the current posterior, activity history, and collapsed inference diagnostics.
**Display defaults** changes shared highlighting defaults without resetting posterior state; experts
can adjust their own view locally.
**Change setup** returns to the run configuration. Each activity entry links to the relationship's
current review in Expert, including entries that have since been superseded. These links use original
column identifiers and the run ID; stale or invalid links show a message instead of opening a pair
in another run. Navigating to a review does not submit or restore historical feedback.

When a Must hold submission would create a directed cycle, Expert highlights the full conflicting
path, including the proposed edge, and links to existing constraints on that path. This does not save
or modify feedback. `POST /api/feedback` preserves its HTTP 400 string `detail` and adds a `conflict`
object containing `path` (original variable identifiers, with the first node repeated at the end),
`run_id`, and `revision`. The UI only highlights conflicts for the current evidence revision. Other
inference failures return a plain error.

Setup's **Initial discovery** graph remains the original discovery snapshot. Expert and Admin show
the **Current graph probability distribution** (the posterior over graphs), updated by feedback.

The `highlighting` config block sets the minimum default context threshold through `min_link_probability`. The frontend also calibrates the starting threshold from the current posterior so the first view is aimed at about 10 linked variables and 20 links. The expert can adjust the threshold locally from the graph header during a run.

## Expert context graph

When the expert is asked about a possible direct causal link between two variables, the expert dashboard defaults to the **Question context** view. This view keeps the whole graph visible in the background, but highlights the question variables and the variables with a likely direct link into or out of either of them: their likely direct causes and direct effects.

The goal is to reduce visual overload without hiding the broader graph. Showing causes as well as effects gives the local neighbourhood an expert needs to judge a direct link, and it means a question about two outcome variables (with no likely effects of their own) still has context. The expert can switch to **Whole graph** to inspect the undimmed graph.

### Expert-facing explanation

The summary above the graph names the question variables, for example:

> Showing 7 variables that may directly affect, or be directly affected by, Sleep or Mood (9 possible direct links).

When nothing qualifies it says so instead of reporting zero counts:

> No other variable currently has a likely direct link to Sleep or Mood. Choose Whole graph to see every displayed link.

The highlights come from the model's current beliefs, so they should orient the expert, not replace expert judgment.

### Data used for highlighting

The frontend (`src/questionContext.js`) computes highlights from `state.marginals`, the posterior directed edge probability matrix returned by `/api/state`:

```text
P(A -> B) = state.marginals[A_index][B_index]
```

For every other variable `X` and each question variable `Q` (the query's `source` and `target`), it reads both directions, `P(Q -> X)` and `P(X -> Q)`.

### Question context

The expert dashboard includes a **Less context / More context** slider in the graph header. For each new query, the frontend chooses a starting threshold aiming for about 10 linked variables and 20 links while respecting `min_link_probability` as a floor. The slider range is trimmed to the query's positive link probabilities: the left edge is the strongest variable's link probability, and the right edge is the weakest positive one. The threshold is kept inside this range when beliefs change under an unchanged question (a manual review, or another expert's answer), so the view never empties because of an out-of-date threshold. Moving the slider does not reset posterior state or call the backend.

The slider is disabled, with the reason shown beside it, when it cannot change the view: no other variable has a positive link probability, only one does, or all of them tie.

### Highlight selection rules

The two question variables are always highlighted. A link between a question variable and another variable `X`, in either direction, is highlighted when its probability is at least the current threshold, and `X` is then highlighted too:

```text
P(source -> X), P(X -> source), P(target -> X) or P(X -> target) >= threshold
```

The 10-variable and 20-link values set the initial threshold only; they are not caps. Highlighted links are drawn strongly, sorted by probability. The full graph remains faintly visible behind them.
