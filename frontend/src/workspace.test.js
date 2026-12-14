import assert from "node:assert/strict";
import test from "node:test";
import { readReviewLink, reviewLink, runStatus, visibleSessionFields, workspaceBase, workspaceRoute, matchesActivity, sessionReviews, graphBounds, discoveryProgressText, uncertaintyChange, uncertaintySinceDiscovery, formatPercent, budgetSummary, twoStepAnswer, revealedEdges, REVEAL_FRAMES, shortLabel, MAX_NODE_LABEL } from "./workspace.js";

test("activity links round-trip original identifiers including URL punctuation and Unicode", () => {
  const state = { run_id: "run-123", nodes: [{ name: "A & B /? +" }, { name: "測定 #2" }] };
  const path = reviewLink(state.run_id, state.nodes[0].name, state.nodes[1].name);
  assert.ok(path.startsWith("/expert?"));
  assert.deepEqual(readReviewLink(new URL(path, "https://local.test").search, state), {
    pair: state.nodes.map((node) => node.name), error: "",
  });
});

test("old-run links are rejected even if the replacement dataset uses the same names", () => {
  const state = { run_id: "new-run", nodes: [{ name: "a" }, { name: "b" }] };
  const result = readReviewLink("?run_id=old-run&source=a&target=b", state);
  assert.equal(result.pair, null);
  assert.match(result.error, /earlier run/);
});

test("incomplete, unknown and self-pair links never open a review", () => {
  const state = { run_id: "run", nodes: [{ name: "a" }, { name: "b" }] };
  for (const query of ["?source=a&target=b", "?run_id=run&source=a", "?run_id=run&source=a&target=missing", "?run_id=run&source=a&target=a"]) {
    const result = readReviewLink(query, state);
    assert.equal(result.pair, null);
    assert.ok(result.error);
  }
  assert.deepEqual(readReviewLink("", state), { pair: null, error: "" });
});

test("Arrow settings exclude bootstrap-only draft fields while retaining shared inference settings", () => {
  const fields = ["particles", "seed", "max_parents", "ridge", "bootstrap_n", "corr_screen_k", "budget", "beta_edge"].map((key) => ({ key }));
  assert.deepEqual(visibleSessionFields(fields, "arrowfm").map((f) => f.key), ["particles", "seed", "budget", "beta_edge"]);
  assert.deepEqual(visibleSessionFields(fields, "linear"), fields);
  assert.equal(fields.length, 8);
});

test("run summary separates not-started, running, updating, and completed states", () => {
  const state = { run_started: false, current_query: {} };
  assert.equal(runStatus(state), "Not started");
  assert.equal(runStatus(state, { resetting: true }), "Preparing run");
  state.run_started = true;
  assert.equal(runStatus(state), "Review in progress");
  assert.equal(runStatus(state, { processingFeedback: true }), "Updating the graph");
  state.current_query = null;
  assert.equal(runStatus(state), "Guided review complete");
});

test("workspace routes preserve review identifiers and normalize tab names", () => {
  assert.deepEqual(workspaceRoute("https://local.test/admin/?filter=all"), { view: "admin", path: "/admin", search: "?filter=all", href: "/admin/?filter=all" });
  assert.equal(workspaceRoute("https://local.test/setup").view, "setup");
  assert.equal(workspaceRoute("https://local.test/expert?source=a%26b").search, "?source=a%26b");
  assert.equal(workspaceRoute("https://local.test/").view, "expert");
  assert.equal(workspaceRoute("https://local.test/").path, "/");
});

test("workspace routes read the tab after a /w/<id> prefix and keep the prefix in links", () => {
  assert.equal(workspaceBase("/w/3f9a1c2b/setup"), "/w/3f9a1c2b");
  assert.equal(workspaceBase("/w/3f9a1c2b"), "/w/3f9a1c2b");
  assert.equal(workspaceBase("/setup"), "");
  assert.equal(workspaceBase("/w/"), "");
  assert.deepEqual(workspaceRoute("https://local.test/w/3f9a1c2b/admin/?filter=all"),
    { view: "admin", path: "/admin", search: "?filter=all", href: "/w/3f9a1c2b/admin/?filter=all" });
  assert.equal(workspaceRoute("https://local.test/w/3f9a1c2b/setup").view, "setup");
  assert.equal(workspaceRoute("https://local.test/w/3f9a1c2b").path, "/");
});

test("activity filters distinguish removals and skips from active evidence events", () => {
  const history = [
    { event_id: 1, answer: 0, mode: "soft", action: "set" },
    { event_id: 2, answer: 2, mode: "hard", action: "set" },
    { event_id: 3, answer: -1, mode: "soft", action: "set" },
    { event_id: 4, answer: 1, mode: "soft", action: "set", supersedes: 1 },
    { event_id: 5, answer: null, mode: "hard", action: "remove", supersedes: 2 },
  ];
  const ids = (filter) => history.filter((item) => matchesActivity(item, filter)).map((item) => item.event_id);
  assert.deepEqual(ids("all"), [1, 2, 3, 4, 5]);
  assert.deepEqual(ids("suggestions"), [1, 4]);
  assert.deepEqual(ids("constraints"), [2]);
  assert.deepEqual(ids("skips"), [3]);
  assert.deepEqual(ids("revisions"), [4]);
  assert.deepEqual(ids("removals"), [5]);
});

test("skipped-pair completion uses each pair's latest event and respects reverse orientation", () => {
  const skip = { source: "a", target: "b", answer: -1, event_id: 1 };
  const answer = { source: "b", target: "a", answer: 0, event_id: 2 };
  assert.deepEqual(sessionReviews({ history: [skip], active_feedback: [] }), [skip]);
  assert.deepEqual(sessionReviews({ history: [skip, answer], active_feedback: [answer] }), [answer]);
  assert.deepEqual(sessionReviews({ history: [skip, answer, { ...answer, event_id: 3, answer: null, action: "remove" }], active_feedback: [] }), []);
});

test("fit bounds contain both selected variables and leave room for their labels", () => {
  const nodes = [{ name: "a", x: -200, y: 400 }, { name: "b", x: 100, y: 50 }];
  const bounds = graphBounds(nodes, 100);
  assert.deepEqual(bounds, { x: -300, y: -50, width: 500, height: 550 });
  assert.equal(graphBounds([{ x: 0, y: 0 }], 0).width, 180);
  assert.ok(graphBounds([]).height > 0);
});

test("discovery progress shows the reported stage and counts only when the backend has them", () => {
  assert.equal(discoveryProgressText(null), "");
  assert.equal(discoveryProgressText({ stage: "Running ArrowFM on the data", completed: null, total: null }), "Running ArrowFM on the data");
  assert.equal(discoveryProgressText({ stage: "Fitting candidate graphs to the data", completed: 230, total: 500 }),
    "Fitting candidate graphs to the data · 230 of 500");
});

test("answer effects compare uncertain links and overall uncertainty, and stay silent without data", () => {
  assert.equal(uncertaintyChange({}, { uncertain_links: 3 }), null);
  assert.deepEqual(uncertaintyChange({ uncertain_links: 116, link_uncertainty: 0.354 }, { uncertain_links: 110, link_uncertainty: 0.33 }),
    { links: [116, 110], level: [0.354, 0.33] });
  assert.equal(formatPercent(0.354), "35%");
});

test("uncertainty since discovery is relative to the discovery baseline", () => {
  const state = { metric_history: [{ link_uncertainty: 0.4, uncertain_links: 120 }], metrics: { link_uncertainty: 0.3, uncertain_links: 90 } };
  assert.ok(Math.abs(uncertaintySinceDiscovery(state).reduction - 0.25) < 1e-12);
  assert.equal(uncertaintySinceDiscovery({ metric_history: [], metrics: {} }), null);
  assert.equal(uncertaintySinceDiscovery({ metric_history: [{ link_uncertainty: 0 }], metrics: { link_uncertainty: 0 } }).reduction, 0);
});

test("the budget counts system questions and is reported separately from unreviewed pairs", () => {
  const nodes = Array.from({ length: 33 }, (_, id) => ({ id, name: `v${id}` }));
  const state = { budget: 40, guided_round: 40, nodes, active_feedback: Array.from({ length: 36 }, () => ({})) };
  assert.deepEqual(budgetSummary(state), { budget: 40, used: 40, left: 0, exhausted: true, pairs: 528, reviewed: 36, unreviewed: 492 });
  assert.deepEqual(budgetSummary({ ...state, guided_round: 12 }), { budget: 40, used: 12, left: 28, exhausted: false, pairs: 528, reviewed: 36, unreviewed: 492 });
});

test("the two-step question maps to the saved answer only once it is complete", () => {
  assert.equal(twoStepAnswer(null, null), null);
  assert.equal(twoStepAnswer("no", null), 2);
  assert.equal(twoStepAnswer("unsure", null), -1);
  assert.equal(twoStepAnswer("yes", null), null);
  assert.equal(twoStepAnswer("yes", 0), 0);
  assert.equal(twoStepAnswer("yes", 1), 1);
  assert.equal(twoStepAnswer("yes", "unsure"), 5);
  assert.equal(twoStepAnswer("no", 0), 2);  // a direction picked before changing step 1 is ignored
});

test("the discovery graph is revealed from empty to complete, strongest links first", () => {
  const edges = [0.2, 0.9, 0.5, 0.7].map((probability, index) => ({ source: `s${index}`, target: "t", probability }));
  assert.deepEqual(revealedEdges(edges, 0), []);
  assert.deepEqual(revealedEdges(edges, 1).map((edge) => edge.probability), [0.9]);
  assert.deepEqual(revealedEdges(edges, REVEAL_FRAMES).map((edge) => edge.probability), [0.9, 0.7, 0.5, 0.2]);
  assert.equal(revealedEdges(edges, REVEAL_FRAMES + 5).length, 4);
});

test("long graph labels are shortened with an ellipsis and short ones are untouched", () => {
  assert.equal(shortLabel("G3"), "G3");
  assert.equal(shortLabel("x".repeat(MAX_NODE_LABEL)), "x".repeat(MAX_NODE_LABEL));
  const shortened = shortLabel("Weekly study time outside school hours");
  assert.equal(shortened.length, MAX_NODE_LABEL);
  assert.ok(shortened.endsWith("…"));
});
