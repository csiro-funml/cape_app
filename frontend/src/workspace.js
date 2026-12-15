import { LINKED_ANSWER } from "./graphExport.js";
import { edgeProbability } from "./questionContext.js";

export const SETTING_GROUPS = [
  { id: "inference", label: "Posterior inference", description: "Particle sampling, resampling, exploration, and reproducibility.",
    fields: ["particles", "ess_threshold", "rejuvenate_steps", "seed"] },
  { id: "evidence", label: "Expert evidence", description: "How suggestions affect posterior beliefs. Must-hold reviews remain hard constraints.",
    fields: ["beta_edge", "beta_dir"] },
  { id: "questions", label: "Question selection", description: "Only system answers and skips use the budget. Manual reviews remain available.",
    fields: ["budget", "screen_k"] },
];

export function reviewLink(runId, source, target) {
  return `/expert?${new URLSearchParams({ run_id: runId, source, target })}`;
}

export function readReviewLink(search, state) {
  const params = new URLSearchParams(search);
  if (!["run_id", "source", "target"].some((key) => params.has(key))) return { pair: null, error: "" };
  const source = params.get("source"), target = params.get("target"), runId = params.get("run_id");
  if (!runId || !source || !target) return { pair: null, error: "This review link is incomplete. Select a relationship in the current graph." };
  if (runId !== state.run_id) return { pair: null, error: "This activity belongs to an earlier run. Select a relationship in the current graph." };
  const names = new Set(state.nodes.map((node) => node.name));
  if (source === target || !names.has(source) || !names.has(target)) return { pair: null, error: "This relationship is unavailable. Select two variables in the current graph." };
  return { pair: [source, target], error: "" };
}

export function runStatus(state, { resetting = false, processingFeedback = false } = {}) {
  if (resetting) return "Preparing run";
  if (!state.run_started) return "Not started";
  if (processingFeedback) return "Updating the graph";
  return state.current_query ? "Review in progress" : "Guided review complete";
}

// The backend reports discovery stages (and particle counts where it has them); nothing is estimated here.
// start_multi_demo.sh serves each user's own backend under /w/<workspace id>/; otherwise there is no prefix.
export function workspaceBase(pathname) {
  return pathname.match(/^\/w\/[^/]+/)?.[0] ?? "";
}

export function workspaceRoute(href) {
  const url = new URL(href);
  const path = url.pathname.slice(workspaceBase(url.pathname).length).replace(/\/+$/, "") || "/";
  return { view: path === "/setup" ? "setup" : path === "/admin" ? "admin" : "expert",
    path, search: url.search, href: url.pathname + url.search + url.hash };
}

export const ACTIVITY_FILTERS = [["all", "All activity"], ["suggestions", "Suggestions"],
  ["constraints", "Constraints"], ["skips", "Skips"], ["revisions", "Revisions"], ["removals", "Removals"]];

export function matchesActivity(item, filter) {
  if (filter === "all") return true;
  if (filter === "removals") return item.action === "remove";
  if (filter === "skips") return item.answer === -1;
  if (filter === "revisions") return Boolean(item.supersedes) && item.action !== "remove";
  if (item.action === "remove" || item.answer === -1) return false;
  return filter === "constraints" ? item.mode === "hard" : filter === "suggestions" && item.mode !== "hard";
}

export function sessionReviews(state) {
  const active = state.active_feedback || [];
  const key = (item) => JSON.stringify([item.source, item.target].sort());
  const occupied = new Set(active.map(key));
  const latest = new Map();
  for (const item of state.history || []) latest.set(key(item), item);
  return [...active, ...[...latest.values()].filter((item) => item.answer === -1 && !occupied.has(key(item)))]
    .sort((a, b) => b.event_id - a.event_id);
}

export function graphBounds(nodes, padding = 90) {
  const xs = nodes.map((node) => node.x), ys = nodes.map((node) => node.y);
  if (!nodes.length) return { x: 0, y: 0, width: 500, height: 420 };
  const x = Math.min(...xs) - padding, y = Math.min(...ys) - padding;
  return { x, y, width: Math.max(180, Math.max(...xs) - x + padding),
    height: Math.max(160, Math.max(...ys) - y + padding) };
}

// How the model's overall uncertainty moved between two metric snapshots; null when unknown.
export function uncertaintyChange(before, after) {
  if (before?.uncertain_links == null || after?.uncertain_links == null) return null;
  return { links: [before.uncertain_links, after.uncertain_links], level: [before.link_uncertainty, after.link_uncertainty] };
}

// How far a link's probability must move to count as changed by an answer. Reweighting the candidate graphs
// shifts most links by a point or two, so a smaller cut would mark nearly every link.
export const CHANGED_LINK_THRESHOLD = 0.05;

// Variable pairs whose link probability, in either direction, moved by more than CHANGED_LINK_THRESHOLD.
export function changedLinks(nodes, before, after) {
  const changed = [];
  for (const a of nodes) for (const b of nodes) {
    if (a.id < b.id && [[a.id, b.id], [b.id, a.id]].some(([i, j]) =>
      Math.abs(edgeProbability(before, i, j) - edgeProbability(after, i, j)) > CHANGED_LINK_THRESHOLD)) changed.push([a.name, b.name]);
  }
  return changed;
}

export function formatPercent(value) {
  return `${Math.round(100 * value)}%`;
}

// Change in overall uncertainty since discovery, relative to its level then.
export function uncertaintySinceDiscovery(state) {
  const baseline = state.metric_history?.[0], current = state.metrics;
  if (baseline?.link_uncertainty == null || current?.link_uncertainty == null) return null;
  return { baseline, current, reduction: baseline.link_uncertainty > 0 ? 1 - current.link_uncertainty / baseline.link_uncertainty : 0 };
}

// The system question budget against the number of variable pairs, which it does not cover.
export function budgetSummary(state) {
  const budget = state.budget ?? 0;
  const used = Math.min(state.guided_round ?? 0, budget);
  const d = state.nodes?.length ?? 0;
  const pairs = d * (d - 1) / 2;
  const reviewed = state.active_feedback?.length ?? 0;
  return { budget, used, left: budget - used, exhausted: used >= budget, pairs, reviewed, unreviewed: Math.max(0, pairs - reviewed) };
}

// A system question is asked in two steps: is there a direct link, and only if so, which way it goes.
// Returns the answer code to save (see graphExport.js), or null until the answer is complete.
export function twoStepAnswer(link, direction) {
  if (link === "no") return 2;
  if (link === "unsure") return -1;
  if (link !== "yes" || direction === null) return null;
  return direction === "unsure" ? LINKED_ANSWER : direction;
}

// The initial discovery graph is revealed strongest link first, in about REVEAL_FRAMES steps.
export const REVEAL_FRAMES = 30;

export function revealedEdges(edges, frame) {
  const ranked = [...edges].sort((a, b) => b.probability - a.probability);
  return ranked.slice(0, Math.ceil((ranked.length * Math.min(frame, REVEAL_FRAMES)) / REVEAL_FRAMES));
}

// Long variable labels are shortened on the graph; the full label stays in the node's tooltip and title.
export const MAX_NODE_LABEL = 18;

export function shortLabel(label) {
  return label.length > MAX_NODE_LABEL ? `${label.slice(0, MAX_NODE_LABEL - 1).trimEnd()}…` : label;
}
