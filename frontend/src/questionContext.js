// The expert graph's "Question context" view: the two question variables plus the
// variables with a likely direct link into or out of either of them (their likely
// causes and effects). The threshold only changes which links are highlighted.
export const DEFAULT_MIN_LINK_PROBABILITY = 0.04;
export const DEFAULT_CONTEXT_NODE_TARGET = 10;
export const DEFAULT_CONTEXT_LINK_TARGET = 20;

export function edgeProbability(marginals, i, j) {
  const value = marginals?.[i]?.[j];
  return typeof value === "number" && Number.isFinite(value) ? value : 0;
}

export function isQueryPair(edge, query) {
  if (!query) return false;
  return (query.source === edge.source && query.target === edge.target) || (query.source === edge.target && query.target === edge.source);
}

// Every directed link between a question variable and another variable, with the
// other variable's index, so callers can score nodes and filter links alike.
function contextLinks(state) {
  if (!state.current_query || !Array.isArray(state.marginals)) return [];
  const nodes = state.nodes || [];
  const queryIds = [Number(state.current_query.i), Number(state.current_query.j)];
  const byId = new Map(nodes.map((node) => [Number(node.id), node]));
  const links = [];
  for (const node of nodes) {
    const other = Number(node.id);
    if (queryIds.includes(other)) continue;
    for (const queryId of queryIds) {
      const queryNode = byId.get(queryId);
      if (!queryNode) continue;
      links.push({ source: queryNode.name, target: node.name, i: queryId, j: other, other, probability: edgeProbability(state.marginals, queryId, other) });
      links.push({ source: node.name, target: queryNode.name, i: other, j: queryId, other, probability: edgeProbability(state.marginals, other, queryId) });
    }
  }
  return links;
}

function nodeScores(links) {
  const scores = new Map();
  for (const link of links) scores.set(link.other, Math.max(scores.get(link.other) ?? 0, link.probability));
  return [...scores.values()];
}

const positive = (scores) => scores.filter((score) => Number.isFinite(score) && score > 0);

export function contextThresholdRange(state) {
  const ranked = positive(nodeScores(contextLinks(state))).sort((a, b) => a - b);
  if (ranked.length === 0) return { min: 0, max: 1, variable: false, tied: false, count: 0 };
  const min = ranked[0];
  const max = ranked[ranked.length - 1];
  return { min, max, variable: min < max, tied: min === max, count: ranked.length };
}

// Why the Less/More context slider cannot change anything, or "" when it can.
export function contextSliderNote(range) {
  if (range.variable) return "";
  if (range.count === 0) return "No other variable has a likely direct link to these two, so there is no context to adjust.";
  if (range.count === 1) return "Only one other variable has a likely direct link to these two, so there is no context to adjust.";
  return "These variables have equal model support, so there is no context to adjust.";
}

export function clampThreshold(value, range) {
  return Math.max(range.min, Math.min(range.max, value));
}

function thresholdForTargetCount(scores, targetCount) {
  const ranked = positive(scores).sort((a, b) => b - a);
  if (ranked.length === 0) return 0;
  if (ranked.length <= targetCount) return ranked[ranked.length - 1];
  return ranked[Math.max(0, targetCount - 1)];
}

function configuredMinLinkProbability(state) {
  const value = state.highlighting?.min_link_probability;
  return typeof value === "number" && Number.isFinite(value) ? value : DEFAULT_MIN_LINK_PROBABILITY;
}

// Aim the first view at about 10 context variables and 20 links; these are not caps.
export function defaultContextThreshold(state) {
  const links = contextLinks(state);
  const calibrated = Math.max(
    thresholdForTargetCount(nodeScores(links), DEFAULT_CONTEXT_NODE_TARGET),
    thresholdForTargetCount(links.map((link) => link.probability), DEFAULT_CONTEXT_LINK_TARGET),
  );
  return clampThreshold(Math.max(configuredMinLinkProbability(state), calibrated), contextThresholdRange(state));
}

export function thresholdToSliderValue(threshold, range) {
  if (!range.variable) return 0;
  return (range.max - clampThreshold(threshold, range)) / (range.max - range.min);
}

export function sliderValueToThreshold(value, range) {
  if (!range.variable) return range.max;
  return clampThreshold(range.max - value * (range.max - range.min), range);
}

function contextGraph(state, requestedThreshold) {
  const links = contextLinks(state);
  // Beliefs can change under an unchanged question (manual reviews, other experts),
  // so keep the threshold inside the current range rather than hiding every link.
  const range = contextThresholdRange(state);
  const threshold = range.count ? clampThreshold(requestedThreshold, range) : requestedThreshold;
  const highlightEdges = links.filter((link) => link.probability > 0 && link.probability >= threshold)
    .map(({ other, ...edge }) => edge)
    .sort((a, b) => b.probability - a.probability);
  const highlightedNodeIds = new Set([Number(state.current_query.i), Number(state.current_query.j)]);
  for (const edge of highlightEdges) highlightedNodeIds.add(edge.i).add(edge.j);
  return { type: "context", nodes: state.nodes, edges: state.edges, highlightEdges, highlightedNodeIds };
}

export function graphDisplay(state, view, threshold = null, labelOf = (name) => name) {
  if (view !== "context" || !state.current_query || !Array.isArray(state.marginals)) {
    return { type: "full", nodes: state.nodes, edges: state.edges, highlightEdges: [], highlightedNodeIds: new Set(), summary: "" };
  }
  const context = contextGraph(state, threshold ?? defaultContextThreshold(state));
  const variables = context.highlightedNodeIds.size - 2;
  const links = context.highlightEdges.length;
  const pair = `${labelOf(state.current_query.source)} or ${labelOf(state.current_query.target)}`;
  const summary = variables > 0
    ? `Showing ${variables} ${variables === 1 ? "variable" : "variables"} that may directly affect, or be directly affected by, ${pair} (${links} possible direct ${links === 1 ? "link" : "links"}).`
    : `No other variable currently has a likely direct link to ${pair}. Choose Whole graph to see every displayed link.`;
  return { ...context, summary, empty: variables === 0 };
}
