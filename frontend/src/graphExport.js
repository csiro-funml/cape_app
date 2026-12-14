const pairKey = (a, b) => JSON.stringify([a, b].sort());
const probability = (value) => Number.isFinite(value) ? Math.max(0, Math.min(1, value)) : 0;
// Review answers: 0/1 a direction, 2 no direct link, 3/4 a blocked direction, 5 linked with unknown direction.
export const LINKED_ANSWER = 5;
const answerNames = ["source_to_target", "target_to_source", "no_direct_link", "forbid_source_to_target", "forbid_target_to_source", "linked_direction_unknown"];

// The same review seen from the other side of the pair: directions swap, symmetric answers stay.
export function reverseAnswer(answer) {
  return answer === 0 || answer === 1 ? 1 - answer : answer === 3 || answer === 4 ? 7 - answer : answer;
}

// Export an explicit public schema, rather than copying session state (which also
// contains the initial graph and administrator diagnostics).
export function buildGraphExport(state, displayed, { contextThreshold = null, questionGuide = true, exportedAt = new Date().toISOString() } = {}) {
  const labelCounts = new Map();
  for (const node of state.nodes) labelCounts.set(node.label || node.name, (labelCounts.get(node.label || node.name) || 0) + 1);
  const nodes = state.nodes.map((node) => ({
    id: node.name, label: node.label || node.name,
    display_label: labelCounts.get(node.label || node.name) > 1 ? `${node.label || node.name} (${node.name})` : node.label || node.name,
    description: node.description || "", x: node.x, y: node.y,
    context: displayed.type === "context" && displayed.highlightedNodeIds?.has(Number(node.id)),
  }));
  const activeReviews = (state.active_feedback || []).map((item) => ({
    event_id: item.event_id, source: item.source, target: item.target,
    answer: item.answer, relationship: answerNames[item.answer], mode: item.mode || "soft", origin: item.selection_source,
  }));
  const reviews = new Map(activeReviews.map((item) => [pairKey(item.source, item.target), item]));
  const pairs = [];
  for (let i = 0; i < state.nodes.length; i++) for (let j = i + 1; j < state.nodes.length; j++) {
    const a = state.nodes[i], b = state.nodes[j];
    const forward = probability(state.marginals?.[a.id]?.[b.id]);
    const reverse = probability(state.marginals?.[b.id]?.[a.id]);
    const review = reviews.get(pairKey(a.name, b.name));
    const answer = !review || review.source === a.name ? review?.answer : reverseAnswer(review.answer);
    pairs.push({ source: a.name, source_label: nodes[i].label, target: b.name, target_label: nodes[j].label,
      p_source_to_target: forward, p_target_to_source: reverse, p_no_direct_link: probability(1 - forward - reverse),
      review_mode: review?.mode || "", review_answer: answer == null ? "" : answerNames[answer], review_event_id: review?.event_id ?? "" });
  }
  const edges = new Map();
  const query = questionGuide ? state.current_query : null;
  for (const edge of [...displayed.edges, ...(displayed.highlightEdges || [])]) {
    // A system question is drawn as a neutral guide on the canvas. Never turn
    // that guide (or an injected zero-probability query edge) into an exported link.
    if (query && pairKey(edge.source, edge.target) === pairKey(query.source, query.target)) continue;
    if (!(edge.probability > 0)) continue;
    edges.set(JSON.stringify([edge.source, edge.target]), {
      source: edge.source, target: edge.target, probability: probability(edge.probability),
      context: displayed.highlightEdges?.some((highlight) => highlight.source === edge.source && highlight.target === edge.target) || false,
      required_by_expert: false,
    });
  }
  for (const review of activeReviews.filter((item) => item.mode === "hard" && item.answer < 2)) {
    const source = review.answer === 0 ? review.source : review.target;
    const target = review.answer === 0 ? review.target : review.source;
    const sourceNode = state.nodes.find((node) => node.name === source), targetNode = state.nodes.find((node) => node.name === target);
    edges.set(JSON.stringify([source, target]), { source, target,
      probability: probability(state.marginals?.[sourceNode.id]?.[targetNode.id]), context: false, required_by_expert: true });
  }
  return {
    schema_version: 1, kind: "cape_posterior_belief_snapshot", exported_at: exportedAt,
    run_id: state.run_id, revision: state.revision,
    dataset: { id: state.dataset?.id, name: state.dataset?.name, observations: state.dataset?.samples, variables: state.nodes.length },
    discovery_method: state.discovery?.method,
    counts: { guided_round: state.guided_round, guided_budget: state.budget, manual_updates: state.manual_count },
    graph: { kind: "displayed_posterior_overview", view: displayed.type, is_single_dag: false,
      context_threshold: displayed.type === "context" ? contextThreshold : null,
      question_pair: query ? [query.source, query.target] : null,
      notes: "Display-filtered marginal probabilities, not one inferred DAG. Question and selection guides are omitted. Required links are included; other constraints are annotations. Missing displayed links do not imply no direct relationship.",
      nodes, edges: [...edges.values()] },
    probabilities: { kind: "posterior_structural_marginals", filtered: false,
      notes: "One row per unordered pair, including zero probabilities. Values incorporate active expert evidence and constraints; they are not causal effect sizes or probabilities of an expert answer.", pairs },
    active_reviews: activeReviews,
  };
}

function csvCell(value) {
  let text = String(value ?? "");
  // Quoting alone does not prevent spreadsheet formulas in uploaded identifiers.
  if (typeof value === "string" && /^[\s]*[=+@-]/.test(text)) text = `'${text}`;
  return `"${text.replaceAll('"', '""')}"`;
}

export function graphExportCsv(snapshot) {
  const columns = ["run_id", "revision", "exported_at", "source", "source_label", "target", "target_label", "p_source_to_target", "p_target_to_source", "p_no_direct_link", "review_mode", "review_answer", "review_event_id"];
  const rows = snapshot.probabilities.pairs.map((pair) => ({ run_id: snapshot.run_id, revision: snapshot.revision, exported_at: snapshot.exported_at, ...pair }));
  return "\uFEFF" + [columns, ...rows.map((row) => columns.map((column) => row[column]))].map((row) => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
}

export function representativeDagCsv(snapshot) {
  const order = snapshot.graph.node_order;
  const rows = [["source / target", ...order], ...order.map((name, index) => [name, ...snapshot.graph.adjacency[index]])];
  return "\uFEFF" + rows.map((row) => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
}

export function graphExportFilename(snapshot, extension) {
  const name = (snapshot.dataset.name || "graph").replace(/[^\p{L}\p{N}_.-]/gu, "_").slice(0, 70);
  const kind = snapshot.kind === "cape_representative_dag" ? "representative-dag" : "beliefs";
  return `cape-${name}-${kind}-${String(snapshot.run_id).slice(0, 8)}-r${snapshot.revision}.${extension}`;
}

export function downloadGraphFile(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url; link.download = filename;
  document.body.append(link); link.click(); link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 30000);
}
