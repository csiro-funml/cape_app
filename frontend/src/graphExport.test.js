import assert from "node:assert/strict";
import test from "node:test";
import { buildGraphExport, graphExportCsv, graphExportFilename, LINKED_ANSWER, representativeDagCsv, reverseAnswer } from "./graphExport.js";

function fixture() {
  return {
    run_id: "run-123", revision: 7, guided_round: 2, budget: 3, manual_count: 4,
    dataset: { id: "data", name: "Study.csv", samples: 40 }, discovery: { method: "arrowfm" },
    nodes: [
      { id: 0, name: "A", label: "Breastfeeding duration", x: 50, y: 100 },
      { id: 1, name: "B", label: "Early cognition", x: 280, y: 100 },
      { id: 2, name: "C", label: "Income", x: 150, y: 300 },
    ],
    marginals: [[0, .6, 0], [.2, 0, .6], [.6, .1, 0]],
    active_feedback: [], current_query: { source: "A", target: "B" },
    // These must never be mistaken for the current posterior or exported.
    map_edges: [{ source: "B", target: "A", probability: 1 }],
    config: { demo_password: "not-for-export" },
  };
}

const displayed = { type: "full", edges: [{ source: "B", target: "C", probability: .6 }], highlightEdges: [] };

test("all pairs and both directions survive display filtering; the initial graph is not exported", () => {
  const snapshot = buildGraphExport(fixture(), displayed);
  assert.equal(snapshot.probabilities.pairs.length, 3);
  assert.equal(snapshot.probabilities.filtered, false);
  const ab = snapshot.probabilities.pairs[0];
  assert.equal(ab.source, "A");
  assert.equal(ab.source_label, "Breastfeeding duration");
  assert.equal(ab.p_source_to_target, .6);
  assert.equal(ab.p_target_to_source, .2);
  assert.ok(Math.abs(ab.p_no_direct_link - .2) < 1e-12);
  assert.equal(snapshot.graph.edges.length, 1);
  assert.equal(snapshot.graph.nodes.length, 3); // Includes graph isolates.
  assert.equal(snapshot.graph.is_single_dag, false);
  assert.ok(!JSON.stringify(snapshot).includes("not-for-export"));
  assert.ok(!Object.hasOwn(snapshot, "map_edges"));
});

test("current-view exports omit neutral query guides and zero support, but retain actual manual-view links", () => {
  const state = fixture();
  const view = { ...displayed, edges: [{ source: "A", target: "B", probability: .6 }, { source: "B", target: "A", probability: 0 }] };
  assert.equal(buildGraphExport(state, view).graph.edges.length, 0);
  assert.equal(buildGraphExport(state, view, { questionGuide: false }).graph.edges.length, 1);
  state.active_feedback = [{ event_id: 1, source: "B", target: "A", answer: 1, mode: "hard" }];
  const required = buildGraphExport(state, view);
  assert.equal(required.graph.edges.length, 1);
  assert.equal(required.graph.edges[0].source, "A");
  assert.equal(required.graph.edges[0].target, "B");
  assert.equal(required.graph.edges[0].required_by_expert, true);
});

test("no-link and blocked-direction constraints stay annotations, with correct pair orientation", () => {
  const state = fixture();
  state.active_feedback = [
    { event_id: 2, source: "B", target: "A", answer: 3, mode: "hard" },
    { event_id: 3, source: "A", target: "C", answer: 2, mode: "hard" },
  ];
  const snapshot = buildGraphExport(state, { ...displayed, edges: [] });
  assert.deepEqual(snapshot.graph.edges, []);
  assert.equal(snapshot.probabilities.pairs[0].review_answer, "forbid_target_to_source");
  assert.equal(snapshot.probabilities.pairs[1].review_answer, "no_direct_link");
  assert.equal(snapshot.active_reviews[0].relationship, "forbid_source_to_target");
  assert.equal(snapshot.active_reviews[1].relationship, "no_direct_link");
});

test("cycles remain an explicitly labelled marginal overview rather than being silently changed into a DAG", () => {
  const state = fixture();
  const snapshot = buildGraphExport(state, { ...displayed, edges: [
    { source: "A", target: "B", probability: .6 },
    { source: "B", target: "C", probability: .6 },
    { source: "C", target: "A", probability: .6 },
  ] }, { questionGuide: false });
  assert.equal(snapshot.graph.edges.length, 3);
  assert.equal(snapshot.graph.is_single_dag, false);
});

test("a captured export keeps its original revision, labels, probabilities and reviews after session changes", () => {
  const state = fixture();
  state.active_feedback = [{ event_id: 4, source: "A", target: "B", answer: 0, mode: "soft" }];
  const snapshot = buildGraphExport(state, displayed, { exportedAt: "2026-10-06T12:00:00Z" });
  state.nodes[0].label = "Changed";
  state.marginals[0][1] = .9;
  state.active_feedback[0].answer = 1;
  state.revision = 8;
  assert.equal(snapshot.revision, 7);
  assert.equal(snapshot.graph.nodes[0].label, "Breastfeeding duration");
  assert.equal(snapshot.probabilities.pairs[0].p_source_to_target, .6);
  assert.equal(snapshot.active_reviews[0].answer, 0);
  const csv = graphExportCsv(snapshot);
  assert.match(csv, /"run-123","7","2026-10-06T12:00:00Z"/);
  assert.equal(csv.trim().split("\r\n").length, 4);
});

test("CSV labels are quoted and duplicate display labels retain distinct identifiers", () => {
  const state = fixture();
  state.nodes[0].label = '<script>alert("x")</script> & é\u0000';
  state.nodes[1].label = 'a, "quoted" label';
  state.nodes[2].label = '=1+2';
  state.dataset.name = '../../Study <script>.csv';
  const snapshot = buildGraphExport(state, displayed);
  const csv = graphExportCsv(snapshot);
  assert.ok(csv.includes('"a, ""quoted"" label"'));
  assert.ok(csv.includes('"\'=1+2"'));
  assert.ok(!graphExportFilename(snapshot, "json").includes("/"));
  state.nodes[1].label = state.nodes[0].label = "Outcome";
  const duplicate = buildGraphExport(state, displayed);
  assert.equal(duplicate.graph.nodes[0].display_label, "Outcome (A)");
  assert.equal(duplicate.graph.nodes[1].display_label, "Outcome (B)");
});

test("DAG CSV is a binary adjacency matrix that preserves isolates and empty graphs", () => {
  const snapshot = { kind: "cape_representative_dag", run_id: "run-123", revision: 9, dataset: { name: "Study.csv" },
    graph: { node_order: ["A", "B", "C"], adjacency: [[0, 1, 0], [0, 0, 0], [0, 0, 0]] } };
  const csv = representativeDagCsv(snapshot);
  assert.equal(csv, '\uFEFF"source / target","A","B","C"\r\n"A","0","1","0"\r\n"B","0","0","0"\r\n"C","0","0","0"\r\n');
  snapshot.graph.adjacency[0][1] = 0;
  assert.equal(representativeDagCsv(snapshot).trim().split("\r\n").length, 4);
  assert.match(graphExportFilename(snapshot, "csv"), /representative-dag-run-123-r9.csv$/);
  assert.notEqual(graphExportFilename(snapshot, "json"), graphExportFilename({ ...snapshot, kind: "cape_posterior_belief_snapshot" }, "json"));
});

test("a linked review of unknown direction keeps its meaning whichever way the pair is stored", () => {
  const state = fixture();
  state.active_feedback = [{ event_id: 5, source: "B", target: "A", answer: LINKED_ANSWER, mode: "soft" }];
  const snapshot = buildGraphExport(state, { ...displayed, edges: [] });
  assert.equal(snapshot.probabilities.pairs[0].review_answer, "linked_direction_unknown");
  assert.equal(snapshot.active_reviews[0].relationship, "linked_direction_unknown");
  assert.deepEqual([0, 1, 2, 3, 4, LINKED_ANSWER].map(reverseAnswer), [1, 0, 2, 4, 3, LINKED_ANSWER]);
});
