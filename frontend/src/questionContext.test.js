import assert from "node:assert/strict";
import test from "node:test";
import { contextSliderNote, contextThresholdRange, defaultContextThreshold, DEFAULT_MIN_LINK_PROBABILITY, graphDisplay, sliderValueToThreshold, thresholdToSliderValue } from "./questionContext.js";

// Nodes: 0=A and 1=B are the question pair; C, D and E are other variables.
function contextState(links, query = { i: 0, j: 1, source: "A", target: "B" }) {
  const names = ["A", "B", "C", "D", "E"];
  const marginals = names.map(() => names.map(() => 0));
  for (const [i, j, p] of links) marginals[i][j] = p;
  return { nodes: names.map((name, id) => ({ id, name })), edges: [], marginals, current_query: query };
}

const ids = (display) => [...display.highlightedNodeIds].sort();

test("context highlights likely causes as well as likely effects of either question variable", () => {
  const state = contextState([[0, 2, 0.6], [3, 1, 0.5], [4, 0, 0.01]]);
  const display = graphDisplay(state, "context", 0.3, (name) => `Label ${name}`);
  assert.deepEqual(ids(display), [0, 1, 2, 3]);
  assert.deepEqual(display.highlightEdges.map((edge) => [edge.source, edge.target]), [["A", "C"], ["D", "B"]]);
  assert.equal(display.summary, "Showing 2 variables that may directly affect, or be directly affected by, Label A or Label B (2 possible direct links).");
  assert.equal(display.empty, false);
});

test("a question pair with no likely links says so instead of showing zero counts", () => {
  const state = contextState([[2, 3, 0.9]]);
  const display = graphDisplay(state, "context", 0.2);
  assert.equal(display.empty, true);
  assert.match(display.summary, /^No other variable currently has a likely direct link to A or B\. Choose Whole graph/);
  assert.doesNotMatch(display.summary, /Showing 0/);
  const range = contextThresholdRange(state);
  assert.equal(range.count, 0);
  assert.match(contextSliderNote(range), /no context to adjust/);
});

test("a threshold left over from older beliefs is kept inside the current range", () => {
  // e.g. the threshold chosen for this question before a manual review weakened every link.
  const state = contextState([[0, 2, 0.2], [3, 0, 0.1]]);
  const display = graphDisplay(state, "context", 0.7);
  assert.deepEqual(ids(display), [0, 1, 2]);
});

test("the disabled slider always comes with a reason", () => {
  assert.equal(contextSliderNote(contextThresholdRange(contextState([[0, 2, 0.4], [3, 1, 0.2]]))), "");
  assert.match(contextSliderNote(contextThresholdRange(contextState([[0, 2, 0.4]]))), /^Only one other variable/);
  assert.match(contextSliderNote(contextThresholdRange(contextState([[0, 2, 0.4], [3, 1, 0.4]]))), /equal model support/);
});

test("the default threshold respects the configured floor and the slider round-trips", () => {
  const state = contextState([[0, 2, 0.9], [2, 1, 0.5], [0, 3, 0.03], [4, 1, 0.02]]);
  assert.equal(defaultContextThreshold(state), DEFAULT_MIN_LINK_PROBABILITY);
  assert.equal(defaultContextThreshold({ ...state, highlighting: { min_link_probability: 0.6 } }), 0.6);
  const range = contextThresholdRange(state);
  const close = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-12, `${actual} != ${expected}`);
  close(sliderValueToThreshold(thresholdToSliderValue(0.5, range), range), 0.5);
  close(sliderValueToThreshold(0, range), range.max);
  close(sliderValueToThreshold(1, range), range.min);
});

test("the whole-graph view and states without a question are unfiltered", () => {
  const state = contextState([[0, 2, 0.6]]);
  assert.equal(graphDisplay(state, "full").type, "full");
  assert.equal(graphDisplay({ ...state, current_query: null }, "context").type, "full");
});
