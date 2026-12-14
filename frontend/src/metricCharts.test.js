import assert from "node:assert/strict";
import test from "node:test";
import { METRICS, metricPlot, roundTicks } from "./metricCharts.js";

const metric = (key) => METRICS.find((entry) => entry.key === key);

test("manual updates share query rounds without losing chronological points", () => {
  const snapshots = [
    { guided_round: 0, ess: 500 }, { guided_round: 1, ess: 320 },
    { guided_round: 1, ess: 400 }, { guided_round: 2, ess: 200 },
  ];
  const plot = metricPlot(snapshots, metric("ess"));
  assert.equal(plot.points[1].x, plot.points[2].x);
  assert.notEqual(plot.points[1].y, plot.points[2].y);
  assert.deepEqual(plot.points.map((point) => point.index), [0, 1, 2, 3]);
  assert.deepEqual(plot.xTicks, [0, 1, 2]);
});

test("unavailable metrics and completed-query EIG stay missing rather than zero", () => {
  const snapshots = [0.4, null, 0, 0.2, null].map((current_eig, i) => ({ guided_round: i, current_eig, ess: null }));
  const eig = metricPlot(snapshots, metric("current_eig"));
  assert.equal(eig.points[1], null);
  assert.equal(eig.points[2].value, 0);
  assert.equal(eig.points[4], null);
  assert.equal(eig.path.match(/M/g).length, 2); // No line bridges missing values.
  const ess = metricPlot(snapshots, metric("ess"));
  assert.equal(ess.hasData, false);
  assert.equal(ess.path, "");
});

test("round zero and flat zero series remain visible with finite coordinates", () => {
  const plot = metricPlot([{ guided_round: 0, manual_count: 0 }], metric("manual_count"));
  assert.equal(plot.hasData, true);
  assert.deepEqual(plot.xTicks, [0]);
  assert.ok(Number.isFinite(plot.points[0].x) && Number.isFinite(plot.points[0].y));
  assert.ok(plot.yTicks.every(Number.isInteger));
});

test("round ticks are integers and include both endpoints for short and long runs", () => {
  for (const round of [0, 1, 3, 9, 40, 1001]) {
    const ticks = roundTicks(round);
    assert.equal(ticks[0], 0);
    assert.equal(ticks.at(-1), round);
    assert.ok(ticks.every(Number.isInteger));
    assert.ok(ticks.length <= 5);
  }
});
