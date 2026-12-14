export const METRICS = [
  { key: "ess", label: "ESS", digits: 0, color: "#2563eb", description: "Effective sample size after weighting, resampling and exploration." },
  { key: "uncertain_links", label: "Uncertain links", digits: 0, integer: true, color: "#be185d", description: "Variable pairs where no relationship (either direction or no direct link) has reached the confidence level shown to experts." },
  { key: "avg_pred_entropy", label: "Entropy", digits: 3, color: "#7c3aed", description: "Mean predictive answer entropy over the remaining screened pairs." },
  { key: "current_eig", label: "Current EIG", digits: 3, color: "#0f766e", description: "Expected information gain of the next system question at this snapshot. Empty when no question remains." },
  { key: "manual_count", label: "Volunteered / revisions", digits: 0, integer: true, color: "#b45309", description: "Cumulative manual submissions, revisions and removals." },
  { key: "active_judgments", label: "Active judgments", digits: 0, integer: true, color: "#7c3aed", description: "Active pair judgments, including suggestions and must-hold constraints." },
];

export const PLOT = { width: 320, height: 160, left: 46, right: 306, top: 12, bottom: 117 };

export function roundTicks(maximum) {
  if (maximum === 0) return [0];
  const step = Math.max(1, Math.ceil(maximum / 4));
  const ticks = [];
  for (let round = 0; round < maximum; round += step) ticks.push(round);
  ticks.push(maximum);
  // Avoid adjacent endpoint labels when the final interval is much shorter.
  if (ticks.length > 2 && maximum - ticks.at(-2) < step / 2) ticks.splice(-2, 1);
  return ticks;
}

export function metricPlot(snapshots, metric) {
  const values = snapshots.map((snapshot) => snapshot[metric.key]).filter(Number.isFinite);
  const maxRound = Math.max(0, ...snapshots.map((snapshot) => snapshot.guided_round));
  const largest = Math.max(0, ...values);
  const rawStep = (largest || 1) / 3;
  const magnitude = 10 ** Math.floor(Math.log10(rawStep));
  const step = Math.max(metric.integer ? 1 : 0,
    [1, 2, 5, 10].find((multiple) => multiple * magnitude >= rawStep) * magnitude);
  const upper = metric.max ?? Math.ceil((largest || 1) / step) * step;
  const yTicks = metric.max ? [0, upper / 2, upper]
    : Array.from({ length: Math.round(upper / step) + 1 }, (_, index) => index * step);
  const x = (round) => PLOT.left + round / Math.max(1, maxRound) * (PLOT.right - PLOT.left);
  const y = (value) => PLOT.bottom - value / upper * (PLOT.bottom - PLOT.top);
  let path = "", connected = false;
  const points = snapshots.map((snapshot, index) => {
    const value = snapshot[metric.key];
    if (!Number.isFinite(value)) { connected = false; return null; }
    const point = { index, x: x(snapshot.guided_round), y: y(value), value };
    path += `${connected ? "L" : "M"}${point.x},${point.y} `;
    connected = true;
    return point;
  });
  return { points, path, x, y, yTicks, xTicks: roundTicks(maxRound), hasData: values.length > 0 };
}

export function snapshotLabel(snapshot) {
  if (snapshot.selection_source === "initial") return "Discovery baseline";
  if (snapshot.selection_source === "manual") return `Manual update ${snapshot.manual_count}`;
  if (snapshot.selection_source === "current") return "Current snapshot";
  return snapshot.skipped ? "System question skipped" : "System question answered";
}
