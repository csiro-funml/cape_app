import React, { useId, useMemo, useState } from "react";
import { METRICS, PLOT, metricPlot, snapshotLabel } from "./metricCharts.js";

const axisNumber = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 3 });

export default function MetricCharts({ state, onSelectSnapshot }) {
  const snapshots = state.metric_history;
  const [inspected, setInspected] = useState(null);
  const helpId = useId();
  const index = inspected == null ? snapshots.length - 1 : Math.min(inspected, snapshots.length - 1);
  return <section className="admin-metrics" aria-labelledby={`${helpId}-heading`}>
    <div className="metric-heading">
      <div><h2 id={`${helpId}-heading`}>Metrics over query rounds</h2>
        <p>Round 0 is the discovery baseline. Manual updates stay at the current round and use diamond markers.</p></div>
      <span className="metric-round-badge">Round {state.guided_round} / {state.budget}</span>
    </div>
    <p id={helpId} className="metric-help">Hover or tap a figure to inspect an update across all charts. With a chart focused, use ← / → to move through updates. Click a point or press Enter to open its activity.</p>
    <div className="metric-chart-grid">
      {METRICS.map((metric) => <MetricFigure key={metric.key} metric={metric} snapshots={snapshots}
        index={index} inspect={setInspected} helpId={helpId} onSelectSnapshot={onSelectSnapshot} />)}
    </div>
  </section>;
}

function MetricFigure({ metric, snapshots, index, inspect, helpId, onSelectSnapshot }) {
  const id = useId();
  const plot = useMemo(() => metricPlot(snapshots, metric), [snapshots, metric]);
  const snapshot = snapshots[index];
  const value = snapshot[metric.key];
  const formatted = Number.isFinite(value) ? value.toFixed(metric.digits) : metric.key === "current_eig" ? "—" : "n/a";
  const selected = plot.points[index];
  const missing = metric.key === "current_eig" ? "No next system question" : "No measurements yet";
  const label = `Round ${snapshot.guided_round} · ${snapshotLabel(snapshot)}`;

  function inspectPointer(event) {
    const svg = event.currentTarget;
    const position = new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
    let nearest = index, distance = Infinity;
    for (let i = 0; i < snapshots.length; i++) {
      // Use both coordinates to distinguish manual updates at the same round.
      const point = plot.points[i];
      const candidateDistance = Math.hypot(position.x - plot.x(snapshots[i].guided_round),
        point ? position.y - point.y : 0);
      if (candidateDistance <= distance) { distance = candidateDistance; nearest = i; }
    }
    inspect(nearest);
    return nearest;
  }

  function inspectKey(event) {
    let next;
    if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onSelectSnapshot?.(snapshot); return; }
    if (event.key === "ArrowLeft") next = Math.max(0, index - 1);
    else if (event.key === "ArrowRight") next = Math.min(snapshots.length - 1, index + 1);
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = snapshots.length - 1;
    else if (event.key === "Escape") { inspect(null); return; }
    else return;
    event.preventDefault();
    inspect(next);
  }

  return <figure className="metric-figure" data-metric={metric.key} style={{ "--metric-color": metric.color }}>
    <figcaption><h3 id={`${id}-heading`} title={metric.description}>{metric.label}</h3>
      <div className="metric-value">{formatted}</div>
    </figcaption>
    <svg className="metric-plot" viewBox={`0 0 ${PLOT.width} ${PLOT.height}`} role="img" tabIndex="0"
      aria-labelledby={`${id}-heading ${id}-description`} aria-describedby={helpId}
      aria-keyshortcuts="ArrowLeft ArrowRight Home End Enter Space" onKeyDown={inspectKey}
      onPointerMove={inspectPointer} onPointerDown={inspectPointer}
      onClick={(event) => onSelectSnapshot?.(snapshots[inspectPointer(event)])}
      onPointerLeave={(event) => { if (event.pointerType !== "touch") inspect(null); }} onBlur={() => inspect(null)}>
      <desc id={`${id}-description`}>{metric.description} {label}: {formatted}.</desc>
      {plot.hasData ? plot.yTicks.map((tick) => <g key={tick} className="metric-tick">
        <line x1={PLOT.left} x2={PLOT.right} y1={plot.y(tick)} y2={plot.y(tick)} />
        <text x={PLOT.left - 8} y={plot.y(tick) + 4} textAnchor="end">{axisNumber.format(tick)}</text>
      </g>) : null}
      <path className="metric-axis" d={`M${PLOT.left},${PLOT.top}V${PLOT.bottom}H${PLOT.right}`} />
      {plot.xTicks.map((round) => <g key={round} className="metric-tick">
        <line x1={plot.x(round)} x2={plot.x(round)} y1={PLOT.bottom} y2={PLOT.bottom + 4} />
        <text x={plot.x(round)} y={PLOT.bottom + 18} textAnchor="middle">{round}</text>
      </g>)}
      <text className="metric-axis-label" x={(PLOT.left + PLOT.right) / 2} y={PLOT.height - 5} textAnchor="middle">Query round</text>
      {plot.hasData ? <>
        <line className="metric-inspection-line" x1={plot.x(snapshot.guided_round)} x2={plot.x(snapshot.guided_round)} y1={PLOT.top} y2={PLOT.bottom} />
        <path className="metric-line" d={plot.path} />
        {plot.points.map((point, i) => point && (snapshots[i].selection_source === "manual"
          ? <rect key={i} className="metric-point manual" x={point.x - 3} y={point.y - 3} width="6" height="6" transform={`rotate(45 ${point.x} ${point.y})`} />
          : <circle key={i} className="metric-point" cx={point.x} cy={point.y} r="2.7" />))}
        {selected ? snapshot.selection_source === "manual"
          ? <rect className="metric-selected-point" x={selected.x - 4} y={selected.y - 4} width="8" height="8" transform={`rotate(45 ${selected.x} ${selected.y})`} />
          : <circle className="metric-selected-point" cx={selected.x} cy={selected.y} r="5" /> : null}
      </> : <text className="metric-empty" x={(PLOT.left + PLOT.right) / 2} y={(PLOT.top + PLOT.bottom) / 2} textAnchor="middle">{missing}</text>}
    </svg>
    <p className="metric-snapshot-label">{label}{!Number.isFinite(value) && plot.hasData ? <span>{missing}</span> : null}</p>
  </figure>;
}
