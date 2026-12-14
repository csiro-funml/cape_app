from __future__ import annotations

import copy
import threading
import time
from dataclasses import asdict
from datetime import datetime, timezone
from collections.abc import Callable
from functools import wraps
from typing import Any
from uuid import uuid4

import numpy as np

from demo_app_backend.bootstrap_prior import BootstrapDiscovery, make_q0_particles_bootstrap
from demo_app_backend.cape.particle_posterior import ParticlePosterior
from demo_app_backend.cape.questions import most_informative_pair, screen_pairs_uncertain
from demo_app_backend.cape.utils import entropy_categorical, ess
from demo_app_backend.config import DemoConfig
from demo_app_backend.constraints import conditioned_particles, constraint_mask, validate_constraints
from demo_app_backend.datasets import DatasetBundle
from demo_app_backend.exploration import LINKED, ExpertHistoryLikelihood, explore
from demo_app_backend.layout import EDGE_THRESHOLD, GRAPH_HEIGHT, GRAPH_WIDTH, compute_layout
from demo_app_backend.map_dag import compute_map_dag
from demo_app_backend.representative_dag import posterior_medoid
from demo_app_backend.uncertainty import UNCERTAIN_LINK_CONFIDENCE, link_uncertainty, uncertain_pairs


LABELS = {
    0: "i_to_j",
    1: "j_to_i",
    2: "none",
    3: "forbid_i_to_j",
    4: "forbid_j_to_i",
    LINKED: "linked",
    -1: "skip",
}
SOFT_ANSWERS = (0, 1, 2, LINKED)
NO_DATA_MESSAGE = "Upload a CSV in Setup to start a run."


def _json_float(value: float) -> float:
    if not np.isfinite(value):
        return 0.0
    return float(value)


def _synchronized(method):
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


class StaleFeedbackError(ValueError):
    """The shared run changed or an idempotency key was reused."""


class DiscoveryInProgressError(RuntimeError):
    """Another request is already building a new run."""


# Live-session bookkeeping that a replacement run or a feedback fork must not overwrite.
_LIVE_ONLY = ("_lock", "_discovery_lock", "discovery_progress")


def _ignore_progress(stage: str, completed: int | None = None, total: int | None = None) -> None:
    pass


class CapeDemoSession:
    def __init__(
        self,
        config: DemoConfig | None = None,
        bundle: DatasetBundle | None = None,
        progress: Callable[..., None] = _ignore_progress,
    ):
        self.config = config or DemoConfig()
        self._lock = threading.RLock()
        # Held while a replacement run is built, so only one discovery runs at a time.
        self._discovery_lock = threading.Lock()
        self.discovery_progress: dict[str, Any] | None = None
        self.run_id = uuid4().hex
        # Without data there is no run yet: Setup's first upload starts one, and Expert waits until then.
        self.bundle = bundle
        if bundle is not None:
            self._initialize_run(progress)

    def _initialize_run(self, progress: Callable[..., None] = _ignore_progress) -> None:
        # The seed's first child stream, so a seed in an existing event log still reproduces its run.
        self.rng = np.random.default_rng(np.random.SeedSequence(self.config.seed).spawn(1)[0])
        self.orders = None
        self.revision = 0
        self.guided_round = 0
        self.manual_count = 0
        self.active_feedback: dict[tuple[int, int], dict[str, Any]] = {}
        self._requests: dict[str, tuple[tuple, dict]] = {}
        self.last_inference = None
        if self.config.discovery_method == "arrowfm":
            from demo_app_backend.arrowfm_prior import make_q0_particles_arrowfm

            progress("Running ArrowFM on the data")
            arrowfm_result = make_q0_particles_arrowfm(self.bundle.X, S=self.config.particles, seed=self.config.seed)
            particles = arrowfm_result.particles
            self.discovery = arrowfm_result.discovery
            self.orders = [order.copy() for order in arrowfm_result.orders]
        else:
            particles = make_q0_particles_bootstrap(
                self.bundle.X,
                S=self.config.particles,
                seed=self.config.seed,
                bootstrap_n=self.config.bootstrap_n,
                max_parents=self.config.max_parents,
                corr_screen_k=self.config.corr_screen_k,
                ridge=self.config.ridge,
                progress=lambda done, total: progress("Fitting candidate graphs to the data", done, total),
            )
            self.discovery = BootstrapDiscovery(
                self.bundle.X, self.config.bootstrap_n, self.config.max_parents,
                self.config.corr_screen_k, self.config.ridge,
            )
        self.posterior = ParticlePosterior(particles, weights=None)
        self._initial_particles = [W.copy() for W in particles]
        self._initial_orders = copy.deepcopy(self.orders)
        for W in self._initial_particles:
            W.setflags(write=False)
        if self._initial_orders is not None:
            for order in self._initial_orders:
                order.setflags(write=False)
        self._initial_inference_rng = copy.deepcopy(self.rng.bit_generator.state)
        progress("Preparing the first question")
        self.map_dag_edges = compute_map_dag(
            self.bundle.var_names,
            self.posterior.edge_marginals(),
        )
        self.layout = compute_layout(
            self.bundle.var_names,
            self.posterior.edge_marginals(),
            previous=None,
            seed=self.config.seed,
        )
        self.asked: set[tuple[int, int]] = set()
        self.history: list[dict[str, Any]] = []
        self.entropy_history: list[float] = []
        self.ess_history: list[float] = []
        self.current_query: dict[str, Any] | None = None
        self._select_next_query()
        self.last_metrics = self._compute_metrics(self._filtered_candidates())
        self.metric_history = [self._metric_snapshot()]

    def reset(self, config: DemoConfig | None = None, bundle: DatasetBundle | None = None) -> dict[str, Any]:
        if not self._discovery_lock.acquire(blocking=False):
            raise DiscoveryInProgressError("Causal discovery is already running. Wait for it to finish, then try again.")
        try:
            with self._lock:
                bundle = bundle if bundle is not None else self.bundle  # A plain reset keeps the current data.
                if bundle is None:
                    raise ValueError(NO_DATA_MESSAGE)
                config = config or self.config
                self.discovery_progress = {"stage": "Starting causal discovery", "completed": None, "total": None}
            # Discovery can take a while, so build the candidate without holding the
            # session lock: state polls and feedback on the current run keep working.
            candidate = CapeDemoSession(config, bundle, progress=self._report_progress)
            state = candidate.state()  # Serialize before touching live state.
            with self._lock:
                self.__dict__.update({key: value for key, value in vars(candidate).items() if key not in _LIVE_ONLY})
            return state
        finally:
            with self._lock:
                self.discovery_progress = None
            self._discovery_lock.release()

    def reconfigure(self, config: DemoConfig) -> dict[str, Any]:
        return self.reset(config=config)

    def _report_progress(self, stage: str, completed: int | None = None, total: int | None = None) -> None:
        with self._lock:
            self.discovery_progress = {"stage": stage, "completed": completed, "total": total}

    def _fork(self):
        """Isolate all mutable inference/session state before doing fallible work."""
        candidate = object.__new__(CapeDemoSession)
        shared = {*_LIVE_ONLY, "config", "bundle", "discovery", "_initial_particles",
                  "_initial_orders", "_initial_inference_rng"}
        candidate.__dict__ = {
            key: value if key in shared else copy.deepcopy(value)
            for key, value in vars(self).items()
        }
        return candidate

    def _commit(self, candidate, result, request_id=None, fingerprint=None):
        if request_id is not None:
            candidate._requests[request_id] = (fingerprint, result)
        state = candidate.state()  # Serialize before touching live state.
        self.__dict__.update({k: v for k, v in vars(candidate).items() if k not in _LIVE_ONLY})
        return {**state, "feedback_result": result}

    def _guard(self, run_id, revision, request_id, fingerprint):
        if run_id is not None and run_id != self.run_id:
            raise StaleFeedbackError("The shared run changed. Refresh before submitting feedback.")
        if request_id is not None and request_id in self._requests:
            previous, result = self._requests[request_id]
            if previous != fingerprint:
                raise StaleFeedbackError("This request_id has already been used for different feedback.")
            return {**self.state(), "feedback_result": {**result, "duplicate": True}}
        if revision is not None and revision != self.revision:
            raise StaleFeedbackError("The shared session changed. Review the refreshed state and submit again.")
        return None

    @staticmethod
    def _canonical(i, j, answer):
        if i > j:
            flipped = 1 - answer if answer in (0, 1) else 7 - answer if answer in (3, 4) else answer
            return j, i, flipped
        return i, j, answer

    @_synchronized
    def answer(self, answer: int, *,
               run_id=None, revision=None, request_id=None) -> dict[str, Any]:
        if self.bundle is None:
            raise ValueError(NO_DATA_MESSAGE)
        if answer not in (-1, *SOFT_ANSWERS):
            raise ValueError(f"answer must be one of -1, 0, 1, 2, {LINKED}")
        fingerprint = ("guided", answer, run_id, revision)
        previous = self._guard(run_id, revision, request_id, fingerprint)
        if previous is not None:
            return previous
        if self.current_query is None:
            return self.state()
        candidate = self._fork()
        q = candidate.current_query
        result = candidate._apply_feedback(q["i"], q["j"], answer, "guided", "human")
        return self._commit(candidate, result, request_id, fingerprint)

    @_synchronized
    def feedback(self, source: str, target: str, answer: int | None = None, *,
                 run_id: str, revision: int, request_id: str,
                 mode: str = "soft", action: str = "set") -> dict[str, Any]:
        if self.bundle is None:
            raise ValueError(NO_DATA_MESSAGE)
        if run_id != self.run_id:
            raise StaleFeedbackError("The shared run changed. Refresh before submitting feedback.")
        if mode not in ("soft", "hard") or action not in ("set", "remove"):
            raise ValueError("mode must be soft or hard; action must be set or remove")
        if action == "set" and mode == "hard" and answer == LINKED:
            raise ValueError("A link of unknown direction can only be saved as a suggestion.")
        if action == "set" and answer not in ((0, 1, 2, 3, 4) if mode == "hard" else SOFT_ANSWERS):
            raise ValueError("Choose an answer. Excluding only one direction requires Must hold mode.")
        if action == "remove" and answer is not None:
            raise ValueError("Do not supply an answer when removing feedback.")
        if source == target:
            raise ValueError("Choose two different variables.")
        try:
            i, j = self.bundle.var_names.index(source), self.bundle.var_names.index(target)
        except ValueError as exc:
            raise ValueError("Feedback must refer to existing variable identifiers.") from exc
        i, j, answer = self._canonical(i, j, answer)
        fingerprint = ("manual", i, j, answer, mode, action, run_id, revision)
        previous = self._guard(run_id, revision, request_id, fingerprint)
        if previous is not None:
            return previous
        candidate = self._fork()
        result = candidate._apply_feedback(i, j, answer, "manual", "human", mode=mode, action=action)
        return self._commit(candidate, result, request_id, fingerprint)

    def _pair_support(self, i, j, answer):
        if answer is None or answer == -1:
            return None
        particles = np.asarray(self.posterior.particles)
        forward = np.abs(particles[:, i, j]) > 1e-12
        reverse = np.abs(particles[:, j, i]) > 1e-12
        matches = {0: forward, 1: reverse, 2: ~(forward | reverse), 3: ~forward, 4: ~reverse,
                   LINKED: forward | reverse}[answer]
        return {
            "particles": int(matches.sum()),
            "probability": _json_float(self.posterior.weights[matches].sum()),
        }

    def _constraints(self):
        return [(i, j, entry["answer"]) for (i, j), entry in self.active_feedback.items()
                if entry.get("mode", "soft") == "hard"]

    def _resample_if_needed(self):
        resampled = ess(self.posterior.weights) / self.config.particles < self.config.ess_threshold
        if resampled:
            ancestors = self.posterior.resample(rng=self.rng)
            if self.orders is not None:
                self.orders = [self.orders[k].copy() for k in ancestors]
        return int(resampled)

    def _observe(self, entries):
        # Reweight by the newest answer.
        self.posterior.reweight(ExpertHistoryLikelihood(entries[-1:], self.config)(np.asarray(self.posterior.particles)))
        resampled = self._resample_if_needed()
        counts = explore(self.posterior, self.orders, self.discovery, entries, self.config, self.rng,
                         constraints=self._constraints())
        return {**counts, "resamples": int(resampled)}

    def _rebuild(self, entries, counts):
        self.rng.bit_generator.state = copy.deepcopy(self._initial_inference_rng)
        constraints = self._constraints()
        if constraints:
            graphs, self.orders, weights, diagnostics = conditioned_particles(
                self.discovery, constraints, self.config.particles, self.rng)
            self.posterior = ParticlePosterior(graphs, weights=weights)
            counts.update(diagnostics)
            counts["resamples"] += self._resample_if_needed()
            # A deterministic constrained starting distribution, independent of
            # which browser/revision triggered replay. Soft evidence follows once.
            for key, value in explore(self.posterior, self.orders, self.discovery, [],
                                      self.config, self.rng, constraints=constraints).items():
                counts[key] += value
        else:
            self.posterior = ParticlePosterior([W.copy() for W in self._initial_particles])
            self.orders = copy.deepcopy(self._initial_orders)
        for length in range(1, len(entries) + 1):
            for key, value in self._observe(entries[:length]).items():
                counts[key] += value

    def _apply_feedback(self, i, j, answer, selection_source, answer_source, mode="soft", action="set"):
        i, j, answer = self._canonical(int(i), int(j), answer)
        pair = (i, j)
        previous = self.active_feedback.get(pair)
        removed = action == "remove"
        if (removed and previous is None) or (not removed and answer != -1 and previous
                and previous["answer"] == answer and previous.get("mode", "soft") == mode):
            return {"changed": False, "event_id": previous["event_id"],
                    "source": self.bundle.var_names[i], "target": self.bundle.var_names[j],
                    "answer": answer, "mode": mode, "action": action} if previous else {
                        "changed": False, "answer": None, "action": "remove"}
        started = time.perf_counter()
        before_ess = ess(self.posterior.weights)
        support_answer = previous["answer"] if removed else answer
        support_before = self._pair_support(i, j, support_answer)
        predictive = self.posterior.predictive_answer_dist(i, j, self.config.beta_edge, self.config.beta_dir)
        eig = self.posterior.eig_for_pair(i, j, self.config.beta_edge, self.config.beta_dir)
        event_id = len(self.history) + 1
        skipped = answer == -1
        replayed = not skipped and (removed or previous is not None or mode == "hard")
        counts = {"fresh_proposals": 0, "fresh_accepted": 0, "block_updates": 0,
                  "block_changed": 0, "resamples": 0}
        if not skipped:
            if removed:
                del self.active_feedback[pair]
            else:
                self.active_feedback[pair] = {
                    "event_id": event_id, "pair": [i, j], "source": self.bundle.var_names[i],
                    "target": self.bundle.var_names[j], "answer": answer, "mode": mode,
                    "answer_label": LABELS[answer], "answer_source": answer_source,
                    "selection_source": selection_source,
                }
            constraints = self._constraints()
            validate_constraints(constraints, self.bundle.var_names)
            entries = [(p[0], p[1], entry["answer"]) for p, entry in self.active_feedback.items()
                       if entry.get("mode", "soft") == "soft"]
            if replayed:
                self._rebuild(entries, counts)
            else:
                counts = self._observe(entries)
            if not constraint_mask(self.posterior.particles, constraints).all():
                raise ValueError("Inference violated a hard constraint; the change was not saved.")
            self.layout = compute_layout(
                self.bundle.var_names, self.posterior.edge_marginals(),
                previous=self.layout, seed=self.config.seed,
            )

        if removed and not any(item["skipped"] and tuple(item["pair"]) == pair for item in self.history):
            self.asked.discard(pair)
        elif not removed:
            self.asked.add(pair)
        if selection_source == "guided":
            self.guided_round += 1
        else:
            self.manual_count += 1
        self.revision += 1
        candidates = self._filtered_candidates()
        current_ess = ess(self.posterior.weights)
        avg_entropy = self._avg_entropy(candidates)
        self.entropy_history.append(avg_entropy)
        self.ess_history.append(current_ess)
        metrics = self._compute_metrics(candidates, avg_entropy=avg_entropy, current_ess=current_ess)
        self.last_metrics = metrics
        support_after = self._pair_support(i, j, support_answer)
        diagnostics = {
            **counts, "replayed": replayed, "exploration_enabled": self.config.rejuvenate_steps > 0,
            "fresh_acceptance_rate": counts["fresh_accepted"] / counts["fresh_proposals"] if counts["fresh_proposals"] else None,
            "block_change_rate": counts["block_changed"] / counts["block_updates"] if counts["block_updates"] else None,
            "support_before": support_before, "support_after": support_after,
            "unrepresented": bool(support_after is not None and support_after["particles"] == 0),
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
            "hard_constraints": len(self._constraints()),
        }
        self.last_inference = diagnostics
        entry = {
            "event_id": event_id, "round": event_id, "pair": [i, j],
            "source": self.bundle.var_names[i], "target": self.bundle.var_names[j],
            "answer": answer, "answer_label": "removed" if removed else LABELS[answer],
            "mode": previous.get("mode", "soft") if removed else mode, "action": action,
            "answer_source": answer_source, "selection_source": selection_source,
            "supersedes": previous["event_id"] if previous and replayed else None,
            "eig": _json_float(eig),
            "predictive": dict(zip(("i_to_j", "j_to_i", "none"), map(_json_float, predictive))),
            "skipped": skipped, "ess_before": _json_float(before_ess), "ess_after": _json_float(current_ess),
            "avg_pred_entropy": _json_float(avg_entropy), "elapsed_ms": diagnostics["elapsed_ms"],
            "metrics": metrics, "inference": diagnostics,
        }
        self.history.append(entry)
        self._select_next_query()
        self.metric_history.append(self._metric_snapshot(event_id, selection_source, skipped=skipped))
        return {"changed": True, "event_id": event_id, "source": entry["source"],
                "target": entry["target"], "answer": answer, "supersedes": entry["supersedes"],
                "mode": entry["mode"], "action": action,
                "inference": diagnostics}

    @_synchronized
    def state(self) -> dict[str, Any]:
        if self.bundle is None:
            return self._empty_state()
        marginals = self.posterior.edge_marginals()
        return {
            "run_id": self.run_id,
            "run_started": True,
            "discovery_progress": self.discovery_progress,
            "revision": self.revision,
            "guided_round": self.guided_round,
            "manual_count": self.manual_count,
            "active_feedback": list(self.active_feedback.values()),
            "hard_constraints": [item for item in self.active_feedback.values() if item.get("mode") == "hard"],
            "inference": self.last_inference,
            "nodes": self._nodes(),
            "graph": {
                "width": GRAPH_WIDTH,
                "height": GRAPH_HEIGHT,
            },
            "dataset": self._dataset_metadata(),
            "discovery": {"method": self.config.discovery_method},
            "marginals": marginals.tolist(),
            "uncertain_pairs": uncertain_pairs(marginals, self.bundle.var_names),
            "uncertain_link_confidence": UNCERTAIN_LINK_CONFIDENCE,
            "edges": self._edges(marginals),
            "map_edges": self.map_dag_edges,
            "current_query": self.current_query,
            "history": self.history,
            "metric_history": self.metric_history,
            "entropy_history": self.entropy_history,
            "ess_history": self.ess_history,
            "round": len(self.history),
            "budget": self.config.budget,
            "settings": asdict(self.config),
            "metrics": self.last_metrics,
        }

    def _empty_state(self) -> dict[str, Any]:
        """The state before any data is uploaded: the same fields as state(), with no run behind them."""
        return {
            "run_id": self.run_id, "run_started": False, "discovery_progress": self.discovery_progress,
            "revision": 0, "guided_round": 0, "manual_count": 0, "active_feedback": [], "hard_constraints": [],
            "inference": None, "nodes": [], "graph": {"width": GRAPH_WIDTH, "height": GRAPH_HEIGHT},
            "dataset": None, "discovery": {"method": self.config.discovery_method}, "marginals": [],
            "uncertain_pairs": [], "uncertain_link_confidence": UNCERTAIN_LINK_CONFIDENCE, "edges": [],
            "map_edges": [], "current_query": None, "history": [], "metric_history": [], "entropy_history": [],
            "ess_history": [], "round": 0, "budget": self.config.budget, "settings": asdict(self.config),
            "metrics": None,
        }

    @_synchronized
    def export_representative_dag(self, run_id: str, revision: int) -> dict[str, Any]:
        if self.bundle is None:
            raise ValueError(NO_DATA_MESSAGE)
        if run_id != self.run_id or revision != self.revision:
            raise StaleFeedbackError("The shared session changed. Refresh the export snapshot before selecting a DAG.")
        graph, marginals, selection = posterior_medoid(self.posterior.particles, self.posterior.weights)
        if not bool(constraint_mask(graph, self._constraints())):
            raise ValueError("The selected graph violates an active constraint; export was not created.")
        required = {(i, j) if answer == 0 else (j, i)
                    for i, j, answer in self._constraints() if answer < 2}
        nodes = [{"id": node["name"], "label": node["label"], "description": node["description"]}
                 for node in self._nodes()]
        reviews = [{key: entry[key] for key in
                    ("event_id", "source", "target", "answer", "mode", "selection_source")}
                   for entry in self.active_feedback.values()]
        return {
            "schema_version": 1, "kind": "cape_representative_dag",
            "run_id": self.run_id, "revision": self.revision,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "dataset": {"id": self.bundle.dataset_id, "name": self.bundle.display_name,
                        "observations": self.bundle.samples, "variables": len(nodes)},
            "discovery_method": self.config.discovery_method,
            "selection": selection,
            "graph": {
                "kind": "representative_dag", "is_single_dag": True, "display_filtered": False,
                "nodes": nodes, "node_order": list(self.bundle.var_names),
                "adjacency": graph.tolist(),
                "edges": [{"source": self.bundle.var_names[i], "target": self.bundle.var_names[j],
                           "posterior_probability": _json_float(marginals[i, j]),
                           "required_by_expert": (int(i), int(j)) in required}
                          for i, j in np.argwhere(graph)],
                "notes": "Binary adjacency: rows are sources and columns are targets, in node_order. All variables are retained. Edge probabilities describe the full weighted posterior, not causal effect sizes. Missing edges are absent in this summary, not necessarily impossible.",
            },
            "active_reviews": reviews,
        }

    def _dataset_metadata(self) -> dict[str, Any]:
        return {
            "id": self.bundle.dataset_id,
            "name": self.bundle.display_name,
            **self.bundle.metadata,
            "samples": self.bundle.samples,
            "variables": len(self.bundle.var_names),
        }

    def _select_next_query(self) -> None:
        if self.guided_round >= self.config.budget:
            self.current_query = None
            return
        candidates = self._filtered_candidates()
        if not candidates:
            self.current_query = None
            return
        (i, j), eig_val = most_informative_pair(self.posterior, candidates, self.config.beta_edge, self.config.beta_dir)
        predictive = self.posterior.predictive_answer_dist(i, j, self.config.beta_edge, self.config.beta_dir)
        self.current_query = {
            "i": int(i),
            "j": int(j),
            "source": self.bundle.var_names[i],
            "target": self.bundle.var_names[j],
            "eig": _json_float(eig_val),
            "predictive": {
                "i_to_j": _json_float(predictive[0]),
                "j_to_i": _json_float(predictive[1]),
                "none": _json_float(predictive[2]),
            },
        }

    def _filtered_candidates(self) -> list[tuple[int, int]]:
        marginals = self.posterior.edge_marginals()
        d = len(self.bundle.var_names)
        top_k = min(self.config.screen_k, d * (d - 1) // 2)
        candidates = screen_pairs_uncertain(marginals, top_k=d * (d - 1) // 2)
        return [(i, j) for i, j in candidates if (min(i, j), max(i, j)) not in self.asked][:top_k]

    def _avg_entropy(self, candidates: list[tuple[int, int]]) -> float:
        if not candidates:
            return 0.0
        values = [
            entropy_categorical(self.posterior.predictive_answer_dist(i, j, self.config.beta_edge, self.config.beta_dir))
            for i, j in candidates
        ]
        return float(np.mean(values))

    def _metric_snapshot(self, event_id: int = 0, selection_source: str = "initial", *,
                         skipped: bool = False) -> dict[str, Any]:
        """Record the current posterior and next query on the guided-round axis.

        Manual updates share their current query round. Capture these after query
        selection: the audit entry's `eig` instead describes the answered pair
        before feedback, which is a different quantity.
        """
        return {
            **self.last_metrics,
            "event_id": event_id, "revision": self.revision,
            "guided_round": self.guided_round, "manual_count": self.manual_count,
            "active_judgments": len(self.active_feedback),
            "current_eig": self.current_query["eig"] if self.current_query else None,
            "selection_source": selection_source, "skipped": skipped,
        }

    def _compute_metrics(
        self,
        candidates: list[tuple[int, int]],
        *,
        avg_entropy: float | None = None,
        current_ess: float | None = None,
    ) -> dict[str, float]:
        if current_ess is None:
            current_ess = ess(self.posterior.weights)
        if avg_entropy is None:
            avg_entropy = self._avg_entropy(candidates)
        return {
            "ess": _json_float(current_ess),
            "ess_ratio": _json_float(current_ess / self.config.particles),
            "avg_pred_entropy": _json_float(avg_entropy),
            **link_uncertainty(self.posterior.edge_marginals()),
        }

    def _nodes(self) -> list[dict[str, Any]]:
        return [
            {
                "id": idx,
                "name": name,
                "label": self.bundle.metadata.get("column_metadata", {}).get(name, {}).get("dag_node", name),
                "description": self.bundle.descriptions.get(name, f"{name} variable."),
                "x": self.layout[name][0],
                "y": self.layout[name][1],
            }
            for idx, name in enumerate(self.bundle.var_names)
        ]

    def _edges(self, marginals: np.ndarray) -> list[dict[str, Any]]:
        edges = []
        for i, source in enumerate(self.bundle.var_names):
            for j, target in enumerate(self.bundle.var_names):
                if i == j:
                    continue
                probability = float(marginals[i, j])
                if probability >= EDGE_THRESHOLD:
                    edges.append(
                        {
                            "source": source,
                            "target": target,
                            "i": i,
                            "j": j,
                            "probability": _json_float(probability),
                        }
                    )
        edges.sort(key=lambda edge: edge["probability"], reverse=True)
        cap = 36 if len(self.bundle.var_names) <= 15 else 80
        selected = edges[:cap]

        if self.current_query is not None:
            qi = int(self.current_query["i"])
            qj = int(self.current_query["j"])
            included = {(edge["i"], edge["j"]) for edge in selected}
            for i, j in ((qi, qj), (qj, qi)):
                if (i, j) not in included:
                    selected.append(
                        {
                            "source": self.bundle.var_names[i],
                            "target": self.bundle.var_names[j],
                            "i": i,
                            "j": j,
                            "probability": _json_float(marginals[i, j]),
                        }
                    )
        return selected
