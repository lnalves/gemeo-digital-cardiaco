"""Choice of k, window and V probability on DS1 (`profile.tuning_split`).

The choice is the fewest false alarms with at most a small loss of S+V alerts.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cardiac_twin.config import Config
from cardiac_twin.evaluation.replay import replay_record
from cardiac_twin.evaluation.system import aggregate, system_metrics
from cardiac_twin.model.inference import BeatClassifier


def with_profile(cfg: Config, k: float, window_seconds: int, alert_prob: dict[str, float | None]) -> Config:
    return dataclasses.replace(
        cfg,
        profile=dataclasses.replace(cfg.profile, k=k, window_seconds=window_seconds),
        decision=dataclasses.replace(cfg.decision, alert_prob=alert_prob),
    )


def with_min_prob(cfg: Config, min_prob: float | None) -> Config:
    return dataclasses.replace(cfg, decision=dataclasses.replace(cfg.decision, classifier_min_prob=min_prob))


class CachedClassifier:
    """Same outputs as the wrapped classifier, computed once per input.

    In the grid only the profile and the decision change, so every point sees the same model inputs.
    The pipeline code is not changed; the cache only skips the repeated model calls.
    """

    def __init__(self, classifier: BeatClassifier) -> None:
        self._clf = classifier
        self.classes = classifier.classes
        self._predict: dict[bytes, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._relevance: dict[bytes, np.ndarray] = {}

    def predict(self, beats: np.ndarray, rr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = _key(beats, rr)
        if key not in self._predict:
            self._predict[key] = self._clf.predict(beats, rr)
        return self._predict[key]

    def relevance(self, beats: np.ndarray, rr: np.ndarray, cls) -> np.ndarray:
        key = _key(beats, rr, np.asarray(cls))
        if key not in self._relevance:
            self._relevance[key] = self._clf.relevance(beats, rr, cls)
        return self._relevance[key]


def _key(*arrays: np.ndarray) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.digest()


def tune_profile(
    cfg: Config, classifier: BeatClassifier, records: Sequence[str], raw_dir: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Replay every record with the classifier alone (A) and with the profile (B) for each grid point."""
    skip = cfg.profile.calibration_seconds
    classes = cfg.data.classes
    source = cfg.engine.rpeak_source

    def run(c: Config, use_profile: bool) -> dict[str, Any]:
        rows = [
            system_metrics(
                replay_record(c, classifier, r, raw_dir, use_profile=use_profile, rpeak_source=source),
                classes,
                skip,
            )
            for r in records
        ]
        return aggregate(rows)

    classifier = CachedClassifier(classifier)
    a = run(cfg, use_profile=False)
    grid = cfg.profile.tuning_grid
    table = []
    points = itertools.product(grid.window_seconds, grid.k, grid.alert_prob_v, grid.alert_prob_s)
    for window, k, p_v, p_s in points:
        b = run(with_profile(cfg, k, window, {"V": p_v, "S": p_s}), use_profile=True)
        drop = 100 * (a["sensitivity_sv"] - b["sensitivity_sv"])
        table.append(
            {
                "k": k,
                "window_seconds": window,
                "alert_prob_v": p_v,
                "alert_prob_s": p_s,
                "fp_a": a["fp"],
                "fp_b": b["fp"],
                "fp_reduction": 1 - b["fp"] / a["fp"] if a["fp"] else float("nan"),
                "sensitivity_sv_a": a["sensitivity_sv"],
                "sensitivity_sv_b": b["sensitivity_sv"],
                "sensitivity_drop_pp": drop,
                "feasible": drop <= cfg.profile.max_sensitivity_drop_pp,
            }
        )
    feasible = [row for row in table if row["feasible"]]
    best = min(feasible, key=lambda row: (row["fp_b"], -row["sensitivity_sv_b"])) if feasible else None
    return {"choice": best, "classifier_alone": a}, table


def tune_baseline(
    cfg: Config, classifier: BeatClassifier, records: Sequence[str], raw_dir: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Choose the probability threshold of configuration C with the criterion of B."""
    skip = cfg.profile.calibration_seconds
    classes = cfg.data.classes
    source = cfg.engine.rpeak_source
    classifier = CachedClassifier(classifier)

    def run(c: Config) -> dict[str, Any]:
        rows = [
            system_metrics(
                replay_record(c, classifier, r, raw_dir, use_profile=False, rpeak_source=source),
                classes,
                skip,
            )
            for r in records
        ]
        return aggregate(rows)

    a = run(with_min_prob(cfg, None))
    table = []
    for t in cfg.evaluation.baseline_grid:
        c = run(with_min_prob(cfg, t))
        drop = 100 * (a["sensitivity_sv"] - c["sensitivity_sv"])
        table.append(
            {
                "min_prob": t,
                "fp_a": a["fp"],
                "fp_c": c["fp"],
                "fp_reduction": 1 - c["fp"] / a["fp"] if a["fp"] else float("nan"),
                "sensitivity_s_c": c["sensitivity_s"],
                "sensitivity_v_c": c["sensitivity_v"],
                "sensitivity_sv_a": a["sensitivity_sv"],
                "sensitivity_sv_c": c["sensitivity_sv"],
                "sensitivity_drop_pp": drop,
                "feasible": drop <= cfg.profile.max_sensitivity_drop_pp,
            }
        )
    feasible = [row for row in table if row["feasible"]]
    best = min(feasible, key=lambda row: (row["fp_c"], -row["sensitivity_sv_c"])) if feasible else None
    return {"choice": best, "classifier_alone": a}, table
