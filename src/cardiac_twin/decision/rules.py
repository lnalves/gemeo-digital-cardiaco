"""Decision rules of the TC Quadro 5, applied per classified beat and per window update (ARQUITETURA §6)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

Level = Literal["normal", "attention", "alert", "critical"]
NORMAL: Level = "normal"
ATTENTION: Level = "attention"
ALERT: Level = "alert"
CRITICAL: Level = "critical"

NORMAL_CLASS = "N"
VENTRICULAR_CLASS = "V"


class VRunCounter:
    """Number of consecutive beats classified as V, the current one included."""

    def __init__(self) -> None:
        self.run = 0

    def update(self, cls: str) -> int:
        self.run = self.run + 1 if cls == VENTRICULAR_CLASS else 0
        return self.run


def decide_beat(
    cls: str,
    v_run: int,
    kl: float | None,
    threshold: float | None,
    *,
    use_profile: bool,
    calibrating: bool,
    vt_consecutive_v: int,
    prob: float = 0.0,
    alert_prob: Mapping[str, float | None] | None = None,
    min_prob: float | None = None,
) -> Level:
    """Level of one classified beat.

    A run of `vt_consecutive_v` or more V beats is critical in every case. Otherwise N is normal, and
    during calibration only critical alerts exist. Without the profile every other class is an alert
    (configuration A), or only when `prob` reaches `min_prob` (configuration C, D-38). With the profile
    (B) it is an alert only if the latest KL is above L, or if `prob` reaches `alert_prob[cls]`
    (D-35, D-37; None or no entry turns this off).
    """
    if cls == VENTRICULAR_CLASS and v_run >= vt_consecutive_v:
        return CRITICAL
    if cls == NORMAL_CLASS or calibrating:
        return NORMAL
    if not use_profile:
        return ALERT if min_prob is None or prob >= min_prob else ATTENTION
    limit = (alert_prob or {}).get(cls)
    if limit is not None and prob >= limit:
        return ALERT
    if kl is None or threshold is None:
        return ATTENTION
    return ALERT if kl > threshold else ATTENTION


def decide_window(has_non_n: bool, kl: float, threshold: float) -> Level:
    """Level of a window update: a deviation with only N beats is a call for attention."""
    return ATTENTION if not has_non_n and kl > threshold else NORMAL
