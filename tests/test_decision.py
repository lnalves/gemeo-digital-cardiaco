"""Quadro 5 of the TC: full truth table of the decision rules."""

import itertools

import pytest

from cardiac_twin.config import load_config
from cardiac_twin.decision.rules import (
    ALERT,
    ATTENTION,
    CRITICAL,
    NORMAL,
    VRunCounter,
    decide_beat,
    decide_window,
)

VT = load_config().decision.vt_consecutive_v
L = 1.0
KL = {"above": 2.0, "below": 0.5, "equal": L, "none": None}


def expected(cls, v_run, kl_case, use_profile, calibrating):
    if cls == "V" and v_run >= VT:
        return CRITICAL
    if cls == "N" or calibrating:
        return NORMAL
    if not use_profile:
        return ALERT
    return ALERT if kl_case == "above" else ATTENTION


CASES = list(itertools.product("NSVFQ", [0, 1, VT - 1, VT, VT + 4], KL, [True, False], [True, False]))


@pytest.mark.parametrize("cls, v_run, kl_case, use_profile, calibrating", CASES)
def test_truth_table(cls, v_run, kl_case, use_profile, calibrating):
    kl = KL[kl_case]
    threshold = None if kl is None else L
    got = decide_beat(
        cls, v_run, kl, threshold, use_profile=use_profile, calibrating=calibrating, vt_consecutive_v=VT
    )
    assert got == expected(cls, v_run, kl_case, use_profile, calibrating)


@pytest.mark.parametrize("calibrating", [True, False])
@pytest.mark.parametrize("use_profile", [True, False])
def test_three_v_in_a_row_is_critical_even_below_threshold(calibrating, use_profile):
    counter = VRunCounter()
    levels = []
    for cls in ["N", "V", "V", "V", "V", "N", "V"]:
        run = counter.update(cls)
        levels.append(
            decide_beat(
                cls, run, 0.1, L, use_profile=use_profile, calibrating=calibrating, vt_consecutive_v=VT
            )
        )
    assert levels[3] == levels[4] == CRITICAL
    assert CRITICAL not in levels[:3] and levels[6] != CRITICAL


def test_configuration_a_ignores_kl():
    for kl in (0.0, 0.5, 2.0, None):
        assert decide_beat("S", 0, kl, L, use_profile=False, calibrating=False, vt_consecutive_v=VT) == ALERT


def test_v_run_counter_resets_on_any_other_class():
    c = VRunCounter()
    assert [c.update(x) for x in "VVQVVVN"] == [1, 2, 0, 1, 2, 3, 0]


@pytest.mark.parametrize(
    "has_non_n, kl, level",
    [
        (False, 2.0, ATTENTION),
        (False, 0.5, NORMAL),
        (False, L, NORMAL),
        (True, 2.0, NORMAL),
        (True, 0.5, NORMAL),
    ],
)
def test_window_rule(has_non_n, kl, level):
    assert decide_window(has_non_n, kl, L) == level


@pytest.mark.parametrize(
    "cls, prob, alert_prob, kl, level",
    [
        ("V", 0.95, {"V": 0.9}, 0.1, ALERT),
        ("V", 0.9, {"V": 0.9}, None, ALERT),
        ("V", 0.85, {"V": 0.9}, 0.1, ATTENTION),
        ("V", 0.99, {"V": None}, 0.1, ATTENTION),
        ("S", 0.99, {"V": 0.9}, 0.1, ATTENTION),
        ("S", 0.95, {"V": 0.9, "S": 0.9}, 0.1, ALERT),
        ("S", 0.85, {"V": 0.9, "S": 0.9}, 0.1, ATTENTION),
        ("F", 0.99, {"V": 0.9, "S": 0.9}, 0.1, ATTENTION),
        ("V", 0.95, {"V": 0.9}, 2.0, ALERT),
        ("N", 0.99, {"N": 0.5}, 2.0, NORMAL),
    ],
)
def test_confident_class_is_an_alert_without_the_profile(cls, prob, alert_prob, kl, level):
    got = decide_beat(
        cls,
        1,
        kl,
        L,
        use_profile=True,
        calibrating=False,
        vt_consecutive_v=VT,
        prob=prob,
        alert_prob=alert_prob,
    )
    assert got == level


def test_confident_v_waits_for_the_end_of_calibration():
    got = decide_beat(
        "V",
        1,
        None,
        None,
        use_profile=True,
        calibrating=True,
        vt_consecutive_v=VT,
        prob=1.0,
        alert_prob={"V": 0.5},
    )
    assert got == NORMAL


@pytest.mark.parametrize(
    "cls, prob, min_prob, level",
    [
        ("S", 0.69, 0.7, ATTENTION),
        ("S", 0.7, 0.7, ALERT),
        ("F", 0.99, 0.7, ALERT),
        ("V", 0.5, None, ALERT),
        ("N", 0.99, 0.7, NORMAL),
    ],
)
def test_configuration_c_alerts_only_confident_beats(cls, prob, min_prob, level):
    got = decide_beat(
        cls,
        1,
        2.0,
        L,
        use_profile=False,
        calibrating=False,
        vt_consecutive_v=VT,
        prob=prob,
        min_prob=min_prob,
    )
    assert got == level


def test_configuration_c_keeps_the_critical_alert():
    got = decide_beat(
        "V", VT, None, None, use_profile=False, calibrating=True, vt_consecutive_v=VT, prob=0.1, min_prob=0.9
    )
    assert got == CRITICAL


def test_min_prob_does_not_change_configuration_b():
    common = dict(use_profile=True, calibrating=False, vt_consecutive_v=VT, prob=0.1)
    for kl in (0.5, 2.0):
        assert decide_beat("S", 0, kl, L, **common, min_prob=0.9) == decide_beat("S", 0, kl, L, **common)
