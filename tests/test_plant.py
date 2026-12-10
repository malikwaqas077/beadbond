"""Directions the synthetic cell has to keep, so a later edit cannot flip them."""

import math

from beadbond.plant import LayerCommand, T_BOND_LO_C, simulate_layer


def _lay(**kwargs):
    base = dict(
        speed_mm_s=52,
        flow_mm3_s=72 * 52,
        nozzle_c=232,
        preheat_pct=15,
        path_mm=4800,
        ambient_c=22,
    )
    base.update(kwargs)
    return simulate_layer(LayerCommand(**base), flow_prev_mm3_s=base["flow_mm3_s"], rng=None)


def test_more_flow_makes_a_wider_bead():
    thin = _lay(flow_mm3_s=72 * 52 * 0.7)
    fat = _lay(flow_mm3_s=72 * 52 * 1.3)
    assert fat["width_mm"] > thin["width_mm"] + 2.0


def test_faster_robot_with_the_same_flow_narrows_the_bead():
    slow = _lay(speed_mm_s=40)
    fast = _lay(speed_mm_s=95)
    assert fast["width_mm"] < slow["width_mm"] - 2.0


def test_a_longer_path_cools_the_interface():
    short = _lay(path_mm=2500, preheat_pct=0, nozzle_c=220)
    long = _lay(path_mm=11000, preheat_pct=0, nozzle_c=220)
    assert long["t_interface_c"] < short["t_interface_c"] - 15


def test_preheat_raises_the_interface():
    off = _lay(preheat_pct=0, path_mm=9000, nozzle_c=210)
    on = _lay(preheat_pct=80, path_mm=9000, nozzle_c=210)
    assert on["t_interface_c"] > off["t_interface_c"] + 20


def test_pellet_lag_means_a_flow_step_is_not_fully_there_yet():
    cmd = LayerCommand(52, 72 * 52 * 1.4, 232, 15, 4800, 22)
    first = simulate_layer(cmd, flow_prev_mm3_s=72 * 52, rng=None)
    # Realised flow sits between the old command and the new one.
    assert first["flow_realised_mm3_s"] < cmd.flow_mm3_s - 100
    assert first["flow_realised_mm3_s"] > 72 * 52 + 100


def test_cold_long_layer_fails_the_bond_window():
    laid = _lay(path_mm=11000, speed_mm_s=46, nozzle_c=200, preheat_pct=0)
    assert laid["t_interface_c"] < T_BOND_LO_C
    assert laid["bond"] == "fail"
    assert "cold" in laid["cause"]


def test_layer_time_is_path_over_speed():
    laid = _lay(path_mm=5200, speed_mm_s=50)
    assert math.isclose(laid["layer_time_s"], 104.0, rel_tol=1e-6)
