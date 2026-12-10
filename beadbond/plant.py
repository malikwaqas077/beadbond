"""A made-up large-format pellet extruder.

Nothing in this module is a polymer datasheet or a Rapid Fusion machine.
The constants exist so the software has a plant with a few effects a naive
flow-over-speed rule misses: pellet-feed lag, bead tear at high speed,
faster cooling of a wider bead, and a local preheat term.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

TARGET_WIDTH_MM = 12.0
WIDTH_LO_MM = 11.0
WIDTH_HI_MM = 13.2
GAP_MM = 6.0
TARGET_AREA_MM2 = TARGET_WIDTH_MM * GAP_MM
T_BOND_LO_C = 142.0
T_BOND_HI_C = 188.0
# Seconds. A large bead holds heat; this number is invented, not measured.
TAU_BASE_S = 260.0
# Degrees added at the interface per percent of local preheat.
PREHEAT_C_PER_PCT = 0.80
# Steady extrusion that would lay the target bead at 52 mm/s, before lag.
NOMINAL_SPEED_MM_S = 52.0
NOMINAL_FLOW_MM3_S = TARGET_AREA_MM2 * NOMINAL_SPEED_MM_S

SPEED_LO, SPEED_HI = 28.0, 110.0
FLOW_LO, FLOW_HI = 1800.0, 7500.0
NOZZLE_LO, NOZZLE_HI = 190.0, 260.0
PREHEAT_LO, PREHEAT_HI = 0.0, 100.0


@dataclass(frozen=True)
class LayerCommand:
    speed_mm_s: float
    flow_mm3_s: float
    nozzle_c: float
    preheat_pct: float
    path_mm: float
    ambient_c: float


def clip_command(speed, flow, nozzle, preheat) -> tuple[float, float, float, float]:
    return (
        min(SPEED_HI, max(SPEED_LO, float(speed))),
        min(FLOW_HI, max(FLOW_LO, float(flow))),
        min(NOZZLE_HI, max(NOZZLE_LO, float(nozzle))),
        min(PREHEAT_HI, max(PREHEAT_LO, float(preheat))),
    )


def _noise(rng, scale: float) -> float:
    if rng is None:
        return 0.0
    return float(rng.normal(0.0, scale))


def simulate_layer(
    cmd: LayerCommand,
    flow_prev_mm3_s: float,
    rng=None,
) -> dict:
    """One layer. `rng=None` is the noise-free cell used for what-if replays."""
    flow_eff = 0.62 * cmd.flow_mm3_s + 0.38 * flow_prev_mm3_s
    flow_eff *= 1.0 + _noise(rng, 0.012)
    speed = cmd.speed_mm_s * (1.0 + _noise(rng, 0.01))
    speed = max(speed, 1.0)
    nozzle = cmd.nozzle_c + _noise(rng, 0.4)

    area = flow_eff / speed
    # At the target cross-section the bead is 12 mm wide. Extra volume goes into width.
    width = TARGET_WIDTH_MM * (area / TARGET_AREA_MM2)
    height = area / max(width, 0.5)

    # Tear only when the robot is fast and the bead is actually starved.
    # A correct 12 mm bead at high speed does not tear.
    tear_mm = 0.0
    if speed > 75.0 and area < 58.0:
        tear_mm = (speed - 75.0) * 0.06 * ((58.0 - area) / 20.0)
    width = width - tear_mm

    t_deposit = nozzle - 14.0 - 0.10 * (speed - 50.0)
    layer_time = cmd.path_mm / speed
    # A wider bead has more surface and cools faster. A single tau misses this.
    tau = TAU_BASE_S * (TARGET_WIDTH_MM / max(width, 5.0)) ** 0.40
    cooled = cmd.ambient_c + (t_deposit - cmd.ambient_c) * math.exp(-layer_time / tau)
    t_interface = cooled + PREHEAT_C_PER_PCT * cmd.preheat_pct

    sag = t_interface > T_BOND_HI_C
    if sag:
        width *= 1.08
        height *= 0.82

    causes: list[str] = []
    if t_interface < T_BOND_LO_C:
        causes.append("cold")
    if sag:
        causes.append("sag")
    if width < WIDTH_LO_MM:
        causes.append("narrow")
    if width > WIDTH_HI_MM:
        causes.append("wide")
    if tear_mm > 0.35:
        causes.append("tear")

    return {
        "speed_mm_s": cmd.speed_mm_s,
        "flow_mm3_s": cmd.flow_mm3_s,
        "flow_lag_mm3_s": flow_prev_mm3_s,
        "flow_realised_mm3_s": flow_eff,
        "nozzle_c": cmd.nozzle_c,
        "preheat_pct": cmd.preheat_pct,
        "path_mm": cmd.path_mm,
        "ambient_c": cmd.ambient_c,
        "layer_time_s": layer_time,
        "width_mm": width,
        "height_mm": height,
        "t_deposit_c": t_deposit,
        "t_interface_c": t_interface,
        "tear_mm": tear_mm,
        "bond": "pass" if not causes else "fail",
        "cause": "ok" if not causes else "+".join(causes),
        "synthetic": True,
    }
