"""Per-layer setpoint advice on the synthetic cell.

The search is local: a few millimetres per second, a few percent of flow,
a few degrees, a step of preheat. It is not a motion controller and it does
not drive a robot. Layer time is path length divided by speed, so a faster
robot also gives the previous bead less time to cool, and starves the bead
unless flow comes up with it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from beadbond.model import predict as predict_frame
from beadbond.plant import (
    T_BOND_HI_C,
    T_BOND_LO_C,
    TARGET_WIDTH_MM,
    LayerCommand,
    clip_command,
    simulate_layer,
)

T_MID_C = 0.5 * (T_BOND_LO_C + T_BOND_HI_C)

SPEED_DELTAS = (-10.0, -5.0, 0.0, 5.0, 10.0)
FLOW_FRACS = (0.88, 0.94, 1.0, 1.06, 1.14)
NOZZLE_DELTAS = (-8.0, 0.0, 8.0)
PREHEAT_DELTAS = (-20.0, 0.0, 20.0)


def advise(row: dict, bundle: dict) -> dict:
    """Pick a nearby setpoint with a lower chance of a failed layer."""
    path = float(row["path_mm"])
    ambient = float(row["ambient_c"])
    flow_lag = float(row["flow_lag_mm3_s"])
    width_lag = float(row["width_lag_mm"])
    base = (
        float(row["speed_mm_s"]),
        float(row["flow_mm3_s"]),
        float(row["nozzle_c"]),
        float(row["preheat_pct"]),
    )
    cands = []
    for ds in SPEED_DELTAS:
        for ff in FLOW_FRACS:
            for dn in NOZZLE_DELTAS:
                for dp in PREHEAT_DELTAS:
                    speed, flow, nozzle, preheat = clip_command(
                        base[0] + ds, base[1] * ff, base[2] + dn, base[3] + dp
                    )
                    cands.append(
                        {
                            "speed_mm_s": speed,
                            "flow_mm3_s": flow,
                            "flow_lag_mm3_s": flow_lag,
                            "nozzle_c": nozzle,
                            "ambient_c": ambient,
                            "layer_time_s": path / max(speed, 1.0),
                            "preheat_pct": preheat,
                            "width_lag_mm": width_lag,
                            "_ds": abs(ds),
                            "_ff": abs(ff - 1.0),
                            "_dn": abs(dn),
                            "_dp": abs(dp),
                        }
                    )
    frame = pd.DataFrame(cands)
    scored = predict_frame(frame, bundle)
    width = scored["width_hat_mm"].to_numpy()
    temp = scored["t_hat_c"].to_numpy()
    # Distance to the middle of the window, so a step that is still outside
    # the window still scores better if it moves the right way.
    score = (
        np.abs(temp - T_MID_C) / 30.0
        + np.abs(width - TARGET_WIDTH_MM) / 4.0
        + 0.008 * frame["_ds"].to_numpy()
        + 0.06 * frame["_ff"].to_numpy()
        + 0.004 * frame["_dn"].to_numpy()
        + 0.001 * frame["_dp"].to_numpy()
    )
    i = int(np.argmin(score))
    return {
        "speed_mm_s": float(frame.loc[i, "speed_mm_s"]),
        "flow_mm3_s": float(frame.loc[i, "flow_mm3_s"]),
        "nozzle_c": float(frame.loc[i, "nozzle_c"]),
        "preheat_pct": float(frame.loc[i, "preheat_pct"]),
        "width_hat_mm": float(width[i]),
        "t_hat_c": float(temp[i]),
        "p_fail": float(scored["p_fail"].iloc[i]),
        "score": float(score[i]),
    }


def explain(current: dict, advised: dict) -> str:
    """One plain sentence on why the setpoints moved. No model jargon."""
    bits = []
    if advised["speed_mm_s"] < current["speed_mm_s"] - 1:
        bits.append("slow the robot a little")
    elif advised["speed_mm_s"] > current["speed_mm_s"] + 1:
        bits.append("speed the robot up so the previous bead has less time to cool")
    if advised["flow_mm3_s"] > current["flow_mm3_s"] * 1.02:
        bits.append("raise extrusion so the bead does not go thin")
    elif advised["flow_mm3_s"] < current["flow_mm3_s"] * 0.98:
        bits.append("ease extrusion so the bead does not go fat")
    if advised["nozzle_c"] > current["nozzle_c"] + 1:
        bits.append("lift the melt temperature")
    elif advised["nozzle_c"] < current["nozzle_c"] - 1:
        bits.append("drop the melt temperature to avoid sag")
    if advised["preheat_pct"] > current["preheat_pct"] + 1:
        bits.append("add local preheat on the previous layer")
    elif advised["preheat_pct"] < current["preheat_pct"] - 1:
        bits.append("cut local preheat")
    if not bits:
        return "The setpoints already sit in the window the model likes, so it leaves them."
    return "The advisor would " + ", ".join(bits) + "."


def replay_job(group: pd.DataFrame, bundle: dict) -> dict:
    """Noise-free open loop against noise-free advice, same part, same upsets.

    Open loop uses the commanded setpoints already in the log. Closed loop
    replaces each layer's command with the advisor's, then the synthetic cell
    lays the bead. Sensor noise is off so the comparison is the controller,
    not a lucky draw.
    """
    group = group.sort_values("layer")
    open_fail = []
    closed_fail = []
    closed_width = []
    first = group.iloc[0]
    # The advisor keeps the setpoints it chose last layer. It does not
    # jump back to the original recipe, which is what made the bead fail.
    held = {
        "speed_mm_s": float(first["speed_mm_s"]),
        "flow_mm3_s": float(first["flow_mm3_s"]),
        "nozzle_c": float(first["nozzle_c"]),
        "preheat_pct": float(first["preheat_pct"]),
    }
    flow_prev_open = held["flow_mm3_s"]
    flow_prev_closed = held["flow_mm3_s"]
    width_lag = 12.0
    for _, row in group.iterrows():
        rec = row.to_dict()
        cmd_open = LayerCommand(
            float(rec["speed_mm_s"]),
            float(rec["flow_mm3_s"]),
            float(rec["nozzle_c"]),
            float(rec["preheat_pct"]),
            float(rec["path_mm"]),
            float(rec["ambient_c"]),
        )
        laid_open = simulate_layer(cmd_open, flow_prev_open, rng=None)
        open_fail.append(laid_open["bond"] == "fail")
        flow_prev_open = float(rec["flow_mm3_s"])

        state = dict(rec)
        state.update(held)
        state["flow_lag_mm3_s"] = flow_prev_closed
        state["width_lag_mm"] = width_lag
        advice = advise(state, bundle)
        cmd_closed = LayerCommand(
            advice["speed_mm_s"],
            advice["flow_mm3_s"],
            advice["nozzle_c"],
            advice["preheat_pct"],
            float(rec["path_mm"]),
            float(rec["ambient_c"]),
        )
        laid = simulate_layer(cmd_closed, flow_prev_closed, rng=None)
        closed_fail.append(laid["bond"] == "fail")
        closed_width.append(laid["width_mm"])
        flow_prev_closed = advice["flow_mm3_s"]
        width_lag = laid["width_mm"]
        held = {
            "speed_mm_s": advice["speed_mm_s"],
            "flow_mm3_s": advice["flow_mm3_s"],
            "nozzle_c": advice["nozzle_c"],
            "preheat_pct": advice["preheat_pct"],
        }
    return {
        "open_fail_rate": float(np.mean(open_fail)),
        "closed_fail_rate": float(np.mean(closed_fail)),
        "closed_width_mm": closed_width,
        "n_layers": int(len(group)),
    }


def replay_summary(df: pd.DataFrame, bundle: dict, job_indexes: list[int] | None = None) -> dict:
    if job_indexes is None:
        job_indexes = sorted(df["job_index"].unique())
    rates = []
    for j in job_indexes:
        group = df[df["job_index"] == j]
        rates.append(replay_job(group, bundle))
    open_m = float(np.mean([r["open_fail_rate"] for r in rates]))
    closed_m = float(np.mean([r["closed_fail_rate"] for r in rates]))
    return {
        "n_jobs": len(rates),
        "open_fail_rate": round(open_m, 3),
        "closed_fail_rate": round(closed_m, 3),
        "jobs": rates,
    }
