"""Build a print log from the synthetic cell.

Each job is one part: a fixed path length, with setpoints that stay put
until a mid-print step (a pellet-feed change or a melt-temperature drift).
That step is what makes feed lag visible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from beadbond.plant import (
    NOMINAL_FLOW_MM3_S,
    LayerCommand,
    simulate_layer,
)

ARCHETYPES = (
    # name, path_mm, speed, flow_scale, nozzle, preheat
    ("in_window", 4800.0, 52.0, 1.00, 232.0, 15.0),
    ("fast_starved", 8600.0, 90.0, 0.78, 226.0, 0.0),
    ("slow_overfill", 3400.0, 34.0, 1.22, 240.0, 10.0),
    ("cold_long", 10500.0, 46.0, 1.00, 200.0, 0.0),
    # Same bead as in_window. High local preheat pushes the interface into sag.
    # A rule that ignores preheat calls these layers good.
    ("preheat_sag", 4200.0, 52.0, 1.00, 230.0, 0.0),
    # A long bead run that is too cold unless local preheat is on.
    ("preheat_save", 9000.0, 52.0, 1.00, 205.0, 0.0),
)

N_JOBS = 24  # four jobs of each of the six families
LAYERS = 40


def generate(seed: int = 11, n_jobs: int = N_JOBS, layers: int = LAYERS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for j in range(n_jobs):
        name, path, speed, scale, nozzle, preheat = ARCHETYPES[j % len(ARCHETYPES)]
        path_j = path * float(rng.uniform(0.92, 1.08))
        speed_j = speed + float(rng.normal(0, 1.5))
        scale_j = scale + float(rng.normal(0, 0.02))
        nozzle_j = nozzle + float(rng.normal(0, 1.5))
        family = j // len(ARCHETYPES)
        if name == "preheat_sag":
            preheat_j = 70.0 if family % 2 == 0 else 0.0
        elif name == "preheat_save":
            preheat_j = 0.0 if family % 2 == 0 else 80.0
        else:
            preheat_j = float(np.clip(preheat + rng.normal(0, 3), 0, 100))
        ambient = float(rng.uniform(18.0, 26.0))
        # Mid-print upset: feed drops, or the melt drifts down.
        upset_at = int(rng.integers(28, 48))
        upset_flow = float(rng.choice([0.82, 1.0, 1.15]))
        upset_nozzle = float(rng.choice([-12.0, 0.0, 8.0]))
        flow_cmd = NOMINAL_FLOW_MM3_S * scale_j
        flow_prev = flow_cmd
        for layer in range(layers):
            speed_l, flow_l, nozzle_l, pre_l = speed_j, flow_cmd, nozzle_j, preheat_j
            if layer >= upset_at:
                flow_l = flow_cmd * upset_flow
                nozzle_l = nozzle_j + upset_nozzle
            cmd = LayerCommand(speed_l, flow_l, nozzle_l, pre_l, path_j, ambient)
            out = simulate_layer(cmd, flow_prev, rng)
            out.update(
                {
                    "job_id": f"J{j:02d}-{name}",
                    "archetype": name,
                    "layer": layer,
                    "job_index": j,
                }
            )
            rows.append(out)
            flow_prev = flow_l
    df = pd.DataFrame(rows)
    df["width_lag_mm"] = df.groupby("job_id")["width_mm"].shift(1)
    df["width_lag_mm"] = df["width_lag_mm"].fillna(12.0)
    df["fail"] = (df["bond"] == "fail").astype(int)
    return df
