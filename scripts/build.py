"""Train on the synthetic print log and write the files the dashboard reads."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from beadbond.control import replay_job  # noqa: E402
from beadbond.model import metrics_for, train_models  # noqa: E402
from beadbond.synth import generate  # noqa: E402


def main() -> None:
    fast = "--fast" in sys.argv
    df = generate(seed=11, n_jobs=12 if fast else 24, layers=20 if fast else 40)
    bundle = train_models(df, fast=fast)
    metrics = metrics_for(df, bundle)
    metrics["fast"] = fast
    if not fast:
        replays = {}
        for name in ("cold_long", "fast_starved", "in_window"):
            jobs = sorted(df.loc[df["archetype"] == name, "job_index"].unique())
            # Last job of each family sits in the held-out block.
            result = replay_job(df[df["job_index"] == jobs[-1]], bundle)
            replays[name] = {
                "job_index": int(jobs[-1]),
                "open_fail_rate": round(result["open_fail_rate"], 3),
                "closed_fail_rate": round(result["closed_fail_rate"], 3),
            }
        metrics["replay"] = replays
    data = ROOT / "data"
    results = ROOT / "results"
    data.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    df.to_csv(data / "synthetic_layers.csv", index=False)
    (results / "model.json").write_text(json.dumps(bundle, indent=2) + "\n")
    (results / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
