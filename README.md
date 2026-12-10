# BeadBond

**Live demo:** https://waqas-thinkcentre-m91p.tail92ae0.ts.net/beadbond/ · **Video walkthrough:** attached to the [v0.1.0 release](https://github.com/malikwaqas077/beadbond/releases/tag/v0.1.0)

Synthetic process-control demo for large-format additive manufacturing. Built for the University of Exeter × Rapid Fusion KTP (vacancy 0899, jobs.ac.uk DTU695).

This is not a Rapid Fusion print, not a real polymer, and not software that should drive a machine. The print log is generated from a pellet-extruder cell I invented. Bead size (target 12 mm) and the bonding window (142–188 °C) are choices I made so the problem is visible. They are not a material datasheet and not Rapid Fusion process settings.

BeadBond ingests that log, fits a bead-geometry model and a cooling model on the earlier prints, and checks them on the later ones. For a bad layer it suggests a small change to robot speed, extrusion, melt temperature or local preheat. On a noise-free replay of the same synthetic cell, those changes cut the failure rate. A good score here only means the fit recovered effects I put in the cell (pellet-feed lag, bead tear when the robot is fast and the bead is starved, and local preheat). It is not a result from a real LFAM machine.

It does not do finite element analysis, DSC, TGA, or any lab measurement. Advice is once per layer, inside fixed setpoint limits. It is not a motion controller.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/build.py
streamlit run app.py
```

Tests:

```bash
pytest
```

## What the held-out prints show

Figures below come from `python scripts/build.py` (seed 11, 24 prints, 40 layers each). Later prints are held out.

| | Fitted model | Flow/speed rule |
|---|---|---|
| Bead width RMSE | 0.41 mm | 0.65 mm |
| Interface temperature RMSE | 2.4 °C | 31.3 °C |
| Failure F1 | 1.00 | 0.84 |

The cooling time constant estimated from the training prints is 260 s, which is the constant the cell was built with. The rule uses that same time constant but ignores preheat and lag, so it misses layers that only pass or fail because of local preheat.

Noise-free replay, original setpoints against the advisor:

| Print | Open loop | With advisor |
|---|---|---|
| Long and cold | 100% fail | 2.5% fail |
| Fast, starved bead | 100% fail | 7.5% fail |
| Already in the window | 0% fail | 0% fail |

## Layout

- `beadbond/plant.py` is the made-up cell.
- `beadbond/synth.py` writes the print log.
- `beadbond/model.py` fits geometry and cooling on the earlier prints.
- `beadbond/control.py` searches a small setpoint step and replays a print.
- `app.py` is the dashboard.

Screenshots in `docs/` are the dashboard on this synthetic log.

Repository: https://github.com/malikwaqas077/beadbond
