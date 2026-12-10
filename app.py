"""Dashboard for one synthetic LFAM print log.

Run from the repo root after `python scripts/build.py`:

    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from beadbond.control import advise, explain, replay_job
from beadbond.model import predict
from beadbond.plant import T_BOND_HI_C, T_BOND_LO_C, TARGET_WIDTH_MM, WIDTH_HI_MM, WIDTH_LO_MM

ROOT = Path(__file__).resolve().parent
BANNER = (
    "Synthetic data only. This is not a Rapid Fusion print, not a real polymer grade, "
    "and not a model that should drive a machine. Bonding temperatures and bead sizes "
    "were chosen so the control problem is visible."
)


@st.cache_resource
def load():
    df = pd.read_csv(ROOT / "data" / "synthetic_layers.csv")
    bundle = json.loads((ROOT / "results" / "model.json").read_text())
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    scored = predict(df, bundle)
    return scored, bundle, metrics


def _band(fig, lo, hi, colour):
    fig.add_hrect(y0=lo, y1=hi, fillcolor=colour, opacity=0.12, line_width=0)


def print_charts(job: pd.DataFrame):
    width = go.Figure()
    width.add_trace(
        go.Scatter(
            x=job["layer"],
            y=job["width_mm"],
            name="Measured width",
            mode="lines",
            line=dict(color="#0f3d5e", width=2),
        )
    )
    width.add_trace(
        go.Scatter(
            x=job["layer"],
            y=job["width_hat_mm"],
            name="Model",
            mode="lines",
            line=dict(color="#c46b2d", width=2, dash="dot"),
        )
    )
    _band(width, WIDTH_LO_MM, WIDTH_HI_MM, "#2f7d4a")
    width.update_layout(
        title="Bead width",
        xaxis_title="Layer",
        yaxis_title="mm",
        height=320,
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(orientation="h"),
    )
    temp = go.Figure()
    temp.add_trace(
        go.Scatter(
            x=job["layer"],
            y=job["t_interface_c"],
            name="Interface temperature",
            mode="lines",
            line=dict(color="#8c2f39", width=2),
        )
    )
    if "t_hat_c" in job.columns:
        temp.add_trace(
            go.Scatter(
                x=job["layer"],
                y=job["t_hat_c"],
                name="Model",
                mode="lines",
                line=dict(color="#c46b2d", width=2, dash="dot"),
            )
        )
    _band(temp, T_BOND_LO_C, T_BOND_HI_C, "#2f7d4a")
    temp.update_layout(
        title="Temperature of the previous layer when the next bead lands",
        xaxis_title="Layer",
        yaxis_title="°C",
        height=320,
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(orientation="h"),
    )
    return width, temp


def main():
    st.set_page_config(page_title="BeadBond", layout="wide")
    missing = not (ROOT / "results" / "model.json").exists()
    if missing:
        st.error("No trained model yet. From the repo root run: python scripts/build.py")
        return

    df, bundle, metrics = load()
    st.markdown(f"**BeadBond.** {BANNER}")
    st.caption(
        "University of Exeter × Rapid Fusion KTP, vacancy 0899. "
        "A pellet-extruder cell I invented, so the software has something to control."
    )

    jobs = list(df["job_id"].unique())
    default = next(j for j in reversed(list(jobs)) if str(j).endswith("cold_long"))
    with st.sidebar:
        job_id = st.selectbox("Print", jobs, index=jobs.index(default))
        st.markdown(
            f"Target bead **{TARGET_WIDTH_MM:.0f} mm** "
            f"(window {WIDTH_LO_MM:.0f}–{WIDTH_HI_MM:.1f}). "
            f"Bond window **{T_BOND_LO_C:.0f}–{T_BOND_HI_C:.0f} °C**. "
            "Both limits are part of the synthetic cell."
        )

    job = df[df["job_id"] == job_id].sort_values("layer")
    fails = job[job["bond"] == "fail"]
    log_tab, cause_tab, model_tab, advice_tab, limits_tab = st.tabs(
        ["Print log", "Failure causes", "Model vs rule", "Setpoint advice", "Limits"]
    )

    with log_tab:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Layers", f"{len(job)}")
        c2.metric("Failed layers", f"{len(fails)} ({len(fails) / len(job):.0%})")
        c3.metric("Mean |width error|", f"{(job['width_mm'] - TARGET_WIDTH_MM).abs().mean():.2f} mm")
        c4.metric("Mean interface", f"{job['t_interface_c'].mean():.0f} °C")
        st.write(
            f"Part family `{job['archetype'].iloc[0]}`. "
            f"Path {job['path_mm'].iloc[0]:.0f} mm, ambient {job['ambient_c'].iloc[0]:.0f} °C. "
            "The shaded bands are the synthetic windows."
        )
        wfig, tfig = print_charts(job)
        st.plotly_chart(wfig, use_container_width=True)
        st.plotly_chart(tfig, use_container_width=True)
        st.subheader("Layers a reviewer would stop on")
        show = fails[["layer", "cause", "width_mm", "t_interface_c", "p_fail", "speed_mm_s", "flow_mm3_s", "nozzle_c", "preheat_pct"]]
        st.dataframe(show.round(2), use_container_width=True, hide_index=True, height=280)

    with cause_tab:
        causes = (
            df["cause"]
            .str.split("+")
            .explode()
            .value_counts()
        )
        order = [c for c in ("cold", "tear", "narrow", "wide", "sag", "ok") if c in causes.index]
        fig = go.Figure(go.Bar(x=order, y=[int(causes[c]) for c in order], marker_color="#0f3d5e"))
        fig.update_layout(
            title="Why layers pass or fail, across every synthetic print",
            yaxis_title="Layers",
            height=380,
            margin=dict(l=40, r=20, t=40, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)
        st.write(
            "Cold means the previous bead had fallen below the bonding window before the next one arrived. "
            "Tear means the robot was fast and the extruder had not kept the cross-section up. "
            "Narrow and wide are geometry. Sag is an interface hot enough to slump the bead. "
            "A layer can carry more than one of these."
        )
        st.write(
            f"Across {metrics['n_jobs']} prints and {metrics['n_layers']} layers, "
            f"{metrics['fail_rate']:.0%} of layers fail at least one check."
        )

    with model_tab:
        st.write(
            "Held-out prints are the later jobs. The fitted model estimates pellet-feed lag, "
            "how much temperature the bead loses leaving the nozzle, the cooling time constant, "
            "and how much local preheat is worth. The rule is commanded flow divided by speed "
            "and one fixed cooling time. It ignores lag and preheat."
        )
        a, b, c, d = st.columns(4)
        a.metric("Width RMSE, model", f"{metrics['width_rmse_mm']:.2f} mm")
        b.metric("Width RMSE, rule", f"{metrics['width_rmse_rule_mm']:.2f} mm")
        c.metric("Interface RMSE, model", f"{metrics['temp_rmse_c']:.1f} °C")
        d.metric("Interface RMSE, rule", f"{metrics['temp_rmse_rule_c']:.1f} °C")
        st.write(
            f"On the same held-out prints the failure-class F1 is {metrics['fail_f1']:.2f} "
            f"for the model and {metrics['fail_f1_rule']:.2f} for the rule."
        )
        st.write(
            "A better score here means the model recovered effects that were built into the synthetic cell. "
            "It is not evidence about a real LFAM machine."
        )
        if "replay" in metrics:
            st.subheader("Same prints, run again with the advisor")
            rows = []
            for name, rec in metrics["replay"].items():
                rows.append(
                    {
                        "Print family": name,
                        "Open-loop fail rate": f"{rec['open_fail_rate']:.1%}",
                        "With advisor": f"{rec['closed_fail_rate']:.1%}",
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.caption("Noise-free replay on the synthetic cell. Open loop uses the original setpoints.")

    with advice_tab:
        st.write(
            "Pick a layer. The advisor tries nearby setpoints and keeps the one with a bead "
            "near 12 mm and a lower chance of failure. Layer time is the path divided by speed, "
            "so going faster also leaves the previous bead hotter, and flow has to keep up."
        )
        layer_no = st.selectbox(
            "Layer",
            job["layer"].tolist(),
            index=int(fails["layer"].iloc[0]) if len(fails) else 0,
        )
        row = job[job["layer"] == layer_no].iloc[0]
        advice = advise(row.to_dict(), bundle)
        st.write(explain(row.to_dict(), advice))
        left, right = st.columns(2)
        with left:
            st.markdown("**Commanded now**")
            st.write(
                f"Speed {row['speed_mm_s']:.0f} mm/s · flow {row['flow_mm3_s']:.0f} mm³/s · "
                f"melt {row['nozzle_c']:.0f} °C · preheat {row['preheat_pct']:.0f}%"
            )
            st.write(
                f"Laid bead {row['width_mm']:.2f} mm · interface {row['t_interface_c']:.0f} °C · "
                f"{row['bond']} ({row['cause']})"
            )
            st.write(f"Model chance of failure {row['p_fail']:.0%}")
        with right:
            st.markdown("**Advised for this layer**")
            st.write(
                f"Speed {advice['speed_mm_s']:.0f} mm/s · flow {advice['flow_mm3_s']:.0f} mm³/s · "
                f"melt {advice['nozzle_c']:.0f} °C · preheat {advice['preheat_pct']:.0f}%"
            )
            st.write(
                f"Predicted bead {advice['width_hat_mm']:.2f} mm · "
                f"predicted chance of failure {advice['p_fail']:.0%}"
            )
        st.subheader("Replay the whole print on the synthetic cell")
        st.write(
            "Each layer is laid again with the advisor in the loop, without sensor noise. "
            "This is the made-up cell, not a Rapid Fusion robot."
        )
        with st.spinner("Replaying"):
            replay = replay_cached(job_id)
        e, f = st.columns(2)
        e.metric("Fail rate, original setpoints", f"{replay['open_fail_rate']:.1%}")
        f.metric("Fail rate, with advisor", f"{replay['closed_fail_rate']:.1%}")

    with limits_tab:
        st.markdown(
            """
**What BeadBond is.** A print log goes in. A model estimates bead width and whether the layer will fail. An advisor suggests a small change to speed, flow, melt temperature or local preheat.

**What it is not.**

- Not a real polymer. There is no grade, no datasheet, and no DSC or TGA trace.
- Not finite element analysis, and not ABAQUS. Cooling is a single time constant with a width term.
- Not validated on a Rapid Fusion cell, or on any machine.
- Not a motion controller. Advice is once per layer, inside fixed setpoint limits.
- The good scores are on data this program generated. They show the model can recover a plant it was shown, which is the starting point for a KTP, not the result of one.
            """
        )


@st.cache_data(show_spinner=False)
def replay_cached(job_id: str) -> dict:
    df, bundle, _ = load()
    group = df[df["job_id"] == job_id]
    result = replay_job(group, bundle)
    return {
        "open_fail_rate": result["open_fail_rate"],
        "closed_fail_rate": result["closed_fail_rate"],
    }


if __name__ == "__main__":
    main()
else:
    main()
