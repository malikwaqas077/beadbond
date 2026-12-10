import pytest

from beadbond.control import advise, explain, replay_job
from beadbond.model import train_models
from beadbond.plant import FLOW_HI, FLOW_LO, NOZZLE_HI, NOZZLE_LO, SPEED_HI, SPEED_LO
from beadbond.synth import generate


@pytest.fixture(scope="module")
def trained():
    df = generate(seed=11)
    return df, train_models(df)


def test_advice_stays_inside_safe_setpoints(trained):
    df, bundle = trained
    row = df[df["bond"] == "fail"].iloc[0].to_dict()
    advice = advise(row, bundle)
    assert SPEED_LO <= advice["speed_mm_s"] <= SPEED_HI
    assert FLOW_LO <= advice["flow_mm3_s"] <= FLOW_HI
    assert NOZZLE_LO <= advice["nozzle_c"] <= NOZZLE_HI
    assert 0 <= advice["preheat_pct"] <= 100
    text = explain(row, advice)
    assert text.startswith("The advisor")
    assert "—" not in text


def test_closed_loop_fails_less_on_a_cold_long_part(trained):
    df, bundle = trained
    job = df[df["archetype"] == "cold_long"].groupby("job_index").size().index[0]
    # Use a later cold job so it was not memorised as the only training example.
    cold_jobs = sorted(df.loc[df["archetype"] == "cold_long", "job_index"].unique())
    job = cold_jobs[-1]
    result = replay_job(df[df["job_index"] == job], bundle)
    assert result["open_fail_rate"] > 0.4
    assert result["closed_fail_rate"] < result["open_fail_rate"] - 0.15


def test_closed_loop_fails_less_when_the_bead_is_starved(trained):
    df, bundle = trained
    fast_jobs = sorted(df.loc[df["archetype"] == "fast_starved", "job_index"].unique())
    result = replay_job(df[df["job_index"] == fast_jobs[-1]], bundle)
    assert result["closed_fail_rate"] < result["open_fail_rate"] - 0.15
