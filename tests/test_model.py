import pytest

from beadbond.model import metrics_for, split_mask, train_models
from beadbond.synth import generate


@pytest.fixture(scope="module")
def trained():
    df = generate(seed=11)
    bundle = train_models(df)
    return df, bundle


def test_log_is_marked_synthetic(trained):
    df, _ = trained
    assert set(df["synthetic"].unique()) == {True}
    assert df["job_id"].nunique() == 24
    causes = set(df["cause"].str.split("+").explode())
    assert "cold" in causes
    assert "ok" in causes


def test_both_classes_exist_in_train_and_test(trained):
    df, _ = trained
    train = split_mask(df)
    assert df.loc[train, "fail"].nunique() == 2
    assert df.loc[~train, "fail"].nunique() == 2


def test_model_beats_the_flow_over_speed_rule(trained):
    df, bundle = trained
    m = metrics_for(df, bundle)
    assert m["width_rmse_mm"] < m["width_rmse_rule_mm"] * 0.85
    assert m["temp_rmse_c"] < m["temp_rmse_rule_c"] * 0.7
    assert m["fail_f1"] > m["fail_f1_rule"] + 0.03
    assert m["synthetic"] is True
