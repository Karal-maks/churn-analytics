import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

DEMO = Path("demo")
pytestmark = pytest.mark.skipif(not (DEMO / "model.txt").exists(),
                                reason="run python -m src.export_demo first")


def test_model_reproduces_saved_scores():
    meta = json.loads((DEMO / "meta.json").read_text())
    df = pd.read_csv(DEMO / "test_features.csv")
    booster = lgb.Booster(model_file=str(DEMO / "model.txt"))
    p = booster.predict(df[meta["features"]].to_numpy(dtype=float))
    assert np.allclose(p, df["score"].to_numpy(), atol=1e-6)


def test_demo_data_shape_and_keys():
    df = pd.read_csv(DEMO / "test_features.csv", parse_dates=["cutoff"])
    assert df["cutoff"].dt.date.nunique() == 2
    assert not df.duplicated(["cutoff", "customer_id"]).any()
    assert set(df["churned"].unique()) <= {0, 1}


def test_app_runs_without_error():
    from streamlit.testing.v1 import AppTest
    script = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")
    at = AppTest.from_file(script, default_timeout=120).run()
    assert not at.exception