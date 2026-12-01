import json
import shutil
from pathlib import Path

import pandas as pd

from src.modeling import FEATURES_V2, load, split


def main():
    out = Path("demo")
    out.mkdir(exist_ok=True)
    _, _, test = split(load())
    saved = pd.read_csv("results/test_predictions.csv", parse_dates=["cutoff"])
    assert (saved["customer_id"].values == test["customer_id"].values).all()
    assert (saved["cutoff"].values == test["cutoff"].values).all()

    demo = test[["cutoff", "customer_id", "churned"] + FEATURES_V2].copy()
    demo["score"] = saved["score_lgbm_v2"].values
    demo.to_csv(out / "test_features.csv", index=False)
    shutil.copy("artifacts/churn_lgbm_v2.txt", out / "model.txt")
    shutil.copy("results/metrics.json", out / "metrics.json")
    meta = {"features": FEATURES_V2,
            "snapshots": sorted({str(c.date()) for c in test["cutoff"]})}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {len(demo)} rows, {demo['cutoff'].nunique()} snapshots to {out}/")


if __name__ == "__main__":
    main()