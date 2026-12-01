import lightgbm as lgb
import numpy as np

from src.modeling import FEATURES_V2, load, split

_, _, test = split(load())
booster = lgb.Booster(model_file="artifacts/churn_lgbm_v2.txt")
s = booster.predict(test[FEATURES_V2].values, pred_contrib=True)[:, FEATURES_V2.index("std_gap_days")]
miss = test.std_gap_days.isna().values
print(f"mean |SHAP| of std_gap_days: missing rows {np.abs(s[miss]).mean():.3f} | present rows {np.abs(s[~miss]).mean():.3f}")
print(f"share of the feature's total |SHAP| from missing rows: {np.abs(s[miss]).sum() / np.abs(s).sum():.1%}")
print(f"mean SHAP when missing: {s[miss].mean():+.3f} (positive = pushes toward churn)")