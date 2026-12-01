import pandas as pd
from sklearn.metrics import roc_auc_score

from src.db import get_engine

engine = get_engine()
df = pd.read_sql("SELECT * FROM snapshot_features", engine)

rows = []
for cutoff, g in df.groupby("cutoff"):
    rows.append({
        "cutoff": cutoff,
        "active_customers": len(g),
        "churn_rate": round(g["churned"].mean(), 3),
        "recency_only_auroc": round(roc_auc_score(g["churned"], g["recency_days"]), 3),
    })
print(pd.DataFrame(rows).to_string(index=False))
print(f"\ntotal rows: {len(df)} | customers: {df['customer_id'].nunique()} "
      f"| overall churn rate: {df['churned'].mean():.3f}")