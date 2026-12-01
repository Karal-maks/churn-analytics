import pandas as pd

from src.db import get_engine

FEATURES_V1 = ["recency_days", "tenure_days", "frequency_total", "frequency_90d",
               "frequency_30d", "monetary_total", "monetary_90d", "avg_order_value"]
FEATURES_V2 = FEATURES_V1 + ["avg_gap_days", "std_gap_days", "recency_gap_ratio",
                             "n_products", "monetary_prev90d", "n_returns", "is_uk"]

HORIZON = pd.Timedelta(days=90)
TRAIN_LAST = pd.Timestamp("2011-01-01")
VAL_CUTOFFS = [pd.Timestamp("2011-04-01"), pd.Timestamp("2011-05-01")]
TEST_CUTOFFS = [pd.Timestamp("2011-08-01"), pd.Timestamp("2011-09-01")]


def load():
    df = pd.read_sql("SELECT * FROM snapshot_features_v2", get_engine())
    df["cutoff"] = pd.to_datetime(df["cutoff"])
    df[FEATURES_V2] = df[FEATURES_V2].astype("float64")  # Postgres numeric arrives as Decimal
    df["churned"] = df["churned"].astype(int)
    return df.sort_values(["cutoff", "customer_id"]).reset_index(drop=True)


def split(df):
    """Time-based split. A snapshot's label looks 90 days ahead, so sets must be 90+ days apart."""
    train = df[df.cutoff <= TRAIN_LAST].reset_index(drop=True)
    val = df[df.cutoff.isin(VAL_CUTOFFS)].reset_index(drop=True)
    test = df[df.cutoff.isin(TEST_CUTOFFS)].reset_index(drop=True)
    assert train.cutoff.max() + HORIZON <= val.cutoff.min()
    assert val.cutoff.max() + HORIZON <= test.cutoff.min()
    return train, val, test