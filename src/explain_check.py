from src.modeling import load, split

train, _, test = split(load())
print("frequency_30d in test: min", test.frequency_30d.min(), "max", test.frequency_30d.max(),
      "distinct values", test.frequency_30d.nunique())
nan = test.std_gap_days.isna()
print(f"std_gap_days missing in {nan.mean():.1%} of test rows | churn rate when missing "
      f"{test.churned[nan].mean():.3f} vs present {test.churned[~nan].mean():.3f}")
print("frequency_total range when std_gap_days is missing:",
      test.frequency_total[nan].min(), "to", test.frequency_total[nan].max())