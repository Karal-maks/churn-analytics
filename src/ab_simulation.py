import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.ab_utils import mde_absolute, n_per_arm, simulate, z_pvalue

SNAPSHOT = "2011-09-01"
R = 0.5                      # decision setting whose validation threshold we reuse
ALPHA = 0.05
SAVE_RATES = [0.0, 0.05, 0.10, 0.20]
REPS = 2000


def main():
    pred = pd.read_csv("results/test_predictions.csv", parse_dates=["cutoff"])
    dec = pd.DataFrame(json.load(open("results/metrics.json"))["decision"])
    thr = float(dec.loc[dec["r"] == R, "model_threshold"].iloc[0])
    snap = pred[pred["cutoff"] == SNAPSHOT]
    elig = snap[snap["score_lgbm_v2"] >= thr]
    y = elig["churned"].values.astype(int)
    N, p0, base = len(y), float(y.mean()), float(snap["churned"].mean())

    print("SEMI-SYNTHETIC SIMULATION: control outcomes are real, treatment effects are assumed.")
    print(f"snapshot {SNAPSHOT} | model threshold {thr:.2f} | eligible (flagged) customers: {N}")
    print(f"churn rate among flagged: {p0:.3f} | churn rate among all active customers: {base:.3f}")

    # 1. sample-size planning
    rows = [{"abs_churn_reduction": d, "relative_reduction": round(d / p0, 3),
             "n_per_arm": n_per_arm(p0, d), "customers_needed": 2 * n_per_arm(p0, d),
             "fits_in_eligible_pool": 2 * n_per_arm(p0, d) <= N}
            for d in (0.02, 0.03, 0.05, 0.08, 0.10)]
    mde = mde_absolute(p0, N // 2)
    print("\n== sample size for 80% power, alpha 0.05, two-sided ==")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"smallest detectable churn reduction using all {N} flagged customers: "
          f"{mde:.3f} ({mde / p0:.0%} relative)")

    # 2. one illustrative experiment
    rng = np.random.default_rng(0)
    s = 0.10
    yo = y[rng.permutation(N)]
    t = rng.random(N) < 0.5
    yo = np.where(t & (yo == 1) & (rng.random(N) < s), 0, yo)
    n_t, n_c, c_t, c_c = t.sum(), (~t).sum(), yo[t].sum(), yo[~t].sum()
    pt, pc = c_t / n_t, c_c / n_c
    se = np.sqrt(pt * (1 - pt) / n_t + pc * (1 - pc) / n_c)
    diff = pt - pc
    pval = float(z_pvalue(c_t, n_t, c_c, n_c))
    print(f"\n== one simulated experiment (assumed save rate {s:.0%}, true effect "
          f"about {s * p0:.3f}) ==")
    print(f"treatment {n_t} customers churn {pt:.3f} | control {n_c} customers churn {pc:.3f}")
    print(f"difference {diff:+.3f}, 95% CI [{diff - 1.96 * se:+.3f}, {diff + 1.96 * se:+.3f}], p = {pval:.4f}")
    print("this is a single random draw; repeating it with another seed gives different numbers")

    # 3. operating characteristics
    ops = []
    for sr in SAVE_RATES:
        pv = simulate(y, sr, REPS, 1, np.random.default_rng(100 + int(sr * 100)))
        ops.append({"assumed_save_rate": sr, "expected_churn_reduction": round(sr * p0, 3),
                    "rejection_rate": round(float(np.mean(pv[:, -1] < ALPHA)), 3)})
    print(f"\n== rejection rate over {REPS} simulated experiments (alpha {ALPHA}) ==")
    print("at save rate 0 this is the false-positive rate; otherwise it is the power")
    print(pd.DataFrame(ops).to_string(index=False))

    # 4. peeking
    pv5 = simulate(y, 0.0, REPS, 5, np.random.default_rng(7))
    final_only = float(np.mean(pv5[:, -1] < ALPHA))
    any_look = float(np.mean((pv5 < ALPHA).any(axis=1)))
    bonf = float(np.mean((pv5 < ALPHA / 5).any(axis=1)))
    print("\n== false positives when there is NO effect and results are checked 5 times ==")
    print(f"single final analysis:                {final_only:.3f}")
    print(f"stop at the first p < {ALPHA} of 5 looks:   {any_look:.3f}")
    print(f"same looks with Bonferroni ({ALPHA / 5:.2f} each): {bonf:.3f}")

    # 5. targeting value under the assumed constant save rate
    print("\n== expected customers saved per 1,000 offers (assumes every churner is equally savable) ==")
    tg = [{"assumed_save_rate": sr, "model_targeted": round(1000 * p0 * sr, 1),
           "random_targeted": round(1000 * base * sr, 1)} for sr in (0.05, 0.10, 0.20)]
    print(pd.DataFrame(tg).to_string(index=False))

    # figure
    grid = np.linspace(0, 0.3, 7)
    power = [float(np.mean(simulate(y, g, REPS // 2, 1, np.random.default_rng(11))[:, -1] < ALPHA)) for g in grid]
    looks_grid = [1, 2, 3, 5, 10]
    fpr = [float(np.mean((simulate(y, 0.0, REPS // 2, k, np.random.default_rng(13)) < ALPHA).any(axis=1)))
           for k in looks_grid]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].plot(grid * p0, power, "o-")
    axes[0].axhline(0.8, color="gray", ls="--", lw=1)
    axes[0].set(xlabel="true absolute churn reduction", ylabel="power", title=f"Power with {N} customers")
    axes[1].plot(looks_grid, fpr, "o-")
    axes[1].axhline(ALPHA, color="gray", ls="--", lw=1)
    axes[1].set(xlabel="number of interim looks", ylabel="false-positive rate", title="Cost of peeking (no true effect)")
    fig.tight_layout()
    fig.savefig("results/ab_simulation.png", dpi=150)

    json.dump({"eligible": N, "p0": p0, "mde": mde, "operating_characteristics": ops,
               "peeking": {"final_only": final_only, "any_look": any_look, "bonferroni": bonf}},
              open("results/ab_simulation.json", "w"), indent=2, default=float)
    print("\nsaved results/ab_simulation.png and results/ab_simulation.json")


if __name__ == "__main__":
    main()