"""Stage 3 R1-M1: adaptive-EBT operating point chosen on the VALIDATION split, applied unchanged to test and COVID.

Inputs (per-step arrays saved by pilot_ebt_convergence.py; G = energy-gradient norm, P = predicted class, T = p(class 1)):
  results_paperE/raw/ebt_steps/s{seed}_{ds}_steps.npz         test   (kernels papere-ebt-{ds}-s{seed})
  results_paperE/raw/ebt_steps/s{seed}_{ds}_covid_steps.npz   COVID  (kernel papere-ebtcovid)
  results_paperE/raw/ebt_steps/vs{seed}_{ds}_val_steps.npz    val    (kernel paperE-ebtvalsel)
Gradient thresholds are quantiles of the validation norms of the same seed and draw. The selected setting per corpus is
the one with the fewest mean validation steps whose validation MCC (mean over seeds and draws) is within DELTA of three
fixed steps. Writes results_paperE/tables/e2_ebt_valsel.csv (every setting) and e2_ebt_valsel_choice.csv.
`python ebt_valsel.py --selfcheck` reproduces the test-quantile sweep (no validation files needed).
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import matthews_corrcoef

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = os.path.join(HERE, "..", "results_paperE", "raw", "ebt_steps")
TAB = os.path.join(HERE, "..", "results_paperE", "tables")
QS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CS = [0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
DELTA, DRAWS, TMAX = 0.005, 3, 8


def load(name):
    z = np.load(os.path.join(STEPS, name))
    return z["y"], [{k: z[f"{k}{d}"] for k in "GPT"} for d in range(DRAWS)]


def evaluate(y, draws, taus):
    """Rows for every setting; taus[d][q] = gradient threshold for draw d."""
    rows = []
    for d, r in enumerate(draws):
        G, P, T = r["G"], r["P"], r["T"]
        n = np.arange(len(P))
        for t in (1, 2, 3, 8):
            rows.append(dict(draw=d, rule="fixed", param=t, steps=t, mcc=matthews_corrcoef(y, P[:, t - 1])))
        for q in QS:
            below = G < taus[d][q]
            stop = np.where(below.any(1), below.argmax(1), TMAX - 1)
            rows.append(dict(draw=d, rule="gradnorm", param=q, steps=(stop + 1).mean(), mcc=matthews_corrcoef(y, P[n, stop])))
        conf = np.maximum(T, 1 - T)
        for c in CS:
            hit = conf >= c
            stop = np.where(hit.any(1), hit.argmax(1), TMAX - 1)
            rows.append(dict(draw=d, rule="confidence", param=c, steps=(stop + 1).mean(), mcc=matthews_corrcoef(y, P[n, stop])))
    return pd.DataFrame(rows)


def own_taus(draws):
    return [dict(zip(QS, np.quantile(r["G"], QS))) for r in draws]


def selfcheck():
    """Thresholds from the evaluation texts' own norms must reproduce e2_ebt_sweep.csv (LIAR q=0.9: 1.773 steps, 0.229)."""
    y, dr = load("s42_liar_steps.npz")
    got = evaluate(y, dr, own_taus(dr))
    ref = pd.read_csv(os.path.join(TAB, "e2_ebt_sweep.csv")).query("dataset == 'liar' and target == 'test' and seed == 42")
    for rule, col in (("confidence", "param"), ("fixed", "param")):
        a = got[got.rule == rule].groupby("param").mcc.mean().round(6)
        b = ref[ref.rule == rule].groupby(col).mcc.mean().round(6)
        i = a.index.intersection(b.index); assert len(i) >= 4 and np.allclose(a.loc[i], b.loc[i]), (rule, a, b)
    g = got[got.rule == "gradnorm"].groupby("param")[["steps", "mcc"]].mean()
    r = ref[ref.rule == "gradnorm"].sort_values("param").assign(qi=lambda x: np.arange(len(x)) // DRAWS)
    r = r.groupby("qi")[["mean_steps", "mcc"]].mean().set_index(pd.Index(QS))
    assert np.allclose(g.steps, r.mean_steps) and np.allclose(g.mcc, r.mcc), (g, r)
    print("selfcheck OK: LIAR s42 q=0.9", g.loc[0.9].round(3).to_dict())


def main():
    rows = []
    for ds in ("liar", "fakenewsnet", "isot"):
        for s in (42, 43, 44):
            vy, vd = load(f"vs{s}_{ds}_val_steps.npz")
            taus = [dict(zip(QS, np.quantile(r["G"], QS))) for r in vd]  # validation norms, same draw
            for split, f in (("val", None), ("test", f"s{s}_{ds}_steps.npz"), ("covid", f"s{s}_{ds}_covid_steps.npz")):
                y, dr = (vy, vd) if f is None else load(f)
                rows.append(evaluate(y, dr, taus).assign(dataset=ds, seed=s, split=split))
    allr = pd.concat(rows)
    allr.to_csv(os.path.join(TAB, "e2_ebt_valsel.csv"), index=False)
    m = allr.groupby(["dataset", "split", "rule", "param"])[["steps", "mcc"]].mean().reset_index()
    pick = []
    for ds, v in m[m.split == "val"].groupby("dataset"):
        t3 = v.query("rule == 'fixed' and param == 3").mcc.item()
        ok = v[(v.rule != "fixed") & (v.mcc >= t3 - DELTA)].sort_values("steps")
        best = ok.iloc[0] if len(ok) else v.query("rule == 'fixed' and param == 3").iloc[0]
        for split in ("val", "test", "covid"):
            x = m[(m.dataset == ds) & (m.split == split)]
            sel = x[(x.rule == best.rule) & (x.param == best.param)].iloc[0]
            ref = x.query("rule == 'fixed' and param == 3").iloc[0]
            pick.append(dict(dataset=ds, split=split, rule=best.rule, param=best.param, steps=sel.steps,
                             mcc=sel.mcc, mcc_T3=ref.mcc, diff=sel.mcc - ref.mcc))
    out = pd.DataFrame(pick)
    out.to_csv(os.path.join(TAB, "e2_ebt_valsel_choice.csv"), index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    selfcheck() if "--selfcheck" in sys.argv else main()
