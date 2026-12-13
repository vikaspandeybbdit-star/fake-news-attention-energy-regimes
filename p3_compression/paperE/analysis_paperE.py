"""Paper E analysis: every table the manuscript uses, from the pulled kernel outputs.

input : p3_compression/results_paperE/raw/<slug>/...   (pull_paperE.py)
output: p3_compression/results_paperE/tables/*.csv  and  results_paperE/summary.md

Rerun after every pull; nothing here is hand-entered. Tables:
  e1_runs, e1_summary, e1_tests        long-document regime (per seed, mean/sd, Welch t vs chunkBERT)
  e2_ebt_metrics                       EBT retrain test metrics (T=3)
  e2_ebt_sweep                         fixed T vs adaptive rules (test + COVID), per seed, draws averaged
  e2_ebt_adaptive                      cheapest adaptive config matching fixed-T3 MCC (within DELTA)
  e2_ebt_energy                        measured mJ/item of adaptive EBT (energy_ebt_adaptive.py), if pulled
  e2_earlyexit                         BERT early exit: layers, MCC, measured energy vs plain BERT
  e3_snn                               SNN test metrics + spike activity + 45 nm estimate (labelled)
  e3_snn_layers                        firing share per layer (mean over seeds)
  e4_energy                            E4 energy per arch x length x batch x dataset (mean over rounds, reps)
  e6                                   Hindi: mBERT / distilmBERT (+ pruning) / EBT-mBERT
  e5_carbon_*                          via carbon_e5.py
"""
import glob, json, os, re, subprocess, sys
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "results_paperE")
RAW, TAB = os.path.join(ROOT, "raw"), os.path.join(ROOT, "tables")
DELTA = 0.005  # adaptive config "matches" fixed T3 if its MCC is at most this much lower
COLLAPSE_MCC = 0.5  # a long-document run below this on ISOT/WELFake counts as collapsed


def g(pat):
    return sorted(glob.glob(os.path.join(RAW, pat), recursive=True))


def seed_of(path):
    return int(re.search(r"[/\\_]s(4\d)[/\\_]", path).group(1))


def save(df, name):
    df.to_csv(os.path.join(TAB, f"{name}.csv"), index=False)
    return df


def ms(x):
    return f"{np.mean(x):.3f} ± {np.std(x, ddof=1):.3f}" if len(x) > 1 else f"{np.mean(x):.3f}"


def e1():
    rows = []
    for f in g("**/results_e1/**/metrics.csv"):
        t = pd.read_csv(f).query("split == 'test'").iloc[-1]
        rows.append(dict(arm=t.arm, dataset=t.dataset, max_len=int(t.max_len), seed=int(t.seed), mcc=t.mcc, f1=t.f1,
                         accuracy=t.accuracy, train_h=t.train_time_s / 3600, train_kj=t.train_energy_j / 1000,
                         epochs=int(t.epochs_done), best_epoch=int(t.best_epoch)))
    runs = save(pd.DataFrame(rows).drop_duplicates(["arm", "dataset", "max_len", "seed"])
                .sort_values(["dataset", "arm", "max_len", "seed"]), "e1_runs")
    summ = runs.groupby(["dataset", "arm", "max_len"]).agg(
        n=("seed", "size"), mcc_mean=("mcc", "mean"), mcc_sd=("mcc", "std"), f1_mean=("f1", "mean"),
        train_h=("train_h", "mean"), train_kj=("train_kj", "mean"),
        collapsed=("mcc", lambda x: int((x < COLLAPSE_MCC).sum()))).reset_index()
    save(summ, "e1_summary")
    tests = []
    for (ds, L), grp in runs.groupby(["dataset", "max_len"]):
        ref = grp[grp.arm == "chunkbert"].mcc
        for arm, x in grp.groupby("arm").mcc:
            if arm == "chunkbert" or len(x) < 2 or len(ref) < 2:
                continue
            t, p = stats.ttest_ind(x, ref, equal_var=False)
            tests.append(dict(dataset=ds, max_len=L, arm=arm, vs="chunkbert", diff=x.mean() - ref.mean(), t=t, p=p,
                              n_arm=len(x), n_ref=len(ref)))
    save(pd.DataFrame(tests), "e1_tests")
    return summ


def e2():
    out = {}
    m = []
    for f in g("**/results_rev_altarch/ebt/*/s4*/metrics.csv"):
        t = pd.read_csv(f).query("split == 'test'").iloc[-1]
        m.append(dict(dataset=t.dataset, seed=int(t.seed), mcc=t.mcc, f1=t.f1, train_h=t.train_time_s / 3600,
                      train_kj=t.train_energy_j / 1000))
    out["metrics"] = save(pd.DataFrame(m).drop_duplicates(["dataset", "seed"]).sort_values(["dataset", "seed"]),
                          "e2_ebt_metrics")
    sw = []
    for f in g("**/results_pilot/s4*_*sweep.csv"):
        base = os.path.basename(f)[:-len("_sweep.csv")]
        parts = base.split("_")  # s42_liar | s42_liar_covid | s42_hinfakenews
        if len(parts) < 2 or parts[0] in ("smoke",):
            continue
        d = pd.read_csv(f)
        d = d[d.rule != "stable_from_step"].groupby(["rule", "param"], as_index=False)[["mean_steps", "acc", "mcc"]].mean()
        d["seed"], d["dataset"] = int(parts[0][1:]), parts[1]
        d["target"] = "covid" if parts[-1] == "covid" else "test"
        sw.append(d)
    sweep = save(pd.concat(sw).drop_duplicates(["dataset", "target", "seed", "rule", "param"]), "e2_ebt_sweep")
    best = []
    for (ds, tg, s), grp in sweep.groupby(["dataset", "target", "seed"]):
        fx = grp[grp.rule == "fixed"].set_index("param").mcc
        ad = grp[(grp.rule != "fixed") & (grp.mcc >= fx[3.0] - DELTA)]
        b = ad.loc[ad.mean_steps.idxmin()] if len(ad) else None
        best.append(dict(dataset=ds, target=tg, seed=s, mcc_T1=fx[1.0], mcc_T2=fx[2.0], mcc_T3=fx[3.0],
                         mcc_T8=fx.get(8.0, np.nan), adapt_rule=None if b is None else b.rule,
                         adapt_param=None if b is None else b.param,
                         adapt_steps=None if b is None else b.mean_steps, adapt_mcc=None if b is None else b.mcc))
    out["adaptive"] = save(pd.DataFrame(best), "e2_ebt_adaptive")
    en = g("**/results_e2ebt/*_energy.csv")
    if en:
        out["energy"] = save(pd.concat(map(pd.read_csv, en)), "e2_ebt_energy")
    ee = []
    for f in g("**/results_e2ee/**/early_exit_energy.csv"):
        e = pd.read_csv(f)
        s = pd.read_csv(f.replace("early_exit_energy", "early_exit_sweep"))
        full = s[(s.threshold < 0)].set_index("target")
        s3 = s[(s.exit_every == 3) & (s.threshold > 0)]
        ds = f.replace("\\", "/").split("/results_e2ee/")[1].split("/")[1]
        for _, r in e.iterrows():
            row = dict(dataset=ds, seed=seed_of(f), config=r.config, threshold=r.threshold,
                       mj_per_item=r.mj_per_item, vs_plain=r.vs_plain)
            for tg in ("test", "covid"):
                if r.config == "plain_bert":
                    row[f"{tg}_mcc"], row[f"{tg}_layers"] = full.loc[tg, "mcc"], 12.0
                else:
                    q = s3[(s3.target == tg) & np.isclose(s3.threshold, r.threshold)].iloc[0]
                    row[f"{tg}_mcc"], row[f"{tg}_layers"] = q.mcc, q.mean_layers
            ee.append(row)
    out["earlyexit"] = save(pd.DataFrame(ee).drop_duplicates(["dataset", "seed", "config"]), "e2_earlyexit")
    return out


def e3():
    rows, layers = [], []
    for f in g("**/results_pilot/snn_s4*_summary.json"):
        j = json.load(open(f))
        ds, s = j["dataset"], seed_of(f)
        mt = glob.glob(os.path.join(f.split("results_pilot")[0], "results_rev_altarch", "snn", "spiking", ds, f"s{s}", "metrics.csv"))
        t = pd.read_csv(mt[0]).query("split == 'test'").iloc[-1] if mt else None
        rates = j["mean_lif_rate"]
        rows.append(dict(dataset=ds, seed=s, mcc=j["mcc"], acc=j["acc"],
                         train_h=None if t is None else t.train_time_s / 3600,
                         mean_lif_rate=float(np.mean(list(rates.values()))),
                         silent_lif=sum(v == 0 for v in rates.values()), n_lif=len(rates),
                         ac_per_example=j["ac_per_example"], mac_per_example=j["mac_per_example"],
                         est_uJ_snn=j["est_energy_uJ_snn"], est_uJ_bert256=j["est_energy_uJ_bert256"],
                         est_uJ_bert64=j["est_energy_uJ_bert64"]))
        lay = pd.read_csv(f.replace("_summary.json", "_layers.csv"))
        lay["dataset"], lay["seed"] = ds, s
        layers.append(lay)
    snn = save(pd.DataFrame(rows).drop_duplicates(["dataset", "seed"]).sort_values(["dataset", "seed"]), "e3_snn")
    if layers:
        save(pd.concat(layers).groupby(["dataset", "layer"], as_index=False)[["input_nonzero_share", "ac_per_example"]].mean(),
             "e3_snn_layers")
    return snn


def e4():
    rows = []
    for f in g("**/results_e4/*/e4_energy.csv"):
        d = pd.read_csv(f)
        d["rep"] = os.path.basename(os.path.dirname(f))
        rows.append(d)
    if not rows:
        return None
    d = pd.concat(rows)
    if "error" not in d:
        d["error"] = None
    err = d[d.error.notna()]
    d = d[d.error.isna() & (d["round"] >= 0) if (d["round"] >= 0).any() else d.error.isna()]
    k = ["arch", "seq_cap", "batch", "dataset"]
    agg = dict(mj_per_item=("mj_per_item", "mean"), mj_sd=("mj_per_item", "std"), ms_per_item=("ms_per_item", "mean"),
               mean_power_w=("mean_power_w", "mean"), n=("mj_per_item", "size"), reps=("rep", "nunique"))
    x = d[~d.rep.str.contains("_rep")]  # --extra sessions (confound, hindi): own table, never pooled
    if len(x):
        save(x.groupby(["rep"] + k, as_index=False).agg(**agg), "e4x_energy")
    d = d[d.rep.str.contains("_rep")]
    save(d.groupby(["rep"] + k, as_index=False).agg(**agg), "e4_energy_by_rep")  # within-session ratios
    s = d.groupby(k, as_index=False).agg(**agg)
    save(s, "e4_energy")
    if len(err):
        save(err[["rep", "arch", "seq_cap", "batch", "dataset", "error"]].drop_duplicates(), "e4_errors")
    return s


def e6():
    rows = []
    for f in g("**/results_e6/**/metrics.csv"):
        for _, t in pd.read_csv(f).query("split == 'test'").iterrows():
            rows.append(dict(arm=t.arm, prune_ratio=t.prune_ratio, seed=int(t.seed), mcc=t.mcc, f1=t.f1,
                             train_h=t.train_time_s / 3600))
    for f in g("**/results_rev_altarch/ebt/hinfakenews/s4*/metrics.csv"):
        t = pd.read_csv(f).query("split == 'test'").iloc[-1]
        rows.append(dict(arm="ebt_mbert", prune_ratio=0.0, seed=int(t.seed), mcc=t.mcc, f1=t.f1, train_h=t.train_time_s / 3600))
    if not rows:
        return None
    d = pd.DataFrame(rows).drop_duplicates(["arm", "prune_ratio", "seed"])
    save(d, "e6_runs")
    return save(d.groupby(["arm", "prune_ratio"], as_index=False).agg(n=("seed", "size"), mcc_mean=("mcc", "mean"),
                                                                    mcc_sd=("mcc", "std"), train_h=("train_h", "mean")), "e6")


def main():
    os.makedirs(TAB, exist_ok=True)
    md = ["# Paper E results summary (generated by analysis_paperE.py; do not edit)\n"]
    s1 = e1()
    md += ["## E1 long documents: test MCC mean ± sd (n seeds), train hours\n",
           s1.assign(mcc=lambda x: x.mcc_mean.round(3).astype(str) + " ± " + x.mcc_sd.round(3).astype(str))
           [["dataset", "arm", "max_len", "n", "mcc", "train_h", "collapsed"]].round(2).to_markdown(index=False), ""]
    t1 = pd.read_csv(os.path.join(TAB, "e1_tests.csv"))
    if len(t1):
        md += ["### Welch t vs chunkBERT\n", t1.round(4).to_markdown(index=False), ""]
    r2 = e2()
    a = r2["adaptive"]
    md += ["## E2 EBT: fixed T vs cheapest adaptive config within %.3f MCC of T3 (draws averaged)\n" % DELTA,
           a.round(3).to_markdown(index=False), ""]
    if "energy" in r2:
        md += ["## E2 EBT measured energy (mJ/item)\n", r2["energy"].round(3).to_markdown(index=False), ""]
    ee = r2["earlyexit"]
    agg = ee.groupby(["dataset", "config"], as_index=False)[["test_layers", "test_mcc", "covid_mcc", "mj_per_item", "vs_plain"]].mean()
    md += ["## E2 BERT early exit (exit check every 3 layers), mean over seeds\n", agg.round(3).to_markdown(index=False), ""]
    s3 = e3()
    md += ["## E3 SNN: test MCC, spike activity, 45 nm estimate (estimate, not a measurement)\n",
           s3.round(4).to_markdown(index=False), ""]
    s4 = e4()
    if s4 is not None:
        md += ["## E4 energy (mJ/item, T4)\n", s4.round(2).to_markdown(index=False), ""]
    s6 = e6()
    if s6 is not None:
        md += ["## E6 HinFakeNews\n", s6.round(3).to_markdown(index=False), ""]
    r = subprocess.run([sys.executable, os.path.join(HERE, "carbon_e5.py"), "--root", RAW, "--out", TAB],
                       capture_output=True, text=True)
    md += ["## E5 carbon\n", "carbon_e5.py exit %d" % r.returncode, "```", (r.stdout + r.stderr)[-1500:], "```"]
    open(os.path.join(ROOT, "summary.md"), "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
