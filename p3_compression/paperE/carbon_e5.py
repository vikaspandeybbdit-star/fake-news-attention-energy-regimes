"""E5: convert measured GPU-board energy (E4 inference, E1/E6/E2 training) to grid CO2.

Analysis only, no GPU. Reads every e4_energy.csv / early_exit_energy.csv / metrics.csv under
--root (the pulled Kaggle outputs) and writes results_paperE/e5/carbon_{inference,training}.csv.

Boundary: GPU board energy only (NVML counter), no host CPU/DRAM, no data-centre PUE. Grid
factors are location-based annual averages, not marginal factors:
  India : CEA CO2 Baseline Database for the Indian Power Sector, User Guide v21.0 (2025),
          all-India weighted average FY 2024-25 = 0.710 tCO2/MWh (1234.19 Mt / 1739.06 BU).
  World : Ember, Global Electricity Review 2026, global average 2025 = 458 gCO2e/kWh.
Usage: python carbon_e5.py --root <pulled results dir>      python carbon_e5.py --selftest
"""
import argparse, glob, os

import pandas as pd

GRID_G_PER_KWH = {"india_cea_v21_fy2425": 710.0, "world_ember_2025": 458.0}
J_PER_KWH = 3.6e6
HERE = os.path.dirname(os.path.abspath(__file__))


def kwh_per_million(mj_per_item):
    return mj_per_item * 1e-3 * 1e6 / J_PER_KWH  # mJ/item -> kWh per 10^6 items


def add_carbon(df, kwh_col):
    for k, g in GRID_G_PER_KWH.items():
        df[f"gco2_{k}"] = df[kwh_col] * g
    return df


def inference(root):
    parts = []
    for f in glob.glob(os.path.join(root, "**", "e4_energy.csv"), recursive=True):
        if "_rep" not in os.path.basename(os.path.dirname(f)):  # replicate sessions only, not --extra runs
            continue
        d = pd.read_csv(f)
        if "error" in d:
            d = d[d["error"].isna()]
        if "round" in d:
            d = d[d["round"] >= 0]  # drop the burn-in round, as analysis_paperE.e4 does
        d["gpu"] = os.path.basename(os.path.dirname(f)).split("_")[0]  # results_e4/{gpu}_{tag}/
        d["source"] = "e4"
        parts.append(d[["source", "gpu", "arch", "dataset", "seq_cap", "batch", "mj_per_item"]])
    for f in glob.glob(os.path.join(root, "**", "early_exit_energy.csv"), recursive=True):
        d = pd.read_csv(f).rename(columns={"config": "arch"})  # .../earlyexit/{dataset}/L256/s{seed}/
        d["dataset"] = f.replace("\\", "/").split("/")[-4]  # T4, batch 16 (training kernel's session)
        d["source"], d["gpu"], d["seq_cap"], d["batch"] = "e2ee", "t4", 256, 16
        parts.append(d[["source", "gpu", "arch", "dataset", "seq_cap", "batch", "mj_per_item"]])
    if not parts:
        return None
    d = pd.concat(parts, ignore_index=True)
    g = (d.groupby(["source", "gpu", "arch", "dataset", "seq_cap", "batch"])["mj_per_item"]
         .agg(mj_per_item="mean", mj_sd="std", n="count").reset_index())
    g["kwh_per_million"] = kwh_per_million(g["mj_per_item"])
    return add_carbon(g, "kwh_per_million")


def training(root):
    parts = []
    for f in glob.glob(os.path.join(root, "**", "metrics.csv"), recursive=True):
        d = pd.read_csv(f)
        if "train_energy_j" not in d:
            continue
        d = d[d["split"] == "test"] if "split" in d else d
        d = d.drop_duplicates(subset=[c for c in ("arm", "dataset", "max_len", "seed", "prune_ratio") if c in d])
        d["path"] = os.path.relpath(f, root)
        parts.append(d)
    if not parts:
        return None
    d = pd.concat(parts, ignore_index=True)
    if "prune_ratio" not in d:
        d["prune_ratio"] = 0.0
    d["prune_ratio"] = d["prune_ratio"].fillna(0.0)
    # Pruned rows carry only their recovery-epoch energy; the dense run's energy is a separate row.
    key = ["arm", "dataset", "max_len", "prune_ratio"]
    g = d.groupby(key)["train_energy_j"].agg(train_j="mean", train_j_sd="std", seeds="count").reset_index()
    g["kwh_per_run"] = g["train_j"] / J_PER_KWH
    return add_carbon(g, "kwh_per_run")


def selftest():
    assert abs(kwh_per_million(3600.0) - 1.0) < 1e-12  # 3.6 J/item x 1e6 = 3.6 MJ = 1 kWh
    t = add_carbon(pd.DataFrame({"k": [1.0]}), "k")
    assert t["gco2_india_cea_v21_fy2425"][0] == 710.0 and t["gco2_world_ember_2025"][0] == 458.0
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, "..", "results_paperE"))
    ap.add_argument("--out", default="", help="default: <root>/e5")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    out = a.out or os.path.join(a.root, "e5")
    os.makedirs(out, exist_ok=True)
    for name, df in (("inference", inference(a.root)), ("training", training(a.root))):
        if df is None:
            print(f"{name}: no input CSVs under {a.root}")
            continue
        df.to_csv(os.path.join(out, f"carbon_{name}.csv"), index=False)
        print(f"{name}: {len(df)} rows -> {out}")


if __name__ == "__main__":
    main()
