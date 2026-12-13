"""Paper E, E2 baseline: evaluate a trained EarlyExitBert (called from train_long.py --arm earlyexit).

1. Accuracy side, full test split and the COVID corpus (out of distribution): entropy threshold
   sweep with exit checks every 1 and every 3 layers, plus full depth. Per config: accuracy, MCC,
   mean layers used, layer histogram. Per-example layers saved for the 3-layer schedule.
2. Energy side, first N_ENERGY test texts in file order, batch 16, each batch padded to its
   longest text: plain HF BERT forward (+ last ramp) vs adaptive early exit at each threshold
   (exit_every 3 = the low-overhead schedule from the smoke test), v2 meter (calibrated windows,
   shuffled rounds). Energy per item in mJ and the ratio to plain BERT.
Writes early_exit_sweep.csv, early_exit_energy.csv, layers_test_every3.csv into the run dir.
"""
import os, random
import numpy as np, pandas as pd, torch
from sklearn.metrics import accuracy_score, matthews_corrcoef

THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
N_ENERGY, ROUNDS = 1024, 3


@torch.no_grad()
def _adaptive(model, tok, texts, max_len, thr, every, bs=16):
    lg, used = [], []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], truncation=True, max_length=max_len, padding="longest", return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            o, u = model.adaptive(b["input_ids"], b["attention_mask"], thr, exit_every=every)
        lg.append(o.float().cpu()); used.append(u.cpu())
    return torch.cat(lg).argmax(-1).numpy(), torch.cat(used).numpy()


def run(model, tok, a, out):
    from pilot_ebt_convergence import load_covid
    model.eval()
    te = pd.read_parquet(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                      "p1_baseline", "results", "data", f"{a.dataset}_test.parquet"))
    sets = {"test": te, "covid": load_covid()}
    if a.smoke:
        sets = {k: v.sample(64, random_state=0) for k, v in sets.items()}
    rows = []
    for name, df in sets.items():
        texts, y = list(df["text"]), df["label"].to_numpy()
        for every in (1, 3):
            for thr in (-1.0, *THRESHOLDS):
                if thr < 0 and every == 3:
                    continue  # full depth once
                pred, used = _adaptive(model, tok, texts, a.max_len, thr, every)
                rows.append(dict(target=name, exit_every=every, threshold=thr, accuracy=accuracy_score(y, pred),
                                 mcc=matthews_corrcoef(y, pred), mean_layers=float(used.mean()),
                                 layer_hist={int(k): int(v) for k, v in zip(*np.unique(used, return_counts=True))}))
                if name == "test" and every == 3 and thr > 0:
                    pd.DataFrame({"label": y, "pred": pred, "layers": used}).to_csv(
                        os.path.join(out, f"layers_test_every3_thr{thr}.csv"), index=False)
    sweep = pd.DataFrame(rows)
    sweep.to_csv(os.path.join(out, "early_exit_sweep.csv"), index=False)
    print(sweep.drop(columns="layer_hist").to_string(index=False), flush=True)

    from reprofile_energy_v2 import Meter, calibrate, measure
    n = 64 if a.smoke else N_ENERGY
    texts = list(te["text"].iloc[:n])
    batches = [tok(texts[i:i + 16], truncation=True, max_length=a.max_len, padding="longest",
                   return_tensors="pt").to("cuda") for i in range(0, len(texts), 16)]

    def plain():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for b in batches:
                model.ramps[-1](model.bert(**b).last_hidden_state[:, 0])

    def early(thr):
        def f():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for b in batches:
                    model.adaptive(b["input_ids"], b["attention_mask"], thr, exit_every=3)
        return f

    configs = {"plain_bert": plain, **{f"exit_thr{t}": early(t) for t in THRESHOLDS}}
    meter = Meter()
    iters = {k: calibrate(f) for k, f in configs.items()}
    mj = {k: [] for k in configs}
    for r in range(1 if a.smoke else ROUNDS):
        order = list(configs); random.Random(r).shuffle(order)
        for k in order:
            m = measure(meter, configs[k], iters[k])
            mj[k].append(1000 * m["energy_counter_j"] / (iters[k] * n))
    base = float(np.mean(mj["plain_bert"]))
    energy = pd.DataFrame([dict(config=k, threshold=(float(k[8:]) if k != "plain_bert" else np.nan),
                                mj_per_item=float(np.mean(v)), mj_sd=float(np.std(v)), vs_plain=float(np.mean(v)) / base,
                                n_items=n, rounds=len(v)) for k, v in mj.items()])
    energy.to_csv(os.path.join(out, "early_exit_energy.csv"), index=False)
    print(energy.to_string(index=False), flush=True)
