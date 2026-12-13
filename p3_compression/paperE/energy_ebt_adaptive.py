"""Paper E, E2: measured inference energy of adaptive-stop EBT (the accuracy side is in
pilot_ebt_convergence.py sweeps; this measures joules).

Same harness as early_exit_eval.py so the numbers compare: first N test texts in file order,
batch 16, each batch padded to its longest text, FP16 autocast, v2 meter (calibrated windows,
shuffled rounds), mJ per item from the NVML energy counter.

Configs, all in one session:
  encoder_only     BERT encoder forward alone (lower bound: what any BERT classifier pays)
  fixed_T{1,2,3,8}  every row refines T steps
  gradnorm_q{..}   row stops at the first step whose energy-gradient norm < tau; tau = quantile q
                   of all per-step gradient norms on these texts (same rule as the sweep)
  confidence_{c}   row stops once max class probability >= c
Adaptive configs drop stopped rows from the batch (compaction), so later steps run on fewer rows.
Accuracy (MCC) and mean steps of each config on the same texts are logged next to the energy.

usage: python energy_ebt_adaptive.py --dataset liar --ckpt '/kaggle/input/**/ebt_liar_s42.pt' --tag s42 [--target covid]
"""
import argparse, glob, json, math, os, random, sys, time
import numpy as np, pandas as pd, torch
from torch.nn import functional as F
from sklearn.metrics import matthews_corrcoef

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ebt"))
sys.path.insert(0, os.path.join(HERE, "..", "revision"))
from adapt_classification import EnergyClassifier  # noqa: E402
from pilot_ebt_convergence import DATA, load_covid  # noqa: E402
from reprofile_energy_v2 import TARGET_S, Meter, measure  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

OUT = os.path.join(HERE, "results_e2ebt")
T_MAX = 8


def run(model, batches, rule, thr, seed=0):
    """One pass over all batches. rule: 'fixed' (thr = T), 'gradnorm', 'confidence'.
    Returns (pred, steps) as numpy arrays."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    alpha = torch.clamp(model.alpha, min=1e-4)
    preds, steps = [], []
    for ids, mask in batches:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            ctx = model.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        kpm = mask == 0
        B = ids.shape[0]
        y = torch.randn(B, 2, device="cuda", generator=gen)
        pred = torch.zeros(B, dtype=torch.long, device="cuda")
        used = torch.full((B,), T_MAX if rule != "fixed" else int(thr), device="cuda")
        act = torch.arange(B, device="cuda")
        t_end = int(thr) if rule == "fixed" else T_MAX
        for t in range(t_end):
            ya = y[act].detach().requires_grad_()
            with torch.enable_grad(), torch.autocast("cuda", dtype=torch.float16):
                e = model._energy(ctx[act], kpm[act], F.softmax(ya, -1), need_double_backward=False)
                g = torch.autograd.grad(e.sum(), ya)[0]
            ya = (ya - alpha * g).detach()
            y[act] = ya
            p = F.softmax(ya.float(), -1)
            pred[act] = p.argmax(-1)
            if rule == "fixed":
                continue
            stop = g.float().norm(dim=-1) < thr if rule == "gradnorm" else p.max(-1).values >= thr
            if t == t_end - 1:
                break
            used[act[stop]] = t + 1
            act = act[~stop]
            if act.numel() == 0:
                break
        preds.append(pred.cpu()); steps.append(used.cpu())
    return torch.cat(preds).numpy(), torch.cat(steps).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ckpt", required=True, help="path or glob (one hit)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--target", default="test", choices=["test", "covid"])
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--encoder", default="bert-base-uncased")
    a = ap.parse_args()
    hits = glob.glob(a.ckpt, recursive=True)
    assert len(hits) == 1, f"expected one checkpoint for {a.ckpt}, found {hits}"
    model = EnergyClassifier(model_name=a.encoder)
    model.load_state_dict(torch.load(hits[0], map_location="cpu", weights_only=True), strict=True)
    model.cuda().eval().requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(a.encoder)

    df = load_covid() if a.target == "covid" else pd.read_parquet(DATA.format(ds=a.dataset))
    df = df.iloc[: a.n]
    y = df["label"].to_numpy()
    batches = []
    for i in range(0, len(df), 16):
        b = tok(list(df["text"].iloc[i:i + 16]), truncation=True, max_length=256, padding="longest", return_tensors="pt")
        batches.append((b["input_ids"].cuda(), b["attention_mask"].cuda()))

    # thresholds for the gradnorm rule: quantiles of per-step gradient norms on these texts
    G = []
    alpha = torch.clamp(model.alpha, min=1e-4)
    for ids, mask in batches:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            ctx = model.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        yy = torch.randn(ids.shape[0], 2, device="cuda")
        for _ in range(T_MAX):
            yy = yy.detach().requires_grad_()
            with torch.enable_grad(), torch.autocast("cuda", dtype=torch.float16):
                e = model._energy(ctx, mask == 0, F.softmax(yy, -1), need_double_backward=False)
                g = torch.autograd.grad(e.sum(), yy)[0]
            G.append(g.float().norm(dim=-1).cpu()); yy = yy - alpha * g
    G = torch.cat(G).numpy()
    qs = (0.3, 0.5, 0.7, 0.9)
    taus = {q: float(np.quantile(G, q)) for q in qs}

    configs = {"encoder_only": None, **{f"fixed_T{t}": ("fixed", t) for t in (1, 2, 3, T_MAX)},
               **{f"gradnorm_q{q}": ("gradnorm", taus[q]) for q in qs},
               **{f"confidence_{c}": ("confidence", c) for c in (0.8, 0.9)}}
    rows = {}
    for k, c in configs.items():
        if c is None:
            rows[k] = dict(rule="encoder", param=np.nan, mean_steps=0.0, mcc=np.nan)
            continue
        pred, used = run(model, batches, *c)
        rows[k] = dict(rule=c[0], param=c[1], mean_steps=float(used.mean()), mcc=float(matthews_corrcoef(y, pred)))
        print(k, rows[k], flush=True)

    def fn(c):
        if c is None:
            def f():
                with torch.autocast("cuda", dtype=torch.float16):
                    for ids, mask in batches:
                        model.encoder(input_ids=ids, attention_mask=mask)
            return f
        return lambda: run(model, batches, *c)

    meter = Meter()
    fns = {k: fn(c) for k, c in configs.items()}
    iters = {}
    for k, f in fns.items():  # one call = a full pass over n texts (seconds), so time it directly
        with torch.no_grad():
            f(); torch.cuda.synchronize(); t0 = time.perf_counter(); f(); torch.cuda.synchronize()
        iters[k] = max(2, math.ceil(TARGET_S / (time.perf_counter() - t0)))
    mj = {k: [] for k in fns}
    for r in range(a.rounds):
        order = list(fns); random.Random(r).shuffle(order)
        for k in order:
            m = measure(meter, fns[k], iters[k])
            mj[k].append(1000 * m["energy_counter_j"] / (iters[k] * len(df)))
    base = float(np.mean(mj["fixed_T3"]))
    out = pd.DataFrame([dict(dataset=a.dataset, target=a.target, seed=a.tag, config=k, **rows[k],
                             mj_per_item=float(np.mean(v)), mj_sd=float(np.std(v)), vs_T3=float(np.mean(v)) / base,
                             n_items=len(df), rounds=len(v)) for k, v in mj.items()])
    os.makedirs(OUT, exist_ok=True)
    pre = f"{a.tag}{'_' if a.tag else ''}{a.dataset}{'_covid' if a.target == 'covid' else ''}"
    out.to_csv(os.path.join(OUT, f"{pre}_energy.csv"), index=False)
    json.dump(taus, open(os.path.join(OUT, f"{pre}_taus.json"), "w"))
    print(out.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
