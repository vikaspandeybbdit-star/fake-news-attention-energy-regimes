"""Paper E, Step 0 pilot for E2 (adaptive-stop EBT).

Uses the seed-42 M9 EBT checkpoints (checkpoints_m9/ebt_<ds>/...) on the test split.
Per example and per refinement step (up to T_MAX) it logs: energy, gradient norm of the
energy w.r.t. the label logits, and the predicted class. Then it sweeps a gradient-norm
stopping threshold tau: each example stops at the first step whose gradient norm < tau
(or at T_MAX) and keeps the prediction made by that step's update.

Go/no-go question: do many examples converge early with no MCC loss vs fixed T=3?
Pilot only (old-protocol checkpoints, one seed); final numbers come from the 3-seed retrain.

usage: python pilot_ebt_convergence.py --dataset liar [--t_max 8] [--draws 3]
"""
import argparse, os, sys
import numpy as np, pandas as pd, torch
from torch.nn import functional as F
from sklearn.metrics import matthews_corrcoef, accuracy_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ebt"))
from adapt_classification import EnergyClassifier  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

ROOT = os.path.join(HERE, "..", "..")
DATA = os.path.join(ROOT, "p1_baseline", "results", "data", "{ds}_{split}.parquet")
OUT = os.path.join(HERE, "results_pilot")


@torch.no_grad()
def encode(model, ids, mask):
    return model.encoder(input_ids=ids, attention_mask=mask).last_hidden_state


def load_covid():
    """Constraint@AAAI-2021 COVID fake news test split (2,140 posts), 1 = real. Same as
    revision/ood_eval.load_covid, copied: importing ood_eval runs its main() (no __main__ guard)."""
    from datasets import load_dataset
    d = load_dataset("nanyy1025/covid_fake_news")["test"].to_pandas()
    return pd.DataFrame({"text": d["tweet"].astype(str), "label": (d["label"].str.lower() == "real").astype(int)})


def refine(model, ctx, mask, t_max, gen):
    """Returns per-step arrays (B, t_max): energy, grad-norm, pred, p_true after update."""
    kpm = mask == 0
    alpha = torch.clamp(model.alpha, min=1e-4)
    y = torch.randn(ctx.shape[0], 2, device=ctx.device, generator=gen)
    E, G, P, PT = [], [], [], []
    for _ in range(t_max):
        y = y.detach().requires_grad_()
        e = model._energy(ctx, kpm, F.softmax(y, -1), need_double_backward=False)
        g = torch.autograd.grad(e.sum(), y)[0]
        y = y - alpha * g
        p = F.softmax(y, -1)
        E.append(e.squeeze(-1)); G.append(g.norm(dim=-1)); P.append(p.argmax(-1)); PT.append(p[:, 1])
    st = lambda xs: torch.stack(xs, 1).detach().cpu().numpy()
    return st(E), st(G), st(P), st(PT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--t_max", type=int, default=8)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N test rows")
    ap.add_argument("--ckpt", default="", help="checkpoint path; default searches /kaggle/input")
    ap.add_argument("--target", default="test", help="'test' or 'val' (dataset's split) or 'covid' (external corpus)")
    ap.add_argument("--tau_from", default="", help="steps .npz of the validation run: gradient thresholds are its "
                    "quantiles, so test/COVID use thresholds fixed before they are seen (Stage 3 review, R1-M1)")
    ap.add_argument("--encoder", default="bert-base-uncased", help="E6: bert-base-multilingual-cased")
    ap.add_argument("--tag", default="", help="output prefix, e.g. s43 for the 3-seed retrain")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    import glob
    pat = a.ckpt or f"/kaggle/input/**/results/{a.dataset}/ebt_checkpoint.pt"  # a path or a glob pattern
    hits = glob.glob(pat, recursive=True)
    assert len(hits) == 1, f"expected one checkpoint for {pat}, found {hits}"
    ckpt = hits[0]
    print("checkpoint:", ckpt, flush=True)
    model = EnergyClassifier(model_name=a.encoder)
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.to(dev).eval()
    tok = AutoTokenizer.from_pretrained(a.encoder)

    if a.target == "covid":
        df = load_covid()
    else:
        df = pd.read_parquet(DATA.format(ds=a.dataset, split=a.target))
    pre = f"{a.tag}{'_' if a.tag else ''}{a.dataset}{'' if a.target == 'test' else '_' + a.target}"
    if a.limit:
        df = df.iloc[: a.limit]
    y_true = df["label"].to_numpy()
    assert set(np.unique(y_true)) == {0, 1}, "both classes must be present"

    per_draw = []
    for d in range(a.draws):
        gen = torch.Generator(device=dev).manual_seed(1000 + d)
        acc = {k: [] for k in "EGPT"}
        for i in range(0, len(df), a.batch):
            enc = tok(list(df["text"].iloc[i:i + a.batch]), truncation=True, max_length=256,
                      padding="max_length", return_tensors="pt").to(dev)
            ctx = encode(model, enc["input_ids"], enc["attention_mask"])
            for k, v in zip("EGPT", refine(model, ctx, enc["attention_mask"], a.t_max, gen)):
                acc[k].append(v)
        per_draw.append({k: np.concatenate(v) for k, v in acc.items()})
        print(f"draw {d} done", flush=True)

    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f"{pre}_steps.npz"), y=y_true,
                        **{f"{k}{d}": r[k] for d, r in enumerate(per_draw) for k in "EGPT"})

    rows = []
    for d, r in enumerate(per_draw):
        P, G = r["P"], r["G"]
        for t in range(1, a.t_max + 1):  # fixed-T baselines
            rows.append(dict(draw=d, rule="fixed", param=t, mean_steps=t,
                             acc=accuracy_score(y_true, P[:, t - 1]), mcc=matthews_corrcoef(y_true, P[:, t - 1])))
        qs = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        Gq = np.load(a.tau_from)[f"G{d}"] if a.tau_from else G  # validation norms, same draw index
        for q, tau in zip(qs, np.quantile(Gq, qs)):
            below = G < tau
            stop = np.where(below.any(1), below.argmax(1), a.t_max - 1)  # step index used
            pred = P[np.arange(len(P)), stop]
            rows.append(dict(draw=d, rule="gradnorm", param=float(tau), q=q, mean_steps=float((stop + 1).mean()),
                             acc=accuracy_score(y_true, pred), mcc=matthews_corrcoef(y_true, pred)))
        conf = np.maximum(r["T"], 1 - r["T"])  # max class probability after each step's update
        for c in (0.6, 0.7, 0.8, 0.9, 0.95, 0.99):  # pilot (M9 ckpts): strongest rule on ISOT/FNN
            hit = conf >= c
            stop = np.where(hit.any(1), hit.argmax(1), a.t_max - 1)
            pred = P[np.arange(len(P)), stop]
            rows.append(dict(draw=d, rule="confidence", param=c, mean_steps=float((stop + 1).mean()),
                             acc=accuracy_score(y_true, pred), mcc=matthews_corrcoef(y_true, pred)))
        # prediction-stability: first step after which the predicted class never changes
        flips = (P[:, 1:] != P[:, :-1])
        last_flip = np.where(flips.any(1), a.t_max - 1 - np.argmax(flips[:, ::-1], 1), 0)
        rows.append(dict(draw=d, rule="stable_from_step", param=np.nan,
                         mean_steps=float((last_flip + 1).mean()),
                         acc=float((last_flip == 0).mean()), mcc=np.nan))  # acc col = share stable from step 1
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, f"{pre}_sweep.csv"), index=False)
    print(res[res.draw == 0].to_string(index=False))


if __name__ == "__main__":
    main()
