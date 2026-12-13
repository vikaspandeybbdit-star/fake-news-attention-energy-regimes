"""Paper E, E1: train one long-document arm on one corpus at one maximum length, one seed.

Arms:  longformer (HF LongformerForSequenceClassification; CLS gets global attention by default)
       mamba      (models.MambaCls; needs the fused kernels, see smoke_long.py)
       chunkbert  (models.ChunkBert; 510-token chunks. NOT plain head truncation at --max_len 512:
                  512/1024/2048 are not multiples of 510, so a budget-filling article gets a final
                  2/4/8-token stub chunk, padded to batch length and mean-pooled with equal weight.
                  WELFake test: 70.3/41.6/8.5% of articles, 1.70/2.12/2.41 chunks on average.
                  Kept as-is for Paper E (user decision 2026-12-09, option A); described in Methods.)
       linformer, performer (pretrained BERT, positions tiled to --max_len (models.extend_positions),
                  self-attention swapped for the JP1/JP2 retrofit modules (Linformer k=64,
                  Performer m=64 features), then trained like every other arm. Linformer's E/F use
                  only the first S columns per batch (models.SlicedLinear): equal to padding to
                  --max_len because pad K/V rows are zeroed; checked numerically under --smoke.)
       earlyexit  (E2 baseline: models.EarlyExitBert, a ramp after every layer, depth-weighted joint
                  loss; selection on the last ramp; then early_exit_eval: threshold sweep on test
                  + COVID and measured energy vs plain BERT. JP1 protocol: 256 tokens, batch 16, lr 5e-5)
       mbert, distilmbert (E6: HF sequence classifiers, multilingual cased; --prune R,..: after
                          training, magnitude head-pruning at each ratio + 1 recovery epoch)
Data:  liar | isot | fakenewsnet   (E2 early exit)
       welfake | isotclean   (p1_baseline/data/download_welfake.py)
       hinfakenews | hindi_fr_news   (E6, paperE/prep_hindi.py)

Protocol (JP1/JP2 recipe where it applies): AdamW, 3 epochs, linear decay with 10% warmup,
effective batch 16 via gradient accumulation, FP16 autocast + grad scaling, each batch padded
only to its longest text (capped at --max_len), best-validation-F1 epoch kept in memory and
reloaded strictly, test metrics + per-example predictions saved, training energy via NVML.
Session guard: training stops after an epoch if the next would pass --max_hours (logged).

usage: python train_long.py --arm longformer --dataset welfake --max_len 2048 --seed 42
"""
import argparse, math, os, sys, time
import numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__))
P3 = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(P3, "revision"), os.path.join(P3, "..", "p1_baseline")]
from models import ChunkBert, EarlyExitBert, MambaCls  # noqa: E402
from run_ebt import score, set_all_seeds  # noqa: E402
from profile_energy import PowerSampler  # noqa: E402
from transformers import AutoTokenizer, get_linear_schedule_with_warmup  # noqa: E402

DATA = os.path.join(P3, "..", "p1_baseline", "results", "data", "{ds}_{split}.parquet")
DEV = "cuda"
LR = {"longformer": 2e-5, "chunkbert": 2e-5, "mamba": 5e-5,  # mamba: provisional until its lr check
      "mbert": 2e-5, "distilmbert": 2e-5,
      "linformer": 5e-5, "performer": 5e-5,  # retrofit lr of the JP2 runs (HF Trainer default)
      "earlyexit": 5e-5}  # JP1 BERT protocol (HF Trainer default lr)
LINEAR = ("linformer", "performer")
HF_CLS = {"mbert": "bert-base-multilingual-cased", "distilmbert": "distilbert-base-multilingual-cased"}  # E6


def build(arm, max_len=512):
    if arm in LINEAR:
        from transformers import AutoModelForSequenceClassification
        sys.path[:0] = [os.path.join(P3, "linear_attention", d) for d in LINEAR]
        from models import SlicedLinear, extend_positions
        m = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2,
                                                               attn_implementation="eager")
        extend_positions(m.bert, max_len)
        if arm == "linformer":
            from adapt_linformer import linformerize
            linformerize(m, proj_k=64, max_seq_len=max_len)
            for layer in m.bert.encoder.layer:
                layer.attention.self.E.__class__ = SlicedLinear
                layer.attention.self.F.__class__ = SlicedLinear
        else:
            from adapt_performer import performerize
            performerize(m, nb_features=64)
        m.gradient_checkpointing_enable()
        return m, AutoTokenizer.from_pretrained("bert-base-uncased"), True
    if arm in HF_CLS:
        from transformers import AutoModelForSequenceClassification
        m = AutoModelForSequenceClassification.from_pretrained(HF_CLS[arm], num_labels=2, attn_implementation="sdpa")
        return m, AutoTokenizer.from_pretrained(HF_CLS[arm]), True
    if arm == "longformer":
        from transformers import LongformerForSequenceClassification
        name = "allenai/longformer-base-4096"
        m = LongformerForSequenceClassification.from_pretrained(name, num_labels=2)
        m.gradient_checkpointing_enable()
        return m, AutoTokenizer.from_pretrained(name), True
    if arm == "mamba":
        tok = AutoTokenizer.from_pretrained("state-spaces/mamba-130m-hf")
        if tok.pad_token is None:  # causal model + right padding + masked pooling: pad id never reaches real tokens
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"
        m = MambaCls()
        from transformers.models.mamba import modeling_mamba as mm  # ops resolved in MambaMixer.__init__
        ops = ("selective_state_update", "selective_scan_fn", "causal_conv1d_fn", "causal_conv1d_update", "mamba_inner_fn")
        assert all(getattr(mm, n, None) is not None for n in ops), \
            f"Mamba fused ops missing {[n for n in ops if getattr(mm, n, None) is None]}: slow path only (unfair energy)"
        return m, tok, True
    if arm == "earlyexit":
        return EarlyExitBert(), AutoTokenizer.from_pretrained("bert-base-uncased"), True
    m = ChunkBert()
    m.bert.gradient_checkpointing_enable()
    return m, AutoTokenizer.from_pretrained("bert-base-uncased"), False  # ChunkBert adds its own CLS/SEP


def forward(arm, model, ids, mask, labels=None):
    if arm == "longformer" or arm in HF_CLS or arm in LINEAR:
        o = model(input_ids=ids, attention_mask=mask, labels=labels)
        return o.loss, o.logits
    return model(ids, mask, labels)


def batches(tok, df, bs, max_len, special, shuffle, seed):
    order = np.random.RandomState(seed).permutation(len(df)) if shuffle else np.arange(len(df))
    texts, labels = df["text"].to_numpy(), df["label"].to_numpy()
    for i in range(0, len(order), bs):
        j = order[i:i + bs]
        enc = tok(list(texts[j]), truncation=True, max_length=max_len, padding="longest",
                  return_tensors="pt", add_special_tokens=special)
        yield enc["input_ids"].to(DEV), enc["attention_mask"].to(DEV), torch.tensor(labels[j], device=DEV)


@torch.no_grad()
def predict(arm, model, tok, df, bs, max_len, special):
    model.eval(); p1 = []
    for ids, mask, _ in batches(tok, df, bs, max_len, special, False, 0):
        with torch.autocast("cuda", dtype=torch.float16):
            _, logits = forward(arm, model, ids, mask)
        p1.append(logits.float().softmax(-1)[:, 1].cpu().numpy())
    return np.concatenate(p1), df["label"].to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["longformer", "mamba", "chunkbert", "earlyexit", *LINEAR, *HF_CLS])
    ap.add_argument("--dataset", required=True, choices=["welfake", "isotclean", "hinfakenews", "hindi_fr_news",
                                                         "liar", "isot", "fakenewsnet"])
    ap.add_argument("--max_len", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--micro_batch", type=int, default=4)
    ap.add_argument("--eff_batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0, help="0 = per-arm default")
    ap.add_argument("--max_hours", type=float, default=11.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--prune", default="", help="E6: head-prune ratios after training, e.g. 0.5,0.75")
    ap.add_argument("--out_dir", default="", help="default results_e1 (E6 arms: results_e6)")
    a = ap.parse_args()
    a.prune = [float(x) for x in a.prune.split(",") if x]
    assert not a.prune or a.arm in HF_CLS, "--prune is for the E6 HF arms"
    a.out_dir = a.out_dir or os.path.join(HERE, "results_e6" if a.arm in HF_CLS else
                                          "results_e2ee" if a.arm == "earlyexit" else "results_e1")

    set_all_seeds(a.seed)
    out = os.path.join(a.out_dir, a.arm, a.dataset, f"L{a.max_len}", f"s{a.seed}")
    os.makedirs(out, exist_ok=True)
    tr, va, te = (pd.read_parquet(DATA.format(ds=a.dataset, split=s)) for s in ("train", "val", "test"))
    for name, d in (("train", tr), ("val", va), ("test", te)):
        assert set(d["label"].unique()) == {0, 1}, f"{name} lost a class"
    if a.smoke:
        tr, va, te = tr.sample(64, random_state=0), va.sample(32, random_state=0), te.sample(32, random_state=0)
        a.epochs = 1

    model, tok, special = build(a.arm, a.max_len)
    if a.smoke and a.arm == "linformer":
        check_sliced(model, tok, tr, a.max_len)
    lr = a.lr or LR[a.arm]
    rows = []
    best, n_ep, t_s, e_j = fit(a, model, tok, special, tr, va, a.epochs, lr)
    rows += report(a, model, tok, special, va, te, out, "", dict(lr=lr, prune_ratio=0.0, best_epoch=best["epoch"],
                   epochs_done=n_ep, train_time_s=t_s, train_energy_j=e_j))
    dense = best["state"]
    for r in a.prune:  # E6: prune the trained model's heads, then 1 recovery epoch (prune.py practice)
        sys.path.insert(0, os.path.join(P3, "combined_framework"))
        from combine import prune_bert_heads, prune_distilbert_heads  # JP1 combined-framework pruners
        m, _, _ = build(a.arm, a.max_len)
        m.load_state_dict(dense, strict=True)
        (prune_distilbert_heads if a.arm == "distilmbert" else prune_bert_heads)(m, r)
        print(f"pruned {r:.0%} heads/layer: {sum(p.numel() for p in m.parameters()):,} params", flush=True)
        best, n_ep, t_s, e_j = fit(a, m, tok, special, tr, va, 1, lr)
        rows += report(a, m, tok, special, va, te, out, f"_p{round(r * 100)}", dict(
            lr=lr, prune_ratio=r, best_epoch=best["epoch"], epochs_done=n_ep, train_time_s=t_s, train_energy_j=e_j))
        del m; torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(os.path.join(out, "metrics.csv"), index=False)
    if a.arm == "earlyexit":
        from early_exit_eval import run
        run(model, tok, a, out)
    print(pd.DataFrame(rows)[["split", "prune_ratio", "accuracy", "mcc", "best_epoch", "epochs_done", "train_time_s"]].to_string(index=False))


def check_sliced(model, tok, df, max_len):
    """Sliced E/F (dynamic padding) must equal padding every input to max_len."""
    model.to(DEV).eval()
    texts = list(df["text"].iloc[df["text"].str.len().argsort()[:2]])  # shortest: real padding on both sides
    with torch.no_grad():
        out = [model(**tok(texts, truncation=True, max_length=max_len, padding=p, return_tensors="pt").to(DEV)).logits
               for p in ("longest", "max_length")]
    diff = (out[0] - out[1]).abs().max().item()
    print(f"linformer sliced-vs-padded max logit diff {diff:.2e}", flush=True)
    assert diff < 1e-4, "SlicedLinear is not equivalent to padding to max_len"


def fit(a, model, tok, special, tr, va, epochs, lr):
    """Train; keep the best-val-F1 epoch and reload it strictly. Returns best, epochs run, secs, joules."""
    model.to(DEV)
    accum = max(1, a.eff_batch // a.micro_batch)
    steps = math.ceil(len(tr) / a.micro_batch / accum) * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler()
    best = {"f1": -1.0, "state": None, "epoch": None}
    t0, epoch_times = time.time(), []
    ps = PowerSampler(); ps.__enter__()
    for ep in range(epochs):
        te0 = time.time(); model.train(); opt.zero_grad()
        for k, (ids, mask, y) in enumerate(batches(tok, tr, a.micro_batch, a.max_len, special, True, a.seed * 100 + ep)):
            with torch.autocast("cuda", dtype=torch.float16):
                loss, _ = forward(a.arm, model, ids, mask, y)
            scaler.scale(loss / accum).backward()
            if (k + 1) % accum == 0:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
            if k % 200 == 0:
                print(f"epoch {ep} step {k} loss {loss.item():.4f}", flush=True)
            assert torch.isfinite(loss), "non-finite loss"
        p1, y = predict(a.arm, model, tok, va, a.micro_batch * 2, a.max_len, special)
        vm = score(p1, y)
        print(f"epoch {ep} val f1={vm['f1']:.4f} mcc={vm['mcc']:.4f}", flush=True)
        if vm["f1"] > best["f1"]:
            best.update(f1=vm["f1"], epoch=ep, state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        epoch_times.append(time.time() - te0)
        if ep + 1 < epochs and (time.time() - t0 + max(epoch_times)) / 3600 > a.max_hours:
            print(f"session guard: stopping after epoch {ep}", flush=True)
            break
    ps.__exit__(None, None, None)
    model.load_state_dict(best["state"], strict=True)
    return best, len(epoch_times), time.time() - t0, ps.energy_joules()


def report(a, model, tok, special, va, te, out, suffix, extra):
    rows = []
    for split, d in (("val", va), ("test", te)):
        p1, y = predict(a.arm, model, tok, d, a.micro_batch * 2, a.max_len, special)
        rows.append(dict(split=split, arm=a.arm, dataset=a.dataset, max_len=a.max_len, seed=a.seed, n=len(y),
                         n_params=sum(p.numel() for p in model.parameters()), **extra, **score(p1, y)))
        pd.DataFrame({"row": np.arange(len(y)), "label": y, "pred": (p1 >= 0.5).astype(int), "p_true": p1}).to_csv(
            os.path.join(out, f"preds_{split}{suffix}.csv"), index=False)
    return rows

if __name__ == "__main__":
    main()
