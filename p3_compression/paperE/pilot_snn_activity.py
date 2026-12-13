"""Paper E, Step 0 pilot for E3 (SpikeBERT spike activity and operation counts).

Loads a seed-42 M9 SpikeBERT checkpoint (mounted from its Kaggle kernel), runs the test
split, and records with forward hooks:
  - every LIF neuron layer: firing rate (share of 1s) per timestep
  - every nn.Linear: input elements, non-zero input elements, sum of |input|
    (inputs after a residual add are spike COUNTS, not binary, so an input value of k
    costs k accumulates; the |input| sum gives that AC count when inputs are integers)
  - the two spike matmuls in attention (q@k^T, attn@v) via the attention LIF outputs
From these it reports accumulate (AC) counts, the multiply-accumulates (MAC) that remain
(LayerNorm, the final classifier input after LayerNorm, the embedding encoding), and a
45 nm estimate (0.9 pJ per AC, 4.6 pJ per MAC; Horowitz 2014) next to BERT-base's MACs.
Estimate only, clearly labelled; the GPU measurement stays the measured number.

usage: python pilot_snn_activity.py --dataset liar [--n 512]
"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.metrics import accuracy_score, matthews_corrcoef

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "snn"))
import adapt_spiking as A  # noqa: E402
from spikingjelly.activation_based import functional, neuron  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

DATA = os.path.join(HERE, "..", "..", "p1_baseline", "results", "data", "{ds}_test.parquet")
OUT = os.path.join(HERE, "results_pilot")
E_AC, E_MAC = 0.9e-12, 4.6e-12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, default=0, help="test rows (0 = all)")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--tag", default="", help="output prefix, e.g. s43 for the 3-seed retrain")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = a.ckpt or (lambda h: (h[0] if len(h) == 1 else (_ for _ in ()).throw(AssertionError(h))))(
        glob.glob(f"/kaggle/input/**/results/{a.dataset}/snn_checkpoint.pt", recursive=True))
    print("checkpoint:", ckpt, flush=True)

    tok = AutoTokenizer.from_pretrained(A.TOKENIZER_NAME)
    model = A.SpikingClassifier(vocab_size=tok.vocab_size)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
    model.to(dev).eval()
    T = model.T

    lin, lif = {}, {}

    def lin_hook(name, m):
        def f(_, inp, __):
            x = inp[0].detach()
            s = lin.setdefault(name, dict(numel=0, nnz=0, abs_sum=0.0, integer=True, out=m.out_features))
            s["numel"] += x.numel(); s["nnz"] += int((x != 0).sum()); s["abs_sum"] += float(x.abs().sum())
            s["integer"] &= bool(torch.equal(x, x.round()))
        return f

    def lif_hook(name):
        def f(_, __, out):  # out: T B L D (multi-step)
            r = out.detach().float().mean(dim=tuple(range(1, out.dim()))).cpu().numpy()
            s = lif.setdefault(name, dict(rate_t=np.zeros(len(r)), batches=0))
            s["rate_t"] += r; s["batches"] += 1
        return f

    for n_, m in model.named_modules():
        if isinstance(m, nn.Linear):
            m.register_forward_hook(lin_hook(n_, m))
        elif isinstance(m, neuron.LIFNode):
            m.register_forward_hook(lif_hook(n_))

    df = pd.read_parquet(DATA.format(ds=a.dataset))
    if a.n:
        df = df.sample(n=min(a.n, len(df)), random_state=0)
    y = df["label"].to_numpy()
    preds = []
    with torch.no_grad():
        for i in range(0, len(df), A.BATCH_SIZE):
            enc = tok(list(df["text"].iloc[i:i + A.BATCH_SIZE]), truncation=True, max_length=A.MAX_LENGTH,
                      padding="max_length", return_tensors="pt")
            preds.append(A.timestep_logits(model, enc["input_ids"].to(dev), T, 2).argmax(-1).cpu())
            functional.reset_net(model)
    preds = torch.cat(preds).numpy()
    n_ex = len(df)

    # attention spike matmuls: q@k^T is (L x hd) @ (hd x L) per head; with binary q,k each
    # non-zero product term is one AC. Upper bound from rates: rate_q * rate_k * L*L*D per timestep.
    L, D = A.MAX_LENGTH, model.emb.embedding_dim
    attn_ac = 0.0
    for b in range(len(model.blocks)):
        rq = lif[f"blocks.{b}.attn.q_lif"]["rate_t"].sum() / lif[f"blocks.{b}.attn.q_lif"]["batches"]
        rk = lif[f"blocks.{b}.attn.k_lif"]["rate_t"].sum() / lif[f"blocks.{b}.attn.k_lif"]["batches"]
        rv = lif[f"blocks.{b}.attn.v_lif"]["rate_t"].sum() / lif[f"blocks.{b}.attn.v_lif"]["batches"]
        attn_ac += (rq * rk + rk * rv) * L * L * D  # summed over timesteps (rates summed over t)

    rows = []
    ac_total, mac_total = attn_ac, 0.0
    for name, s in lin.items():
        per_ex_in = s["abs_sum"] / n_ex
        if s["integer"]:  # spike or spike-count input: |x| accumulates per output
            ac = per_ex_in * s["out"]; ac_total += ac; mac = 0.0
        else:  # real-valued input (after LayerNorm): every element is a MAC
            mac = s["numel"] / n_ex * s["out"]; mac_total += mac; ac = 0.0
        rows.append(dict(layer=name, input_nonzero_share=s["nnz"] / s["numel"], integer_input=s["integer"],
                         ac_per_example=ac, mac_per_example=mac))
    # LayerNorms on the residual path are MAC work: ~5 ops per element per timestep (count once)
    n_ln = sum(isinstance(m, nn.LayerNorm) for m in model.modules())
    ln_mac = n_ln * T * L * D * 5
    mac_total += ln_mac
    # BERT-base reference at 256 tokens (same as the GPU protocol) and at 64 tokens
    def bert_macs(seq): return 12 * (4 * seq * 768 * 768 + 2 * seq * 768 * 3072 + 2 * seq * seq * 768)
    summary = dict(dataset=a.dataset, n_examples=n_ex, T=T, seq_len=L,
                   acc=accuracy_score(y, preds), mcc=matthews_corrcoef(y, preds),
                   mean_lif_rate={k: float(v["rate_t"].sum() / v["batches"] / T) for k, v in lif.items()},
                   ac_per_example=ac_total, mac_per_example=mac_total, layernorm_mac=ln_mac, attn_ac=attn_ac,
                   est_energy_uJ_snn=(ac_total * E_AC + mac_total * E_MAC) * 1e6,
                   est_energy_uJ_bert256=bert_macs(256) * E_MAC * 1e6,
                   est_energy_uJ_bert64=bert_macs(64) * E_MAC * 1e6,
                   note="45nm per-op estimate (0.9pJ AC, 4.6pJ MAC); excludes memory access; not a measurement")
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"snn_{a.tag}{'_' if a.tag else ''}{a.dataset}_layers.csv"), index=False)
    pd.DataFrame({k: v["rate_t"] / v["batches"] for k, v in lif.items()}).to_csv(
        os.path.join(OUT, f"snn_{a.tag}{'_' if a.tag else ''}{a.dataset}_rate_per_timestep.csv"), index_label="t")
    json.dump(summary, open(os.path.join(OUT, f"snn_{a.tag}{'_' if a.tag else ''}{a.dataset}_summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "mean_lif_rate"}, indent=1))
    print("mean LIF rate over layers:", np.mean(list(summary["mean_lif_rate"].values())))


if __name__ == "__main__":
    main()
