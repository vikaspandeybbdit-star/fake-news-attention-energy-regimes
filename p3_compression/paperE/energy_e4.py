"""Paper E, E4: one-session inference energy for every Paper E family on one GPU (T4 or P100),
on REAL test texts, at batch sizes 1 / 16 / 64, v2 protocol (reprofile_energy_v2: hardware energy
counter, ~10 s calibrated windows, burn-in round discarded, configuration order shuffled per round).

Short regime (n <= 256; LIAR and ISOT test texts, each batch padded to its longest text):
  bert_sdpa, distil_prune75 (JP1 framework), linformer, performer, ebt_T1, ebt_T3 (FP16),
  snn (SpikeBERT T=16, 64 tokens, FP32, fixed-length input as trained)          x  b in {1,16,64}
Long regime (WELFake test texts, n in {512,1024,2048}):
  bert_sdpa (512 only), chunkbert, longformer, linformer, performer, mamba      x  b in {1,16}
Weights are untrained or pretrained-only: inference cost does not depend on weight values
(reprofile_energy_v2 rationale). Adaptive methods (early exit, adaptive EBT) are measured with
their trained weights in their own kernels, since their cost depends on the exits taken.

Each measured call processes one group of max(b,16) items; calls cycle over GROUPS groups of real
texts, so one number averages over GROUPS*max(b,16) different inputs. Energy per item in mJ.
usage: python energy_e4.py --gpu t4|p100 [--repeats 3] [--smoke]
Writes results_e4/{gpu}_{tag}/e4_energy.csv and env.json.
"""
import argparse, gc, json, os, platform, random, sys
import pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__))
P3 = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(P3, "revision"), os.path.join(P3, "ebt"), os.path.join(P3, "snn")]
import reprofile_energy_v2 as v2  # noqa: E402
from train_long import build as build_long  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

DATA = os.path.join(P3, "..", "p1_baseline", "results", "data", "{}_test.parquet")
GROUPS = 8
SHORT = ["bert_sdpa", "distil_prune75", "linformer", "performer", "ebt_T1", "ebt_T3", "snn"]
LONG = ["bert_sdpa", "chunkbert", "longformer", "linformer", "performer", "mamba"]


def build(arch, n):
    """-> (model on cuda, eval; tokenizer; forward(model, ids, mask); add_special_tokens; fixed_len)."""
    bert_tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    hf = lambda m, i, k: m(input_ids=i, attention_mask=k)  # noqa: E731
    if arch == "bert_sdpa":
        m = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2, attn_implementation="sdpa")
        return m.cuda().half().eval(), bert_tok, hf, True, False
    if arch == "distil_prune75":
        return v2.build("distil_prune75", n_max=n).cuda().half().eval(), bert_tok, hf, True, False
    if arch.startswith("ebt_T"):
        from adapt_classification import EnergyClassifier
        m = EnergyClassifier(mcmc_num_steps=int(arch[5:]), mcmc_step_size=0.1, langevin_noise=0.02, energy_layers=2)
        return m.cuda().half().eval(), bert_tok, (lambda m, i, k: m(i, k, training=False)), True, False
    if arch == "snn":
        from adapt_spiking import SpikingClassifier
        from spikingjelly.activation_based import functional

        def f(m, i, k):
            out = m(i).mean(dim=1)
            functional.reset_net(m)
            return out
        m = SpikingClassifier(vocab_size=bert_tok.vocab_size, dim=768, depths=6, T=16, tau=10.0, common_thr=1.0)
        return m.cuda().eval(), bert_tok, f, True, True  # FP32, 64 tokens padded to length (as trained)
    # --extra (Stage 3 review, 2026-12-10): kernel and precision confounds, Hindi
    if arch in ("bert_eager", "bert_fp32"):
        m = AutoModelForSequenceClassification.from_pretrained(
            "bert-base-uncased", num_labels=2, attn_implementation="eager" if arch == "bert_eager" else "sdpa")
        return (m.cuda().half() if arch == "bert_eager" else m.cuda()).eval(), bert_tok, hf, True, False
    if arch == "snn_fp16":
        m, tok, f, special, fixed = build("snn", n)
        return m.half(), tok, f, special, fixed
    base, _, pr = arch.partition("_prune")  # mbert, distilmbert, *_prune50, *_prune75
    if base in ("mbert", "distilmbert"):
        m, tok, special = build_long(base, n)
        if pr:
            sys.path.insert(0, os.path.join(P3, "combined_framework"))
            from combine import prune_bert_heads, prune_distilbert_heads
            (prune_distilbert_heads if base == "distilmbert" else prune_bert_heads)(m, int(pr) / 100)
        return m.cuda().half().eval(), tok, hf, special, False
    m, tok, special = build_long(arch, n)  # longformer, mamba, chunkbert, linformer, performer
    if arch == "mamba":  # SSM params (A_log, D, dt bias) stay FP32 in the fused path: .half() gives a Float/Half
        def fm(m, i, k):  # matmul error (rep2, 2026-12-09); FP16 autocast as in training/eval instead
            with torch.autocast("cuda", dtype=torch.float16):
                return m(i, k)
        return m.cuda().eval(), tok, fm, special, False
    m = m.cuda().half().eval()
    if arch in ("longformer", "linformer", "performer"):
        return m, tok, hf, special, False
    return m, tok, (lambda m, i, k: m(i, k)), special, False


def groups(tok, texts, n, b, special, fixed, bucket=False):
    size = max(b, 16)
    if bucket:  # same GROUPS*size texts as the plain run, re-batched in length order (padding ablation)
        texts = sorted(texts[:GROUPS * size], key=lambda t: len(tok(t, truncation=True, max_length=n)["input_ids"]))
    out = []
    for g in range(GROUPS):
        chunk = texts[g * size:(g + 1) * size]
        bs = [tok(chunk[i:i + b], truncation=True, max_length=n, padding="max_length" if fixed else "longest",
                  add_special_tokens=special, return_tensors="pt") for i in range(0, size, b)]
        out.append([(x["input_ids"].cuda(), x["attention_mask"].cuda()) for x in bs])
    return out, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", required=True, choices=["t4", "p100"])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tag", default="rep1")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--extra", choices=["confound", "hindi"],
                    help="confound: eager-attention and FP32 BERT, FP16 spiking net, length-bucketed batches; "
                         "hindi: mBERT family on HinFakeNews (and LIAR for tokens per word)")
    a = ap.parse_args()
    name = torch.cuda.get_device_name(0)
    assert a.gpu.upper() in name.upper().replace(" ", ""), f"asked for {a.gpu}, got {name}"
    x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize(); assert torch.isfinite(x @ x).all()  # kernels exist for this GPU arch
    out = os.path.join(HERE, "results_e4", f"{a.gpu}_{a.tag}")
    os.makedirs(out, exist_ok=True)
    meter = v2.Meter()
    import pynvml
    env = dict(gpu=name, capability=torch.cuda.get_device_capability(), torch=torch.__version__, cuda=torch.version.cuda,
               driver=pynvml.nvmlSystemGetDriverVersion(), python=platform.python_version(), energy_counter=meter.counter,
               power_limit_w=pynvml.nvmlDeviceGetEnforcedPowerLimit(meter.h) / 1000.0)
    json.dump(env, open(os.path.join(out, "env.json"), "w"), indent=1)
    print(env, flush=True)

    sets = ("liar", "hinfakenews") if a.extra == "hindi" else ("liar", "isot", "welfake")
    txt = {ds: pd.read_parquet(DATA.format(ds))["text"].tolist() for ds in sets}
    jobs = [(arch, 64 if arch == "snn" else 256, b, ds) for arch in SHORT for b in (1, 16, 64) for ds in ("liar", "isot")]
    jobs += [(arch, n, b, "welfake") for arch in LONG for n in (512, 1024, 2048) for b in (1, 16)
             if not (arch == "bert_sdpa" and n > 512)]
    if a.extra == "confound":
        # ~38 jobs x 4 rounds: fits the ~1.5 h left on one account before the 12-12 reset
        jobs = [(arch, 256, b, ds) for arch in ("bert_sdpa", "bert_eager") for b in (1, 16, 64) for ds in ("liar", "isot")]
        jobs += [(arch, 64, b, ds) for arch in ("bert_sdpa", "bert_fp32", "snn", "snn_fp16") for b in (1, 16) for ds in ("liar", "isot")]
        jobs += [("bert_eager", 512, b, "welfake") for b in (1, 16)]
        jobs += [(arch + sfx, 2048, 16, "welfake") for arch in ("chunkbert", "longformer", "linformer", "performer")
                 for sfx in ("", "+bucket")]
    elif a.extra == "hindi":
        arms = [f"{m}{p}" for m in ("mbert", "distilmbert") for p in ("", "_prune50", "_prune75")]
        jobs = [(arch, 256, b, "hinfakenews") for arch in arms for b in (1, 16, 64)]
        jobs += [(arch, 256, b, "liar") for arch in ("mbert", "distilmbert", "bert_sdpa") for b in (1, 16, 64)]
        for ds in sets:  # tokenizer fertility on the measured texts: tokens per whitespace word, no truncation
            words = sum(len(t.split()) for t in txt[ds][:2048])
            for name in ("bert-base-uncased", "bert-base-multilingual-cased"):
                tk = AutoTokenizer.from_pretrained(name)
                ntok = sum(len(tk(t, add_special_tokens=False)["input_ids"]) for t in txt[ds][:2048])
                print(f"fertility {ds} {name}: {ntok / words:.3f} tokens/word", flush=True)
                json.dump(dict(dataset=ds, tokenizer=name, words=words, tokens=ntok),
                          open(os.path.join(out, f"fertility_{ds}_{name.split('-')[2]}.json"), "w"))
    if a.smoke:
        v2.TARGET_S, a.repeats = 0.5, 1
        jobs = [j for j in jobs if j[2] == 16 and j[3] in ("liar", "welfake") and j[1] in (64, 256, 2048)] + \
               [("bert_sdpa", 256, 1, "liar"), ("bert_sdpa", 256, 64, "isot")]
    random.seed(7)
    rows = []

    def run_round(r, burn_in):
        order = jobs[:]; random.shuffle(order)
        for arch, n, b, ds in order:
            model = gs = fn = None
            try:
                torch.manual_seed(7)
                model, tok, fwd, special, fixed = build(arch.split("+")[0], n)
                gs, size = groups(tok, txt[ds], n, b, special, fixed, bucket=arch.endswith("+bucket"))
                state = {"g": 0}

                def fn():
                    for ids, mask in gs[state["g"] % GROUPS]:
                        fwd(model, ids, mask)
                    state["g"] += 1
                iters = v2.calibrate(fn)
                res = v2.measure(meter, fn, iters)
                items = iters * size
                ntok = sum(int(m.sum()) for g in gs for _, m in g) / (GROUPS * size)
                rows.append(dict(arch=arch, seq_cap=n, batch=b, dataset=ds, round=r, burn_in=burn_in, iters=iters, items=items,
                                 mean_tokens_per_item=ntok, mj_per_item=1000 * res["energy_counter_j"] / items,
                                 ms_per_item=1000 * res["time_s"] / items, mean_power_w=res["mean_power_w"],
                                 sm_clock_mhz=res["mean_sm_clock_mhz"], max_temp_c=res["max_temp_c"],
                                 energy_sampled_j=res["energy_sampled_j"], energy_counter_j=res["energy_counter_j"],
                                 n_params=sum(p.numel() for p in model.parameters())))
                print(f"r{r}{'B' if burn_in else ''} {arch:14s} n={n:4d} b={b:2d} {ds:7s} "
                      f"{rows[-1]['mj_per_item']:9.2f} mJ/item {rows[-1]['ms_per_item']:8.2f} ms/item", flush=True)
            except Exception as e:  # e.g. out of memory: record and go on, never lose the session
                rows.append(dict(arch=arch, seq_cap=n, batch=b, dataset=ds, round=r, burn_in=burn_in, error=repr(e)[:300]))
                print("FAILED", arch, n, b, ds, repr(e)[:300], flush=True)
            finally:
                model = gs = fn = None  # free GPU memory before the next build
                gc.collect(); torch.cuda.empty_cache()
            pd.DataFrame(rows).to_csv(os.path.join(out, "e4_energy.csv"), index=False)

    if not a.smoke:
        run_round(-1, True)
    for r in range(a.repeats):
        run_round(r, False)
    print("wrote", os.path.join(out, "e4_energy.csv"), len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
