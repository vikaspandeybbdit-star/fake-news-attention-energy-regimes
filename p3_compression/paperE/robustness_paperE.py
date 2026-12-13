"""Paper E reviewer checks that need no GPU (CPU only, local):
  1. TF-IDF + logistic regression floor on WELFake and ISOT-clean (C picked on validation MCC).
  2. Paired bootstrap 95% CIs over test articles for the MCC difference of each long-document arm vs chunked BERT
     (seed-mean MCC recomputed on every resample; collapsed runs excluded as in the paper).
  3. Representativeness of the energy texts: token lengths of the first 128 test texts vs the whole test split.
Writes results_paperE/tables/{tfidf_floor,e1_bootstrap,e4_sample_lengths,e1_chunk_stats}.csv.
"""
import glob, os
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results_paperE")
RAW, TAB = os.path.join(RES, "raw"), os.path.join(RES, "tables")
SPL = os.path.join(HERE, "kaggle_out", "smoke-trainlong", "out", "{}_{}.parquet")  # full cleaned splits
P1 = os.path.join(HERE, "..", "..", "p1_baseline", "results", "data", "{}_test.parquet")  # energy texts
COLLAPSE = 0.5


def tfidf_floor():
    rows = []
    for ds in ("welfake", "isotclean"):
        tr, va, te = (pd.read_parquet(SPL.format(ds, s)) for s in ("train", "val", "test"))
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200_000, sublinear_tf=True)
        Xtr, Xva, Xte = vec.fit_transform(tr.text), vec.transform(va.text), vec.transform(te.text)
        best = max(((matthews_corrcoef(va.label, LogisticRegression(C=C, max_iter=2000).fit(Xtr, tr.label).predict(Xva)), C)
                    for C in (0.1, 1, 10, 100)))
        m = LogisticRegression(C=best[1], max_iter=2000).fit(Xtr, tr.label)
        rows.append(dict(dataset=ds, C=best[1], val_mcc=best[0], test_mcc=matthews_corrcoef(te.label, m.predict(Xte))))
    return pd.DataFrame(rows)


def mcc(y, p):  # vectorised MCC over the rows of (resamples x n) arrays
    tp = (p & y).sum(1); tn = (~p & ~y).sum(1); fp = (p & ~y).sum(1); fn = (~p & y).sum(1)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)).astype(float)
    return np.where(den > 0, (tp * tn - fp * fn) / np.where(den > 0, den, 1), 0.0)


def bootstrap(B=2000):
    preds = {}
    for f in sorted(glob.glob(os.path.join(RAW, "**", "results_e1", "**", "preds_test.csv"), recursive=True)):
        arm, ds, L, s = f.replace("\\", "/").split("/results_e1/")[1].split("/")[:4]
        key = (ds, int(L[1:]), arm, int(s[1:].rstrip("r")))
        if key not in preds:  # first in glob order, as analysis_paperE.e1 dedupes metrics
            preds[key] = pd.read_csv(f).sort_values("row")
    rng = np.random.default_rng(0)
    rows = []
    for ds, L in sorted({k[:2] for k in preds}):
        runs = {k: v for k, v in preds.items() if k[:2] == (ds, L)}
        y = next(iter(runs.values())).label.to_numpy().astype(bool)
        n = len(y); idx = rng.integers(0, n, size=(B, n)); yb = y[idx]
        arm_mcc = {}
        for arm in sorted({k[2] for k in runs}):
            ps = [v.pred.to_numpy().astype(bool) for k, v in runs.items() if k[2] == arm]
            ps = [p for p in ps if matthews_corrcoef(y, p) >= COLLAPSE]
            if ps:
                arm_mcc[arm] = (np.mean([matthews_corrcoef(y, p) for p in ps]), np.mean([mcc(yb, p[idx]) for p in ps], 0), len(ps))
        if "chunkbert" not in arm_mcc:
            continue
        ref, refb, _ = arm_mcc["chunkbert"]
        for arm, (m, mb, k) in arm_mcc.items():
            if arm == "chunkbert":
                continue
            d = mb - refb
            rows.append(dict(dataset=ds, max_len=L, arm=arm, seeds=k, diff=m - ref, lo=np.percentile(d, 2.5),
                             hi=np.percentile(d, 97.5), p_le0=(d <= 0).mean(), p_ge0=(d >= 0).mean(), n_test=n))
    return pd.DataFrame(rows)


def sample_lengths():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    rows = []
    for ds in ("liar", "isot", "welfake"):
        t = pd.read_parquet(SPL.format(ds, "test") if ds == "welfake" else P1.format(ds)).text.tolist()
        lens = np.array([len(x) for x in tok(t, add_special_tokens=True, truncation=False)["input_ids"]])
        for name, x in (("all", lens), ("first128", lens[:128]), ("first512", lens[:512])):
            rows.append(dict(dataset=ds, sample=name, n=len(x), mean=x.mean(), median=np.median(x),
                             p90=np.percentile(x, 90), share_over_256=(x > 256).mean(), share_over_2048=(x > 2048).mean()))
    return pd.DataFrame(rows)


def chunk_stats():
    """Chunked BERT on the WELFake test split: share of articles that fill the budget (and so end in a
    2/4/8-token stub piece), mean pieces, and the stub's share of encoder passes (models.ChunkBert, CH=510)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    t = pd.read_parquet(SPL.format("welfake", "test")).text.tolist()
    lens = np.array([len(x) for x in tok(t, add_special_tokens=False, truncation=False)["input_ids"]])
    rows = []
    for B in (512, 1024, 2048):
        L = np.minimum(lens, B)
        pieces = np.ceil(L / 510)
        stub = (lens >= B) & (B % 510 > 0)
        rows.append(dict(budget=B, share_stub=stub.mean(), mean_pieces=pieces.mean(),
                         excess_if_energy_per_piece=stub.mean() / (pieces.mean() - stub.mean())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for name, fn in (("tfidf_floor", tfidf_floor), ("e1_bootstrap", bootstrap), ("e4_sample_lengths", sample_lengths), ("e1_chunk_stats", chunk_stats)):
        df = fn(); df.to_csv(os.path.join(TAB, f"{name}.csv"), index=False)
        print(name); print(df.round(4).to_string(index=False))
