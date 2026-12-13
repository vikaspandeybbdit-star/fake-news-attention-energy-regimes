"""Paper E (E6): Hindi candidates mounted under /kaggle/input -> train/val/test parquets.

Reuses inspect_hindi's loaders (label 1 = real, 0 = fake). Exact duplicates after whitespace/case
normalisation are collapsed; a text seen with both labels is dropped. Texts under MIN_WORDS words
are dropped. Stratified 80/10/10 split (seed 42). Writes p1_baseline/results/data/{name}_{split}.parquet
and {name}_prep_report.json.

usage: python prep_hindi.py hinfakenews hindi_fr_news
"""
import json, os, sys
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from inspect_hindi import load_candidates, normalise  # noqa: E402

OUT = os.path.join(HERE, "..", "..", "p1_baseline", "results", "data")
MIN_WORDS, SEED = 10, 42


def prep(name, raw):
    df, notes = normalise(name, raw)
    rep = dict(notes=notes, rows_raw=len(df))
    df["key"] = df["text"].str.lower().str.split().str.join(" ")
    conflict = df.groupby("key")["label"].transform("nunique") > 1
    rep["rows_label_conflict_dropped"] = int(conflict.sum())
    df = df[~conflict].drop_duplicates("key")
    df = df[df["key"].str.split().str.len() >= MIN_WORDS]
    rep.update(rows_final=len(df), real_share=round(float(df["label"].mean()), 4))
    tr, rest = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    va, te = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=SEED)
    keys = [set(d["key"]) for d in (tr, va, te)]
    assert not (keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2]), "split leak"
    os.makedirs(OUT, exist_ok=True)
    for split, d in (("train", tr), ("val", va), ("test", te)):
        assert set(d["label"]) == {0, 1}, f"{name} {split} lost a class"
        d[["text", "label"]].reset_index(drop=True).to_parquet(os.path.join(OUT, f"{name}_{split}.parquet"))
        rep[f"n_{split}"] = len(d)
    json.dump(rep, open(os.path.join(OUT, f"{name}_prep_report.json"), "w"), ensure_ascii=False, indent=1)
    print(name, json.dumps(rep, ensure_ascii=False), flush=True)


def main():
    only = set(sys.argv[1:])
    for name, raw in load_candidates().items():
        if not only or name in only:
            prep(name, raw)


if __name__ == "__main__":
    main()
