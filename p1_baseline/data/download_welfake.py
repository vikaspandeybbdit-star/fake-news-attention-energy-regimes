"""Paper E (E1, long documents): WELFake (Verma et al. 2021), deduplicated against ISOT,
plus ISOT itself with source markers stripped and duplicates removed.

Outputs (results/data/):
  welfake_{train,val,test}.parquet     WELFake after cleaning + dedup, stratified 80/10/10 (SEED)
  isotclean_{train,val,test}.parquet   ISOT with source markers stripped, duplicates removed
  welfake_prep_report.json             counts at every step, label check, artifact check

Label convention (as every other download_*.py): 1 = true/real, 0 = fake.
WELFake's own label column is documented as 0 = fake / 1 = real, but this is VERIFIED here,
not assumed: rows that match ISOT articles (whose labels are known) must agree with ISOT's
labels. If they mostly disagree, WELFake's labels are inverted to the project convention.

Dedup (WELFake merges four corpora, ISOT among them) on a normalised content key:
markers stripped, lowercased, non-alphanumerics removed. Two keys per article:
full-text hash and the first 300 normalised characters (catches truncated copies).
  1. within WELFake: keys with conflicting labels are dropped entirely; other repeats keep one row
  2. against ISOT: any WELFake row sharing either key with ANY ISOT row (all splits) is dropped
  3. ISOT clean set: same keys, repeats removed before splitting (no train/test duplicates)
"""
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import SEED  # noqa: E402

WELFAKE_DATASET = "saurabhshahane/fake-news-classification"
ISOT_SLUG = "fake-and-real-news-dataset"
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "data")

# Copied verbatim from p3_compression/revision/ood_eval.py (MARKERS, clean), the marker
# ablation used for ISOT in the IEEE Access paper; that file is frozen, so not imported
# (importing it pulls in torch/transformers).
MARKERS = [r"\(reuters\)", r"reuters", r"featured image", r"21st century wire", r"getty images", r"image via", r"screengrab", r"screen capture"]


def clean(text):
    t = re.sub(r"^[^()]{0,60}\(Reuters\)\s*-?\s*", "", str(text), flags=re.I)
    for m in MARKERS:
        t = re.sub(m, " ", t, flags=re.I)
    return re.sub(r"\s+", " ", t).strip()


def keys(cleaned: pd.Series):
    norm = cleaned.str.lower().str.replace(r"[^a-z0-9]+", "", regex=True)
    full = norm.map(lambda s: hashlib.sha1(s.encode()).hexdigest())
    pre = norm.str[:300].map(lambda s: hashlib.sha1(s.encode()).hexdigest())
    return full, pre, norm.str.len()


def _src(slug_or_ref):
    hits = glob.glob(f"/kaggle/input/**/{slug_or_ref.split('/')[-1]}", recursive=True)
    if hits:
        return hits[0]
    import kagglehub  # local fallback only
    return kagglehub.dataset_download(slug_or_ref)


def split_save(df, name, rep):
    tr, tmp = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.5, stratify=tmp["label"], random_state=SEED)
    sets = {}
    for s, d in (("train", tr), ("val", va), ("test", te)):
        assert set(d["label"].unique()) == {0, 1}, f"{name}_{s} lost a class"
        d[["text", "label", "dataset"]].to_parquet(os.path.join(OUT_DIR, f"{name}_{s}.parquet"), index=False)
        sets[s] = set(d["k_full"]) | set(d["k_pre"])
        rep[f"{name}_{s}"] = dict(rows=len(d), real_share=round(float(d["label"].mean()), 4))
        print(f"{name}_{s}: {len(d)} rows, real share {d['label'].mean():.3f}")
    assert not (sets["train"] & sets["test"]) and not (sets["train"] & sets["val"]) and not (sets["val"] & sets["test"]), \
        f"{name}: content key shared across splits"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rep = {}

    # ---- ISOT (all rows, before any split) ----
    ip = _src(f"clmentbisaillon/{ISOT_SLUG}")
    isot = pd.concat([pd.read_csv(os.path.join(ip, "True.csv")).assign(label=1),
                      pd.read_csv(os.path.join(ip, "Fake.csv")).assign(label=0)], ignore_index=True)
    isot["text"] = (isot["title"].fillna("") + " " + isot["text"].fillna("")).map(clean)
    isot["dataset"] = "isotclean"
    isot["k_full"], isot["k_pre"], isot["nchar"] = keys(isot["text"])
    rep["isot_raw_rows"] = len(isot)

    # ---- WELFake ----
    wp = _src(WELFAKE_DATASET)
    w = pd.read_csv(glob.glob(os.path.join(wp, "*.csv"))[0])
    rep["welfake_raw_rows"] = len(w)
    w["text"] = (w["title"].fillna("") + " " + w["text"].fillna("")).map(clean)
    w["label"] = w["label"].astype(int)
    w["dataset"] = "welfake"
    w["k_full"], w["k_pre"], w["nchar"] = keys(w["text"])
    w = w[w["nchar"] >= 200]  # empty / title-only rows carry no article body
    rep["welfake_after_min_length"] = len(w)

    # label check against ISOT on exact-content matches
    m = w.merge(isot.drop_duplicates("k_full")[["k_full", "label"]], on="k_full", suffixes=("", "_isot"))
    agree = float((m["label"] == m["label_isot"]).mean()) if len(m) else float("nan")
    rep["label_check"] = dict(matched_rows=len(m), agreement_with_isot=round(agree, 4))
    print("WELFake rows matching ISOT:", len(m), "label agreement:", round(agree, 4))
    assert len(m) >= 1000, "too few ISOT matches to verify WELFake's label direction"
    assert agree > 0.95 or agree < 0.05, f"WELFake labels neither agree nor invert cleanly ({agree:.3f})"
    if agree < 0.05:
        w["label"] = 1 - w["label"]
        rep["label_check"]["inverted_to_project_convention"] = True

    # 1. within-WELFake duplicates
    for k in ("k_full", "k_pre"):
        conflict = w.groupby(k)["label"].transform("nunique") > 1
        rep[f"welfake_conflicting_label_rows_{k}"] = int(conflict.sum())
        w = w[~conflict].drop_duplicates(k)
    rep["welfake_after_internal_dedup"] = len(w)

    # 2. overlap with ISOT
    ik = set(isot["k_full"]) | set(isot["k_pre"])
    overlap = w["k_full"].isin(ik) | w["k_pre"].isin(ik)
    rep["welfake_rows_overlapping_isot"] = int(overlap.sum())
    w = w[~overlap]
    rep["welfake_final_rows"] = len(w)
    assert not (set(w["k_full"]) | set(w["k_pre"])) & ik, "ISOT overlap remains"

    # artifact check: markers left after cleaning, per class
    for s in ("reuters", "featured image", "21st century wire"):
        rep[f"welfake_marker_rate_{s.replace(' ', '_')}"] = {
            int(c): round(float(g["text"].str.contains(s, case=False, regex=False).mean()), 4) for c, g in w.groupby("label")}
    rep["welfake_words"] = {q: int(w["text"].str.split().str.len().quantile(q / 100)) for q in (50, 75, 95)}

    split_save(w, "welfake", rep)

    # 3. ISOT clean: markers stripped (above), duplicates removed
    for k in ("k_full", "k_pre"):
        conflict = isot.groupby(k)["label"].transform("nunique") > 1
        isot = isot[~conflict].drop_duplicates(k)
    isot = isot[isot["nchar"] >= 200]
    rep["isotclean_rows"] = len(isot)
    split_save(isot, "isotclean", rep)

    with open(os.path.join(OUT_DIR, "welfake_prep_report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
