"""Paper E (E6): inspect candidate Hindi fake-news datasets mounted under /kaggle/input.

For each candidate: rows, class balance, words per article, exact duplicates (and duplicates
with conflicting labels), and a LEAKAGE probe -- HinFakeNews takes its fake class from
IFCN fact-checkers whose rows "include a justification", so the debunking text itself may
give the label away (an ISOT-style artifact). Probes:
  - share of rows per class containing fact-check vocabulary
  - a one-rule classifier: predict fake iff any fact-check term occurs (MCC on all rows)
  - char 2-4-gram TF-IDF + logistic regression (80/20 split, MCC)
  - after deleting every fact-check term, the same TF-IDF model again (does it still separate?)
Prints 3 sample rows per class. Writes results_smoke/hindi_inspect.json.
"""
import glob, json, os, re
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import train_test_split

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_smoke")
FC_TERMS = ["फैक्ट चेक", "फैक्ट-चेक", "फ़ैक्ट चेक", "पड़ताल", "दावा", "दावे", "फर्जी", "फ़र्ज़ी", "भ्रामक", "झूठा", "झूठी",
            "गलत", "ग़लत", "वायरल", "सच्चाई", "सच", "fact check", "fact-check", "misleading", "fake", "claim", "viral"]
FC_RE = re.compile("|".join(map(re.escape, FC_TERMS)), flags=re.I)


def load_candidates():
    c = {}
    for f in glob.glob("/kaggle/input/**/HinFakeNews1.xlsx", recursive=True):
        c["hinfakenews"] = pd.read_excel(f)
    for f in glob.glob("/kaggle/input/**/dataset-merged.csv", recursive=True):
        c["hfdnd"] = pd.read_csv(f)
    txt = glob.glob("/kaggle/input/**/Hindi_FR_News/**/*.txt", recursive=True)
    if txt:
        # label from the file's own folder (the mount path itself contains "fake")
        rows = [dict(text=open(p, encoding="utf-8", errors="ignore").read(),
                     label_raw="fake" if "fake" in os.path.basename(os.path.dirname(p)).lower() else "real") for p in txt]
        c["hindi_fr_news"] = pd.DataFrame(rows)
    return c


def normalise(name, df):
    """Pick text + label columns; map label to 1 = real, 0 = fake. Returns df[text,label] + notes."""
    cols = {k.lower(): k for k in df.columns}
    lab = next((cols[k] for k in cols if any(t in k for t in ("label", "class", "target", "category", "bool"))), None)
    if lab is None:
        raise KeyError(f"no label column among {list(df.columns)}; dtypes {df.dtypes.astype(str).to_dict()}")
    strcols = [k for k in df.columns if df[k].dtype == object and k != lab]
    avg = {k: df[k].astype(str).str.len().mean() for k in strcols}
    title = next((cols[k] for k in cols if k in ("title", "headline", "heading")), None)
    body = max((k for k in avg if k != title and "url" not in k.lower()), key=avg.get)
    text = (df[title].fillna("").astype(str) + " " if title else "") + df[body].fillna("").astype(str)
    raw = df[lab]
    vals = sorted(raw.astype(str).str.lower().unique())
    if set(vals) <= {"0", "1"}:
        y = raw.astype(int)  # direction checked below from the docs; HinFakeNews: 0 = FAKE, 1 = REAL
    else:
        y = raw.astype(str).str.lower().map(lambda v: 0 if ("fake" in v or "false" in v) else 1)
    notes = dict(columns=list(df.columns), label_col=lab, label_values=vals[:10], title_col=title, body_col=body)
    return pd.DataFrame({"text": text.str.strip(), "label": y}), notes


def probe(df):
    r = {}
    r["rows"] = len(df)
    r["real_share"] = round(float(df["label"].mean()), 4)
    w = df["text"].str.split().str.len()
    r["words_p50_p95"] = [int(w.quantile(.5)), int(w.quantile(.95))]
    dup = df.duplicated("text", keep=False)
    r["dup_rows"] = int(dup.sum())
    r["dup_conflicting_label_rows"] = int((df[dup].groupby("text")["label"].transform("nunique") > 1).sum())
    has = df["text"].str.contains(FC_RE)
    r["factcheck_term_share_by_class"] = {int(k): round(float(v), 4) for k, v in has.groupby(df["label"]).mean().items()}
    r["rule_mcc_factcheck_terms_means_fake"] = round(matthews_corrcoef(df["label"], (~has).astype(int)), 4)
    d = df.drop_duplicates("text")
    if len(d) > 20000:  # char TF-IDF on ~68k long articles took hours; a 20k sample answers the question
        d = d.groupby("label", group_keys=False).apply(lambda g: g.sample(frac=20000 / len(d), random_state=0))
    tr, te = train_test_split(d, test_size=0.2, stratify=d["label"], random_state=42)
    for tag, f in (("tfidf_char_mcc", lambda s: s), ("tfidf_char_mcc_terms_removed", lambda s: s.str.replace(FC_RE, " ", regex=True))):
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=100000, sublinear_tf=True, min_df=3)
        clf = LogisticRegression(max_iter=2000).fit(vec.fit_transform(f(tr["text"])), tr["label"])
        r[tag] = round(matthews_corrcoef(te["label"], clf.predict(vec.transform(f(te["text"])))), 4)
    return r


def main():
    res = {}
    import sys
    only = set(sys.argv[1:])  # optional: candidate names to run
    for name, raw in load_candidates().items():
        if only and name not in only:
            continue
        try:
            df, notes = normalise(name, raw)
            df = df[df["text"].str.len() > 0]
            res[name] = dict(notes=notes, **probe(df))
            print(f"\n===== {name}\n", json.dumps(res[name], ensure_ascii=False, indent=1), flush=True)
            for lab in (0, 1):
                for t in df[df["label"] == lab]["text"].sample(3, random_state=0):
                    print(f"[label {lab}]", t[:300].replace("\n", " "), "\n")
        except Exception as e:
            res[name] = dict(error=repr(e)[:1500]); print(name, "FAILED", e)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"hindi_inspect{'_' + '_'.join(sorted(only)) if only else ''}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
