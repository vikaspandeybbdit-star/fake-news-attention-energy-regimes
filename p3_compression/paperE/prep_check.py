"""Paper E: lexical-artifact check for the E1 long-document sets (CPU, sklearn).
TF-IDF + logistic regression trained on train, scored on test, for welfake, isotclean, and
raw isot (reference: MCC 0.983 in the IEEE Access paper). A near-perfect lexical score means
the set is separable from surface cues, which the paper must state.
Writes results_smoke/prep_check.json.
"""
import json, os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, matthews_corrcoef

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "p1_baseline", "results", "data")
OUT = os.path.join(HERE, "results_smoke")

res = {}
for name in ("welfake", "isotclean", "isot"):
    tr = pd.read_parquet(os.path.join(DATA, f"{name}_train.parquet"))
    te = pd.read_parquet(os.path.join(DATA, f"{name}_test.parquet"))
    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(vec.fit_transform(tr["text"]), tr["label"])
    p = clf.predict(vec.transform(te["text"]))
    res[name] = dict(train=len(tr), test=len(te), acc=round(accuracy_score(te["label"], p), 4),
                     mcc=round(matthews_corrcoef(te["label"], p), 4))
    print(name, res[name], flush=True)
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(os.path.join(OUT, "prep_check.json"), "w"), indent=1)
