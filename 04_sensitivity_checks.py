# -*- coding: utf-8 -*-
"""Additional analyses requested in review (Table 5 confidence intervals, Section 3.6 and Table 9).

Usage:  python 04_sensitivity_checks.py data.xlsx
Needs:  results/pred_LR.csv, results/pred_RF.csv (from 01_main_analysis.py)
Optional: berturk_main.csv, berturk_masked.csv, berturk_grouped.csv (from 02), masked.csv (from 03),
          source_medium.csv with columns ID, medium ("website" / other) for the source-medium analysis.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import fisher_exact
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.proportion import proportion_confint
from common import *

d = attach_folds(load(sys.argv[1]))
d["t_both"] = (d[COL_HEADLINE].astype(str) + " " + d[COL_LEAD].astype(str)).map(preprocess)
pred = {m: pd.read_csv(f"{OUT}/pred_{m}.csv") for m in ["LR", "RF"]}
if os.path.exists("berturk_main.csv"): pred["BERTurk"] = pd.read_csv("berturk_main.csv")
pred = {m: t.set_index("ID").loc[d[COL_ID]].reset_index() for m, t in pred.items()}
def acc(t): return f"{summary(t)[0]['accuracy'][0]*100:.2f}"

# ---- 1) Table 5: correct/total and 95% Wilson intervals
print("Table 5 — correct/total, accuracy and 95% Wilson CI")
for m, t in pred.items():
    t = t.merge(d[[COL_ID, COL_CATEGORY]], left_on="ID", right_on=COL_ID)
    for c, g in t.groupby(COL_CATEGORY):
        k, n = int((g.pred == g.y).sum()), len(g); lo, hi = proportion_confint(k, n, method="wilson")
        f = g[g.y == 1]; kf = int((f.pred == 1).sum()); flo, fhi = proportion_confint(kf, len(f), method="wilson")
        print(f"  {m:8s} {c:28s} {k}/{n} ({k/n*100:.1f}) [{lo*100:.1f}–{hi*100:.1f}]   fake recall {kf}/{len(f)} ({kf/len(f)*100:.1f}) [{flo*100:.1f}–{fhi*100:.1f}]")

# ---- 2) duplicate and same-event screening; event-grouped folds
S = cosine_similarity(TfidfVectorizer().fit_transform(d[COL_RAW].astype(str).str.lower())); np.fill_diagonal(S, 0)
iu = np.triu_indices(len(d), 1)
for th in (0.9, 0.5, 0.3): print(f"pairs with cosine similarity >= {th}: {(S[iu] >= th).sum()}")
parent = list(range(len(d)))
def find(i):
    while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
    return i
for i, j in zip(*iu):
    if S[i, j] >= 0.30: parent[find(i)] = find(j)
group = np.array([find(i) for i in range(len(d))])
# event_grouped_folds.csv was created as follows:
gf = pd.Series(-1, index=d.index)
for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(d, d.y.astype(str) + "_" + d[COL_CATEGORY], groups=group)):
    gf.iloc[te] = k + 1
d["gfold"] = gf.values
print("\nTable 9")
rows = [["Main analysis"] + [acc(pred[m]) for m in pred]]
for m in ["LR", "RF"]:
    t = run_cv(d, "t_both", m, fold_col="gfold"); print(f"  event-grouped folds {m}: {acc(t)} (p = {mcnemar(pred[m], t)[2]:.3f})")
if os.path.exists("berturk_grouped.csv"):
    t = pd.read_csv("berturk_grouped.csv").set_index("ID").loc[d[COL_ID]].reset_index()
    print(f"  event-grouped folds BERTurk: {acc(t)} (p = {mcnemar(pred['BERTurk'], t)[2]:.3f})")
dup = d[COL_ID][d[COL_RAW].duplicated(keep="first")].tolist()
for m, t in pred.items():
    tt = t[~t.ID.isin(dup)]; print(f"  without exact duplicates {m}: {(tt.pred == tt.y).mean()*100:.2f}")

# ---- 3) entity masking (classical models; BERTurk from 02 'masked')
if os.path.exists("masked.csv"):
    mk = pd.read_csv("masked.csv")[[COL_ID, "masked"]]; d2 = d.merge(mk, on=COL_ID)
    d2["t_raw"] = d2[COL_RAW].astype(str).map(preprocess); d2["t_mask"] = d2.masked.astype(str).map(preprocess)
    for m in ["LR", "RF"]:
        t0, t1 = run_cv(d2, "t_raw", m), run_cv(d2, "t_mask", m)
        print(f"  entities masked {m}: {acc(t1)} (p vs main = {mcnemar(pred[m], t1)[2]:.3f}; raw-text reference {acc(t0)}, p = {mcnemar(t0, t1)[2]:.3f})")
if os.path.exists("berturk_masked.csv") and "BERTurk" in pred:
    t = pd.read_csv("berturk_masked.csv").set_index("ID").loc[d[COL_ID]].reset_index()
    print(f"  entities masked BERTurk: {acc(t)} (p = {mcnemar(pred['BERTurk'], t)[2]:.3f})")

# ---- 4) first paragraph of multi-paragraph leads
first = d[COL_LEAD].astype(str).str.strip().str.split("\n").str[0]
d["t_first"] = (d[COL_HEADLINE].astype(str) + " " + first).map(preprocess)
print("  multi-paragraph leads: fake", int(d[COL_LEAD].astype(str).str.strip().str.contains("\n")[d.y == 1].sum()),
      "real", int(d[COL_LEAD].astype(str).str.strip().str.contains("\n")[d.y == 0].sum()))
for m in ["LR", "RF"]:
    t = run_cv(d, "t_first", m); print(f"  first paragraph only {m}: {acc(t)} (p = {mcnemar(pred[m], t)[2]:.3f})")

# ---- 5) alternative representations (unstemmed word TF-IDF, character n-grams on raw text)
d["t_unstemmed"] = (d[COL_HEADLINE].astype(str) + " " + d[COL_LEAD].astype(str)).map(lambda s: " ".join(tokens(s)))
reps = {"word 1–2-grams, unstemmed, TF-IDF": ("t_unstemmed", lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")),
        "character 2–5-grams, raw text, TF-IDF": (COL_RAW, lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, lowercase=False))}
for name, (col, vec) in reps.items():
    for m in ["LR", "RF"]:
        t = run_cv(d, col, m, vectorizer=vec); print(f"  {name} {m}: {acc(t)} (p = {mcnemar(pred[m], t)[2]:.3f})")

# ---- 6) length and formatting baseline (eight surface features)
def surface(s):
    s = str(s); letters = [c for c in s if c.isalpha()]
    return [len(s.split()), len(s), s.count("!"), s.count("?"), sum(s.count(q) for q in "\"“”'"),
            sum(c.isdigit() for c in s), (sum(c.isupper() for c in letters) / len(letters)) if letters else 0, s.count("\n")]
for name, ser in {"headline": d[COL_RAW_HEADLINE], "lead": d[COL_RAW_LEAD].astype(str), "headline + lead": d[COL_RAW_HEADLINE].astype(str) + " " + d[COL_RAW_LEAD].astype(str)}.items():
    X = np.vstack(ser.map(surface).values).astype(float); rows = []
    for k in range(1, 6):
        tr, te = d.fold != k, d.fold == k
        mdl = make_pipeline(StandardScaler(), build_model("LR")).fit(X[tr], d.y[tr])
        p = mdl.predict_proba(X[te])[:, 1]
        rows.append(pd.DataFrame({"ID": d[COL_ID][te].values, "fold": k, "y": d.y[te].values, "prob": p, "pred": (p >= .5).astype(int)}))
    print(f"  length/format baseline, {name} (LR): {acc(pd.concat(rows))}")

# ---- 7) source medium of fake items (optional)
if os.path.exists("source_medium.csv") and "BERTurk" in pred:
    med = pd.read_csv("source_medium.csv")
    for m, t in pred.items():
        f = t[t.y == 1].merge(med, on="ID"); w = f[f.medium == "website"]; o = f[f.medium != "website"]
        tab = [[(w.pred == 1).sum(), (w.pred == 0).sum()], [(o.pred == 1).sum(), (o.pred == 0).sum()]]
        print(f"  fake recall, news websites vs. other — {m}: {(w.pred==1).mean()*100:.1f}% vs {(o.pred==1).mean()*100:.1f}% (Fisher p = {fisher_exact(tab)[1]:.3f})")
