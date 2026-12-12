# -*- coding: utf-8 -*-
"""Main analysis with Logistic Regression and Random Forest (RQ1–RQ4) and the robustness check.

Produces Tables 2–6 and 8 (classical models) and the prediction files used by the other scripts.
BERTurk predictions (from 02_berturk_colab.py) are added automatically if present.

Usage:  python 01_main_analysis.py data.xlsx [berturk_main.csv]
"""
import os, re, sys, json
from collections import Counter
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from common import *

os.makedirs(OUT, exist_ok=True)
d = load(sys.argv[1])
bert_path = sys.argv[2] if len(sys.argv) > 2 else None
d = attach_folds(d)
d["t_headline"] = d[COL_HEADLINE].map(preprocess)
d["t_lead"] = d[COL_LEAD].map(preprocess)
d["t_both"] = (d[COL_HEADLINE].astype(str) + " " + d[COL_LEAD].astype(str)).map(preprocess)
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)

# ------------------------------------------------------------ RQ1: model comparison (Tables 2, 3)
say("RQ1 — model comparison (headline + lead, five folds)")
pred = {m: run_cv(d, "t_both", m) for m in ["LR", "RF"]}
if bert_path:
    b = pd.read_csv(bert_path).set_index("ID").loc[d[COL_ID]].reset_index()
    assert (b.fold.values == d.fold.values).all(), "BERTurk must use folds.csv"
    pred["BERTurk"] = b
rows, per_fold = [], {}
for m, t in pred.items():
    s, o = summary(t); per_fold[m] = o
    rows.append({"Model": m, **{k: fmt(*v, pct=(k != "auc")) for k, v in s.items()}})
    t.to_csv(f"{OUT}/pred_{m}.csv", index=False)
say(pd.DataFrame(rows).to_string(index=False))
for m, t in pred.items():
    cm = confusion_matrix(t.y, t.pred, labels=[0, 1])
    say(f"  {m}: real→real {cm[0,0]}, real→fake {cm[0,1]}, fake→real {cm[1,0]}, fake→fake {cm[1,1]}")
names = list(pred); rows = []
for i, a in enumerate(names):
    for b_ in names[i + 1:]:
        nb, nc, p = mcnemar(pred[a], pred[b_])
        rows.append([f"{a} – {b_}", nb, nc, p, stats.ttest_rel(per_fold[a].accuracy, per_fold[b_].accuracy).pvalue])
t3 = pd.DataFrame(rows, columns=["Comparison", "Only first correct", "Only second correct", "McNemar p", "t p"])
t3["McNemar p (Holm; primary)"] = holm(t3["McNemar p"]); t3["t p (Holm; supporting)"] = holm(t3["t p"])
say(t3.round(3).to_string(index=False)); t3.round(4).to_csv(f"{OUT}/table3.csv", index=False)

# ------------------------------------------------------------ RQ2: headline vs lead (Table 4, classical part)
say("\nRQ2 — headline only / lead only / both")
rows, sig = [], []
for m in ["LR", "RF"]:
    tt = {"Headline only": run_cv(d, "t_headline", m), "Lead only": run_cv(d, "t_lead", m), "Headline + lead": pred[m]}
    for k, t in tt.items():
        s, _ = summary(t)
        rows.append({"Model": m, "Input": k, "Accuracy": fmt(*s["accuracy"]), "F1": fmt(*s["f1"]), "AUC": fmt(*s["auc"], pct=False)})
        t.to_csv(f"{OUT}/pred_{m}_{ {'Headline only': 'headline', 'Lead only': 'lead', 'Headline + lead': 'both'}[k] }.csv", index=False)
    e = list(tt); ps = []
    for a, b_ in [(e[0], e[1]), (e[0], e[2]), (e[1], e[2])]:
        ps.append([m, f"{a} – {b_}", *mcnemar(tt[a], tt[b_])])
    for x, h in zip(ps, holm([x[-1] for x in ps])): sig.append(x + [h])
say(pd.DataFrame(rows).to_string(index=False))
say(pd.DataFrame(sig, columns=["Model", "Comparison", "b", "c", "p", "p (Holm)"]).round(3).to_string(index=False))

# ------------------------------------------------------------ RQ3: categories (Table 5, accuracy and chi-square)
say("\nRQ3 — accuracy by category")
for m, t in pred.items():
    t = t.merge(d[[COL_ID, COL_CATEGORY]], left_on="ID", right_on=COL_ID)
    acc = t.groupby(COL_CATEGORY).apply(lambda g: round(accuracy_score(g.y, g.pred) * 100, 1))
    chi, p, dof, _ = stats.chi2_contingency(pd.crosstab(t[COL_CATEGORY], t.pred == t.y))
    say(f"  {m}: {acc.to_dict()}  chi2({dof}) = {chi:.2f}, p = {p:.4f}")

# ------------------------------------------------------------ RQ4: log-odds (Figures 5–6, Tables A2–A3)
say("\nRQ4 — log-odds")
toks = d.apply(lambda r: tokens(str(r[COL_HEADLINE]) + " " + str(r[COL_LEAD])), axis=1)
surface = {}
def stem(w):
    k = w[:STEM_LEN]; surface.setdefault(k, Counter())[w] += 1; return k
cf, cr, bf, br = Counter(), Counter(), Counter(), Counter()
for t, y in zip(toks, d.y):
    (cf if y == 1 else cr).update(stem(w) for w in t)
    (bf if y == 1 else br).update(f"{a} {b_}" for a, b_ in zip(t, t[1:]))
lo1 = log_odds(cf, cr); lo1["most_frequent_form"] = lo1.expression.map(lambda k: surface[k].most_common(1)[0][0])
lo2 = log_odds(bf, br)
lo1.to_csv(f"{OUT}/logodds_unigrams.csv", index=False); lo2.to_csv(f"{OUT}/logodds_bigrams.csv", index=False)
say("  significant bigrams (|z| > 1.96):", lo2[lo2.z.abs() > 1.96].expression.tolist())

# ------------------------------------------------------------ RQ4: lexicons (Table 6, Table A1)
LEXICONS = {
    "Vague subjects": [r"herkes\w*", r"halk(ı|ın|a|tan|ımız|ımızın)?", r"vatandaş\w*", r"mahalleli\w*", r"insanlar\w*",
                       r"kadınlar\w*", r"gençler\w*", r"birçok kişi\w*", r"kimse\w*", r"tüm türkiye\w*"],
    "Emotional / exaggerated": [r"şok\w*", r"skandal\w*", r"inanılmaz\w*", r"korkunç\w*", r"dehşet\w*", r"olay olay",
                                r"yasa boğ\w*", r"büyük tepki\w*", r"çok üzül\w*", r"akıl ?almaz\w*"],
    "Clickbait": [r"dikkat çek\w*", r"gündem ol\w*", r"görüntü\w*", r"video\w*", r"tıklayın\w*", r"işte", r"bakın",
                  r"ortaya çıktı", r"son dakika", r"merak edilen\w*"],
    "Reporting verbs": [r"açıkladı", r"açıklama yaptı", r"açıklamasında", r"açıklamasına göre", r"söyledi", r"dedi",
                        r"ifade etti", r"belirtti", r"vurguladı", r"duyurdu", r"bildirdi", r"kaydetti"],
}
full = (d[COL_HEADLINE].astype(str) + " " + d[COL_LEAD].astype(str)).map(clean)
rows = []
for name, pats in LEXICONS.items():
    rgx = re.compile(r"(?<!\w)(" + "|".join(pats) + r")(?!\w)")
    has = full.map(lambda s: bool(rgx.search(s)))
    tab = pd.crosstab(d.y, has).reindex(index=[0, 1], columns=[False, True], fill_value=0)
    chi, p, dof, _ = stats.chi2_contingency(tab)          # Yates' continuity correction (2 x 2)
    rows.append({"Feature": name, "Fake n (%)": f"{tab.loc[1, True]} ({tab.loc[1, True]/tab.loc[1].sum()*100:.1f})",
                 "Real n (%)": f"{tab.loc[0, True]} ({tab.loc[0, True]/tab.loc[0].sum()*100:.1f})",
                 f"chi2({dof})": round(chi, 2), "p": p})
t6 = pd.DataFrame(rows); t6["p (Holm)"] = holm(t6.p)
say(t6.round(4).to_string(index=False)); t6.to_csv(f"{OUT}/table6.csv", index=False)
json.dump(LEXICONS, open(f"{OUT}/lexicons.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

# ------------------------------------------------------------ robustness check (Table 8, classical part)
say("\nRobustness check — removing source and platform cues")
SETS = {"A": r"\bsosyal medya\w*|\bmedya\w*|\biddia\w*",
        "B": r"\bsosyal medya\w*|\bmedya\w*|\biddia\w*|\bpaylaş\w*|\bgörüntü\w*|\bvideo\w*|\bviral\w*"}
for k, pat in SETS.items():
    rg = re.compile(pat)
    d[f"t_set{k}"] = (d[COL_HEADLINE].astype(str) + " " + d[COL_LEAD].astype(str)).map(lambda s: preprocess(rg.sub(" ", clean(s))))
    for m in ["LR", "RF"]:
        t = run_cv(d, f"t_set{k}", m); s, _ = summary(t)
        say(f"  set {k} removed, {m}: accuracy {fmt(*s['accuracy'])}, McNemar p = {mcnemar(pred[m], t)[2]:.3f}")

open(f"{OUT}/report_main.txt", "w", encoding="utf-8").write("\n".join(log))
print("done ->", OUT)
