# -*- coding: utf-8 -*-
"""Shared configuration, preprocessing and evaluation helpers.

Paper: "Can Fake News Be Detected from the Headline? A Classification Study on
Turkish News Headlines and Leads" (Aydın & Aktaş).
"""
import re
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

SEED = 42
OUT = "results"

# ---------------------------------------------------------------- data columns
# Rename these if your file uses other column names.
COL_ID = "ID"
COL_LABEL = "Etiket"          # 1 = fake, 0 = real
COL_CATEGORY = "Kategori"     # news category (five categories in the paper)
COL_HEADLINE = "baslik"       # headline (used by the classical models)
COL_LEAD = "baslik_spot"      # lead (used by the classical models)
COL_RAW = "birlestirilmis2"   # unprocessed headline + " " + lead (used by BERTurk)
COL_RAW_HEADLINE = "Baslik"   # unprocessed headline (BERTurk headline-only run)
COL_RAW_LEAD = "Metin"        # unprocessed lead (BERTurk lead-only run)


def load(path):
    d = pd.read_excel(path) if str(path).endswith(".xlsx") else pd.read_csv(path)
    d["y"] = d[COL_LABEL].astype(int)
    return d


# ---------------------------------------------------------------- preprocessing (classical models)
def tr_lower(s):
    """Turkish-aware lowercasing (I -> ı, İ -> i)."""
    return str(s).replace("I", "ı").replace("İ", "i").lower()


def clean(s):
    s = tr_lower(s)
    s = re.sub(r"http\S+|www\.\S+|@\w+", " ", s)   # URLs and mentions
    s = s.replace("#", " ")                          # hashtag sign
    s = re.sub(r"[^\wçğıöşü\s]", " ", s)             # punctuation, symbols, emoji
    s = re.sub(r"_", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# About 80 Turkish function words. General subject and quantifier words
# (herkes, halk, tüm, her, bazı, çok ...) are deliberately NOT in this list (decided a priori).
STOPWORDS = set("""
ve veya ya yahut ile ama fakat ancak lakin ki de da mi mı mu mü
bir bu şu o bunu buna bunun bunlar bunları şunu onu onun ona onlar onları
için gibi kadar daha en ise ne neden nasıl hem ya yani çünkü eğer diye
olan olarak olduğu olduğunu olduğunun olup olmak olmuş üzere
bile sadece artık zaten ayrıca ise ki kendi kendisi
""".split())

STEM_LEN = 5   # prefix stemming (first five characters), cf. Can et al. (2008)


def tokens(s):
    return [w for w in clean(s).split() if w not in STOPWORDS and len(w) > 1]


def preprocess(s):
    """Input of the classical models: stopwords removed, words truncated to five characters."""
    return " ".join(w[:STEM_LEN] for w in tokens(s))


# ---------------------------------------------------------------- folds
def attach_folds(d, folds_csv="folds.csv", col="fold"):
    f = pd.read_csv(folds_csv)
    d = d.merge(f[[COL_ID, col]], on=COL_ID, how="left")
    assert d[col].between(1, 5).all(), "fold file does not match the data"
    return d


def make_folds(d):
    """How folds.csv was created: five folds stratified by label x category (seed 42)."""
    from sklearn.model_selection import StratifiedKFold
    strata = d["y"].astype(str) + "_" + d[COL_CATEGORY].astype(str)
    fold = pd.Series(-1, index=d.index)
    for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(d, strata)):
        fold.iloc[te] = k + 1
    return fold


# ---------------------------------------------------------------- models
def build_model(name):
    if name == "LR":   # L2, C = 1.0, lbfgs (scikit-learn defaults)
        return LogisticRegression(max_iter=2000, random_state=SEED)
    return RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1)   # Gini, sqrt features


def run_cv(d, text_col, name, fold_col="fold", vectorizer=None):
    """Five-fold CV; the vectorizer is fitted on the training part of each fold only."""
    rows = []
    for k in range(1, 6):
        tr, te = d[d[fold_col] != k], d[d[fold_col] == k]
        vec = vectorizer() if vectorizer else CountVectorizer(min_df=2, token_pattern=r"(?u)\b\w+\b")
        Xtr, Xte = vec.fit_transform(tr[text_col]), vec.transform(te[text_col])
        p = build_model(name).fit(Xtr, tr.y).predict_proba(Xte)[:, 1]
        rows.append(pd.DataFrame({"ID": te[COL_ID].values, "fold": k, "y": te.y.values,
                                  "prob": p, "pred": (p >= 0.5).astype(int)}))
    return pd.concat(rows).set_index("ID").loc[d[COL_ID]].reset_index()


# ---------------------------------------------------------------- evaluation
def fold_metrics(t):
    r = []
    for k, g in t.groupby("fold"):
        r.append(dict(fold=k, accuracy=accuracy_score(g.y, g.pred),
                      precision=precision_score(g.y, g.pred, average="macro", zero_division=0),
                      recall=recall_score(g.y, g.pred, average="macro", zero_division=0),
                      f1=f1_score(g.y, g.pred, average="macro", zero_division=0),
                      auc=roc_auc_score(g.y, g.prob)))
    return pd.DataFrame(r)


def summary(t):
    o = fold_metrics(t)
    return {c: (o[c].mean(), o[c].std(ddof=1)) for c in ["accuracy", "precision", "recall", "f1", "auc"]}, o


def fmt(m, s, pct=True):
    return f"{m*100:.2f} ± {s*100:.2f}" if pct else f"{m:.3f} ± {s:.3f}"


def mcnemar(t1, t2):
    """Exact (binomial) McNemar test. b: only t1 correct, c: only t2 correct."""
    c1 = t1.pred.values == t1.y.values
    c2 = t2.pred.values == t2.y.values
    b, c = int(np.sum(c1 & ~c2)), int(np.sum(~c1 & c2))
    p = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c > 0 else 1.0
    return b, c, p


def holm(ps):
    ps = np.asarray(ps, float); n = len(ps); out = np.empty(n); prev = 0
    for i, j in enumerate(np.argsort(ps)):
        prev = max(prev, min(1.0, (n - i) * ps[j])); out[j] = prev
    return out


def log_odds(counts_fake, counts_real, min_n=5):
    """Log-odds ratio with an informative Dirichlet prior (Monroe et al., 2008).
    Prior for each word = its frequency in the combined corpus (alpha_0 = total tokens)."""
    prior = counts_fake + counts_real; a0 = sum(prior.values())
    nf, nr = sum(counts_fake.values()), sum(counts_real.values()); r = []
    for w, a in prior.items():
        if a < min_n: continue
        yf, yr = counts_fake[w], counts_real[w]
        delta = np.log((yf + a) / (nf + a0 - yf - a)) - np.log((yr + a) / (nr + a0 - yr - a))
        r.append((w, yf, yr, delta / np.sqrt(1 / (yf + a) + 1 / (yr + a))))
    return pd.DataFrame(r, columns=["expression", "fake_n", "real_n", "z"]).sort_values("z")
