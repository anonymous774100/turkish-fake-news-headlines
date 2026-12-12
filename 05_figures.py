# -*- coding: utf-8 -*-
"""English figures of the paper (Figures 1–6).
Usage: python 05_figures.py      (after 01_main_analysis.py; BERTurk predictions in berturk_main.csv)"""
import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

S = "results/"; O = "results/figures/"; os.makedirs(O, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
NAME = {"LR": "Logistic Regression", "RF": "Random Forest", "BERTurk": "BERTurk"}
COL = {"LR": "#2a78d6", "RF": "#eb6834", "BERTurk": "#1baf7a"}
C_REAL, C_FAKE, INK2 = "#2a78d6", "#eb6834", "#52514e"
T = {"LR": pd.read_csv(S + "pred_LR.csv"), "RF": pd.read_csv(S + "pred_RF.csv"), "BERTurk": pd.read_csv("berturk_main.csv")}

# Figure 2: mean ± sd across folds
fig, ax = plt.subplots(figsize=(7.2, 3.6)); w = 0.8 / 3
mets = [("acc", "Accuracy"), ("f1", "F1-score"), ("auc", "AUC")]
for i, (m, t) in enumerate(T.items()):
    rows = []
    for k, g in t.groupby("fold"):
        rows.append(dict(acc=accuracy_score(g.y, g.pred), f1=f1_score(g.y, g.pred, average="macro"),
                         auc=roc_auc_score(g.y, g.prob)))
    o = pd.DataFrame(rows); x = np.arange(3) + (i - 1) * w
    ax.bar(x, [o[c].mean() * 100 for c, _ in mets], w * 0.92, yerr=[o[c].std(ddof=1) * 100 for c, _ in mets],
           capsize=3, color=COL[m], label=NAME[m], error_kw=dict(ecolor=INK2, lw=1))
ax.set_xticks(range(3)); ax.set_xticklabels([e for _, e in mets]); ax.set_ylabel("Value (%; AUC × 100)")
ax.set_ylim(50, 100); ax.grid(axis="y", color="#e6e5e1", lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, loc="upper left"); fig.tight_layout(); fig.savefig(O + "figure2_model_performance.png", dpi=300); plt.close(fig)

# Figure 3: confusion matrices
fig, axs = plt.subplots(1, 3, figsize=(9.9, 3.1))
for ax, (m, t) in zip(axs, T.items()):
    cm = confusion_matrix(t.y, t.pred, labels=[0, 1])
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() * 0.6 else "#0b0b0b", fontsize=12)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Real", "Fake"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Real", "Fake"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(NAME[m])
    for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig(O + "figure3_confusion_matrices.png", dpi=300); plt.close(fig)

# Figure 4: ROC
fig, ax = plt.subplots(figsize=(4.4, 4.2))
for m, t in T.items():
    f, tp, _ = roc_curve(t.y, t.prob)
    ax.plot(f, tp, color=COL[m], lw=2, label=f"{NAME[m]} (AUC = {roc_auc_score(t.y, t.prob):.3f})")
ax.plot([0, 1], [0, 1], ls="--", color="#a3a29c", lw=1)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(O + "figure4_roc.png", dpi=300); plt.close(fig)


# Figures 5–6: log-odds with English glosses (dashed lines: |z| = 1.96)
GL1 = {"görüntüler": "footage", "medyada": "media", "sosyal": "social", "iddia": "claim", "suriye": "Syria",
       "yayın": "broadcast", "israil": "Israel", "video": "video", "kılıçdaroğlu": "Kılıçdaroğlu", "sokak": "street",
       "bölgede": "in the region", "maduro": "Maduro", "yasak": "ban", "yaptığı": "made/did", "anlar": "moments",
       "parti": "party", "bakanı": "minister", "iki": "two", "yaralandı": "was injured", "tutuklandı": "was arrested",
       "ekim": "October", "soruşturma": "investigation", "dedi": "said", "ilişkin": "regarding", "yeni": "new",
       "düzenlenen": "organized", "yürütülen": "conducted", "fon": "fund", "yaklaşık": "approximately", "eylül": "September"}
PROPER = {"suriye": "Suriye", "israil": "İsrail", "kılıçdaroğlu": "Kılıçdaroğlu", "maduro": "Maduro"}
GL2 = {"sosyal medyada": "on social media", "iddia edildi": "it was claimed", "kemal kılıçdaroğlu": "Kemal Kılıçdaroğlu",
       "gündem oldu": "went viral", "mustafa kemal": "Mustafa Kemal", "ortaya çıkan": "emerging",
       "güney kore": "South Korea", "başkanı kemal": "chairman Kemal", "şaşkına çevirdi": "stunned",
       "israil iran": "Israel Iran", "söz konusu": "in question", "iddia edilen": "alleged", "chp genel": "CHP general",
       "konusu oldu": "became the subject of", "başkanı joe": "President Joe", "yeni parti": "new party",
       "bilim insanları": "scientists", "ak parti": "AK Party", "akın gürlek": "Akın Gürlek", "cemil tugay": "Cemil Tugay",
       "adalet bakanı": "Minister of Justice", "hayatını kaybetti": "lost their life",
       "içişleri bakanlığı": "Ministry of Interior", "soruşturma kapsamında": "within the investigation",
       "cumhurbaşkanı yardımcısı": "Vice President", "tugay ak": "Cemil Tugay + AK Party", "cevdet yılmaz": "Cevdet Yılmaz",
       "kişi yaralandı": "people injured", "bakanı akın": "Minister Akın", "parti genel": "party general"}
CAP2 = {"kemal kılıçdaroğlu": "Kemal Kılıçdaroğlu", "mustafa kemal": "Mustafa Kemal", "güney kore": "Güney Kore",
        "başkanı kemal": "başkanı Kemal", "israil iran": "İsrail İran", "chp genel": "CHP genel", "başkanı joe": "başkanı Joe",
        "ak parti": "AK Parti", "akın gürlek": "Akın Gürlek", "cemil tugay": "Cemil Tugay", "adalet bakanı": "Adalet Bakanı",
        "içişleri bakanlığı": "İçişleri Bakanlığı", "cumhurbaşkanı yardımcısı": "Cumhurbaşkanı Yardımcısı",
        "tugay ak": "Tugay AK", "cevdet yılmaz": "Cevdet Yılmaz", "bakanı akın": "Bakanı Akın"}

def plot(sec, labels, fn, thresholds=True):
    fig, ax = plt.subplots(figsize=(6.6, 7.2))
    ax.barh(range(len(sec)), sec.z, color=[C_FAKE if z > 0 else C_REAL for z in sec.z], height=0.75)
    ax.set_yticks(range(len(sec))); ax.set_yticklabels(labels)
    ax.axvline(0, color=INK2, lw=0.8)
    for v in ((-1.96, 1.96) if thresholds else ()): ax.axvline(v, color=INK2, lw=0.8, ls=(0, (4, 3)))
    if thresholds:
        ax.text(1.96, -1.2, "|z| = 1.96", ha="center", va="top", fontsize=8, color=INK2)
        ax.text(-1.96, -1.2, "|z| = 1.96", ha="center", va="top", fontsize=8, color=INK2)
    ax.set_xlabel("Log-odds ratio (z-score)")
    ax.grid(axis="x", color="#e6e5e1", lw=0.8); ax.set_axisbelow(True)
    lim = np.abs(sec.z).max() * 1.08; ax.set_xlim(-lim, lim)
    ax.text(-lim * 0.97, len(sec) - 0.5, "◀ Real news", color=C_REAL, va="top", fontsize=9)
    ax.text(lim * 0.97, 0, "Fake news ▶", color=C_FAKE, ha="right", va="bottom", fontsize=9)
    fig.tight_layout(); fig.savefig(O + fn, dpi=300); plt.close(fig)

l1 = pd.read_csv(S + "logodds_unigrams.csv")
l1 = l1[l1.most_frequent_form != "maduro"]   # as in the paper, this proper name is not shown in Figure 5 (see Table A2)
s1 = pd.concat([l1.head(15), l1.tail(14)]).sort_values("z")
lab1 = [f"{PROPER.get(w, w)} ({GL1.get(w, w)})" if PROPER.get(w, w) != GL1.get(w, w) else PROPER.get(w, w) for w in s1["most_frequent_form"]]
plot(s1, lab1, "figure5_logodds_unigrams.png", thresholds=False)
l2 = pd.read_csv(S + "logodds_bigrams.csv"); l2["expression"] = l2["expression"].str.lower()
s2 = pd.concat([l2.head(15), l2.tail(15)]).sort_values("z")
lab2 = [f"{CAP2.get(w, w)} ({GL2.get(w, w)})" if CAP2.get(w, w) != GL2.get(w, w) else CAP2.get(w, w) for w in s2.expression]
plot(s2, lab2, "figure6_logodds_bigrams.png")

# Figure 1: research design
plt.rcParams.update({"font.family": "Liberation Serif", "mathtext.fontset": "stix"})
W, H = 11.0, 8.4
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

BLUE = ("#dbe8f8", "#2a6fc4"); GREEN = ("#d9f1e6", "#1f9a69"); ORANGE = ("#fbe3d6", "#e06a2c"); GREY = ("#efefef", "#8a8a8a")
FS, FT = 10.2, 10.8

def box(cx, cy, w, h, title, lines, col, title_suffix=""):
    fc, ec = col
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.18",
                                fc=fc, ec=ec, lw=1.2, zorder=2))
    n = len(lines) + 1; lh = 0.205; top = cy + (n - 1) * lh / 2
    t = ax.text(cx, top, title, ha="center", va="center", fontsize=FT, fontweight="bold", zorder=3)
    if title_suffix:
        fig.canvas.draw()
        bb = t.get_window_extent().transformed(ax.transData.inverted())
        t.set_x(cx - (len(title_suffix) * 0.052) / 2)
        fig.canvas.draw(); bb = t.get_window_extent().transformed(ax.transData.inverted())
        ax.text(bb.x1 + 0.05, top, title_suffix, ha="left", va="center", fontsize=FS, zorder=3)
    for i, l in enumerate(lines):
        ax.text(cx, top - (i + 1) * lh, l, ha="center", va="center", fontsize=FS, zorder=3)
    return (cx, cy, w, h)

def region(x0, y0, x1, y1, label, col):
    fc, ec = col
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.02,rounding_size=0.2",
                                fc=fc, ec=ec, lw=1.2, ls=(0, (5, 3)), alpha=0.35, zorder=0))
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.02,rounding_size=0.2",
                                fc="none", ec=ec, lw=1.2, ls=(0, (5, 3)), zorder=1))
    ax.text(x0 + 0.12, y1 - 0.17, label, ha="left", va="center", fontsize=FT, fontweight="bold", zorder=3)

def arrow(p, q, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.1, color="#444444",
                                 connectionstyle=f"arc3,rad={rad}", zorder=1.5, shrinkA=0, shrinkB=0))

b1 = box(5.0, 7.72, 5.6, 1.05, "1. Data collection", [
    "compiled 10 September – 9 October 2026; n = 614",
    "Fake (n = 302): original false content of claims rated false by Turkish fact-checkers",
    "Real (n = 312): online news outlets and claims rated true; verified independently",
    "Five categories, balanced between classes"], BLUE)
b2 = box(5.0, 6.45, 3.6, 0.62, "2. Input construction (body text excluded)",
         ["Headline only  |  Lead only  |  Headline + lead"], BLUE)
region(0.25, 3.95, 7.15, 5.85, "3. Preprocessing and representation", GREEN)
bc = box(2.05, 4.78, 3.2, 1.45, "Classical pipeline", [
    "Remove URLs, @, #, symbols, punctuation", "Lowercase; remove function-word stopwords",
    "(keep “herkes”, “halk”, “tüm”)", "Stem to first five characters", "Bag-of-words counts (min. 2 documents)"], GREEN)
bb = box(5.4, 4.85, 2.9, 1.1, "BERTurk pipeline", [
    "Unprocessed, cased text", "No stopword removal or stemming", "Headline and lead joined by a space",
    "(max. 160 tokens)"], GREEN)
b6 = box(9.15, 4.85, 3.4, 1.2, "6. Linguistic pattern analysis (RQ4)", [
    "Log-odds ratio with informative Dirichlet prior", "(words and bigrams, frequency ≥ 5)",
    "Lexicon-based χ² tests (exploratory): clickbait,", "emotional, reporting verbs, vague subjects"], GREY)
region(0.25, 2.55, 9.6, 3.7, "", ORANGE)
ax.text(8.2, 3.12, "4. Classification\nmodels", ha="center", va="center", multialignment="center", fontsize=FT, fontweight="bold", zorder=3)
blr = box(1.45, 2.98, 2.05, 0.55, "Logistic Regression", ["L2, C = 1, max. 2,000 iterations"], ORANGE)
brf = box(3.45, 2.98, 1.7, 0.55, "Random Forest", ["500 trees"], ORANGE)
bft = box(5.65, 2.98, 2.4, 0.55, "BERTurk fine-tuning", ["4 epochs, lr 2 × 10$^{-5}$, batch 16"], ORANGE)
b5 = box(3.7, 1.7, 6.0, 1.0, "5. Evaluation (RQ1–RQ3)", [
    "Stratified five-fold cross-validation (class × category; same folds for all models)",
    "Accuracy, precision, recall, F1-score, AUC",
    "Exact McNemar (primary) and paired t-tests (supporting), Holm; χ² across categories"], GREY)
b7 = box(3.7, 0.5, 7.0, 0.82, "7. Robustness and sensitivity checks", [
    "Removal of source and platform cues (sets A and B)  •  Masking of named entities and dates",
    "Event-grouped folds  •  First-paragraph leads  •  Length/format baseline  •  Alternative representations"], GREY)

arrow((5.0, 7.72 - 0.545), (5.0, 6.45 + 0.33))
arrow((4.4, 6.45 - 0.33), (3.0, 4.78 + 0.75), rad=0.10)
arrow((5.0, 6.45 - 0.33), (5.25, 4.85 + 0.57))
arrow((6.6, 6.45 - 0.33), (8.9, 4.85 + 0.62), rad=-0.12)
arrow((1.6, 4.78 - 0.75), (1.45, 2.98 + 0.29))
arrow((2.6, 4.78 - 0.75), (3.3, 2.98 + 0.29))
arrow((5.55, 4.85 - 0.57), (5.65, 2.98 + 0.29))
arrow((1.6, 2.98 - 0.29), (2.6, 1.7 + 0.52))
arrow((3.45, 2.98 - 0.29), (3.55, 1.7 + 0.52))
arrow((5.4, 2.98 - 0.29), (4.6, 1.7 + 0.52))
arrow((3.7, 1.7 - 0.52), (3.7, 0.5 + 0.43))
fig.savefig(O + "figure1_research_design.png", dpi=400, facecolor="white")
fig.savefig(O + "figure1_research_design.pdf", facecolor="white")
print("figures ->", O)
