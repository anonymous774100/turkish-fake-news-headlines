# -*- coding: utf-8 -*-
"""BERTurk fine-tuning with five-fold cross-validation (same folds as the classical models).
Run on Google Colab with a GPU (Runtime > Change runtime type > T4 GPU).

    !pip install -q transformers
    !python 02_berturk_colab.py data.xlsx main          # Table 2 (headline + lead)
    !python 02_berturk_colab.py data.xlsx headline      # Table 4
    !python 02_berturk_colab.py data.xlsx lead          # Table 4
    !python 02_berturk_colab.py data.xlsx setA          # Table 8
    !python 02_berturk_colab.py data.xlsx setB          # Table 8
    !python 02_berturk_colab.py data.xlsx masked        # Table 9 (needs masked.csv from 03_entity_masking_colab.py)
    !python 02_berturk_colab.py data.xlsx grouped       # Table 9 (uses event_grouped_folds.csv)

Output: berturk_<mode>.csv with columns ID, fold, y, prob, pred.
"""
import os, re, sys, random
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from common import load, attach_folds, COL_ID, COL_CATEGORY, COL_RAW, COL_RAW_HEADLINE, COL_RAW_LEAD, SEED

MODEL = "dbmdz/bert-base-turkish-cased"
MAX_LEN, BATCH, EPOCHS = 160, 16, 4
LR_, WEIGHT_DECAY, WARMUP, VAL_SHARE = 2e-5, 0.01, 0.1, 0.125   # validation = 1/8 of the training part

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

path, mode = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "main")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
d = load(path)
d = attach_folds(d, "event_grouped_folds.csv" if mode == "grouped" else "folds.csv")

# ---- input text (unprocessed, cased; headline and lead joined by a single space, no [SEP])
SETS = {"setA": r"\b(?:[Ss]osyal [Mm]edya|SOSYAL MEDYA|[Mm]edya|MEDYA|[İiI]ddia|İDDİA)\w*",
        "setB": r"\b(?:[Ss]osyal [Mm]edya|SOSYAL MEDYA|[Mm]edya|MEDYA|[İiI]ddia|İDDİA|[Pp]aylaş|PAYLAŞ|[Gg]örüntü|GÖRÜNTÜ|[Vv]ideo|VİDEO|[Vv]iral|VİRAL)\w*"}
if mode in ("main", "grouped"):
    d["text"] = d[COL_RAW].astype(str)
elif mode == "headline":
    d["text"] = d[COL_RAW_HEADLINE].astype(str)
elif mode == "lead":
    d["text"] = d[COL_RAW_LEAD].astype(str)
elif mode in SETS:
    d["text"] = d[COL_RAW].astype(str).map(lambda s: re.sub(r"\s+", " ", re.sub(SETS[mode], " ", s)).strip())
elif mode == "masked":
    d = d.merge(pd.read_csv("masked.csv")[[COL_ID, "masked"]], on=COL_ID); d["text"] = d.masked.astype(str)
else:
    raise SystemExit(f"unknown mode: {mode}")

tok = AutoTokenizer.from_pretrained(MODEL)
def encode(texts, labels):
    e = tok(list(texts), truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="pt")
    return TensorDataset(e["input_ids"], e["attention_mask"], torch.tensor(list(labels)))

def evaluate(model, loader):
    model.eval(); P, Y, L = [], [], 0.0
    with torch.no_grad():
        for ids, mask, y in loader:
            out = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=y.to(device))
            L += out.loss.item() * len(y); P += torch.softmax(out.logits, -1)[:, 1].cpu().tolist(); Y += y.tolist()
    return np.array(P), np.array(Y), L / len(Y)

res = []
for k in range(1, 6):
    set_seed(SEED + k)
    train_all, test = d[d.fold != k], d[d.fold == k]
    strata = train_all.y.astype(str) + "_" + train_all[COL_CATEGORY].astype(str)
    train, val = train_test_split(train_all, test_size=VAL_SHARE, stratify=strata, random_state=SEED)
    g = torch.Generator().manual_seed(SEED + k)
    dl_tr = DataLoader(encode(train.text, train.y), batch_size=BATCH, shuffle=True, generator=g)
    dl_va = DataLoader(encode(val.text, val.y), batch_size=64)
    dl_te = DataLoader(encode(test.text, test.y), batch_size=64)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_, weight_decay=WEIGHT_DECAY)
    steps = len(dl_tr) * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(steps * WARMUP), steps)
    best, state = np.inf, None
    for ep in range(1, EPOCHS + 1):
        model.train()
        for ids, mask, y in dl_tr:
            opt.zero_grad()
            out = model(input_ids=ids.to(device), attention_mask=mask.to(device), labels=y.to(device))
            out.loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        _, _, vloss = evaluate(model, dl_va)
        print(f"fold {k} epoch {ep} validation loss {vloss:.4f}")
        if vloss < best:                      # keep the epoch with the lowest validation loss
            best = vloss; state = {n: v.detach().cpu().clone() for n, v in model.state_dict().items()}
    model.load_state_dict(state)
    p, yt, _ = evaluate(model, dl_te)
    print(f"fold {k} TEST accuracy {accuracy_score(yt, p >= .5):.4f}  F1 {f1_score(yt, p >= .5, average='macro'):.4f}  AUC {roc_auc_score(yt, p):.4f}")
    res.append(pd.DataFrame({"ID": test[COL_ID].values, "fold": k, "y": yt, "prob": p, "pred": (p >= .5).astype(int)}))
    del model; torch.cuda.empty_cache()
out = pd.concat(res); out.to_csv(f"berturk_{mode}.csv", index=False)
print("saved", f"berturk_{mode}.csv", "| pooled accuracy", round(accuracy_score(out.y, out.pred), 4))
