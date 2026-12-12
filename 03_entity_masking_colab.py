# -*- coding: utf-8 -*-
"""Mask named entities and dates (Section 3.6). Run on Colab (needs the Hugging Face hub).

    !pip install -q transformers
    !python 03_entity_masking_colab.py data.xlsx      ->  masked.csv
"""
import re, sys
import pandas as pd, torch
from transformers import pipeline
from common import load, COL_ID, COL_RAW

NER_MODEL = "akdeniz27/bert-base-turkish-cased-ner"
ner = pipeline("ner", model=NER_MODEL, aggregation_strategy="simple", device=0 if torch.cuda.is_available() else -1)
TAG = {"PER": "[PER]", "ORG": "[ORG]", "LOC": "[LOC]"}

MONTHS = ["ocak", "şubat", "mart", "nisan", "mayıs", "haziran", "temmuz", "ağustos", "eylül", "ekim", "kasım", "aralık"]
DAYS = ["pazartesi", "salı", "çarşamba", "perşembe", "cumartesi"]      # "pazar" (also 'market') and "cuma" excluded
def tr_upper(s): return s.replace("i", "İ").replace("ı", "I").upper()
def alt(words): return "|".join(sorted(set(sum([[w, w.capitalize(), tr_upper(w)] for w in words], [])), key=len, reverse=True))
M, D = alt(MONTHS), alt(DAYS)
SUF = r"(?:['’]?\w+)?"                                               # Turkish suffixes: 2024'te, Ekim'de
UNITS = r"kişi|lira|TL|dolar|euro|avro|adet|metre|km|kilo|ton|asker|polis|öğrenci|işçi|yolcu|ev|araç"
DATE = re.compile("|".join(f"(?:{p})" for p in [
    rf"\b\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{2,4}}\b",
    rf"\b\d{{1,2}}\s+(?:{M}){SUF}(?:\s+(?:19|20)\d{{2}}{SUF})?",
    rf"\b(?:{M}){SUF}\s+(?:19|20)\d{{2}}{SUF}",
    rf"\b(?:19[5-9]\d|20[0-2]\d)(?!\s+(?:{UNITS})\b){SUF}\b",        # years, but not quantities ("2000 kişi")
    rf"\b(?:{M})(?:['’](?:\w+))?\b",
    rf"\b(?:{D}){SUF}\b"]))

def mask(s):
    s = str(s); n = {"PER": 0, "ORG": 0, "LOC": 0, "DATE": 0}
    ents = [e for e in ner(s) if e["entity_group"] in TAG and e["score"] >= 0.5]
    for e in sorted(ents, key=lambda e: e["start"], reverse=True):
        s = s[:e["start"]] + TAG[e["entity_group"]] + s[e["end"]:]; n[e["entity_group"]] += 1
    s, n["DATE"] = DATE.subn("[DATE]", s)
    s = re.sub(r"(\[(?:PER|ORG|LOC|DATE)\])(?:\s*\1)+", r"\1", s)
    return s, n

d = load(sys.argv[1]); rows = []
for _, r in d.iterrows():
    m, n = mask(r[COL_RAW]); rows.append({COL_ID: r[COL_ID], "y": r.y, "masked": m, **{f"n_{k}": v for k, v in n.items()}})
out = pd.DataFrame(rows); out.to_csv("masked.csv", index=False)
print(out.groupby("y")[["n_PER", "n_ORG", "n_LOC", "n_DATE"]].mean().round(2))
