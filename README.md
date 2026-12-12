# Can Fake News Be Detected from the Headline?

Code for the article *“Can Fake News Be Detected from the Headline? A Classification Study on Turkish News Headlines and Leads”* (Fatime Aydın and Tuğrul Aktaş, Yalova University).

The study classifies 614 Turkish news items (302 fake, 312 real) using only their headline and lead, with Logistic Regression, Random Forest and BERTurk, and examines the linguistic features that distinguish the two classes.

## Data

The dataset is **not included** in this repository, because part of the fake items consists of social media posts. It is available from the corresponding author on reasonable request. The scripts expect an Excel or CSV file with one row per item and the following columns (names can be changed at the top of `common.py`):

| Column | Content |
|---|---|
| `ID` | item identifier |
| `Etiket` | label (1 = fake, 0 = real) |
| `Kategori` | news category (five categories) |
| `baslik`, `baslik_spot` | headline and lead (used by the classical models) |
| `birlestirilmis2` | unprocessed headline + " " + lead (used by BERTurk) |
| `Baslik`, `Metin` | unprocessed headline and lead (BERTurk headline-only and lead-only runs, length baseline) |

`folds.csv` and `event_grouped_folds.csv` contain only item IDs and fold numbers. With them, all results of the paper can be reproduced on the original data.

## Scripts and what they produce

| Script | Where it runs | Paper |
|---|---|---|
| `common.py` | — | preprocessing, models, cross-validation, McNemar/Holm, log-odds |
| `01_main_analysis.py data.xlsx [berturk_main.csv]` | local | Tables 2, 3, 4 (classical), 5 (accuracy, χ²), 6, 8 (classical); log-odds tables |
| `02_berturk_colab.py data.xlsx <mode>` | Google Colab (GPU) | BERTurk results in Tables 2, 4, 8 and 9; modes: `main`, `headline`, `lead`, `setA`, `setB`, `masked`, `grouped` |
| `03_entity_masking_colab.py data.xlsx` | Google Colab | `masked.csv` (named entities and dates masked) |
| `04_sensitivity_checks.py data.xlsx` | local | Table 5 (counts, 95% Wilson CIs), Table 9 and Section 3.6 |
| `05_figures.py` | local | Figures 1–6 |

Recommended order: `01` (classical models) → `03` and `02` on Colab → `01` again with `berturk_main.csv` → `04` → `05`.

## Settings

- Five-fold cross-validation stratified by label × category (seed 42); the same folds for all models.
- Classical models: Turkish function-word removal, five-character prefix stemming, bag-of-words counts (min. 2 documents; vectorizer fitted on the training part of each fold). Logistic Regression (L2, C = 1.0, lbfgs, max. 2,000 iterations); Random Forest (500 trees). No hyperparameter optimization.
- BERTurk (`dbmdz/bert-base-turkish-cased`): unprocessed cased text, headline and lead joined by a space, max. 160 tokens, batch 16, 4 epochs, learning rate 2 × 10⁻⁵ (AdamW, weight decay 0.01, 10% warm-up); 1/8 of the training part as stratified validation set; the epoch with the lowest validation loss is kept.
- Tests: exact McNemar test (primary), paired t-test on fold accuracies (supporting), Holm correction; χ² across categories; log-odds ratio with an informative Dirichlet prior (Monroe et al., 2008).

GPU training is not fully deterministic, so BERTurk results may differ slightly between runs.

## License and citation

Please cite the article when using this code.
