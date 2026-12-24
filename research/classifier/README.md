# Rule conformity: evaluation results

Kept as they were produced. Nothing here was re-run for the integrated system.

- `cross_validation.txt`: per-rule cross-validation of the configurations we compared, over the 5,299 real petitions of
  the gold set (each petition is scored by a model that never saw it). "DoBERTa" in the file is DeBERTa-v3-base.
- `bert-baseline/`: configuration and training report of the BERT baseline, from the `master` branch (`model_full/`).
  Its weights were never committed.

| Configuration | Threshold | Macro F1 | Micro F1 | Clean petitions flagged |
| --- | --- | --- | --- | --- |
| BERT | 0.35 | 0.514 | 0.625 | 13.3% |
| BERT, with synthetic training petitions | 0.35 | 0.575 | 0.642 | 19.9% |
| DeBERTa | 0.50 | 0.610 | 0.702 | 10.4% |
| **DeBERTa + CNN (final system)** | **0.50** | **0.628** | **0.714** | **10.2%** |
| DeBERTa + BiLSTM | 0.35 | 0.625 | 0.701 | 12.0% |
| DeBERTa + BiLSTM + XGBoost | 0.30 | 0.641 | 0.710 | 11.5% |

DeBERTa + CNN was chosen for the highest micro F1 and the fewest clean petitions flagged. Its weakest rules are
`offensive_or_extreme` (F1 0.167), `advert_or_spam` (0.205) and `defamatory` (0.444), which have few real examples
because Parliament withholds the text of such petitions.
