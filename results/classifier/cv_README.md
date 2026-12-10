# Headline classifier: 5-fold cross-validation

Stratified 5-fold CV (seed 42) over all 1780 labelled headlines (rumour: 296, confirmed: 97, denied_collapsed: 51, not_transfer: 1336). Each headline is held out exactly once. Values: mean ± sample std over the folds. The fine-tuned model is retrained on each fold with the unchanged `classifier.train` procedure (early-stopping split carved from the training folds only); the zero-shot and LLM baselines need no training.

| System | Accuracy | Macro-F1 | F1 rumour | F1 confirmed | F1 denied_collapsed | F1 not_transfer |
|---|---:|---:|---:|---:|---:|---:|
| Fine-tuned DistilBERT | 0.910 ± 0.011 | 0.739 ± 0.026 | 0.806 ± 0.018 | 0.833 ± 0.042 | 0.359 ± 0.064 | 0.959 ± 0.008 |
| Zero-shot NLI (DistilBERT-MNLI) | 0.264 ± 0.014 | 0.226 ± 0.011 | 0.290 ± 0.046 | 0.233 ± 0.021 | 0.084 ± 0.017 | 0.298 ± 0.036 |
| Plain LLM prompt | 0.927 ± 0.013 | 0.802 ± 0.028 | 0.840 ± 0.037 | 0.844 ± 0.034 | 0.555 ± 0.071 | 0.971 ± 0.004 |

Per-fold macro-F1:

| System | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 |
|---|---:|---:|---:|---:|---:|
| Fine-tuned DistilBERT | 0.766 | 0.711 | 0.717 | 0.764 | 0.739 |
| Zero-shot NLI (DistilBERT-MNLI) | 0.214 | 0.229 | 0.233 | 0.215 | 0.240 |
| Plain LLM prompt | 0.825 | 0.837 | 0.770 | 0.784 | 0.795 |

Pooled confusion matrices (rows = gold, columns = predicted, order rumour, confirmed, denied_collapsed, not_transfer) are in `cv_metrics.json`; out-of-fold predictions in `cv_predictions.csv`.
The single held-out split (`README.md`, `metrics.json`) is kept for the demo and the model card.

Runtime: 766 s. LLM: 963 headline(s) newly requested in 39 batch(es), 0 fallback(s) counted as `not_transfer`
