# Banking Intent Detection with Banking77

A notebook-first NLP classification project comparing sparse lexical features,
frozen sentence embeddings, and transformer fine-tuning on the public Banking77
benchmark. Given a short customer-support query, the system predicts one of 77
fine-grained banking intents and estimates its confidence.

The controlled experiment compares:

1. **TF-IDF + logistic regression**;
2. **frozen `all-MiniLM-L6-v2` embeddings + logistic regression**; and
3. **fine-tuned `distilbert-base-uncased`**.

All methods use the same train, validation, and test examples. The project has no
application interface; the complete reproducible workflow lives in one Google
Colab-friendly notebook.

## Project structure

```text
Banking-Intent-Detection-Banking77/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── notebooks/
│   └── banking_intent_detection_banking77.ipynb
├── results/
│   └── README.md
└── src/
    └── README.md
```

`results/` receives metrics, predictions, calibration outputs, figures, model
checkpoints, cached embeddings, and run metadata after execution.

## Dataset and splits

[Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) contains 13,083
English online-banking queries across 77 fine-grained intents. The notebook loads
the official [`PolyAI/banking77`](https://huggingface.co/datasets/PolyAI/banking77)
packaging through Hugging Face Datasets.

| Split | Full-run rows | Purpose |
|---|---:|---|
| Train | 8,502 | Learn vectorizers, classifier heads, and DistilBERT weights |
| Validation | 1,501 | Select DistilBERT checkpoint and fit temperatures |
| Official test | 3,080 | Final evaluation only |

The train/validation split is a deterministic, stratified 85/15 partition of the
official 10,003-row training set. All 77 intents appear in every experiment split.
A CSV manifest records the exact source row assigned to each split.

Banking77 is distributed under Creative Commons Attribution 4.0. The repository's
MIT license applies to project code, not the dataset or pretrained model weights.

## Controlled model comparison

| Method | Representation | What learns from Banking77 | Main trade-off |
|---|---|---|---|
| TF-IDF + LR | Word unigrams and bigrams | Logistic regression | Fast and interpretable; limited semantic generalization |
| Frozen MiniLM + LR | 384-D sentence vectors | Logistic regression | Strong reusable semantics with cheap training |
| Fine-tuned DistilBERT | Contextual tokens | Entire classifier | Highest training cost; task-specific adaptation |

`all-MiniLM-L6-v2` and DistilBERT are distinct pretrained backbones. The purpose is
to compare three practical modelling regimes—not to attribute every difference to
fine-tuning alone.

## Evaluation

The notebook reports:

- accuracy and macro-F1;
- per-intent precision, recall, and F1;
- top-label expected calibration error (ECE);
- negative log-likelihood and multiclass Brier score;
- raw versus validation-only temperature-scaled calibration;
- confidence-versus-coverage curves for abstention;
- warm end-to-end batch-one median and p95 latency;
- 77 × 77 normalized confusion matrices;
- most frequent confusion pairs and high-confidence errors; and
- offline feature extraction and training time.

Temperature scaling fits one positive scalar on validation logits. The test labels
never choose a temperature or checkpoint. Because scalar temperature scaling
preserves logit ordering, raw and calibrated accuracy/macro-F1 are identical; ECE,
NLL, Brier score, and confidence coverage may change.

## Quick start

Python 3.10 or 3.11 is recommended. A Colab GPU is strongly recommended for
DistilBERT fine-tuning.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
jupyter lab notebooks/banking_intent_detection_banking77.ipynb
```

Run the notebook from top to bottom. Colab installs dependencies automatically.
Set `QUICK_RUN = True` for a short pipeline check that retains all 77 classes and
trains DistilBERT for one epoch. Turn it off before reporting benchmark results.

## Generated results

The repository contains no invented scores. A complete run writes:

```text
results/
├── metrics.json
├── metrics.csv
├── validation_calibration.csv
├── training_history.csv
├── temperatures.json
├── reliability_bins.csv
├── confidence_coverage.csv
├── test_predictions.csv
├── per_class_metrics.csv
├── top_confusion_pairs.csv
├── high_confidence_errors.csv
├── latency.csv
├── offline_costs.csv
├── split_manifest.csv
├── class_distribution.csv
├── run_metadata.json
├── figures/
├── cache/
└── models/
```

Fill this table only after a full notebook run:

| Model | Accuracy | Macro-F1 | Raw ECE | Calibrated ECE | Median latency |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR | Run notebook | Run notebook | Run notebook | Run notebook | Run notebook |
| Frozen MiniLM + LR | Run notebook | Run notebook | Run notebook | Run notebook | Run notebook |
| Fine-tuned DistilBERT | Run notebook | Run notebook | Run notebook | Run notebook | Run notebook |

## What this project demonstrates

- why TF-IDF remains a valuable lexical baseline;
- how frozen sentence embeddings support efficient semantic classification;
- how to fine-tune DistilBERT with validation-based checkpoint selection;
- why macro-F1 matters in a 77-class task;
- how ECE, NLL, Brier score, and reliability diagrams complement accuracy;
- how validation-only temperature scaling avoids test leakage;
- how calibrated confidence supports an abstain-and-escalate policy;
- how to compare online latency separately from offline training cost; and
- how per-intent and paired error analysis reveal confusing labels.

## Limitations

- Banking77 is English, relatively clean, and limited to one banking domain.
- The benchmark is closed-set; it does not contain an explicit out-of-scope class.
- Confidence is not equivalent to correctness or financial safety.
- Temperature scaling cannot repair incorrect class rankings.
- MiniLM and DistilBERT differ in architecture and pretraining, so this is a
  practical system comparison rather than a controlled backbone ablation.
- A real banking deployment requires privacy controls, drift monitoring,
  out-of-distribution detection, security review, human escalation, and broader
  multilingual and adversarial evaluation.
- Latency depends on hardware and software versions.

## Resume bullet template

> Built a 77-class Banking77 intent-detection benchmark comparing TF-IDF,
> frozen MiniLM embeddings, and fine-tuned DistilBERT; achieved **X macro-F1**
> while reducing calibration error from **Y to Z** through validation-only
> temperature scaling and quantifying batch-one latency.

Replace **X**, **Y**, and **Z** only with values generated by a full notebook run.
