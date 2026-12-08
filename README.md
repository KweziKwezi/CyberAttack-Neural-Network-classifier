# CyberAttack Neural Network Classifier

A neural network that classifies network requests as **attack** or **benign**, with a Streamlit app for single-request and batch predictions.



## Table of contents

1. [Overview](#overview)
2. [Dataset](#dataset)
3. [Feature engineering](#feature-engineering)
4. [Model](#model)
5. [Training setup](#training-setup)
6. [Results](#results)
7. [Constraints and limitations](#constraints-and-limitations)
8. [Lessons learned](#lessons-learned)
9. [Run the app](#run-the-app)
10. [Project structure](#project-structure)
11. [Possible improvements](#possible-improvements)

## Overview

The goal is a binary classifier: given the details of a network request (ports, protocol, bytes transferred, user agent, URL, and so on), predict whether it is part of an attack.

Attacks are rare, only 4% of rows, so the project focuses on handling class imbalance and on judging the model with metrics that suit it (precision, recall, PR-AUC) instead of accuracy.

## Dataset

- **File:** `cybersecurity.csv`
- **Size:** 10,000 rows, 13 columns
- **Target:** `attack_type`, collapsed into a binary label (`benign` vs any attack)

| Class | Rows |
|---|---|
| Benign | 9,600 (96%) |
| Attack (all types) | 400 (4%) |

Attack types present: brute-force (108), port-scan (81), sql-injection (64), xss (34), credential-stuffing (28), ddos (27), command-injection (26), exploit-attempt (22), c2 (10).

Columns: `timestamp`, `src_ip`, `dst_ip`, `src_port`, `dst_port`, `protocol`, `bytes_sent`, `bytes_received`, `user_agent`, `url`, `is_internal_traffic`, `label`, `attack_type`.

## Feature engineering

| Feature | Description |
|---|---|
| `log_bytes_sent`, `log_bytes_received` | `log1p` of the byte counts (they are heavily skewed) |
| `log_bytes_ratio` | Difference of the two log values (sent vs received balance) |
| `src_port` | Source port, standardized |
| `has_url`, `url_length` | Whether a URL is present, and its length |
| `is_internal_traffic` | Internal vs external flag |
| `protocol` | One-hot encoded (TCP, UDP, ICMP) |
| `dst_port_group` | Common destination ports kept as categories, everything else grouped as `other` |
| `agent_type` | Category from the user agent: `browser`, `curl`, `python-requests`, `python-urllib`, `sqlmap`, `zgrab` |

**Deliberately excluded:**

- `label`: it is the target itself in 0/1 form (see [Lessons learned](#lessons-learned)).
- `src_ip` and `dst_ip`, plus anything derived from them: every IP in the dataset is unique, so they carry no usable pattern and can only act as fingerprints.
- `timestamp`: the share of attack rows is roughly flat across hours of the day.
- URL keyword flags (SQL or script patterns): they never matched any row in this dataset.

## Model

A small fully-connected network built with Keras:

```
Input
  -> Dense(64, ReLU)
  -> BatchNormalization
  -> Dropout(0.3)
  -> Dense(32, ReLU)
  -> Dropout(0.2)
  -> Dense(1, sigmoid)
```

- **Loss:** binary cross-entropy
- **Optimizer:** Adam
- **Imbalance handling:** balanced class weights
- **Callbacks:** `EarlyStopping` (patience 10, restores best weights) and `ReduceLROnPlateau` (factor 0.5, patience 5)

## Training setup

- Stratified **60 / 20 / 20** split into train, validation and test sets
- The preprocessor (`StandardScaler` + `OneHotEncoder`) is **fit on the training set only**
- The validation set drives early stopping and learning-rate changes
- The test set is used **once**, for the final evaluation
- Random seed fixed for reproducibility

## Results

Evaluated on the held-out test set (2,000 rows: 1,920 benign, 80 attacks) at a 0.5 threshold.

| Metric | Value |
|---|---|
| ROC-AUC | 0.84 |
| PR-AUC | 0.27 (random baseline is about 0.04) |
| Attack recall | 66% (53 of 80 caught) |
| Attack precision | 16% |
| Attack F1 | 0.26 |
| Overall accuracy | 85% |

**Confusion matrix**

|  | Predicted benign | Predicted attack |
|---|---|---|
| **Actual benign** | 1,642 | 278 |
| **Actual attack** | 27 | 53 |

**How to read this**

- The model ranks attacks well above benign traffic (ROC-AUC 0.84, close to the validation AUC of about 0.86), so it is learning real signal and is not just memorizing.
- At the default threshold it catches about two thirds of attacks but raises roughly five false alarms for every real attack found. Treat its output as "needs review", not as a verdict.
- Accuracy (85%) is lower than a model that always predicts "benign" (96%). That is expected with a 4% attack rate, and it is why accuracy is not used to judge this model.
- Training AUC (about 0.95) is above validation AUC (about 0.86), which shows mild overfitting. Early stopping limits it.
- The threshold can be moved to trade precision against recall. A higher threshold means fewer false alarms but more missed attacks.

## Constraints and limitations

- **Severe class imbalance:** only 4% of rows are attacks.
- **Very few attack examples:** 400 in total and 80 in the test set. A single miss changes recall by more than 1 percentage point, so the metrics are noisy and could shift noticeably on a different split.
- **Rare attack types:** some types have very few examples (c2 has 10), so per-type performance cannot be measured reliably. The model is binary and does not identify the attack type.
- **Synthetic-looking data:** unique IPs on every row, destination IPs outside normal public ranges, and source and destination ports that sometimes look swapped. Results will not necessarily transfer to real traffic.
- **Weak signal:** attack rows look very similar to benign rows on most fields. The main differences are the user agent (tools like `sqlmap`, `zgrab`, `curl`), very large byte counts in some attacks, and port patterns.
- **No sequence or context:** each row is classified on its own. Real detection often needs behavior over time (for example, many ports hit by one source), which this dataset cannot express because every IP appears only once.
- **Small dataset:** 10,000 rows leaves limited room for a larger model or extensive tuning.

## Lessons learned

The first version of this project reported **100% precision and recall**, which was a red flag, not a success. Two problems caused it:

1. **Target leakage:** the `label` column (0/1) was left in the features, so the model was given the answer. Removing it dropped performance to realistic levels.
2. **Test set used for validation:** the test set was used for early stopping, so model selection was influenced by the data meant to be unseen. A separate validation set fixed this.

Other issues found and removed along the way: IP-count features that were constant in training and zero in test, and URL-pattern flags that never fired.

The takeaway: a perfect score on an imbalanced problem is a reason to look for leakage, not to celebrate.

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app has two modes:

- **Single request:** enter ports, protocol, bytes, user agent and URL, and get an attack probability.
- **Batch:** upload a CSV with the columns `src_port, dst_port, protocol, bytes_sent, bytes_received, user_agent, url, is_internal_traffic` and download the predictions.

The decision threshold is set by `THRESHOLD` at the top of `app.py` (default 0.5).

**Notes**

- Use the same `scikit-learn` and `tensorflow` versions that produced the saved files, or loading may fail.
- Feature engineering in `app.py` must stay identical to the notebook.

## Project structure

```
.
├── NeuralNetworkPrediction.ipynb   # training and evaluation
├── app.py                          # Streamlit app
├── attack_model.keras              # trained model
├── preprocessor.joblib             # fitted preprocessing pipeline
├── cybersecurity.csv               # dataset
├── requirements.txt
└── README.md
```

## Possible improvements

- Choose the decision threshold on the validation set, based on how costly a missed attack is compared with a false alarm.
- Compare against tree-based models (for example a random forest or gradient boosting), which often match or beat neural networks on small tabular data.
- Use stratified k-fold cross-validation for a more stable performance estimate.
- Add multi-class classification to predict the attack type.
- Test on real traffic data (for example CIC-IDS2017) and add behavioral features such as per-source request counts over time windows.
- Add model explainability (SHAP or permutation importance) to show which features drive each prediction.
