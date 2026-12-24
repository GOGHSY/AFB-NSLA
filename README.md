# Tally Forests: Continual Intrusion Detection That Audits Its Own Forgetting

**Author:** Safal Kumar Shrestha

A detector that learns new attack families one after another must not lose the old ones. Existing methods reduce this
forgetting, but nobody can see what is lost: the old attack flows are gone, or the model has trained on the few it kept.
We call this gap between what a detector reports about itself and what it really detects **silent forgetting**.

The **tally forest** learns with at most 8,000 stored numbers and 200 stored benign flows. It stores no attack flow.

- **One small forest per attack family.** Its shape is frozen. Every leaf holds two tallies, one for the family and one
  for benign traffic, and all later benign flows are simply counted in all older forests.
- **Receipts.** For a few withheld attack flows of each family, only the numbers of the leaves they fall into are kept.
  Leaves never change, so these few bits are enough to score the flows again at any later time.
- **Self-audit.** At any time the model reports how much it still detects of the attacks that each family was learned
  from, with a 95 % lower bound.
- **Certificate.** Right after learning a family, it states how much of it will survive any later training with up to
  *n* contradicting flows, for example old attacks that are labelled as benign by mistake. This assumes that the alarm
  threshold does not rise.

```python
from tally import TallyForest           # code/tally.py

model = TallyForest(n_tasks=4)
model.fit_task(X, y)                    # one call per task; y = 1 for attacks, 0 for benign traffic
model.score(X_new) > 0                  # alarm?
model.audit()                           # per family: recall estimate, 95 % lower bound, number of receipts
model.audit(extra=100)                  # the same after any later training with 100 contradicting flows
```

This repository started as AFB-NSLA, a neural detector with one frozen specialist per task. That model is still here
as a baseline (`afb`).

## Results

Test results after the last task, mean over ten seeds. All methods may store 8,000 numbers and 200 flows, and each was
tuned with 40 configurations. Bold marks the best method, not counting joint training, which sees all data at once.

**Macro-F1 (%)**

| Method | NSL-KDD | UNSW-NB15 | CIC-IDS2017 | TON_IoT | CSE-CIC-IDS2018 | CICIoT2023 | **Average** |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Frozen Task-0 | 61.1 | 83.2 | 57.1 | 81.3 | 65.7 | 67.3 | 69.3 |
| Naive fine-tuning | 53.4 | 74.4 | 63.7 | 71.7 | 54.1 | 68.8 | 64.4 |
| LwF | 69.5 | 80.8 | 74.9 | 89.2 | 76.1 | 68.3 | 76.4 |
| Replay+EWC | 67.5 | 79.6 | 90.1 | 90.5 | 96.1 | 71.0 | 82.4 |
| GPM | 61.5 | 79.1 | 64.1 | 71.0 | 64.0 | 58.4 | 66.4 |
| GPM+Replay | 55.2 | 80.5 | 77.1 | 76.5 | 94.8 | 69.4 | 75.6 |
| ER | 65.5 | 80.8 | 89.6 | 87.6 | 95.8 | 72.5 | 82.0 |
| DER++ | 69.7 | 80.9 | 93.9 | 88.9 | 95.5 | 69.7 | 83.1 |
| Incremental forest | 61.7 | 83.8 | 91.1 | 86.3 | **97.7** | **73.6** | 82.4 |
| AFB-NSLA (our earlier neural model) | **74.5** | 82.8 | 96.1 | 90.1 | 95.4 | 58.8 | 82.9 |
| **Tally forest (ours)** | 63.2 | **90.0** | **99.0** | **92.6** | 96.8 | 73.3 | **85.8** |
| Joint training (reference) | 68.9 | 79.9 | 96.9 | 91.7 | 91.0 | 74.8 | 83.9 |

**Accuracy (%)**

| Method | NSL-KDD | UNSW-NB15 | CIC-IDS2017 | TON_IoT | CSE-CIC-IDS2018 | CICIoT2023 | **Average** |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Frozen Task-0 | 75.5 | 85.5 | 84.4 | 83.1 | 84.4 | 71.9 | 80.8 |
| Naive fine-tuning | 67.7 | 76.3 | 98.6 | 75.1 | 75.2 | 76.5 | 78.2 |
| LwF | 78.4 | 82.8 | 96.6 | 91.8 | 88.7 | 73.4 | 85.3 |
| Replay+EWC | 78.2 | 82.2 | 99.2 | 92.8 | 99.9 | 77.8 | 88.3 |
| GPM | 73.2 | 81.3 | 98.3 | 75.3 | 77.4 | 65.0 | 78.4 |
| GPM+Replay | 67.8 | 82.9 | 96.8 | 80.9 | 99.8 | 77.8 | 84.3 |
| ER | 76.4 | 83.1 | 99.2 | 90.7 | 99.9 | 79.5 | 88.1 |
| DER++ | 80.0 | 83.3 | 99.7 | 91.7 | 99.9 | 79.2 | 89.0 |
| Incremental forest | 74.8 | 86.2 | 99.3 | 89.4 | 99.5 | 79.0 | 88.0 |
| AFB-NSLA (our earlier neural model) | **82.5** | 85.2 | 99.8 | 92.5 | 99.8 | 74.4 | 89.0 |
| **Tally forest (ours)** | 76.1 | **91.5** | **99.9** | **94.2** | **99.9** | **79.9** | **90.2** |
| Joint training (reference) | 79.9 | 82.6 | 99.9 | 93.6 | 99.4 | 80.5 | 89.3 |

**How much do the detectors overstate their own recall on older attack families?** (percentage points, lower is better)

| Method | NSL-KDD | UNSW-NB15 | CIC-IDS2017 | TON_IoT | CSE-CIC-IDS2018 | CICIoT2023 | **Average** | Error in both directions |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Naive fine-tuning | 53.5 | 26.7 | 81.1 | 21.8 | 35.9 | 6.9 | 37.6 | 37.8 |
| LwF | 30.9 | 13.7 | 25.9 | 1.3 | 16.5 | 6.9 | 15.9 | 16.3 |
| GPM | 41.6 | 18.3 | 87.5 | 19.8 | 35.3 | 14.2 | 36.1 | 36.4 |
| GPM+Replay | 20.6 | 13.5 | 4.6 | 6.1 | 2.6 | 11.9 | 9.9 | 10.7 |
| ER | 36.4 | 13.7 | 3.7 | 3.5 | 2.5 | 12.4 | 12.0 | 12.1 |
| DER++ | 26.9 | 5.9 | 1.5 | 2.1 | 2.5 | 8.0 | 7.8 | 8.4 |
| Replay+EWC | 33.7 | 4.0 | 2.8 | 1.3 | 2.2 | 10.1 | 9.0 | 9.2 |
| Incremental forest | 38.1 | 1.7 | 0.8 | 11.5 | 3.3 | 6.3 | 10.3 | 10.5 |
| Frozen Task-0 | 8.7 | 2.7 | 0.4 | 3.8 | 0.6 | 2.0 | 3.0 | 5.6 |
| AFB-NSLA (our earlier neural model) | 24.6 | 4.3 | 0.6 | 0.4 | 2.0 | 7.0 | 6.5 | 7.0 |
| **Tally forest (ours)** | 36.7 | 0.1 | 0.4 | 0.1 | 0.4 | 0.2 | 6.3 | 12.2 |
| Replay+EWC, checking itself on half of its memory | 29.3 | 4.8 | 1.1 | 1.9 | 0.6 | 4.6 | 7.0 | 8.6 |

The last row is measured per attack pattern, like ours (near-identical flows count once). In that unit Replay+EWC overstates by
11.6 points if it trains on all of its memory.

**How to read this**

- **Detection:** the tally forest has the best average accuracy and macro-F1. In 60 comparisons with ten baselines it is
  significantly better in 35 (accuracy) and 39 (macro-F1), and significantly worse in 4 and 5. All losses are on NSL-KDD.
- **CICIoT2023** is the only test set that was never used before the final test. There the tally forest has the highest
  accuracy, but its lead over ER, DER++, GPM+Replay and the incremental forest is not significant.
- **Self-audit:** on five datasets the tally forest overstates its recall by 0.1 to 0.4 points on average, and its 95 % lower bound
  holds in at least 99.5 % of the cases.
- **NSL-KDD:** the audit fails there. It reports 98.5 % where the truth is 61.8 %. The test set contains new attack types and a
  different mix of old ones, and an audit of past attacks cannot see that.
- **Safe, not sharp:** the audit errs on the low side. Counting errors in both directions, its reports are less accurate than those of
  several baselines.
- **Many small families:** with 33 tasks, one per attack type, each family gets too little memory. The tally forest then has a lower
  macro-F1 than the replay methods and the incremental forest (70.3 % against 74.2 % for DER++).
- **SSF (INFOCOM 2025)**, run through its authors' code, stores about 200 to 500 times as many flows but sees labels for only 1 % or
  10 % of the later ones. It is significantly behind on five and four of the six datasets, and ahead on none.
- **For users of replay methods:** never train on half of the stored flows and use them to check the model. This cuts the
  overstatement by about two thirds on the five datasets, at a cost of about one point of macro-F1 or less.

Recall, false-positive rates, significance tests, ablations and hidden attacks are in [`results/SUMMARY.md`](results/SUMMARY.md).
[`results/PROTOCOL.md`](results/PROTOCOL.md) records every round of this work, including the failed ones, and what we expected before each test.

## Reproduce

Needs Python 3.10 or newer. Everything runs on a CPU.

```bash
pip install -r requirements.txt
python code/download_data.py      # checksum-verified; or name some of: nsl unsw cic ton cic18 iot
python -m pytest tests            # invariants behind the paper's claims

python code/benchmark.py final    # ten-seed test evaluation with the stored configurations
python code/benchmark.py hidden   # old attacks reappear, labelled as benign
python code/benchmark.py check    # baselines that keep half of their memory for checking themselves
python code/benchmark.py long     # CICIoT2023 with 33 tasks
python code/benchmark.py ablate
python code/benchmark.py budget   # optional alarm budget
python code/benchmark.py final --data nsl unsw --dedup   # duplicate test rows removed
python code/extra.py types        # why the audit fails on NSL-KDD (also: memory, hidden)
python code/report.py             # rebuilds the paper's tables and SUMMARY.md
```

Add `--data nsl` (or any other names) to run a subset. `python code/benchmark.py tune` repeats the validation-only
hyper-parameter search. `code/compare_ssf.py` runs SSF through its authors' public code, which you have to clone yourself.
Small numerical differences between BLAS libraries can shift individual seeds.

Build the paper with `cd paper && latexmk -pdf fb_nsla_paper.tex` (or `tectonic fb_nsla_paper.tex`).

## Layout

| Path | Contents |
|:--|:--|
| `code/tally.py` | The tally forest, and the incremental forest as a baseline |
| `code/learners.py` | AFB-NSLA, all neural baselines and the boosted trees |
| `code/nids_data.py` | Task streams, near-duplicate-aware splits, normalisation |
| `code/benchmark.py`, `code/report.py` | Experiments; tables and statistics |
| `code/compare_ssf.py`, `code/latency.py`, `code/extra.py` | Comparison with SSF; training and scoring time; small checks |
| `code/fb_nsla_real.py` | The first version of AFB-NSLA, used as a baseline |
| `paper/` | `fb_nsla_paper.tex` (article) and `fb_nsla_paper_ieee.tex` (IEEE) share `body.tex` |
| `results/` | Evaluation record, tuned configurations and per-seed results |
| `legacy/` | Superseded scripts and report, with [the reasons they were replaced](legacy/README.md) |

[![AFB-NSLA on VouchHunt](https://vouchunt.lokoon.com/badge/afb-nsla?variant=featured&theme=light)](https://vouchunt.lokoon.com/afb-nsla)
