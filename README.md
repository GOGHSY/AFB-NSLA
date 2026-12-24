# AFB-NSLA: Adaptive Fixed-Budget Null-Space Low-Rank Adaptation for Continual Network Intrusion Detection

**Author:** Safal Kumar Shrestha

AFB-NSLA learns new attack families one task at a time, with at most 8,000 parameters and 200 stored flows.

- **Stable path.** A small base network is frozen after the first task. Each new task adds one isolated low-rank
  specialist, and an alert is raised if **any** of them fires. Old parts never change, so this path provably
  never loses a detection.
- **Consensus core (optional).** Specialists can only add false alarms. Where that hurts, a small network that
  keeps learning must agree with the stable path. It is used only if it clearly helps on validation data.

No router or task label is needed at test time.

## Results

Test results after four tasks, mean over ten seeds. All methods share the parameter limit, the number of tuning
configurations and the training recipe. Bold marks the best method, not counting joint training.

**Accuracy (%)**

| Method | NSL-KDD | UNSW-NB15 | CIC-IDS2017 | TON_IoT | CSE-CIC-IDS2018 | **Average** |
|:--|--:|--:|--:|--:|--:|--:|
| Frozen Task-0 | 75.5 | **85.5** | 84.4 | 83.1 | 84.4 | 82.6 |
| Naive fine-tuning | 67.7 | 76.3 | 98.6 | 75.1 | 75.2 | 78.6 |
| LwF | 78.4 | 82.8 | 96.6 | 91.8 | 88.7 | 87.7 |
| Replay+EWC | 78.2 | 82.2 | 99.2 | 92.8 | 99.9 | 90.4 |
| GPM | 73.2 | 81.3 | 98.3 | 75.3 | 77.4 | 81.1 |
| GPM+Replay | 67.8 | 82.9 | 96.8 | 80.9 | 99.8 | 85.6 |
| ER | 76.4 | 83.1 | 99.2 | 90.7 | 99.9 | 89.8 |
| DER++ | 80.0 | 83.3 | 99.7 | 91.7 | **99.9** | 90.9 |
| AFB-NSLA (first version) | 82.5 | 81.8 | 99.0 | **93.7** | 88.9 | 89.2 |
| **AFB-NSLA (ours)** | **82.5** | 85.2 | **99.8** | 92.5 | 99.8 | **92.0** |
| Joint training (reference) | 79.9 | 82.6 | 99.9 | 93.6 | 99.4 | 91.1 |

**Macro-F1 (%)**

| Method | NSL-KDD | UNSW-NB15 | CIC-IDS2017 | TON_IoT | CSE-CIC-IDS2018 | **Average** |
|:--|--:|--:|--:|--:|--:|--:|
| Frozen Task-0 | 61.1 | **83.2** | 57.1 | 81.3 | 65.7 | 69.7 |
| Naive fine-tuning | 53.4 | 74.4 | 63.7 | 71.7 | 54.1 | 63.5 |
| LwF | 69.5 | 80.8 | 74.9 | 89.2 | 76.1 | 78.1 |
| Replay+EWC | 67.5 | 79.6 | 90.1 | 90.5 | **96.1** | 84.7 |
| GPM | 61.5 | 79.1 | 64.1 | 71.0 | 64.0 | 68.0 |
| GPM+Replay | 55.2 | 80.5 | 77.1 | 76.5 | 94.8 | 76.8 |
| ER | 65.5 | 80.8 | 89.6 | 87.6 | 95.8 | 83.9 |
| DER++ | 69.7 | 80.9 | 93.9 | 88.9 | 95.5 | 85.8 |
| AFB-NSLA (first version) | 73.4 | 78.9 | 89.5 | **91.6** | 73.4 | 81.4 |
| **AFB-NSLA (ours)** | **74.5** | 82.8 | **96.1** | 90.1 | 95.4 | **87.8** |
| Joint training (reference) | 68.9 | 79.9 | 96.9 | 91.7 | 91.0 | 85.7 |

**How to read this**

- **Overall:** AFB-NSLA has the best average accuracy and macro-F1. In 40 comparisons with eight baselines it is
  significantly better in 33 (accuracy) and 32 (macro-F1), and never significantly worse.
- **NSL-KDD and CIC-IDS2017:** significantly better than all eight baselines.
- **UNSW-NB15:** significantly better than the seven baselines that adapt. A frozen model that never learns the new
  tasks is on par: it raises fewer false alarms but misses more attacks.
- **TON_IoT and CSE-CIC-IDS2018:** on par with the best replay methods, not better. These two datasets were kept
  untouched during development, so they are the fairest test.
- The test sets of the other three datasets were looked at more than once while the method was developed.
  [`results/PROTOCOL.md`](results/PROTOCOL.md) records every round, including the failed ones.
- The null-space projection contributes little (at most 0.5 points). Most of the gain comes from the isolated
  specialists and the core.

Recall, false-positive rates, significance tests and ablations are in [`results/SUMMARY.md`](results/SUMMARY.md).

## Reproduce

Needs Python 3.10 or newer. Everything runs on a CPU.

```bash
pip install -r requirements.txt
python code/download_data.py      # about 1.8 GB, checksum-verified; or name some of: nsl unsw cic ton cic18
python -m pytest tests            # invariants behind the paper's claims

python code/benchmark.py final    # ten-seed test evaluation with the stored configurations
python code/benchmark.py ablate
python code/benchmark.py final --data nsl unsw --dedup   # duplicate test rows removed
python code/report.py             # rebuilds the paper's tables and SUMMARY.md
```

Add `--data nsl` (or any other names) to run a subset. `python code/benchmark.py tune` repeats the validation-only
hyper-parameter search, which takes most of the time: allow about two hours for everything on a laptop.
Small numerical differences between BLAS libraries can shift individual seeds.

Build the paper with `cd paper && latexmk -pdf fb_nsla_paper.tex` (or `tectonic fb_nsla_paper.tex`).

## Layout

| Path | Contents |
|:--|:--|
| `code/learners.py` | AFB-NSLA and all baselines |
| `code/nids_data.py` | Task streams, near-duplicate-aware splits, normalisation |
| `code/benchmark.py`, `code/report.py` | Experiments; tables and statistics |
| `code/latency.py` | Scoring time per flow |
| `code/fb_nsla_real.py` | The first version of the model, used as a baseline |
| `paper/` | `fb_nsla_paper.tex` (article) and `fb_nsla_paper_ieee.tex` (IEEE) share `body.tex` |
| `results/` | Evaluation record, tuned configurations and per-seed results |
| `legacy/` | Superseded scripts and report, with [the reasons they were replaced](legacy/README.md) |

[![AFB-NSLA on VouchHunt](https://vouchunt.lokoon.com/badge/afb-nsla?variant=featured&theme=light)](https://vouchunt.lokoon.com/afb-nsla)
