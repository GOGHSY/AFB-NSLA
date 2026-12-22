# AFB-NSLA: Autonomous Fixed-Budget Null-Space Low-Rank Adaptation for Continual Network Intrusion Detection

**Author:** Safal Kumar Shrestha

Official manuscript and reproducible benchmark suite for **AFB-NSLA v3** (*Autonomous Fixed-Budget Null-Space Low-Rank Adapter*), a continual Network Intrusion Detection System (NIDS) architecture operating under strict parameter ($|\Theta| \le 8{,}000$, $<105\text{ KB}$ total float32 footprint) and replay-buffer ($B_{\text{mem}} \le 200$) budgets.

---

## Key Benchmark Results ($|\Theta| \le 8{,}000$, $B_{\text{mem}} \le 200$)

| Dataset | Method | Params | Acc (%) | Macro-F1 (%) | Attack TPR (%) | Mean CF (pp) | Max CF (pp) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **NSL-KDD** | DER++ ($B=200$) | 3,457 | 78.71 | 69.36 | 47.69 | 5.42 | 10.11 |
| **NSL-KDD** | **AFB-NSLA v3** | 6,460 | **81.66** | **75.42** | **60.69** | **0.15** | **0.19** |
| **UNSW-NB15** | DER++ ($B=200$) | 2,625 | 91.54 | 90.51 | 90.97 | 4.77 | 11.89 |
| **UNSW-NB15** | **AFB-NSLA v3** | 5,316 | **91.83** | **90.69** | **92.03** | **0.68** | **1.49** |
| **CIC-IDS2017 (4-Day)** | DER++ ($B=200$) | 6,401 | 98.81 | 86.89 | **90.50** | 1.08 | 1.80 |
| **CIC-IDS2017 (4-Day)** | **AFB-NSLA v3** | 7,890 | **99.48** | **91.38** | 87.96 | **0.22** | **0.59** |

---

## Repository Structure

```text
fb_nsla_q1_package/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── paper/
│   ├── fb_nsla_paper.pdf                 # Compiled 6-page manuscript
│   ├── fb_nsla_paper.tex                 # LaTeX source
│   ├── references.bib                    # 19 verified BibTeX citations
│   └── fb_nsla_benchmark_report.html     # Interactive HTML benchmark summary
└── code/
    ├── fb_nsla_v3_real.py                # Core AFB-NSLA v3 + NSL-KDD & UNSW-NB15 loaders
    ├── fb_nsla_pytorch.py                # PyTorch nn.Module reference implementation
    ├── test_fb_nsla_cicids2017.py        # 4-day CIC-IDS2017 loader & benchmark
    ├── run_paper_experiments.py          # LwF, GPM, DER++, SOC metrics, threshold & 8-task stress test
    ├── run_multiseed_stability.py        # Multi-seed stability (5 seeds NSL/UNSW, 3 seeds CIC)
    ├── run_q1_significance_and_soul.py   # SOUL-Base benchmark & 5-seed paired t-tests
    ├── run_q1_reviewer_fixes.py          # Parameter-matched baselines, precision & reversed task order
    └── fb_nsla_auto.py                     # Autonomous boundary-free / label-free streaming NIDS
```

---

## Quick Start

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

### 2. Datasets

Download the three public NIDS benchmarks into `data/` (or set `AFB_NSLA_DATA_DIR` / update the paths in `code/fb_nsla_v3_real.py` and `code/test_fb_nsla_cicids2017.py`):

- **NSL-KDD** (`KDDTrain+.txt`, `KDDTest+.txt`): [UNB CIC NSL-KDD](https://www.unb.ca/cic/datasets/nsl.html)
- **UNSW-NB15** (`UNSW_NB15_training-set.csv`): [UNSW Research](https://research.unsw.edu.au/projects/unsw-nb15-dataset)
- **CIC-IDS2017** (Tuesday, Thursday-Morning-WebAttacks, Friday-Morning, Friday-Afternoon-DDos CSVs): [UNB CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)

### 3. Reproduce Paper Experiments

```bash
# Core AFB-NSLA v3 evaluation (NSL-KDD & UNSW-NB15)
python3 code/fb_nsla_v3_real.py

# 4-day CIC-IDS2017 evaluation
python3 code/test_fb_nsla_cicids2017.py

# Full baseline suite (Naive FT, Replay+EWC, LwF, GPM, DER++), SOC metrics, threshold & component ablations, 8-task stress test
python code/run_paper_experiments.py --part nsl_unsw
python code/run_paper_experiments.py --part cic
python code/run_paper_experiments.py --part stress
python code/run_paper_experiments.py --part ablation
python code/run_paper_experiments.py --part comp_ablation

# Multi-seed stability
python3 code/run_multiseed_stability.py

# SOUL-Base comparison & 5-seed paired t-tests
python3 code/run_q1_significance_and_soul.py

# Parameter-matched baselines, precision & reversed task-order check
python3 code/run_q1_reviewer_fixes.py

# Autonomous streaming (0% and 5% active-query labels)
python3 code/fb_nsla_auto.py
```

### 4. Compile the Manuscript

```bash
cd paper
lualatex fb_nsla_paper.tex
lualatex fb_nsla_paper.tex
```
[![AFB-NSLA on VouchHunt](https://vouchunt.lokoon.com/badge/afb-nsla?variant=featured&theme=light)](https://vouchunt.lokoon.com/afb-nsla)

