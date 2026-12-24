# Evaluation record

The test sets of NSL-KDD, UNSW-NB15 and CIC-IDS2017 were looked at more than once while the method
was developed. This file records every round, so that readers can weigh the results.

## Round 1
Design: slices with replay, max fusion. Tested on NSL-KDD, UNSW-NB15 and CIC-IDS2017 (seeds 0-9).
Best on NSL-KDD only. On the other two, false positives accumulated over the slices.

## Round 2 (2026-12-24)
Design: slices trained without replay, one-sided FPR limit, max fusion; fixed before testing.
Tested on NSL-KDD and UNSW-NB15 (seeds 10-19), then stopped.
- NSL-KDD: 81.4 % accuracy, above all eight baselines (best: DER++ 79.0).
- UNSW-NB15: 83.8 %, below Frozen Task-0 (85.2), GPM+Replay (83.9) and DER++ (83.9), with an FPR of 25.9 %.

The run was stopped before CIC-IDS2017, TON_IoT and CSE-CIC-IDS2018 were tested.

## Round 3 (plan fixed 2026-12-24 10:40, before any test run of this round)
- **Design:** the slice path of round 2 plus an optional plastic consensus core (see code/learners.py).
  Developed on validation data of NSL-KDD, UNSW-NB15 and CIC-IDS2017 only. On 16 further validation splits its
  lead over the best baseline was +0.7 (s.e. 1.0), +1.2 (1.7) and +5.0 (1.0) points of the selection score,
  so only the CIC-IDS2017 lead was clearly larger than the noise.
- **Frozen files (SHA-256):** learners.py d2506e4523d021ce, benchmark.py f93ef3d82b02c951, nids_data.py 47541c79e44efb5a.
- **Tuning:** training files only, 40 configurations for every method: all on one seed, the best eight on eight seeds.
  Score: mean of macro-F1 on ordinary validation rows and balanced accuracy on withheld attack types and benign services.
- **Reporting:** seeds 20-29, not used before.
- **Primary metrics:** mean per-task accuracy and macro-F1 after the last task.
- **"Outperforms"** means a higher mean than each of the eight baselines, with Holm-corrected paired t-tests at 0.05.
- **Confirmation sets:** no model has been tested on TON_IoT or CSE-CIC-IDS2018 before this point, and neither
  was used for design choices. Their files were inspected for schema and duplicate rows, and one smoke test
  trained two configurations on TON_IoT training files. They are the strongest evidence here.
- All results are reported whether or not they favour AFB-NSLA.

### Outcome on NSL-KDD, and a change of the selection rule (2026-12-24 10:45)
On NSL-KDD, validation preferred the model with a core by a margin below its noise. On the test set that model
reached 78.4 %, below DER++ (80.0 %), while the slice path alone reached 82.5 %. We therefore changed one thing: the core
is now used only if its paired validation gain over the best slice path exceeds one standard error
(`select_afb` in code/benchmark.py). This rule was written after seeing the NSL-KDD result above, but before reading
any round-3 result on UNSW-NB15 or CIC-IDS2017, and before any model was tested on TON_IoT or CSE-CIC-IDS2018.
Models, grids, seeds, metrics and the success criterion are unchanged. For NSL-KDD the final result is
therefore not an unbiased estimate; for the two confirmation sets it is.
For NSL-KDD the rule was a close call: the validation gain of the core was +2.30 points with a standard error of 2.33.

### Final outcome of round 3
- "Outperforms all" as defined above was met on NSL-KDD and CIC-IDS2017.
- It was not met on UNSW-NB15 (tie with Frozen Task-0), TON_IoT (ties with Replay+EWC and GPM+Replay) and
  CSE-CIC-IDS2018 (ties with Replay+EWC, ER, DER++ and GPM+Replay).
- No baseline was significantly better than AFB-NSLA in accuracy or macro-F1 on any dataset.
- No further design changes were made, because every test set has now been used.
