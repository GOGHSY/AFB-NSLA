"""Corrected benchmark: validation-only tuning, then one multi-seed test evaluation.

    python code/benchmark.py tune  --data nsl unsw cic     # writes results/tuned.json
    python code/benchmark.py final --data nsl unsw cic     # writes results/final_<data>.json
    python code/benchmark.py ablate --data nsl unsw cic    # writes results/ablate_<data>.json

`tune` sees training files only. Every model may use up to 8,000 parameters.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import functools
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from learners import AFBNSLA, PublishedAFBNSLA, SingleHead, SlicePath
from nids_data import load_stream, load_tuning_stream

RESULTS = Path(__file__).resolve().parent.parent / "results"
DATASETS = ["nsl", "unsw", "cic", "ton", "cic18"]
MAX_PARAMS, TASKS = 8000, 4
SEEDS = range(20, 30)  # reporting seeds
TUNING_SEEDS = range(1000, 1008)
CALIB = [None, ("set", 0.01), ("set", 0.03), ("limit", 0.01), ("limit", 0.03)]
SHARED = dict(calib=CALIB, pos_cap=[1.0, 5.0])
LRS = [1e-3, 2e-3, 5e-3, 1e-2]
THR = [0.90, 0.95, 0.97, 0.99]

# 40 configurations per method.
GRIDS = {
    "frozen": dict(lr=LRS, **SHARED),
    "ft": dict(lr=LRS, **SHARED),
    "ewc": dict(lam=[1.0, 10.0, 100.0, 1000.0], **SHARED),
    "lwf": dict(lam=[0.5, 1.0, 2.0, 5.0], **SHARED),
    "gpm": dict(thr=THR, **SHARED),
    "gpmr": dict(thr=THR, **SHARED),
    "er": dict(beta=[0.5, 1.0, 2.0, 4.0], **SHARED),
    "derpp": dict(ab=[(0.1, 0.5), (0.5, 0.5), (0.5, 1.0), (1.0, 1.0)], **SHARED),
    "joint": dict(lr=LRS, **SHARED),
}
CORES = [("ewc", 100.0), ("ewc", 1000.0), ("lwf", 2.0), ("lwf", 5.0)]
AFB_GRID = [dict(core=None, limit=e, pos_cap=c) for e in (None, 0.01, 0.03, 0.05) for c in (1.0, 5.0)] + [
    dict(core=k, limit=0.03, pos_cap=c, fusion=f, calib=q)
    for k in CORES for f in ("mean", "min") for c in (1.0, 5.0) for q in (None, ("set", 0.03))
]
METHODS = [*GRIDS, "afb"]


def configs(method):
    if method == "afb":
        return AFB_GRID
    return [dict(zip(GRIDS[method], v)) for v in itertools.product(*GRIDS[method].values())]


def ablations(cfg, rows):
    """Variants of the tuned AFB-NSLA. ``rows``: tuning log, used to pick the best model of the other type."""
    plan = {"no_nullspace": {**cfg, "null_space": False}}
    if cfg["limit"] is None:
        plan["with_limit"] = {**cfg, "limit": 0.03}
    else:
        plan["no_limit"] = {**cfg, "limit": None}
    other = best_config(rows, [c for c in AFB_GRID if bool(c["core"]) != bool(cfg["core"])])
    if cfg["core"]:
        plan["slices_only"] = other
        plan["core_only"] = {**cfg, "drop": "slices"}
        plan["two_cores"] = {**cfg, "drop": "twin"}
        plan["other_fusion"] = {**cfg, "fusion": "min" if cfg["fusion"] == "mean" else "mean"}
    else:
        plan["with_core"] = other
        plan["two_cores"] = {**other, "drop": "twin"}
    return plan


def build(method, d, seed, cfg):
    cfg = {k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()}
    if method == "afb_v1":
        return PublishedAFBNSLA(d, seed=seed)
    if method == "afb":
        return build_afb(d, seed, **cfg)
    if "ab" in cfg:
        cfg["alpha"], cfg["beta"] = cfg.pop("ab")
    return SingleHead(d, (MAX_PARAMS - 1) // (d + 2), method, seed=seed, **cfg)


def build_afb(d, seed, core, limit, pos_cap, fusion="mean", calib=None, null_space=True, drop=None, h=32):
    """Splits the budget evenly between the paths. ``drop`` builds the ablation controls:
    'slices' keeps only the half-size core, 'twin' replaces the slices by a second core."""
    budget, n = MAX_PARAMS // (2 if core else 1), TASKS - 1

    def make_core(s):
        return SingleHead(d, (budget - 1) // (d + 2), core[0], seed=s, pos_cap=pos_cap, lam=core[1])

    rank = (budget - (h * (d + 2) + 1) - n * (h + 1)) // (n * (d + h + 1))
    stable = SlicePath(d, h=h, rank=rank, n_slices=n, seed=seed + 500, limit=limit, pos_cap=pos_cap, null_space=null_space)
    if drop:
        stable = make_core(seed + 500) if drop == "twin" else None
    return AFBNSLA(stable, make_core(seed) if core else None, fusion, calib)


@functools.lru_cache(maxsize=1)
def stream(data, seed, kind):
    if kind == "tune":
        return load_tuning_stream(data, seed=seed)
    return load_stream(data, seed=seed, drop_test_duplicates=kind == "dedup")


def evaluate(s, y):
    p, a = s > 0, y == 1
    tp, fp, fn, tn = (p & a).sum(), (p & ~a).sum(), (~p & a).sum(), (~p & ~a).sum()
    f1 = 0.5 * (2 * tp / max(1, 2 * tp + fp + fn) + 2 * tn / max(1, 2 * tn + fp + fn))
    return dict(acc=(tp + tn) / len(y), f1=f1, tpr=tp / max(1, tp + fn), fpr=fp / max(1, fp + tn),
                pr=average_precision_score(a, s))


def run(job):
    data, method, cfg, seed, kind = job
    tasks, d = stream(data, seed, kind)
    split = "val" if kind == "tune" else "test"
    model, T = build(method, d, seed, cfg), len(tasks)
    acc, rec = np.full((T, T), np.nan), np.full((T, T), np.nan)
    if method == "joint":
        model.fit_task(*(np.concatenate([t["train"][i] for t in tasks]) for i in (0, 1)))
    for t in range(T):
        if method != "joint":
            model.fit_task(*tasks[t]["train"])
        for j in range(t + 1):
            m = evaluate(model.score(tasks[j][split][0]), tasks[j][split][1])
            acc[t, j], rec[t, j] = m["acc"], m["tpr"]
    per = [evaluate(model.score(t[split][0]), t[split][1]) for t in tasks]

    def forgetting(R):
        return float(np.mean([np.nanmax(R[j : T - 1, j]) - R[-1, j] for j in range(T - 1)]))

    out = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    out.update(cf=forgetting(acc), rf=forgetting(rec), params=int(model.param_count()),
               per_acc=[float(p["acc"]) for p in per], per_tpr=[float(p["tpr"]) for p in per],
               per_fpr=[float(p["fpr"]) for p in per])
    if kind == "tune":
        sh = [evaluate(model.score(t["shift"][0]), t["shift"][1]) for t in tasks if len(t["shift"][1])]
        tpr = [m["tpr"] for m, t in zip(sh, tasks) if t["shift"][1].sum() >= 5]
        out["shift"] = float(0.5 * (np.mean(tpr) + 1 - np.mean([m["fpr"] for m in sh])))
        out["select"] = 0.5 * (out["f1"] + out["shift"])
    return dict(data=data, method=method, cfg=cfg, seed=seed, **out)


def run_all(jobs, workers):
    jobs = sorted(jobs, key=lambda j: (j[0], j[3], j[4]))  # keep each stream's jobs together
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(run, jobs, chunksize=max(1, len(jobs) // (workers * 6))))


def key(method, cfg):
    return json.dumps([method, cfg])


def ranked(rows, method, cfgs):
    score = {}
    for r in rows:
        score.setdefault(key(r["method"], r["cfg"]), []).append(r["select"])
    return sorted(cfgs, key=lambda c: -np.mean(score[key(method, c)]))


def best_config(rows, cfgs, method="afb"):
    """Best configuration among those that were run on every tuning seed."""
    n = {}
    for r in rows:
        n[key(r["method"], r["cfg"])] = n.get(key(r["method"], r["cfg"]), 0) + 1
    full = [c for c in cfgs if n.get(key(method, c), 0) == len(TUNING_SEEDS)]
    return ranked(rows, method, full or cfgs)[0]


def select_afb(rows):
    """One-standard-error rule: add the core only if it clearly beats the simpler slice path.

    "Clearly" means that the mean paired gain of the best model with a core over the best model
    without one exceeds its standard error over the tuning seeds.
    """
    plain, cored = (best_config(rows, [c for c in AFB_GRID if bool(c["core"]) == k]) for k in (False, True))
    a, b = ({r["seed"]: r["select"] for r in rows if key(r["method"], r["cfg"]) == key("afb", c)} for c in (plain, cored))
    gain = np.array([b[s] - a[s] for s in TUNING_SEEDS])
    se = gain.std(ddof=1) / np.sqrt(len(gain))
    print(f"      core gain on validation {100*gain.mean():+.2f} (s.e. {100*se:.2f})", flush=True)
    return cored if gain.mean() > se else plain


def tune(data, workers, old=(), keep=8):
    """Two rounds: every configuration on one seed, then the best ``keep`` per method on all seeds.

    ``old`` holds rows of an earlier, interrupted or smaller run; matching jobs are not repeated.
    """
    rows = list(old)

    def add(jobs):
        done = {(key(r["method"], r["cfg"]), r["seed"]) for r in rows}
        rows.extend(run_all([j for j in jobs if (key(j[1], j[2]), j[3]) not in done], workers))

    first = TUNING_SEEDS[0]
    add([(data, m, c, first, "tune") for m in METHODS for c in configs(m)])
    one = [r for r in rows if r["seed"] == first]
    short = {m: ranked(one, m, configs(m))[:keep] for m in METHODS}
    # AFB-NSLA has two model types; the ablation needs the best of each on all seeds.
    for has_core in (False, True):
        c = ranked(one, "afb", [c for c in AFB_GRID if bool(c["core"]) == has_core])[0]
        short["afb"] += [c] if c not in short["afb"] else []
    add([(data, m, c, s, "tune") for m in METHODS for c in short[m] for s in TUNING_SEEDS])
    best = {}
    for m in METHODS:
        best[m] = select_afb(rows) if m == "afb" else ranked(rows, m, short[m])[0]
        sel = [r for r in rows if key(r["method"], r["cfg"]) == key(m, best[m])]
        print(f"{data:5s} {m:7s} n={len(sel)} val " + " ".join(f"{k}={100*np.mean([r[k] for r in sel]):6.2f}" for k in ("select", "f1", "acc", "tpr", "fpr", "shift")), best[m], flush=True)
    return best, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["tune", "final", "ablate"])
    ap.add_argument("--data", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--resume", action="store_true", help="tune: reuse rows of an existing tuning log")
    ap.add_argument("--dedup", action="store_true", help="drop test rows whose features also occur in training")
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    for data in a.data:
        path = RESULTS / f"tuned_{data}.json"
        if a.stage == "tune":
            log = RESULTS / f"tuning_log_{data}.json"
            best, rows = tune(data, a.workers, json.loads(log.read_text()) if a.resume and log.exists() else ())
            path.write_text(json.dumps(best, indent=1))
            log.write_text(json.dumps(rows))
            continue
        best = json.loads(path.read_text())
        plan = {**best, "afb_v1": {}}
        if a.stage == "ablate":
            plan = {"afb": best["afb"], **{f"afb:{k}": v for k, v in ablations(best["afb"], json.loads((RESULTS / f"tuning_log_{data}.json").read_text())).items()}}
        kind = "dedup" if a.dedup else "test"
        rows = run_all([(data, m.split(":")[0], c, s, kind) for m, c in plan.items() for s in SEEDS], a.workers)
        names = {key(m.split(":")[0], c): m for m, c in reversed(plan.items())}
        for r in rows:
            r["variant"] = names[key(r["method"], r["cfg"])]
        (RESULTS / f"{a.stage}_{data}{'_dedup' if a.dedup else ''}.json").write_text(json.dumps(rows))
        for m in plan:
            sel = [r for r in rows if key(r["method"], r["cfg"]) == key(m.split(":")[0], plan[m])]
            print(f"{data:5s} {m:18s} P={sel[0]['params']} " + " ".join(f"{k}={100*np.mean([r[k] for r in sel]):6.2f}±{100*np.std([r[k] for r in sel], ddof=1):4.2f}" for k in ("acc", "f1", "tpr", "fpr", "pr", "cf", "rf")), flush=True)


if __name__ == "__main__":
    main()
