"""Turn results/*.json into the paper's LaTeX tables and a Markdown summary.

    python code/report.py        # writes paper/tables/*.tex and results/SUMMARY.md

Significance: two-sided paired t-tests over seeds, Holm-corrected over the eight baselines within
each dataset and metric. The first version of AFB-NSLA is tested separately, without correction.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nids_data import TASK_NAMES

ROOT = Path(__file__).resolve().parent.parent
RES, TAB = ROOT / "results", ROOT / "paper" / "tables"
DATA = {"nsl": "NSL-KDD", "unsw": "UNSW-NB15", "cic": "CIC-IDS2017", "ton": "TON_IoT", "cic18": "CSE-CIC-IDS2018"}
TEX = {d: n.replace("_", r"\_") for d, n in DATA.items()}
OURS = "afb"
BASELINES = ["frozen", "ft", "lwf", "ewc", "gpm", "gpmr", "er", "derpp"]
NAMES = {
    "frozen": "Frozen Task-0", "ft": "Naive fine-tuning", "lwf": "LwF", "ewc": "Replay+EWC", "gpm": "GPM",
    "gpmr": "GPM+Replay", "er": "ER", "derpp": "DER++", "afb_v1": "AFB-NSLA (first version)", OURS: "AFB-NSLA (ours)", "joint": "Joint training (reference)",
}
METRICS = [("acc", "Acc.", 1), ("f1", "Macro-F1", 1), ("tpr", "Recall", 1), ("fpr", "FPR", -1),
           ("pr", "PR-AUC", 1), ("cf", "CF", -1), ("rf", "Recall forg.", -1)]
ABL = {OURS: "Full method", f"{OURS}:no_nullspace": "$-$ null-space projection", f"{OURS}:no_limit": "$-$ FPR limit per slice",
       f"{OURS}:with_limit": "$+$ FPR limit per slice (3%)", f"{OURS}:other_fusion": "other fusion (mean/min)",
       f"{OURS}:slices_only": "slices only, no core", f"{OURS}:with_core": "$+$ consensus core", f"{OURS}:core_only": "half-size core only",
       f"{OURS}:two_cores": "two cores, no slices"}


def load(stage, data):
    path = RES / f"{stage}_{data}.json"
    if not path.exists():
        return None
    out = {}
    for r in json.loads(path.read_text()):
        out.setdefault(r["variant"], []).append(r)
    return {m: sorted(v, key=lambda r: r["seed"]) for m, v in out.items()}


def num(x, spec=".1f"):
    """Format without a signed zero."""
    t = format(x, spec)
    return t.replace("-", "") if float(t) == 0 and "+" not in spec else ("0.0" if float(t) == 0 else t)


def col(rows, k):
    return 100 * np.array([r[k] for r in rows])


def paired(rows, metric, others):
    """{method: (mean difference ours - other, Holm-adjusted p)}"""
    a, raw = col(rows[OURS], metric), {}
    for m in others:
        d = a - col(rows[m], metric)
        raw[m] = (d.mean(), 1.0 if np.allclose(d, 0) else stats.ttest_1samp(d, 0).pvalue)
    adj, prev = {}, 0.0
    for i, m in enumerate(sorted(raw, key=lambda m: raw[m][1])):
        prev = max(prev, min(1.0, raw[m][1] * (len(raw) - i)))
        adj[m] = (raw[m][0], prev)
    return adj


def compact(R, pair, means=False):
    """Methods x datasets for two metrics. Superscripts mark Holm-significant differences from ours."""
    ks = [m for m in METRICS if m[0] in pair]
    ms, tex = list(NAMES), []
    vals = {(d, k, m): col(R[d][m], k).mean() for d in R for k, _, _ in ks for m in ms}
    avg = {(k, m): np.mean([vals[d, k, m] for d in R]) for k, _, _ in ks for m in ms}
    top = lambda f, s: max((m for m in ms if m != "joint"), key=lambda m: s * f(m))
    for m in ms:
        t = []
        for d in R:
            for k, _, s in ks:
                x = num(vals[d, k, m])
                if m == top(lambda q: vals[d, k, q], s):
                    x = r"\textbf{%s}" % x
                if m in BASELINES:
                    diff, p = paired(R[d], k, BASELINES)[m]
                    x += "" if p >= 0.05 else ("$^{-}$" if s * diff > 0 else "$^{+}$")
                t.append(x)
        if means:
            for k, _, s in ks:
                x = num(avg[k, m])
                t.append(r"\textbf{%s}" % x if m == top(lambda q: avg[k, q], s) else x)
        rule = r"\midrule " if m in ("afb_v1", "joint") else ""
        tex.append(rule + NAMES[m] + " & " + " & ".join(t) + r" \\")
    return "\n".join(tex)


def main_table(R):
    tex, md = [], ["| Dataset | Method | Params | " + " | ".join(n for _, n, _ in METRICS) + " |", "|:--|:--|--:|" + "--:|" * len(METRICS)]
    for d, rows in R.items():
        ms = [m for m in NAMES if m in rows]
        best = {k: max((m for m in ms if m != "joint"), key=lambda m: s * col(rows[m], k).mean()) for k, _, s in METRICS if k not in ("cf", "rf")}
        tex.append(rf"\midrule \multicolumn{{9}}{{l}}{{\textbf{{{TEX[d]}}} ({len(rows[OURS])} seeds)}}\\")
        for m in ms:
            t, k_ = [], []
            for k, _, _ in METRICS:
                v = col(rows[m], k)
                b = best.get(k) == m
                sd = v.std(ddof=1)
                t.append((r"\textbf{%s}" if b else "$%s$") % num(v.mean()) + r"\,{\scriptsize$\pm$%.1f}" % sd)
                k_.append(("**%s**" if b else "%s") % num(v.mean()) + " ± %.1f" % sd)
            if m == "joint":
                t[-2:] = k_[-2:] = ["--", "--"]
            p = rows[m][0]["params"]
            tex.append(f"{NAMES[m]} & {p:,} & " + " & ".join(t) + r" \\")
            md.append(f"| {DATA[d]} | {NAMES[m]} | {p:,} | " + " | ".join(k_) + " |")
    return "\n".join(tex), "\n".join(md)


def significance(R):
    tex, md = [], ["| Dataset | Versus | Δ Acc. (pp) | p | Δ Macro-F1 (pp) | p | Δ Recall (pp) | p |", "|:--|:--|--:|--:|--:|--:|--:|--:|"]
    fmt = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
    for d, rows in R.items():
        others = [*BASELINES, "afb_v1"]
        T = {k: {**paired(rows, k, BASELINES), **paired(rows, k, ["afb_v1"])} for k in ("acc", "f1", "tpr")}
        tex.append(rf"\midrule \multicolumn{{7}}{{l}}{{\textbf{{{TEX[d]}}}}}\\")
        for m in others:
            cells = [x for k in T for x in (num(T[k][m][0], "+.1f"), fmt(T[k][m][1]))]
            tex.append(NAMES[m] + " & " + " & ".join(f"${c}$" for c in cells) + r" \\")
            md.append(f"| {DATA[d]} | {NAMES[m]} | " + " | ".join(cells) + " |")
    return "\n".join(tex), "\n".join(md)


def per_task(R):
    tex = []
    for d, rows in R.items():
        tex.append(rf"\midrule \textbf{{{TEX[d]}}} & " + " & ".join(TASK_NAMES[d]) + r" & FPR \\ \midrule")
        for m in ("frozen", "ewc", "er", "derpp", OURS, "joint"):
            v = 100 * np.mean([r["per_tpr"] for r in rows[m]], 0)
            tex.append(NAMES[m] + " & " + " & ".join(f"{x:.1f}" for x in v) + f" & {col(rows[m], 'fpr').mean():.1f}" + r" \\")
    return "\n".join(tex)


def ablation(A):
    ds = [d for d in A if A[d]]
    tex, md = [], ["| Variant | " + " | ".join(f"{DATA[d]} Acc. | Δ | p" for d in ds) + " |", "|:--|" + "--:|" * (3 * len(ds))]
    for v, name in ABL.items():
        if not any(v in A[d] for d in ds):
            continue
        t, k = [], []
        for d in ds:
            if v not in A[d]:  # the variant does not apply to the configuration chosen for d
                t += ["", ""]
                k += ["", "", ""]
                continue
            full, x = col(A[d][OURS], "acc"), col(A[d][v], "acc")
            diff = x - full
            p = None if np.allclose(diff, 0) else stats.ttest_1samp(diff, 0).pvalue
            ps = "--" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")
            star = "^{*}" if p is not None and p < 0.05 else ""
            t += [f"{x.mean():.1f}", "" if v == OURS else f"${num(diff.mean(), '+.2f')}{star}$"]
            k += [f"{x.mean():.1f}", "--" if v == OURS else num(diff.mean(), "+.2f"), ps]
        tex.append(name.replace("%", r"\%") + " & " + " & ".join(t) + r" \\")
        md.append("| " + name.replace("$-$", "−").replace("$+$", "+") + " | " + " | ".join(k) + " |")
    return "\n".join(tex), "\n".join(md)


def scoreboard(R):
    """Wins / ties / losses of AFB-NSLA against the eight baselines (Holm-corrected, 0.05)."""
    md = ["| Dataset | Metric | Better | Not significant | Worse | Best baseline | Ours |", "|:--|:--|--:|--:|--:|:--|--:|"]
    for d, rows in R.items():
        for k, n, s in METRICS[:3]:
            T = paired(rows, k, BASELINES)
            w, l = (sum(p < 0.05 and x * sg > 0 for x, p in T.values()) for sg in (1, -1))
            b = max(BASELINES, key=lambda m: col(rows[m], k).mean())
            md.append(f"| {DATA[d]} | {n} | {w} | {len(T)-w-l} | {l} | {NAMES[b]} {num(col(rows[b], k).mean())} | {num(col(rows[OURS], k).mean())} |")
    return "\n".join(md)


def macros(R, U, A):
    r"""\\res{key} lookups for numbers quoted in the prose; an unknown key is a LaTeX error."""
    vals = {}
    for tag, src in (("", R), ("dedup.", U)):
        for d, rows in src.items():
            for m, v in rows.items():
                for k, _, _ in METRICS:
                    vals[f"{tag}{d}.{m}.{k}"] = num(col(v, k).mean())
                    vals[f"{tag}{d}.{m}.{k}.sd"] = f"{col(v, k).std(ddof=1):.1f}"
                vals[f"{tag}{d}.{m}.params"] = f"{v[0]['params']:,}"
    for d in R:
        for k, _, _ in METRICS[:3]:
            T, b = paired(R[d], k, BASELINES), max(BASELINES, key=lambda m: col(R[d][m], k).mean())
            vals[f"{d}.best.{k}"], vals[f"{d}.best.{k}.name"] = num(col(R[d][b], k).mean()), NAMES[b]
            vals[f"{d}.wins.{k}"] = str(sum(p < 0.05 and x > 0 for x, p in T.values()))
            vals[f"{d}.losses.{k}"] = str(sum(p < 0.05 and x < 0 for x, p in T.values()))
        for m in R[d]:
            for j, x in enumerate(100 * np.mean([r["per_tpr"] for r in R[d][m]], 0)):
                vals[f"{d}.{m}.tpr.{j}"] = f"{x:.1f}"
    ms = [*BASELINES, OURS]
    for k, _, _ in METRICS[:2]:
        V = np.array([[col(R[d][m], k).mean() for m in ms] for d in R])
        rank = np.mean([stats.rankdata(-v) for v in V], 0)
        for i, m in enumerate(ms):
            vals[f"all.{m}.{k}"], vals[f"all.{m}.{k}.rank"] = f"{V[:, i].mean():.1f}", f"{rank[i]:.1f}"
        for w in ("wins", "losses"):
            vals[f"all.{w}.{k}"] = str(sum(int(vals[f"{d}.{w}.{k}"]) for d in R))
    for d, rows in A.items():
        for v in rows or {}:
            vals[f"abl.{d}.{v.partition(':')[2] or 'full'}"] = f"{col(rows[v], 'acc').mean():.1f}"
    lines = [r"\newcommand{\res}[1]{\ifcsname res@#1\endcsname\csname res@#1\endcsname\else\errmessage{unknown result: #1}\fi}"]
    return "\n".join(lines + [rf"\expandafter\def\csname res@{k}\endcsname{{{v}}}" for k, v in vals.items()])


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    R = {d: r for d in DATA if (r := load("final", d))}
    A = {d: load("ablate", d) for d in DATA}
    U = {d: r for d in DATA if (r := load("final", f"{d}_dedup"))}
    out = ["# Results summary", "", "Generated by `python code/report.py`. Percent, mean ± sample std over seeds. "
           "Bold = best among methods that are not trained jointly.", ""]
    out += ["## Scoreboard against the eight baselines", "", scoreboard(R), ""]
    for name, (tex, md) in {"main": main_table(R), "significance": significance(R), "ablation": ablation(A)}.items():
        (TAB / f"{name}.tex").write_text(tex + "\n")
        out += [f"## {name.capitalize()}", "", md, ""]
    (TAB / "compact_acc.tex").write_text(compact(R, ("acc", "f1"), means=True) + "\n")
    (TAB / "compact_recall.tex").write_text(compact(R, ("tpr", "fpr")) + "\n")
    (TAB / "per_task.tex").write_text(per_task(R) + "\n")
    (TAB / "numbers.tex").write_text(macros(R, U, A) + "\n")
    if U:
        out += ["## Main table with duplicate test rows removed", "", main_table(U)[1], ""]
    (RES / "SUMMARY.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
