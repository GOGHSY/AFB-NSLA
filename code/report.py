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
DATA = {"nsl": "NSL-KDD", "unsw": "UNSW-NB15", "cic": "CIC-IDS2017", "ton": "TON_IoT", "cic18": "CSE-CIC-IDS2018",
        "iot": "CICIoT2023"}
TEX = {d: n.replace("_", r"\_") for d, n in DATA.items()}
OURS = "afb"
BASELINES = ["frozen", "ft", "lwf", "ewc", "gpm", "gpmr", "er", "derpp"]
NAMES = {
    "frozen": "Frozen Task-0", "ft": "Naive fine-tuning", "lwf": "LwF", "ewc": "Replay+EWC", "gpm": "GPM",
    "gpmr": "GPM+Replay", "er": "ER", "derpp": "DER++", "afb_v1": "AFB-NSLA (first version)", OURS: "AFB-NSLA (ours)", "joint": "Joint training (reference)",
}
TREES = {"hgb": "Boosted trees, refitted + 200 flows", "hgb_spec": "Boosted trees, one per task + max", "hgb_joint": "Boosted trees, all data (reference)"}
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


def per_task(R, iot=False):
    tex = []
    for d, rows in R.items():
        if (d == "iot") != iot:  # seven tasks, so it has its own table
            continue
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


def mark(diff, p, s=1):
    """Superscript for a method whose difference from ours (ours - other) is significant."""
    return "" if p >= 0.05 else ("^{-}" if s * diff > 0 else "^{+}")


def references(R, S):
    """Boosted trees and SSF against ours: accuracy and macro-F1, with sizes. Holm within each family."""
    names = {OURS: NAMES[OURS], **TREES, "ssf0.01": "SSF, 1% of later flows labelled", "ssf0.1": "SSF, 10% of later flows labelled"}
    rows = {d: {**{m: v for m, v in R[d].items() if m in names}, **S.get(d, {})} for d in R}
    tex, md = [], ["| Method | " + " | ".join(f"{DATA[d]} Acc. | F1 | Values" for d in rows) + " |", "|:--|" + "--:|" * (3 * len(rows))]
    for m, name in names.items():
        t, k = [], []
        for d in rows:
            if m not in rows[d]:
                t += ["--", "--"]
                k += ["--", "--", "--"]
                continue
            fam = [q for q in rows[d] if q in TREES] if m in TREES else [q for q in rows[d] if q.startswith("ssf")]
            for metric in ("acc", "f1"):
                x = num(col(rows[d][m], metric).mean())
                sup = "" if m == OURS else mark(*paired(rows[d], metric, fam)[m])
                t.append(f"${x}{sup}$")
                k.append(x + {"": "", "^{-}": " (−)", "^{+}": " (+)"}[sup])
            k.append(f"{np.mean([r['params'] for r in rows[d][m]]):,.0f}")
        rule = r"\midrule " if m in ("hgb", "ssf0.01") else ""
        tex.append(rule + name.replace("%", r"\%") + " & " + " & ".join(t) + r" \\")
        md.append(f"| {name} | " + " | ".join(k) + " |")
    return "\n".join(tex), "\n".join(md)


BUDGET = {OURS: "Main model (no budget)", "derpp": "DER++ (no budget)", "ewc": "Replay+EWC (no budget)",
          **{f"{m}:budget{e}": f"{n}, {l}" for e, l in (("0.01", "1%"), ("0.05", "5%"), ("0.1", "10%"))
             for m, n in ((OURS, "Budget mode"), ("derpp", "DER++ calibrated"), ("ewc", "Replay+EWC calibrated"))},
          **{f"{OURS}:sidak{e}": f"IncrementDET thresholds on our slices, {l}" for e, l in (("0.01", "1%"), ("0.05", "5%"), ("0.1", "10%"))}}


def budget(Q):
    """Accuracy, recall and false alarms (mean and worst seed) of the alarm-budget mode."""
    tex, md = [], ["| Dataset | Method | Acc. | Macro-F1 | Recall | Recall forg. (max) | Flows: FPR (max) | Groups: FPR (max) |", "|:--|:--|--:|--:|--:|--:|--:|--:|"]
    for d, rows in Q.items():
        tex.append(rf"\midrule \multicolumn{{7}}{{l}}{{\textbf{{{TEX[d]}}}}}\\")
        for m, name in BUDGET.items():
            v = {k: col(rows[m], k) for k in ("acc", "f1", "tpr", "rf", "flow_fpr", "group_fpr")}
            c = [num(v[k].mean()) for k in ("acc", "f1", "tpr")] + [f"{num(v[k].mean())} ({num(v[k].max())})" for k in ("rf", "flow_fpr", "group_fpr")]
            md.append(f"| {DATA[d]} | {name} | " + " | ".join(c) + " |")
            if not m.endswith(("0.01", "0.1")):  # the paper shows 5%; the summary has all
                tex.append(name.replace("%", r"\%") + " & " + " & ".join(c) + r" \\")
    return "\n".join(tex), "\n".join(md)


def low_fpr(R):
    """Recall at a false-positive rate of 1%, with the threshold set on the test scores."""
    tex, md = [], ["| Method | " + " | ".join(DATA[d] for d in R) + " | Average |", "|:--|" + "--:|" * (len(R) + 1)]
    ms = [m for m in (*NAMES, *TREES) if all(m in R[d] for d in R)]
    nets = [m for m in ms if m not in TREES and m != "joint"]
    v = {m: [col(R[d][m], "r1").mean() for d in R] for m in ms}
    v = {m: x + [np.mean(x)] for m, x in v.items()}
    for m in ms:
        b = [m in nets and v[m][i] == max(v[q][i] for q in nets) for i in range(len(R) + 1)]
        name = {**NAMES, **TREES}[m]
        tex.append((r"\midrule " if m in ("afb_v1", "joint", "hgb") else "") + name + " & " + " & ".join((r"\textbf{%s}" if q else "%s") % num(x) for x, q in zip(v[m], b)) + r" \\")
        md.append(f"| {name} | " + " | ".join(("**%s**" if q else "%s") % num(x) for x, q in zip(v[m], b)) + " |")
    return "\n".join(tex), "\n".join(md)


def steps_figure(rows, budgeted):
    """Two panels: mean false-positive rate and recall over the tasks seen so far, after each task."""
    series = [("AFB-NSLA", "257de0", "*", rows[OURS]), ("Budget mode, 5\\%", "f47230", "square*", budgeted[f"{OURS}:budget0.05"]),
              ("DER++", "00b894", "triangle*", rows["derpp"])]
    n = len(series[0][3][0]["steps"]["fpr"])
    tex = [rf"\definecolor{{step{i}}}{{HTML}}{{{c.upper()}}}" for i, (_, c, _, _) in enumerate(series)]
    tex += [r"\begin{tikzpicture}", r"\begin{groupplot}[group style={group size=2 by 1,horizontal sep=9mm}, width=0.57\linewidth, height=43mm,",
            rf"  xmin=0.7, xmax={n + 0.3}, ymin=0, xtick={{1,...,{n}}}, xlabel={{Tasks learned}}, axis lines=left, axis line style={{black!45,-}},",
            r"  ymajorgrids, major grid style={black!10}, tick style={draw=none}, every axis label/.append style={font=\scriptsize},",
            r"  tick label style={font=\scriptsize}, title style={font=\scriptsize,yshift=-1mm},",
            r"  legend style={draw=none,fill=none,font=\scriptsize,legend columns=3,/tikz/every even column/.append style={column sep=2mm}}]"]
    for p, (k, title) in enumerate((("fpr", "False-positive rate (\\%)"), ("tpr", "Attack recall (\\%)"))):
        extra = ",legend to name=stepslegend" if p == 0 else ",ymax=100"
        tex.append(rf"\nextgroupplot[title={{{title}}}{extra}]")
        for i, (name, _, mark_, rs) in enumerate(series):
            v = 100 * np.mean([r["steps"][k] for r in rs], 0)
            pts = " ".join(f"({t + 1},{x:.2f})" for t, x in enumerate(v))
            tex.append(rf"\addplot[color=step{i},line width=1pt,mark={mark_},mark size=1.6pt] coordinates {{{pts}}};")
            if p == 0:
                tex.append(rf"\addlegendentry{{{name}}}")
    tex += [r"\end{groupplot}", r"\end{tikzpicture}", r"", r"\ref{stepslegend}"]
    return "\n".join(tex)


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


def macros(R, U, A, S, Q):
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
    for d, rows in S.items():
        for m, v in rows.items():
            for k in ("acc", "f1", "tpr", "fpr"):
                vals[f"{d}.{m}.{k}"] = num(col(v, k).mean())
    for d, rows in Q.items():
        for m, v in rows.items():
            for k in ("acc", "f1", "tpr", "rf", "flow_fpr", "group_fpr"):
                vals[f"bud.{d}.{m}.{k}"], vals[f"bud.{d}.{m}.{k}.max"] = num(col(v, k).mean()), num(col(v, k).max())
    for m in BUDGET if Q else ():
        for k in ("acc", "f1", "tpr", "rf", "flow_fpr", "group_fpr"):
            vals[f"bud.all.{m}.{k}"] = num(np.mean([col(Q[d][m], k).mean() for d in Q]))
            vals[f"bud.all.{m}.{k}.max"] = num(max(col(Q[d][m], k).max() for d in Q))
    if all("r1" in r for d in R for v in R[d].values() for r in v):
        for m in (*NAMES, *TREES):
            if all(m in R[d] for d in R):
                x = [col(R[d][m], "r1").mean() for d in R]
                vals[f"all.{m}.r1"] = num(np.mean(x))
                vals.update({f"{d}.{m}.r1": num(y) for d, y in zip(R, x)})
    lines = [r"\newcommand{\res}[1]{\ifcsname res@#1\endcsname\csname res@#1\endcsname\else\errmessage{unknown result: #1}\fi}"]
    return "\n".join(lines + [rf"\expandafter\def\csname res@{k}\endcsname{{{v}}}" for k, v in vals.items()])


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    R = {d: r for d in DATA if (r := load("final", d))}
    A = {d: load("ablate", d) for d in DATA}
    U = {d: r for d in DATA if (r := load("final", f"{d}_dedup"))}
    S = {}
    for d in R:
        if (RES / f"ssf_{d}.json").exists():
            for r in sorted(json.loads((RES / f"ssf_{d}.json").read_text()), key=lambda r: r["seed"]):
                S.setdefault(d, {}).setdefault(f"ssf{r['labels']:g}", []).append(r)
    Q = {d: r for d in DATA if (r := load("budget", d))}
    out = ["# Results summary", "", "Generated by `python code/report.py`. Percent, mean ± sample std over seeds. "
           "Bold = best among methods that are not trained jointly.", ""]
    out += ["## Scoreboard against the eight baselines", "", scoreboard(R), ""]
    for name, (tex, md) in {"main": main_table(R), "significance": significance(R), "ablation": ablation(A)}.items():
        (TAB / f"{name}.tex").write_text(tex + "\n")
        out += [f"## {name.capitalize()}", "", md, ""]
    (TAB / "compact_acc.tex").write_text(compact(R, ("acc", "f1"), means=True) + "\n")
    (TAB / "compact_recall.tex").write_text(compact(R, ("tpr", "fpr")) + "\n")
    (TAB / "per_task.tex").write_text(per_task(R) + "\n")
    (TAB / "per_task_iot.tex").write_text(per_task(R, iot=True) + "\n")
    (TAB / "numbers.tex").write_text(macros(R, U, A, S, Q) + "\n")
    extra = {"references": ("Boosted trees and SSF ((−)/(+): significantly worse/better than ours)", references, (R, S))}
    if Q:
        extra["budget"] = ("Optional alarm-budget mode", budget, (Q,))
    if all("r1" in r for d in R for v in R[d].values() for r in v):
        extra["low_fpr"] = ("Recall at 1% false positives", low_fpr, (R,))
    for name, (title, fn, args) in extra.items():
        tex, md = fn(*args)
        (TAB / f"{name}.tex").write_text(tex + "\n")
        out += [f"## {title}", "", md, ""]
    if "iot" in Q and "steps" in R["iot"][OURS][0]:
        (TAB / "steps.tex").write_text(steps_figure(R["iot"], Q["iot"]) + "\n")
    if U:
        out += ["## Main table with duplicate test rows removed", "", main_table(U)[1], ""]
    (RES / "SUMMARY.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
