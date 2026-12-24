"""Single-thread scoring time per flow (batches of 1,000). Timings depend on the machine."""

import json
import time

import benchmark as B  # sets BLAS to one thread before importing numpy
import numpy as np

for data in B.DATASETS:
    tasks, d = B.stream(data, 0, "test")
    cfg = {**json.loads((B.RESULTS / f"tuned_{data}.json").read_text()), "afb_v1": {}}
    X = np.vstack([t["test"][0] for t in tasks])[:20_000]
    for method in ("derpp", "afb", "afb_v1"):
        model = B.build(method, d, 0, cfg[method])
        model.epochs = 1  # weights do not affect the cost, except slightly for the router of afb_v1
        for t in tasks:
            model.fit_task(t["train"][0][:4000], t["train"][1][:4000])
        runs = []
        for _ in range(9):
            t0 = time.perf_counter()
            for i in range(0, len(X), 1000):
                model.score(X[i : i + 1000])
            runs.append(1e6 * (time.perf_counter() - t0) / len(X))
        print(f"{data:5s} {method:7s} {np.median(runs):.2f} us/flow", flush=True)
