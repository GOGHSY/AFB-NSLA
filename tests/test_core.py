"""Invariants the paper relies on. Synthetic data only; run with `pytest tests`."""

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import benchmark
import download_data
import learners
import nids_data
from benchmark import AFB_GRID, MAX_PARAMS, METHODS, ablations, build, configs, evaluate
from fb_nsla_real import binary_pr_auc
from learners import AFBNSLA, AlarmBudget, BoostedTrees, GroupCalibrated, SingleHead, SlicePath, fpr_offset, withhold_groups

D = 20


def make_tasks(T=4, n=600, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for t in range(T):
        X = rng.normal(size=(n, D)).astype(np.float32)
        y = (rng.random(n) < 0.3).astype(np.int64)
        X[y == 1, 2 * t : 2 * t + 2] += 3.0
        out.append((X, y))
    return out


@pytest.fixture(scope="module")
def tasks():
    return make_tasks()


def test_slice_path_never_loses_a_detection(tasks):
    m = SlicePath(D, h=16, rank=4, epochs=3, limit=0.02)
    X = np.vstack([t[0] for t in tasks])
    prev = np.zeros(len(X), bool)
    for Xt, yt in tasks:
        m.fit_task(Xt, yt)
        now = m.score(X) > 0
        assert not np.any(prev & ~now)
        prev = now


def test_slice_path_false_positives_obey_union_bound(tasks):
    m = SlicePath(D, h=16, rank=4, epochs=3, limit=0.02)
    for t in tasks:
        m.fit_task(*t)
    ben = np.vstack([X[y == 0] for X, y in make_tasks(seed=9)])
    assert (m.score(ben) > 0).mean() <= (m.slice_logits(ben) > 0).mean(0).sum() + 1e-12


def test_old_slices_are_frozen_and_new_ones_blind_to_old_attack_directions(tasks):
    m = SlicePath(D, h=16, rank=4, epochs=3)
    X = tasks[0][0]
    m.fit_task(*tasks[0])
    m.fit_task(*tasks[1])
    z, U = m.slice_logits(X).copy(), m.U.copy()
    m.fit_task(*tasks[2])
    np.testing.assert_array_equal(m.slice_logits(X)[:, :2], z)
    assert np.abs(m.slices[-1]["A"] @ U).max() < 1e-4


def test_gpm_updates_stay_in_null_space_including_bias(tasks):
    m = SingleHead(D, 16, "gpm", thr=0.95, epochs=3)
    m.fit_task(*tasks[0])
    U = {k: v.copy() for k, v in m.U.items()}
    before = {k: v.copy() for k, v in m.p.items()}
    m.fit_task(*tasks[1])
    for w, b in (("W1", "b1"), ("W2", "b2")):
        step = np.vstack([m.p[w] - before[w], (m.p[b] - before[b])[None]])
        assert np.abs(step).max() > 1e-4
        assert np.abs(U[w].T @ step).max() < 1e-3


@pytest.mark.parametrize("method", METHODS)
def test_budgets(tasks, method):
    for d in (52, 39, 78, 36):
        for cfg in configs(method)[::7]:
            m = build(method, d, 0, cfg)
            m.epochs = 1
            for X, y in tasks:
                m.fit_task(np.pad(X, ((0, 0), (0, d - D))), y)
            assert 0.9 * MAX_PARAMS < m.param_count() <= MAX_PARAMS
            if m.buf is not None:
                assert len(m.buf) <= 200


def test_slice_path_stores_no_flows(tasks):
    m = SlicePath(D, h=16, rank=4, epochs=1)
    for t in tasks:
        m.fit_task(*t)
    assert m.buf is None
    assert m.U.shape[1] < D  # only a basis of attack directions is kept


def test_min_fusion_raises_no_alert_that_either_path_rejects(tasks):
    def pair(fusion):
        m = AFBNSLA(SlicePath(D, h=16, rank=4, epochs=3), SingleHead(D, 16, "ewc", lam=100.0, epochs=3), fusion)
        for t in tasks:
            m.fit_task(*t)
        return m

    X = np.vstack([X for X, _ in make_tasks(seed=9)])
    m = pair("min")
    a, b = (p.score(X) > 0 for p in m.paths)
    np.testing.assert_array_equal(m.score(X) > 0, a & b)
    avg = pair("mean").score(X) > 0
    assert not np.any(avg & ~(a | b)) and not np.any(a & b & ~avg)


def test_ablation_controls_respect_the_budget(tasks):
    rows = [dict(method="afb", cfg=c, select=0.0, seed=0) for c in AFB_GRID]
    for cfg in (AFB_GRID[0], AFB_GRID[-1]):
        for name, c in ablations(cfg, rows).items():
            m = build("afb", 52, 0, c)
            m.epochs = 1
            for X, y in tasks:
                m.fit_task(np.pad(X, ((0, 0), (0, 52 - D))), y)
            assert m.param_count() <= MAX_PARAMS, name
            assert len(m.paths) == (2 if c["core"] and c.get("drop") != "slices" else 1)


def test_core_is_added_only_if_its_gain_exceeds_one_standard_error():
    plain, cored = AFB_GRID[0], AFB_GRID[-1]
    noise = np.tile([-0.02, 0.02], 4)

    def pick(gain):
        rows = [dict(method="afb", cfg=c, seed=s, select=0.7 + k * (gain + noise[i]))
                for i, s in enumerate(benchmark.TUNING_SEEDS) for k, c in ((0, plain), (1, cored))]
        return benchmark.select_afb(rows)

    assert pick(0.005) == plain and pick(-0.05) == plain and pick(0.05) == cored


def test_fpr_limit_is_one_sided():
    y, z = np.zeros(1000, int), np.random.default_rng(0).normal(size=1000)
    assert ((z - fpr_offset(z, y, ("limit", 0.05))) > 0).mean() == pytest.approx(0.05, abs=0.002)
    assert fpr_offset(z - 10, y, ("limit", 0.05)) == 0.0
    assert fpr_offset(z - 10, y, ("set", 0.05)) < 0
    assert fpr_offset(z, y, None) == 0.0


def test_rank_pool_overflow_is_an_error(tasks):
    m = SlicePath(D, h=16, rank=4, n_slices=2, epochs=1)
    for t in tasks[:3]:
        m.fit_task(*t)
    with pytest.raises(ValueError):
        m.fit_task(*tasks[3])


def test_seed_changes_result(tasks):
    s = []
    for seed in (0, 0, 1):
        m = SlicePath(D, h=16, rank=4, epochs=1, seed=seed)
        m.fit_task(*tasks[0])
        m.fit_task(*tasks[1])
        s.append(m.score(tasks[0][0]))
    np.testing.assert_array_equal(s[0], s[1])
    assert not np.allclose(s[0], s[2])


def test_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.2).astype(int)
    s = rng.normal(size=500) + y
    assert evaluate(s, y)["f1"] == pytest.approx(f1_score(y, s > 0, average="macro"))
    assert binary_pr_auc(y, s) == pytest.approx(average_precision_score(y, s))


def test_seven_task_models_respect_the_budget():
    for cfg in configs("afb"):
        m = build("afb", 57, 0, cfg, n_tasks=7)
        stable = m.paths[0]
        final = m.param_count() + stable.r_max // stable.rank * (stable.h + 1)  # heads of the six later slices
        assert 0.9 * MAX_PARAMS < final <= MAX_PARAMS


def test_split_keeps_near_duplicates_together():
    X = np.repeat(np.random.default_rng(0).integers(10, 99, size=(2000, 4)) * 1.0, 3, axis=0)
    X *= 1 + np.tile([0.0, 1e-4, -1e-4], 2000)[:, None]
    u = nids_data._side(nids_data._near_key(X), 0, 1).reshape(-1, 3)
    assert np.all(u == u[:, :1])
    assert abs((u[:, 0] < 0.2).mean() - 0.2) < 0.04
    assert not np.array_equal(u, nids_data._side(nids_data._near_key(X), 1, 1).reshape(-1, 3))


DATASETS = {"nsl": 52, "unsw": 39, "cic": 78, "ton": 36, "cic18": 78, "iot": 57}


@pytest.mark.parametrize("data", DATASETS)
def test_streams_have_no_leakage(data):
    try:
        tasks, d = nids_data.load_stream(data, seed=0, cic_cap=20_000)
        tuning, _ = nids_data.load_tuning_stream(data, seed=0, cap=20_000)
    except FileNotFoundError:
        pytest.skip(f"{data} not downloaded")
    assert d == DATASETS[data] and len(tasks) == len(tuning) == len(nids_data.TASK_NAMES[data])
    assert abs(tasks[0]["train"][0].mean()) < 0.05  # normalised on Task 0

    if data not in ("nsl", "unsw"):  # these two have official test files, used as they are
        rng = np.random.default_rng([0, 11])
        (X, _, _, tr), (Xte, _, te) = nids_data._split_tasks(data, 0, rng, 20_000)
        keys = nids_data._near_key(X)
        assert not np.isin(keys[np.concatenate(te)], keys[np.concatenate(tr)]).any()


def test_tuning_never_reads_the_official_test_files(monkeypatch):
    try:
        data = nids_data._cached("nsl", nids_data._raw_nsl)
    except FileNotFoundError:
        pytest.skip("nsl not downloaded")
    a = nids_data.load_tuning_stream("nsl", seed=3)[0]
    data[3], data[4] = data[3] * 0 + 7.0, data[4]
    monkeypatch.setattr(nids_data, "_cached", lambda *_: data)
    b = nids_data.load_tuning_stream("nsl", seed=3)[0]
    for x, y in zip(a, b):
        for k in x:
            np.testing.assert_array_equal(x[k][0], y[k][0])


# ---- alarm-budget mode and tree baselines ----


def test_alarm_budget_is_never_overspent():
    rng, led, spent = np.random.default_rng(0), AlarmBudget(0.05), 0.0
    for _ in range(60):
        before = led.left
        led.offset(rng.normal(size=400), rng.random(400) < 0.02)
        spent += before - led.left
        assert led.left >= 0
    assert spent <= 0.05 + 1e-12


def test_silent_specialists_keep_scores_finite():
    X, y = make_tasks(T=1, n=300)[0]  # too few flows to certify any alarm at a budget of 0.1%
    for rule in ("spend", "sidak"):
        m = SlicePath(D, h=16, rank=4, epochs=2, budget=0.001, rule=rule)
        m.fit_task(X, y)
        s = m.score(X)
        assert np.isfinite(s).all() and not (s > 0).any()
        assert evaluate(s, y)["pr"] > 0


def test_alarm_budget_holds_on_average_over_many_tasks():
    rng, T, n, m = np.random.default_rng(1), 30, 400, 4000
    rates = []
    for _ in range(60):
        mix = rng.normal(size=(T, 4))
        draw = lambda k: 0.6 * rng.normal(size=(k, 4)) @ mix.T + rng.normal(size=(k, T))
        led, cs, test, alarm = AlarmBudget(0.05), [], draw(m), np.zeros(m, bool)
        for t in range(T):
            C = draw(n)
            flagged = (C[:, :t] > np.array(cs)).any(1) if t else np.zeros(n, bool)
            cs.append(led.offset(C[:, t], flagged))
            alarm |= test[:, t] > cs[-1]
        rates.append(alarm.mean())
    assert np.mean(rates) <= 0.05 + 2 * np.std(rates, ddof=1) / np.sqrt(len(rates))


def test_withheld_groups_do_not_leak_into_training():
    rng = np.random.default_rng(2)
    base = rng.normal(size=(200, D)).round(1).astype(np.float32)
    X = np.repeat(base, rng.integers(1, 30, 200), axis=0)
    y = np.zeros(len(X), int)
    y[:50] = 1
    Xt, yt, C = withhold_groups(rng, X, y)
    rows = lambda A: {tuple(r) for r in np.round(A, 2)}
    assert len(rows(C)) == len(C)  # one representative per group
    assert not rows(C) & rows(Xt[yt == 0])
    assert (yt == 1).sum() == 50  # attacks are never withheld


def test_budget_mode_never_loses_a_detection_and_stores_at_most_200_benign_flows(tasks):
    m = SlicePath(D, h=16, rank=4, epochs=3, budget=0.05)
    X, prev, first = np.vstack([t[0] for t in tasks]), None, []
    for Xt, yt in tasks:
        m.fit_task(Xt, yt)
        now = m.score(X) > 0
        assert prev is None or not np.any(prev & ~now)
        assert m.offsets[: len(first)] == first  # earlier thresholds never move
        prev, first = now, list(m.offsets)
        assert len(m.buf) <= 200 and not m.buf.data()[1].any()
    assert m.ledger.left >= 0


def test_sidak_thresholds_tighten_and_can_lose_detections(tasks):
    m = SlicePath(D, h=16, rank=4, epochs=3, budget=0.05, rule="sidak")
    X, first, lost, prev = np.vstack([t[0] for t in tasks]), [], 0, None
    for t in tasks:
        m.fit_task(*t)
        now = m.score(X) > 0
        lost += 0 if prev is None else int((prev & ~now).sum())
        first.append(m.offsets[0])
        prev = now
    assert first == sorted(first) and first[-1] > first[0]
    assert lost > 0  # this is what the spending rule avoids


def test_sidak_rate_matches_the_target_for_independent_specialists():
    rng = np.random.default_rng(3)
    c = learners.sidak_offsets([np.sort(rng.normal(size=20000)) for _ in range(12)], 0.05)
    assert abs((rng.normal(size=(50000, 12)) > np.array(c)).any(1).mean() - 0.05) < 0.006


def test_group_calibrated_baseline_only_raises_its_threshold(tasks):
    m = GroupCalibrated(SingleHead(D, 16, "er", epochs=3), 0.05)
    for t in tasks:
        m.fit_task(*t)
        assert m.offset >= 0.0


@pytest.mark.parametrize("mode", ["replay", "joint", "spec"])
def test_boosted_trees(tasks, mode):
    m = BoostedTrees(mode, calib=("limit", 0.03), iters=20)
    for t in tasks[:2]:
        m.fit_task(*t)
    assert len(m.models) == (2 if mode == "spec" else 1)
    assert (m.buf is not None and len(m.buf) <= 200) == (mode == "replay")
    assert m.param_count() > 0
    X, y = tasks[1]
    assert evaluate(m.score(X), y)["acc"] > 0.9


def test_recall_at_fixed_false_positive_rate():
    s, y = np.arange(200.0), np.r_[np.zeros(100, int), np.ones(100, int)]
    assert benchmark.recall_at(s, y) == 1.0
    assert benchmark.recall_at(-s, y) == 0.0


def test_iot_families_match_the_published_attack_list():
    names = [a for f in nids_data.IOT_FAMILIES.values() for a in f]
    assert len(names) == len(set(names)) == 33 and len(nids_data.IOT_FAMILIES) == 7
    assert {*names, *nids_data.IOT_BENIGN} == set(download_data.IOT_SHA)
