"""Invariants the paper relies on. Synthetic data only; run with `pytest tests`."""

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import benchmark
import nids_data
from benchmark import AFB_GRID, MAX_PARAMS, METHODS, ablations, build, configs, evaluate
from fb_nsla_real import binary_pr_auc
from learners import AFBNSLA, SingleHead, SlicePath, fpr_offset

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


def test_split_keeps_near_duplicates_together():
    X = np.repeat(np.random.default_rng(0).integers(10, 99, size=(2000, 4)) * 1.0, 3, axis=0)
    X *= 1 + np.tile([0.0, 1e-4, -1e-4], 2000)[:, None]
    u = nids_data._side(nids_data._near_key(X), 0, 1).reshape(-1, 3)
    assert np.all(u == u[:, :1])
    assert abs((u[:, 0] < 0.2).mean() - 0.2) < 0.04
    assert not np.array_equal(u, nids_data._side(nids_data._near_key(X), 1, 1).reshape(-1, 3))


DATASETS = {"nsl": 52, "unsw": 39, "cic": 78, "ton": 36, "cic18": 78}


@pytest.mark.parametrize("data", DATASETS)
def test_streams_have_no_leakage(data):
    try:
        tasks, d = nids_data.load_stream(data, seed=0, cic_cap=20_000)
        tuning, _ = nids_data.load_tuning_stream(data, seed=0, cap=20_000)
    except FileNotFoundError:
        pytest.skip(f"{data} not downloaded")
    assert d == DATASETS[data] and len(tasks) == len(tuning) == 4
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
