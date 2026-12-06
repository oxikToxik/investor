"""Автотесты ядра оптимизации, ковариации и бэктеста валютного портфеля."""
from __future__ import annotations

import numpy as np
import pytest

from backtest import run_rolling_backtest
from data import compute_log_returns, generate_demo_rates
from optimize import (
    christoffersen_independence_test,
    efficient_frontier,
    kupiec_test,
    solve_strategy,
)
from risk import estimate_covariance, estimate_mean_returns


@pytest.fixture
def demo_returns():
    prices = generate_demo_rates(currencies=("USD", "EUR", "RUB", "CNY"), n_days=420, seed=123)
    return compute_log_returns(prices)


def test_weights_constraints_all_strategies(demo_returns):
    win = demo_returns.iloc[-200:]
    mu = estimate_mean_returns(win)
    cov, _ = estimate_covariance(win, method="ewma")
    cap = 0.6

    for strat in ("equal", "min_var", "max_sharpe", "risk_parity", "min_cvar"):
        w = solve_strategy(strat, returns=win, mu=mu, cov=cov, rf_daily=0.0003, max_weight=cap)
        assert len(w) == win.shape[1]
        assert np.all(w >= -1e-9)
        assert np.all(w <= cap + 1e-6)
        assert pytest.approx(float(np.sum(w)), abs=1e-6) == 1.0


def test_efficient_frontier_non_empty(demo_returns):
    win = demo_returns.iloc[-200:]
    mu = estimate_mean_returns(win)
    cov, _ = estimate_covariance(win, method="sample")
    ef = efficient_frontier(mu, cov, max_weight=0.6, n_points=10)
    assert len(ef) >= 3
    assert (ef["Волатильность, % год."] >= 0.0).all()
    # эффективная граница: риск не убывает с ростом доходности
    assert (ef["Волатильность, % год."].diff().dropna() >= -1e-9).all()
    assert (ef["Доходность, % год."].diff().dropna() > 0.0).all()


def test_risk_parity_equal_risk_contributions(demo_returns):
    win = demo_returns.iloc[-200:]
    cov, _ = estimate_covariance(win, method="sample")
    w = solve_strategy("risk_parity", returns=win, mu=estimate_mean_returns(win), cov=cov,
                       rf_daily=0.0, max_weight=1.0)
    c = cov.values
    rc = w * (c @ w) / float(w @ c @ w)
    assert np.allclose(rc, 0.25, atol=1e-3)


def test_rolling_backtest_and_var_tests(demo_returns):
    res = run_rolling_backtest(
        returns=demo_returns,
        strategies=("equal", "min_var", "risk_parity", "min_cvar"),
        window=120,
        rebalance_days=21,
        cost_rate=0.0005,
        cov_method="sample",
        max_weight=0.6,
    )
    metrics_df = res["metrics_df"]
    var_tests_df = res["var_tests_df"]
    assert len(metrics_df) == 4
    assert len(var_tests_df) == 4
    assert (metrics_df["Волат., % год."] > 0).all()


def test_kupiec_and_christoffersen_functions():
    rng = np.random.default_rng(7)
    exc = rng.binomial(1, 0.05, size=250)
    k = kupiec_test(exc, confidence=0.95)
    c = christoffersen_independence_test(exc)
    assert 0.0 <= k["p_value"] <= 1.0
    assert 0.0 <= c["p_value"] <= 1.0
