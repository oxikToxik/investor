"""Скользящий бэктестинг портфельных стратегий и оценка качества риска."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from optimize import (
    STRATEGY_LABELS,
    StrategyName,
    christoffersen_independence_test,
    kupiec_test,
    solve_strategy,
)
from risk import CovMethod, estimate_covariance, estimate_mean_returns, historical_var_es


def _max_drawdown(equity: np.ndarray) -> float:
    if len(equity) == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / np.where(peak > 0, peak, 1.0)
    return float(abs(np.min(dd)))


def run_rolling_backtest(
    returns: pd.DataFrame,
    strategies: Sequence[StrategyName] = ("equal", "min_var", "max_sharpe", "risk_parity", "min_cvar"),
    window: int = 250,
    rebalance_days: int = 21,
    cost_rate: float = 0.0005,
    cov_method: CovMethod = "sample",
    ewma_lambda: float = 0.94,
    max_weight: float = 0.6,
    rf_annual: float = 0.08,
    confidence: float = 0.95,
) -> dict[str, object]:
    """Выполняет walk-forward бэктестинг на скользящем окне с учётом трансакционных издержек."""
    n_obs, n_assets = returns.shape
    if n_obs <= window + 5:
        raise ValueError(
            f"Недостаточно наблюдений ({n_obs}) для окна {window}. Увеличьте период или уменьшите окно."
        )

    rf_daily = rf_annual / 252.0
    idx_eval = returns.index[window:]
    ret_eval = returns.iloc[window:].values
    cols = list(returns.columns)

    equity_curves: dict[str, pd.Series] = {}
    weights_history: dict[str, pd.DataFrame] = {}
    metrics_rows: list[dict[str, float | str]] = []
    var_test_rows: list[dict[str, float | str]] = []

    for strat in strategies:
        w_curr = np.full(n_assets, 1.0 / n_assets, dtype=float)
        eq = 1.0
        eq_list: list[float] = []
        port_ret_list: list[float] = []
        var_series_list: list[float] = []
        turnover_list: list[float] = []
        w_records: list[dict[str, float]] = []

        for step in range(len(idx_eval)):
            abs_t = window + step
            if step % rebalance_days == 0:
                win_df = returns.iloc[abs_t - window : abs_t]
                mu_hat = estimate_mean_returns(win_df, annualize=False)
                cov_hat, _ = estimate_covariance(
                    win_df, method=cov_method, ewma_lambda=ewma_lambda, annualize=False
                )
                w_target = solve_strategy(
                    strat,
                    returns=win_df,
                    mu=mu_hat,
                    cov=cov_hat,
                    rf_daily=rf_daily,
                    max_weight=max_weight,
                    confidence=confidence,
                )
                turnover = float(np.sum(np.abs(w_target - w_curr)))
                cost = float(cost_rate) * turnover
                w_curr = w_target
            else:
                turnover = 0.0
                cost = 0.0

            win_df_var = returns.iloc[max(0, abs_t - window) : abs_t]
            hist_port_r = win_df_var.values @ w_curr
            var_day, _ = historical_var_es(hist_port_r, confidence=confidence)

            day_r = float(ret_eval[step] @ w_curr) - cost
            eq = eq * max(1.0 + day_r, 1e-6)
            eq_list.append(eq)
            port_ret_list.append(day_r)
            var_series_list.append(var_day)
            turnover_list.append(turnover)

            rec = {"Дата": idx_eval[step]}
            for j, c_name in enumerate(cols):
                rec[c_name] = round(float(w_curr[j] * 100.0), 2)
            w_records.append(rec)

        eq_s = pd.Series(eq_list, index=idx_eval, name=STRATEGY_LABELS.get(strat, strat))
        r_arr = np.asarray(port_ret_list, dtype=float)
        var_arr = np.asarray(var_series_list, dtype=float)
        _, es_day = historical_var_es(r_arr, confidence=confidence)

        ann_ret = float(np.mean(r_arr) * 252.0)
        ann_vol = float(np.std(r_arr, ddof=1) * np.sqrt(252.0))
        sharpe = float((ann_ret - rf_annual) / ann_vol) if ann_vol > 1e-12 else 0.0
        mdd = _max_drawdown(np.asarray(eq_list, dtype=float))
        mean_var_pct = float(np.mean(var_arr) * 100.0)
        mean_es_pct = float(es_day * 100.0)
        total_turnover = float(np.sum(turnover_list))

        equity_curves[strat] = eq_s
        weights_history[strat] = pd.DataFrame(w_records).set_index("Дата")

        metrics_rows.append(
            {
                "Стратегия": STRATEGY_LABELS.get(strat, strat),
                "Доход., % год.": round(ann_ret * 100.0, 2),
                "Волат., % год.": round(ann_vol * 100.0, 2),
                "Шарп": round(sharpe, 3),
                "Просадка, %": round(mdd * 100.0, 2),
                f"VaR {int(confidence*100)}%, %": round(mean_var_pct, 3),
                f"ES {int(confidence*100)}%, %": round(mean_es_pct, 3),
                "Оборот": round(total_turnover, 2),
            }
        )

        exceed = (-r_arr > var_arr).astype(int)
        k_res = kupiec_test(exceed, confidence=confidence)
        c_res = christoffersen_independence_test(exceed)
        both_ok = bool(k_res["adequate"]) and bool(c_res["adequate"])
        var_test_rows.append(
            {
                "Стратегия": STRATEGY_LABELS.get(strat, strat),
                "Пробоев (x)": int(k_res["x"]),
                "Доля, %": float(k_res["p_hat"]),
                "LR_uc": float(k_res["lr_uc"]),
                "p-val (Купик)": float(k_res["p_value"]),
                "LR_ind": float(c_res["lr_ind"]),
                "p-val (Христофферсен)": float(c_res["p_value"]),
                "Вывод (5%)": "Адекватна" if both_ok else "Отвергается",
            }
        )

    return {
        "equity_df": pd.DataFrame(equity_curves),
        "metrics_df": pd.DataFrame(metrics_rows),
        "var_tests_df": pd.DataFrame(var_test_rows),
        "weights_history": weights_history,
    }
