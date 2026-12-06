"""Оптимизация валютного портфеля: MinVar, MaxSharpe, RiskParity, MinCVaR, Markowitz и тесты VaR."""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize
from scipy.stats import chi2

StrategyName = Literal["equal", "min_var", "max_sharpe", "risk_parity", "min_cvar"]

STRATEGY_LABELS: dict[str, str] = {
    "equal": "Равные веса",
    "min_var": "Минимум дисперсии",
    "max_sharpe": "Максимум Шарпа",
    "risk_parity": "Risk Parity",
    "min_cvar": "Минимум CVaR",
}


def _effective_cap(n_assets: int, max_weight: float) -> float:
    """Гарантирует допустимость задачи при ограничении max_weight."""
    min_feasible = 1.0 / max(n_assets, 1)
    return float(max(min(max_weight, 1.0), min_feasible + 1e-9)) if max_weight < 1.0 else 1.0


def _bounds_and_constraints(n_assets: int, max_weight: float) -> tuple[list[tuple[float, float]], list[dict]]:
    cap = _effective_cap(n_assets, max_weight)
    bounds = [(0.0, cap) for _ in range(n_assets)]
    cons = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    return bounds, cons


def _initial_weights(n_assets: int, max_weight: float) -> np.ndarray:
    cap = _effective_cap(n_assets, max_weight)
    w0 = np.full(n_assets, 1.0 / n_assets, dtype=float)
    w0 = np.clip(w0, 0.0, cap)
    s = float(np.sum(w0))
    return w0 / s if s > 0 else np.full(n_assets, 1.0 / n_assets)


def equal_weights(n_assets: int) -> np.ndarray:
    """Равные доли 1/n."""
    return np.full(n_assets, 1.0 / n_assets, dtype=float)


def optimize_min_variance(
    cov: np.ndarray,
    max_weight: float = 0.6,
    target_return: float | None = None,
    mu: np.ndarray | None = None,
) -> np.ndarray:
    """Минимизация дисперсии портфеля (опционально с целевой доходностью w^T mu >= target_return)."""
    cov_m = np.asarray(cov, dtype=float)
    n = cov_m.shape[0]
    bounds, cons = _bounds_and_constraints(n, max_weight)
    if target_return is not None and mu is not None:
        mu_v = np.asarray(mu, dtype=float)
        cons.append({"type": "ineq", "fun": lambda w, m=mu_v, tr=float(target_return): float(w @ m - tr)})

    w0 = _initial_weights(n, max_weight)
    # масштабирование целевой функции: дневные дисперсии ~1e-5, что мешает сходимости SLSQP
    scale = float(np.mean(np.diag(cov_m))) or 1.0
    cov_s = cov_m / scale
    res = minimize(
        lambda w: float(w @ cov_s @ w),
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    w_opt = res.x if res.success and res.x is not None else w0
    w_opt = np.clip(w_opt, 0.0, _effective_cap(n, max_weight))
    return w_opt / float(np.sum(w_opt))


def optimize_max_sharpe(
    mu: np.ndarray,
    cov: np.ndarray,
    rf_daily: float = 0.0,
    max_weight: float = 0.6,
) -> np.ndarray:
    """Максимизация коэффициента Шарпа."""
    mu_v = np.asarray(mu, dtype=float)
    cov_m = np.asarray(cov, dtype=float)
    n = len(mu_v)
    bounds, cons = _bounds_and_constraints(n, max_weight)
    w0 = _initial_weights(n, max_weight)

    def neg_sharpe(w: np.ndarray) -> float:
        ex_ret = float(w @ mu_v - rf_daily)
        vol = float(np.sqrt(max(float(w @ cov_m @ w), 1e-16)))
        return -(ex_ret / vol)

    res = minimize(
        neg_sharpe,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"ftol": 1e-11, "maxiter": 500},
    )
    if not res.success or res.x is None:
        return optimize_min_variance(cov_m, max_weight=max_weight)
    w_opt = np.clip(res.x, 0.0, _effective_cap(n, max_weight))
    return w_opt / float(np.sum(w_opt))


def _erc_weights(cov_s: np.ndarray, iters: int = 200) -> np.ndarray:
    """Точное решение ERC без ограничений на доли: min 0.5 y'Sy - (1/n) sum ln y (выпуклая задача, метод Ньютона)."""
    n = cov_s.shape[0]
    y = np.full(n, 1.0 / n)
    for _ in range(iters):
        grad = cov_s @ y - (1.0 / n) / y
        hess = cov_s + np.diag((1.0 / n) / y ** 2)
        step = np.linalg.solve(hess, grad)
        t = 1.0
        while np.any(y - t * step <= 0.0):
            t *= 0.5
        y = y - t * step
        if np.max(np.abs(grad)) < 1e-12:
            break
    return y / float(np.sum(y))


def _cap_and_redistribute(w: np.ndarray, cap: float) -> np.ndarray:
    """Срезает доли выше лимита и пропорционально перераспределяет избыток."""
    w = np.asarray(w, dtype=float).copy()
    for _ in range(len(w) + 1):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = float(np.sum(w[over] - cap))
        w[over] = cap
        free = ~over & (w < cap - 1e-12)
        if not free.any():
            break
        w[free] += excess * w[free] / float(np.sum(w[free]))
    return w / float(np.sum(w))


def optimize_risk_parity(
    cov: np.ndarray,
    max_weight: float = 0.6,
) -> np.ndarray:
    """Стратегия равного вклада активов в общий риск (Equal Risk Contribution).

    1) Точное ERC-решение находится как решение выпуклой задачи (единственное, не зависит
       от версии решателя). Если оно удовлетворяет лимиту c, оно и возвращается.
    2) Если лимит активен, равенство вкладов недостижимо: доли выше лимита срезаются, а затем
       локально минимизируется сумма квадратов отклонений относительных вкладов в риск от 1/N
       (SLSQP из детерминированной стартовой точки). Решение непрерывно зависит от данных.
    """
    cov_m = np.asarray(cov, dtype=float)
    n = cov_m.shape[0]
    cap = _effective_cap(n, max_weight)
    scale = float(np.mean(np.diag(cov_m))) or 1.0
    cov_s = cov_m / scale

    w_erc = _erc_weights(cov_s)
    if float(np.max(w_erc)) <= cap + 1e-9:
        return w_erc

    w_start = _cap_and_redistribute(w_erc, cap)

    def rc_dispersion(w: np.ndarray) -> float:
        port_var = max(float(w @ cov_s @ w), 1e-16)
        rc_rel = w * (cov_s @ w) / port_var
        return float(np.sum((rc_rel - 1.0 / n) ** 2)) * 100.0

    res = minimize(
        rc_dispersion,
        w_start,
        method="SLSQP",
        bounds=[(0.0, cap)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-14, "maxiter": 2000},
    )
    w = res.x
    ok = (
        w is not None
        and np.all(np.isfinite(w))
        and abs(float(np.sum(w)) - 1.0) < 1e-8
        and np.all(w >= -1e-9)
        and np.all(w <= cap + 1e-9)
        and rc_dispersion(w) <= rc_dispersion(w_start) + 1e-12
    )
    w_out = np.clip(w, 0.0, cap) if ok else w_start
    return w_out / float(np.sum(w_out))


def optimize_min_cvar(
    returns: pd.DataFrame | np.ndarray,
    confidence: float = 0.95,
    max_weight: float = 0.6,
) -> np.ndarray:
    """Минимизация CVaR_alpha методом линейного программирования (Rockafellar-Uryasev)."""
    r_mat = np.asarray(returns, dtype=float)
    if r_mat.ndim != 2 or r_mat.shape[0] == 0:
        raise ValueError("Некорректная матрица сценариев доходностей для CVaR")

    t_scen, n = r_mat.shape
    alpha = float(confidence)
    tail_prob = max(1.0 - alpha, 1e-4)
    cap = _effective_cap(n, max_weight)

    # Переменные x = [w_0..w_{n-1}, z, u_0..u_{t_scen-1}]
    # Всего n + 1 + t_scen переменных
    n_vars = n + 1 + t_scen
    c_obj = np.zeros(n_vars, dtype=float)
    c_obj[n] = 1.0
    c_obj[n + 1 :] = 1.0 / (tail_prob * t_scen)

    # Неравенства: -r_t^T w - z - u_t <= 0  =>  [-r_t, -1, -I_t] x <= 0
    a_ub = np.zeros((t_scen, n_vars), dtype=float)
    a_ub[:, :n] = -r_mat
    a_ub[:, n] = -1.0
    a_ub[:, n + 1 :] = -np.eye(t_scen)
    b_ub = np.zeros(t_scen, dtype=float)

    # Равенство: sum(w_i) = 1
    a_eq = np.zeros((1, n_vars), dtype=float)
    a_eq[0, :n] = 1.0
    b_eq = np.array([1.0], dtype=float)

    var_bounds: list[tuple[float | None, float | None]] = []
    for _ in range(n):
        var_bounds.append((0.0, cap))
    var_bounds.append((None, None))  # z (VaR)
    for _ in range(t_scen):
        var_bounds.append((0.0, None))  # u_t >= 0

    res = linprog(c_obj, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=var_bounds, method="highs")
    if not res.success or res.x is None:
        return equal_weights(n)
    w_opt = np.clip(res.x[:n], 0.0, cap)
    s = float(np.sum(w_opt))
    return w_opt / s if s > 0 else equal_weights(n)


def solve_strategy(
    strategy: StrategyName,
    returns: pd.DataFrame,
    mu: pd.Series,
    cov: pd.DataFrame,
    rf_daily: float = 0.0,
    max_weight: float = 0.6,
    confidence: float = 0.95,
) -> np.ndarray:
    """Вычисляет вектор весов для выбранной стратегии."""
    n = returns.shape[1]
    if strategy == "equal":
        return equal_weights(n)
    if strategy == "min_var":
        return optimize_min_variance(cov.values, max_weight=max_weight)
    if strategy == "max_sharpe":
        return optimize_max_sharpe(mu.values, cov.values, rf_daily=rf_daily, max_weight=max_weight)
    if strategy == "risk_parity":
        return optimize_risk_parity(cov.values, max_weight=max_weight)
    if strategy == "min_cvar":
        return optimize_min_cvar(returns.values, confidence=confidence, max_weight=max_weight)
    raise ValueError(f"Неизвестная стратегия: {strategy}")


def _min_var_for_target(
    cov_s: np.ndarray, mu_d: np.ndarray, target: float, cap: float, w_start: np.ndarray
) -> np.ndarray | None:
    """Минимум дисперсии при w'mu = target; None, если решение не найдено."""
    n = len(mu_d)
    cons = [
        {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        {"type": "eq", "fun": lambda w: float(w @ mu_d - target) * 1e3},
    ]
    res = minimize(
        lambda w: float(w @ cov_s @ w),
        w_start,
        method="SLSQP",
        bounds=[(0.0, cap)] * n,
        constraints=cons,
        options={"ftol": 1e-13, "maxiter": 1000},
    )
    if res.x is None:
        return None
    w = np.clip(res.x, 0.0, cap)
    if abs(float(np.sum(w)) - 1.0) > 1e-6 or abs(float(w @ mu_d) - target) > 1e-7:
        return None
    return w / float(np.sum(w))


def efficient_frontier(
    mu: pd.Series,
    cov: pd.DataFrame,
    max_weight: float = 0.6,
    n_points: int = 25,
) -> pd.DataFrame:
    """Строит эффективную границу Марковица (верхняя ветвь от портфеля минимума дисперсии).

    Границы целевой доходности вычисляются из допустимого множества (линейная программа),
    недостижимые точки отбрасываются, ряд сортируется по риску и очищается от доминируемых точек.
    """
    mu_d = mu.values.astype(float)
    cov_m = cov.values.astype(float)
    cols = list(mu.index)
    n = len(cols)
    cap = _effective_cap(n, max_weight)
    scale = float(np.mean(np.diag(cov_m))) or 1.0
    cov_s = cov_m / scale

    w_gmv = optimize_min_variance(cov_m, max_weight=max_weight)
    ret_lo = float(w_gmv @ mu_d)
    lp = linprog(-mu_d, A_eq=np.ones((1, n)), b_eq=[1.0], bounds=[(0.0, cap)] * n, method="highs")
    ret_hi = float(-lp.fun) if lp.success else float(np.max(mu_d))
    targets = np.linspace(ret_lo, ret_hi, n_points)

    rows: list[dict[str, float]] = []
    w_prev = w_gmv
    for tr in targets:
        w = _min_var_for_target(cov_s, mu_d, float(tr), cap, w_prev)
        if w is None:
            continue
        w_prev = w
        rows.append(
            {
                "ret": float(w @ mu_d) * 252.0,
                "vol": float(np.sqrt(max(float(w @ cov_m @ w), 0.0)) * np.sqrt(252.0)),
                "w": w,
            }
        )
    if not rows:
        return pd.DataFrame()
    rows.sort(key=lambda r: r["ret"])
    clean: list[dict] = []
    best_vol = -np.inf
    for r in rows:  # эффективная граница: риск не убывает с ростом доходности
        if r["vol"] >= best_vol - 1e-9:
            clean.append(r)
            best_vol = r["vol"]
    out = []
    for r in clean:
        row = {
            "Доходность, % год.": round(r["ret"] * 100.0, 2),
            "Волатильность, % год.": round(r["vol"] * 100.0, 2),
        }
        for k, c in enumerate(cols):
            row[f"{c}, %"] = round(float(r["w"][k] * 100.0), 1)
        out.append(row)
    return pd.DataFrame(out)


def kupiec_test(exceedances: np.ndarray | pd.Series, confidence: float = 0.95) -> dict[str, float | bool]:
    """Тест безусловного покрытия Купика (LR_uc)."""
    exc = np.asarray(exceedances, dtype=int)
    t_obs = int(len(exc))
    if t_obs == 0:
        return {"x": 0, "T": 0, "p_hat": 0.0, "lr_uc": 0.0, "p_value": 1.0, "adequate": True}

    x = int(np.sum(exc))
    p = max(min(1.0 - float(confidence), 1.0 - 1e-9), 1e-9)
    p_hat = x / t_obs

    if x == 0:
        lr_uc = -2.0 * t_obs * np.log(1.0 - p)
    elif x == t_obs:
        lr_uc = -2.0 * t_obs * np.log(p)
    else:
        num = ((1.0 - p) ** (t_obs - x)) * (p ** x)
        den = ((1.0 - p_hat) ** (t_obs - x)) * (p_hat ** x)
        lr_uc = max(-2.0 * np.log(max(num / max(den, 1e-300), 1e-300)), 0.0)

    pval = float(1.0 - chi2.cdf(lr_uc, df=1))
    return {
        "x": x,
        "T": t_obs,
        "p_hat": round(p_hat * 100.0, 2),
        "lr_uc": round(float(lr_uc), 4),
        "p_value": round(pval, 4),
        "adequate": bool(pval > 0.05),
    }


def christoffersen_independence_test(exceedances: np.ndarray | pd.Series) -> dict[str, float | bool]:
    """Тест независимости пробоев VaR Христофферсена (LR_ind)."""
    exc = np.asarray(exceedances, dtype=int)
    if len(exc) < 2:
        return {"lr_ind": 0.0, "p_value": 1.0, "adequate": True}

    prev = exc[:-1]
    curr = exc[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))

    denom0 = n00 + n01
    denom1 = n10 + n11
    total = denom0 + denom1
    if total == 0 or (n01 + n11) == 0:
        return {"lr_ind": 0.0, "p_value": 1.0, "adequate": True}

    pi = (n01 + n11) / total
    pi0 = (n01 / denom0) if denom0 > 0 else 0.0
    pi1 = (n11 / denom1) if denom1 > 0 else 0.0

    def _safe_term(count: int, prob: float) -> float:
        if count == 0:
            return 0.0
        p_clip = min(max(prob, 1e-12), 1.0 - 1e-12)
        return count * np.log(p_clip)

    log_l0 = _safe_term(n00 + n10, 1.0 - pi) + _safe_term(n01 + n11, pi)
    log_l1 = (
        _safe_term(n00, 1.0 - pi0)
        + _safe_term(n01, pi0)
        + _safe_term(n10, 1.0 - pi1)
        + _safe_term(n11, pi1)
    )
    lr_ind = max(-2.0 * (log_l0 - log_l1), 0.0)
    pval = float(1.0 - chi2.cdf(lr_ind, df=1))
    return {
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "lr_ind": round(float(lr_ind), 4),
        "p_value": round(pval, 4),
        "adequate": bool(pval > 0.05),
    }
