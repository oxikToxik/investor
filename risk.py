"""Оценка ожидаемой доходности, ковариации (Sample, EWMA, TGARCH/GARCH+CCC) и мер риска."""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

CovMethod = Literal["sample", "ewma", "garch_ccc"]
TRADING_DAYS_PER_YEAR = 252.0


def estimate_mean_returns(
    returns: pd.DataFrame, annualize: bool = False
) -> pd.Series:
    """Оценка вектора средних доходностей."""
    mu = returns.astype(float).mean(axis=0)
    return mu * TRADING_DAYS_PER_YEAR if annualize else mu


def sample_covariance(
    returns: pd.DataFrame, annualize: bool = False
) -> pd.DataFrame:
    """Выборочная ковариационная матрица."""
    cov = returns.astype(float).cov(ddof=1)
    return cov * TRADING_DAYS_PER_YEAR if annualize else cov


def ewma_covariance(
    returns: pd.DataFrame, lam: float = 0.94, annualize: bool = False
) -> pd.DataFrame:
    """Экспоненциально взвешенная ковариационная матрица (RiskMetrics)."""
    vals = returns.astype(float).values
    cols = list(returns.columns)
    t_len, n_assets = vals.shape
    if t_len == 0:
        raise ValueError("Пустой массив доходностей для EWMA")

    centered = vals - np.mean(vals, axis=0, keepdims=True)
    sigma_t = np.cov(centered, rowvar=False, bias=False)
    if n_assets == 1:
        sigma_t = np.array([[float(np.var(centered[:, 0], ddof=1))]])

    for t in range(1, t_len):
        r_prev = centered[t - 1 : t].T
        sigma_t = lam * sigma_t + (1.0 - lam) * (r_prev @ r_prev.T)

    sigma_t = 0.5 * (sigma_t + sigma_t.T)
    if annualize:
        sigma_t = sigma_t * TRADING_DAYS_PER_YEAR
    return pd.DataFrame(sigma_t, index=cols, columns=cols)


def _fit_univariate_tgarch_or_garch(series: pd.Series) -> tuple[float, pd.Series, str]:
    """Оценивает TGARCH(1,1) (при значимом gamma редуцирует к GARCH(1,1)) на масштабированном ряде (x100)."""
    s = series.dropna().astype(float)
    fallback_vol = float(s.std(ddof=1)) if len(s) > 1 else 0.01
    if fallback_vol <= 0 or not np.isfinite(fallback_vol):
        fallback_vol = 0.01

    try:
        from arch import arch_model

        scaled = s * 100.0
        q_lo, q_hi = np.quantile(scaled, [0.005, 0.995])
        clipped = scaled.clip(lower=q_lo, upper=q_hi)

        tg_mod = arch_model(
            clipped, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="normal", rescale=False
        )
        tg_res = tg_mod.fit(disp="off", show_warning=False)

        gamma_pval = float(tg_res.pvalues.get("gamma[1]", 1.0))
        if gamma_pval < 0.05:
            fcast = tg_res.forecast(horizon=1, reindex=False)
            var_next_pct2 = float(fcast.variance.iloc[-1, 0])
            vol_next = float(np.sqrt(max(var_next_pct2, 1e-12)) / 100.0)
            std_resid = (tg_res.std_resid.dropna())
            return vol_next, std_resid, "TGARCH(1,1)"

        g_mod = arch_model(
            clipped, mean="Constant", vol="GARCH", p=1, o=0, q=1, dist="normal", rescale=False
        )
        g_res = g_mod.fit(disp="off", show_warning=False)
        fcast_g = g_res.forecast(horizon=1, reindex=False)
        var_next_pct2 = float(fcast_g.variance.iloc[-1, 0])
        vol_next = float(np.sqrt(max(var_next_pct2, 1e-12)) / 100.0)
        std_resid = (g_res.std_resid.dropna())
        return vol_next, std_resid, "GARCH(1,1)"
    except Exception:
        std_resid = s / fallback_vol
        return fallback_vol, std_resid, "Fallback-Vol"


def garch_ccc_covariance(
    returns: pd.DataFrame, annualize: bool = False
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Оценивает ковариационную матрицу Sigma_t = D_t * R * D_t (TGARCH/GARCH + CCC)."""
    cols = list(returns.columns)
    n_assets = len(cols)
    vols = np.zeros(n_assets, dtype=float)
    std_list: list[pd.Series] = []
    model_used: dict[str, str] = {}

    for i, col in enumerate(cols):
        v_next, z_s, m_name = _fit_univariate_tgarch_or_garch(returns[col])
        vols[i] = v_next
        std_list.append(z_s.rename(col))
        model_used[col] = m_name

    z_df = pd.concat(std_list, axis=1).dropna()
    if len(z_df) > 2:
        corr_mat = z_df.corr().fillna(0.0).to_numpy(copy=True)
    else:
        corr_mat = returns.corr().fillna(0.0).to_numpy(copy=True)

    np.fill_diagonal(corr_mat, 1.0)
    corr_mat = 0.5 * (corr_mat + corr_mat.T)

    d_mat = np.diag(vols)
    cov_t = d_mat @ corr_mat @ d_mat
    cov_t = 0.5 * (cov_t + cov_t.T)

    if annualize:
        cov_t = cov_t * TRADING_DAYS_PER_YEAR
    return pd.DataFrame(cov_t, index=cols, columns=cols), model_used


def estimate_covariance(
    returns: pd.DataFrame,
    method: CovMethod = "sample",
    ewma_lambda: float = 0.94,
    annualize: bool = False,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Единая точка оценки ковариационной матрицы по выбранному методу."""
    if method == "sample":
        return sample_covariance(returns, annualize=annualize), {c: "Sample" for c in returns.columns}
    if method == "ewma":
        return ewma_covariance(returns, lam=ewma_lambda, annualize=annualize), {
            c: f"EWMA(λ={ewma_lambda})" for c in returns.columns
        }
    if method == "garch_ccc":
        return garch_ccc_covariance(returns, annualize=annualize)
    raise ValueError(f"Неизвестный метод оценки ковариации: {method}")


def portfolio_return_and_vol(
    weights: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    annualize: bool = False,
) -> tuple[float, float]:
    """Возвращает (доходность, волатильность/ст.откл.) портфеля."""
    w = np.asarray(weights, dtype=float)
    ret = float(w @ np.asarray(mu, dtype=float))
    var = float(w @ np.asarray(cov, dtype=float) @ w)
    vol = float(np.sqrt(max(var, 0.0)))
    if annualize:
        ret = ret * TRADING_DAYS_PER_YEAR
        vol = vol * np.sqrt(TRADING_DAYS_PER_YEAR)
    return ret, vol


def historical_var_es(
    port_returns: pd.Series | np.ndarray,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Возвращает положительные оценки убытка (VaR_alpha, ES_alpha) по историческим доходностям."""
    arr = np.asarray(port_returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return 0.0, 0.0
    losses = -arr
    q_val = float(np.quantile(losses, confidence))
    tail = losses[losses >= q_val]
    es_val = float(np.mean(tail)) if len(tail) > 0 else q_val
    return max(q_val, 0.0), max(es_val, 0.0)
