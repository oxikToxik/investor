"""Загрузка официальных курсов НБРБ, предобработка и генерация демо-данных."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import requests

NBRB_BASE_URL = "https://api.nbrb.by/exrates"
SUPPORTED_CURRENCIES: tuple[str, ...] = ("USD", "EUR", "RUB", "CNY")
SCALE_MAP: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.0,
    "RUB": 100.0,
    "CNY": 10.0,
}


def get_currency_history(abbr: str, timeout: int = 20) -> list[tuple[int, date, date]]:
    """Возвращает отсортированный список (Cur_ID, start_date, end_date) для валюты."""
    abbr_u = abbr.upper()
    resp = requests.get(f"{NBRB_BASE_URL}/currencies", timeout=timeout)
    resp.raise_for_status()
    items = resp.json()
    segments: list[tuple[int, date, date]] = []
    for row in items:
        if str(row.get("Cur_Abbreviation", "")).upper() != abbr_u:
            continue
        cur_id = int(row["Cur_ID"])
        d_start = datetime.fromisoformat(str(row["Cur_DateStart"])[:10]).date()
        d_end = datetime.fromisoformat(str(row["Cur_DateEnd"])[:10]).date()
        segments.append((cur_id, d_start, d_end))
    segments.sort(key=lambda x: x[1])
    return segments


def _fetch_dynamics_chunk(
    cur_id: int, d_from: date, d_to: date, timeout: int = 25
) -> list[dict]:
    url = (
        f"{NBRB_BASE_URL}/rates/dynamics/{cur_id}"
        f"?startDate={d_from.isoformat()}&endDate={d_to.isoformat()}"
    )
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    return payload if isinstance(payload, list) else []


def fetch_currency_series(
    abbr: str, start_date: date, end_date: date, timeout: int = 25
) -> pd.Series:
    """Загружает ряд официального курса в BYN за 1 единицу валюты."""
    abbr_u = abbr.upper()
    scale = SCALE_MAP.get(abbr_u, 1.0)
    segments = get_currency_history(abbr_u, timeout=timeout)
    if not segments:
        raise RuntimeError(f"Не найдены сегменты Cur_ID для валюты {abbr_u}")

    records: list[tuple[pd.Timestamp, float]] = []
    for cur_id, seg_start, seg_end in segments:
        s_dt = max(start_date, seg_start)
        e_dt = min(end_date, seg_end)
        if s_dt > e_dt:
            continue
        cursor = s_dt
        while cursor <= e_dt:
            chunk_end = min(cursor + timedelta(days=360), e_dt)
            rows = _fetch_dynamics_chunk(cur_id, cursor, chunk_end, timeout=timeout)
            for item in rows:
                dt_str = str(item.get("Date", ""))[:10]
                raw_rate = item.get("Cur_OfficialRate")
                cur_scale = float(item.get("Cur_Scale") or scale)
                if dt_str and raw_rate is not None:
                    ts = pd.Timestamp(dt_str)
                    val = float(raw_rate) / cur_scale
                    records.append((ts, val))
            cursor = chunk_end + timedelta(days=1)

    if not records:
        raise RuntimeError(f"Пустая выборка по {abbr_u} за {start_date} — {end_date}")

    df = pd.DataFrame(records, columns=["Date", abbr_u]).dropna()
    df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    s = df.set_index("Date")[abbr_u].astype(float)
    return s


def load_nbrb_rates(
    currencies: Sequence[str] = SUPPORTED_CURRENCIES,
    start_date: date = date(2019, 1, 1),
    end_date: date | None = None,
) -> pd.DataFrame:
    """Формирует выровненный дневной DataFrame курсов (BYN за 1 ед. валюты)."""
    if end_date is None:
        end_date = date.today()
    cur_list = [c.upper() for c in currencies]
    series_dict: dict[str, pd.Series] = {}
    for c in cur_list:
        series_dict[c] = fetch_currency_series(c, start_date=start_date, end_date=end_date)

    combined = pd.DataFrame(series_dict).sort_index()
    full_idx = pd.date_range(start=combined.index.min(), end=combined.index.max(), freq="B")
    aligned = combined.reindex(full_idx).ffill().bfill()
    return aligned


def generate_demo_rates(
    currencies: Sequence[str] = SUPPORTED_CURRENCIES,
    n_days: int = 900,
    seed: int = 42,
) -> pd.DataFrame:
    """Автономный генератор реалистичных курсов с кластеризацией волатильности."""
    rng = np.random.default_rng(seed)
    cur_list = [c.upper() for c in currencies]
    idx = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n_days, freq="B")

    base_levels = {"USD": 3.15, "EUR": 3.42, "RUB": 0.034, "CNY": 0.44}
    daily_vol = {"USD": 0.0055, "EUR": 0.0065, "RUB": 0.0110, "CNY": 0.0060}
    daily_drift = {"USD": 0.00012, "EUR": 0.00010, "RUB": -0.00008, "CNY": 0.00011}

    m = len(cur_list)
    corr_base = np.eye(m)
    for i in range(m):
        for j in range(i + 1, m):
            ci, cj = cur_list[i], cur_list[j]
            rho = 0.65 if {ci, cj} == {"USD", "CNY"} else (0.55 if {ci, cj} == {"USD", "EUR"} else 0.25)
            corr_base[i, j] = corr_base[j, i] = rho

    chol = np.linalg.cholesky(corr_base)
    z_mat = rng.standard_normal((n_days, m)) @ chol.T

    out: dict[str, np.ndarray] = {}
    for k, cur in enumerate(cur_list):
        s0 = base_levels.get(cur, 1.0)
        sig0 = daily_vol.get(cur, 0.007)
        mu0 = daily_drift.get(cur, 0.0)
        h = np.full(n_days, sig0 ** 2)
        eps = np.zeros(n_days)
        for t in range(1, n_days):
            shock = 1.6 if (t in range(250, 275) or t in range(620, 650)) else 1.0
            h[t] = 0.08 * (sig0 ** 2) + 0.14 * (eps[t - 1] ** 2) + 0.78 * h[t - 1]
            eps[t] = np.sqrt(h[t]) * z_mat[t, k] * shock
        log_ret = mu0 + eps
        log_ret[0] = 0.0
        prices = s0 * np.exp(np.cumsum(log_ret))
        out[cur] = prices

    return pd.DataFrame(out, index=idx)


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Вычисляет дневные логарифмические доходности r_t = ln(P_t / P_{t-1})."""
    clean = prices.astype(float).replace([np.inf, -np.inf], np.nan).ffill().bfill()
    rets = np.log(clean / clean.shift(1)).dropna(how="all")
    return rets.dropna()


def normalize_prices(prices: pd.DataFrame, base: float = 100.0) -> pd.DataFrame:
    """Нормирует ряды курсов так, чтобы первое наблюдение равнялось base."""
    clean = prices.astype(float).ffill().bfill()
    first_row = clean.iloc[0].replace(0.0, np.nan)
    return clean.div(first_row, axis=1) * base


def descriptive_statistics(returns: pd.DataFrame) -> pd.DataFrame:
    """Формирует таблицу описательных статистик (в % в день для средних и волатильности)."""
    from scipy.stats import jarque_bera
    from statsmodels.stats.diagnostic import het_arch

    rows: list[dict[str, float | str]] = []
    for col in returns.columns:
        s = returns[col].dropna().astype(float)
        jb_stat, jb_p = jarque_bera(s)
        nlags = min(12, max(1, len(s) // 10))
        lm_stat, lm_p, _, _ = het_arch(s, nlags=nlags)
        rows.append(
            {
                "Валюта": col,
                "Наблюдений": int(len(s)),
                "Среднее, %/день": round(float(s.mean() * 100.0), 5),
                "Ст. откл., %/день": round(float(s.std(ddof=1) * 100.0), 5),
                "Годовая волат., %": round(float(s.std(ddof=1) * np.sqrt(252.0) * 100.0), 2),
                "Асимметрия": round(float(s.skew()), 4),
                "Эксцесс (избыт.)": round(float(s.kurtosis()), 4),
                "Жарке–Бера (p-val)": round(float(jb_p), 6),
                "ARCH-LM (p-val)": round(float(lm_p), 6),
            }
        )
    return pd.DataFrame(rows)
