"""Единая выгрузка всех расчётов курсового проекта в папку results/ (CSV).

Запуск (из папки проекта, с интернетом для API НБРБ):
    python export_results.py                # реальные данные НБРБ 2020-01-01 .. 2026-11-30
    python export_results.py --csv rates.csv  # использовать готовый файл курсов
Результат: папка results/ и архив results.zip — загрузите его в чат.
"""
from __future__ import annotations

import argparse
import json
import shutil
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import run_rolling_backtest
from data import SUPPORTED_CURRENCIES, compute_log_returns, load_nbrb_rates
from optimize import STRATEGY_LABELS, efficient_frontier, solve_strategy
from risk import estimate_covariance, estimate_mean_returns, historical_var_es

warnings.filterwarnings("ignore")

RF = 0.0925      # ставка рефинансирования НБРБ с 01.06.2026 (проверьте актуальность)
CAP = 0.60       # лимит доли одной валюты
WINDOW = 250
REBAL = 21
COST = 0.0005
CONF = 0.95
START, END = date(2020, 1, 1), date(2026, 11, 30)
OUT = Path("results")


def save(df: pd.DataFrame, name: str, index: bool = False) -> None:
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / name, index=index, encoding="utf-8-sig")
    print("  saved", name, df.shape)


def safe(title, fn):
    print(title)
    try:
        fn()
    except Exception as exc:  # продолжаем выгрузку остальных блоков
        print("  !! пропущено:", type(exc).__name__, exc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    if args.csv:
        prices = pd.read_csv(args.csv, index_col=0, parse_dates=True)[list(SUPPORTED_CURRENCIES)]
    else:
        prices = load_nbrb_rates(SUPPORTED_CURRENCIES, START, END)
    save(prices.rename_axis("Date").reset_index(), "rates.csv")
    rets = compute_log_returns(prices)
    meta = {"first_date": str(prices.index[0].date()), "last_date": str(prices.index[-1].date()),
            "n_prices": int(len(prices)), "n_returns": int(len(rets)), "rf": RF, "cap": CAP,
            "window": WINDOW, "rebalance": REBAL, "cost": COST, "confidence": CONF,
            "last_rates": {c: float(prices[c].iloc[-1]) for c in prices.columns}}
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))

    # 1. Описательная статистика + тесты (JB, ARCH-LM) + корреляции
    def block1():
        from data import descriptive_statistics
        save(descriptive_statistics(rets), "t21_descriptive.csv")
        save(rets.corr().round(4).rename_axis("Валюта").reset_index(), "t22_corr.csv")
    safe("[1] описательная статистика", block1)

    # 2. ADF по уровням и по доходностям, Льюнг–Бокс по квадратам доходностей
    def block2():
        from statsmodels.stats.diagnostic import acorr_ljungbox
        from statsmodels.tsa.stattools import adfuller
        rows = []
        for c in rets.columns:
            lv = adfuller(np.log(prices[c].dropna()), autolag="AIC")
            rr = adfuller(rets[c], autolag="AIC")
            lb = acorr_ljungbox(rets[c] ** 2, lags=[10], return_df=True)
            rows.append({"Валюта": c, "ADF ln(курс), stat": round(lv[0], 3), "ADF ln(курс), p": round(lv[1], 4),
                         "ADF доходность, stat": round(rr[0], 3), "ADF доходность, p": round(rr[1], 4),
                         "Льюнг–Бокс r^2 (10), stat": round(float(lb['lb_stat'].iloc[0]), 2),
                         "Льюнг–Бокс r^2 (10), p": round(float(lb['lb_pvalue'].iloc[0]), 4)})
        save(pd.DataFrame(rows), "t_unitroot.csv")
    safe("[2] ADF и Льюнг–Бокс", block2)

    # 3. Оценки GJR-GARCH(1,1): нормальное и t-распределение
    def block3():
        from arch import arch_model
        rows = []
        for c in rets.columns:
            s = rets[c] * 100.0
            for dist in ("normal", "t"):
                m = arch_model(s, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist=dist).fit(disp="off")
                p = m.params
                rows.append({"Валюта": c, "Распределение": dist, "omega": p.get("omega"), "alpha": p.get("alpha[1]"),
                             "gamma": p.get("gamma[1]"), "beta": p.get("beta[1]"),
                             "p(gamma)": m.pvalues.get("gamma[1]"), "nu": p.get("nu", np.nan),
                             "alpha+beta+gamma/2": p.get("alpha[1]") + p.get("beta[1]") + 0.5 * p.get("gamma[1]"),
                             "logL": m.loglikelihood, "AIC": m.aic, "BIC": m.bic})
        save(pd.DataFrame(rows).round(5), "t_garch_params.csv")
    safe("[3] GARCH-параметры", block3)

    # 4. Точность прогноза волатильности равновесного портфеля (горизонт 21 день)
    def block4():
        n = rets.shape[1]
        w = np.full(n, 1.0 / n)
        res = {"sample": [], "ewma": [], "garch_ccc": []}
        realized = []
        for t in range(WINDOW, len(rets) - REBAL, REBAL):
            win = rets.iloc[t - WINDOW:t]
            real = float(np.std(rets.iloc[t:t + REBAL].values @ w, ddof=1) * np.sqrt(252))
            realized.append(real)
            for m in res:
                cov, _ = estimate_covariance(win, method=m, annualize=False)
                res[m].append(float(np.sqrt(w @ cov.values @ w) * np.sqrt(252)))
        realized = np.array(realized)
        rows = []
        for m, f in res.items():
            f = np.array(f)
            rows.append({"Метод": m, "MAE, п.п.": round(float(np.mean(np.abs(f - realized)) * 100), 3),
                         "RMSE, п.п.": round(float(np.sqrt(np.mean((f - realized) ** 2)) * 100), 3),
                         "Смещение, п.п.": round(float(np.mean(f - realized) * 100), 3), "Прогнозов": len(f)})
        save(pd.DataFrame(rows), "t23_vol_forecast.csv")
        save(pd.DataFrame({"realized": realized, **{k: v for k, v in res.items()}}), "vol_forecast_series.csv")
    safe("[4] точность прогноза волатильности", block4)

    # 5. Оптимальные портфели на последнем окне, чувствительность к лимиту c, граница
    def block5():
        win = rets.iloc[-WINDOW:]
        mu = estimate_mean_returns(win)
        cov, _ = estimate_covariance(win, method="sample")
        rows = []
        for cap in (0.40, 0.60, 1.00):
            for st in STRATEGY_LABELS:
                w = solve_strategy(st, returns=win, mu=mu, cov=cov, rf_daily=RF / 252, max_weight=cap, confidence=CONF)
                ret = float(w @ mu.values) * 252
                vol = float(np.sqrt(w @ cov.values @ w) * np.sqrt(252))
                pr = win.values @ w
                var, es = historical_var_es(pr, CONF)
                row = {"Лимит c": cap, "Стратегия": STRATEGY_LABELS[st]}
                row.update({f"{c}, %": round(float(x) * 100, 1) for c, x in zip(win.columns, w)})
                row.update({"Доход., % год.": round(ret * 100, 2), "Волат., % год.": round(vol * 100, 2),
                            "Шарп": round((ret - RF) / vol, 3), "VaR95, %": round(var * 100, 3), "ES95, %": round(es * 100, 3)})
                rows.append(row)
        save(pd.DataFrame(rows), "t24_portfolios.csv")
        save(efficient_frontier(mu, cov, CAP, 30), "frontier.csv")
        # для рисунка: отдельные валюты (риск/доходность на окне)
        ind = pd.DataFrame({"Валюта": win.columns, "Доход., % год.": (mu * 252 * 100).round(2).values,
                            "Волат., % год.": (win.std() * np.sqrt(252) * 100).round(2).values})
        save(ind, "frontier_assets.csv")
    safe("[5] портфели и граница", block5)

    # 6. Бэктест (три метода ковариации)
    def block6():
        for m in ("sample", "ewma", "garch_ccc"):
            print("  backtest", m)
            r = run_rolling_backtest(rets, window=WINDOW, rebalance_days=REBAL, cost_rate=COST, cov_method=m,
                                     max_weight=CAP, rf_annual=RF, confidence=CONF)
            save(r["metrics_df"], f"t26_backtest_{m}.csv")
            save(r["var_tests_df"], f"t27_vartests_{m}.csv")
            if m == "sample":
                save(r["equity_df"].rename_axis("Date").reset_index(), "equity_sample.csv")
                for k, v in r["weights_history"].items():
                    save(v.reset_index(), f"weights_{k}.csv")
    safe("[6] бэктест", block6)

    shutil.make_archive("results", "zip", OUT)
    print("\nГОТОВО: results.zip — загрузите его в чат.")


if __name__ == "__main__":
    main()
