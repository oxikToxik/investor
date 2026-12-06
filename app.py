"""Веб-приложение Streamlit для оптимизации валютного портфеля инвестора (BYN)."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backtest import run_rolling_backtest
from data import (
    SUPPORTED_CURRENCIES,
    compute_log_returns,
    descriptive_statistics,
    generate_demo_rates,
    load_nbrb_rates,
    normalize_prices,
)
from optimize import STRATEGY_LABELS, StrategyName, efficient_frontier, solve_strategy
from risk import CovMethod, estimate_covariance, estimate_mean_returns, historical_var_es, portfolio_return_and_vol

st.set_page_config(
    page_title="Оптимизация валютного портфеля (НБРБ)",
    page_icon="💹",
    layout="wide",
)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_nbrb(currencies: tuple[str, ...], start_dt: date, end_dt: date) -> pd.DataFrame:
    return load_nbrb_rates(currencies=currencies, start_date=start_dt, end_date=end_dt)


def main() -> None:
    st.title("Оптимизация валютного портфеля инвестора (BYN)")
    st.caption(
        "Официальные курсы НБРБ (USD, EUR, RUB, CNY), оценка ковариации (Sample, EWMA, TGARCH/GARCH+CCC), "
        "оптимизация и walk-forward бэктестинг."
    )

    with st.sidebar:
        st.header("Параметры расчёта")
        source_mode = st.radio(
            "Источник данных",
            options=["API НБРБ (реальные курсы)", "Демо-данные (автономно)"],
            index=0,
        )
        selected_currencies = st.multiselect(
            "Валюты портфеля (мин. 2)",
            options=list(SUPPORTED_CURRENCIES),
            default=list(SUPPORTED_CURRENCIES),
        )
        if len(selected_currencies) < 2:
            st.error("Выберите минимум две валюты для формирования портфеля.")
            st.stop()

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            start_dt = st.date_input("Начало", value=date(2020, 1, 1))
        with col_d2:
            end_dt = st.date_input("Конец", value=date.today())

        cov_method_label = st.selectbox(
            "Метод оценки ковариации Σ",
            options=["Выборочная", "EWMA (λ = 0.94)", "TGARCH/GARCH + CCC"],
            index=1,
        )
        cov_map: dict[str, CovMethod] = {
            "Выборочная": "sample",
            "EWMA (λ = 0.94)": "ewma",
            "TGARCH/GARCH + CCC": "garch_ccc",
        }
        cov_method = cov_map[cov_method_label]

        max_weight = st.slider("Макс. доля актива (c)", min_value=0.25, max_value=1.0, value=0.60, step=0.05)
        rf_annual = st.number_input("Безрисковая ставка (BYN), % год.", min_value=0.0, max_value=30.0, value=9.25, step=0.25) / 100.0
        confidence = st.selectbox("Уровень доверия VaR / CVaR", options=[0.95, 0.99], index=0)
        invest_byn = st.number_input("Сумма инвестиций, BYN", min_value=100.0, value=10000.0, step=500.0)

    try:
        if source_mode.startswith("API"):
            with st.spinner("Загрузка официальных курсов с API НБРБ..."):
                prices = _cached_nbrb(tuple(selected_currencies), start_dt, end_dt)
        else:
            prices = generate_demo_rates(currencies=selected_currencies, n_days=900, seed=42)
    except Exception as exc:
        st.warning(f"Не удалось получить данные из API НБРБ ({exc}). Переключитесь на демо-данные или проверьте сеть.")
        prices = generate_demo_rates(currencies=selected_currencies, n_days=900, seed=42)

    returns = compute_log_returns(prices)
    if len(returns) < 60:
        st.error("Слишком короткий ряд доходностей для корректного анализа (нужно не менее 60 наблюдений).")
        st.stop()

    win_recent = min(250, len(returns))
    recent_returns = returns.iloc[-win_recent:]
    mu_daily = estimate_mean_returns(recent_returns, annualize=False)
    cov_daily, vol_models = estimate_covariance(recent_returns, method=cov_method, ewma_lambda=0.94, annualize=False)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Данные", "Оптимальный портфель", "Эффективная граница", "Бэктест"]
    )

    with tab1:
        st.subheader("Динамика курсов и описательная статистика")
        norm_df = normalize_prices(prices, base=100.0)
        fig_norm = go.Figure()
        for col in norm_df.columns:
            fig_norm.add_trace(go.Scatter(x=norm_df.index, y=norm_df[col], mode="lines", name=col))
        fig_norm.update_layout(
            title="Нормированная динамика официальных курсов (начало периода = 100)",
            xaxis_title="Дата",
            yaxis_title="Индекс (база = 100)",
            height=400,
        )
        st.plotly_chart(fig_norm, use_container_width=True)

        c1, c2 = st.columns([1.4, 1.0])
        with c1:
            st.markdown("**Таблица 2.1 — Описательные статистики дневных логдоходностей**")
            st.dataframe(descriptive_statistics(returns), use_container_width=True, hide_index=True)
        with c2:
            st.markdown("**Таблица 2.2 — Корреляции дневных доходностей**")
            st.dataframe(returns.corr().round(4), use_container_width=True)

        if cov_method == "garch_ccc":
            st.info("Спецификации волатильности по валютам: " + ", ".join(f"{k}: {v}" for k, v in vol_models.items()))

    with tab2:
        st.subheader(f"Структура оптимального портфеля (окно оценки: {win_recent} дн.)")
        strat_choice = st.selectbox(
            "Критерий оптимизации",
            options=["min_var", "max_sharpe", "risk_parity", "min_cvar", "equal"],
            format_func=lambda s: STRATEGY_LABELS[s],
            index=1,
        )
        w_opt = solve_strategy(
            strat_choice,
            returns=recent_returns,
            mu=mu_daily,
            cov=cov_daily,
            rf_daily=rf_annual / 252.0,
            max_weight=max_weight,
            confidence=confidence,
        )
        ann_ret, ann_vol = portfolio_return_and_vol(w_opt, mu_daily.values, cov_daily.values, annualize=True)
        sharpe_val = (ann_ret - rf_annual) / ann_vol if ann_vol > 1e-12 else 0.0
        hist_p_ret = recent_returns.values @ w_opt
        var_d, es_d = historical_var_es(hist_p_ret, confidence=confidence)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Ожидаемая доходность, % год.", f"{ann_ret * 100:.2f}%")
        m2.metric("Волатильность, % год.", f"{ann_vol * 100:.2f}%")
        m3.metric("Коэффициент Шарпа", f"{sharpe_val:.2f}")
        m4.metric(f"Дневной VaR ({int(confidence*100)}%), BYN", f"{var_d * invest_byn:.2f} BYN")

        st.caption(
            f"Оценка ожидаемых потерь ES ({int(confidence*100)}%): {es_d * 100:.3f}% в день "
            f"({es_d * invest_byn:.2f} BYN на портфель {invest_byn:.0f} BYN)."
        )

        alloc_df = pd.DataFrame(
            {
                "Валюта": list(recent_returns.columns),
                "Доля, %": np.round(w_opt * 100.0, 2),
                "Сумма, BYN": np.round(w_opt * invest_byn, 2),
            }
        )
        col_w1, col_w2 = st.columns([1.0, 1.2])
        with col_w1:
            st.dataframe(alloc_df, use_container_width=True, hide_index=True)
        with col_w2:
            fig_pie = go.Figure(
                data=[go.Pie(labels=alloc_df["Валюта"], values=alloc_df["Доля, %"], hole=0.35)]
            )
            fig_pie.update_layout(title="Распределение весов портфеля", height=320)
            st.plotly_chart(fig_pie, use_container_width=True)

    with tab3:
        st.subheader("Эффективная граница Марковица")
        n_pts = st.slider("Число точек границы", min_value=10, max_value=50, value=25, step=5)
        ef_df = efficient_frontier(mu_daily, cov_daily, max_weight=max_weight, n_points=n_pts)

        fig_ef = go.Figure()
        fig_ef.add_trace(
            go.Scatter(
                x=ef_df["Волатильность, % год."],
                y=ef_df["Доходность, % год."],
                mode="lines+markers",
                name="Эффективная граница",
            )
        )
        fig_ef.update_layout(
            title="Эффективная граница (доходность — риск)",
            xaxis_title="Волатильность, % годовых",
            yaxis_title="Ожидаемая доходность, % годовых",
            height=400,
        )
        st.plotly_chart(fig_ef, use_container_width=True)
        st.dataframe(ef_df, use_container_width=True, hide_index=True)

    with tab4:
        st.subheader("Скользящий walk-forward бэктестинг")
        max_win = max(60, len(returns) - 20)
        default_win = min(250, max(60, len(returns) // 2))
        b_col1, b_col2, b_col3 = st.columns(3)
        with b_col1:
            bt_win = st.number_input("Окно оценки, дн.", min_value=60, max_value=max_win, value=default_win, step=10)
        with b_col2:
            rebal_days = st.number_input("Шаг ребалансировки, дн.", min_value=1, max_value=63, value=21, step=1)
        with b_col3:
            cost_pct = st.number_input("Издержки, % оборота", min_value=0.0, max_value=2.0, value=0.05, step=0.01)

        try:
            bt_res = run_rolling_backtest(
                returns=returns,
                strategies=("equal", "min_var", "max_sharpe", "risk_parity", "min_cvar"),
                window=int(bt_win),
                rebalance_days=int(rebal_days),
                cost_rate=float(cost_pct) / 100.0,
                cov_method=cov_method,
                ewma_lambda=0.94,
                max_weight=max_weight,
                rf_annual=rf_annual,
                confidence=confidence,
            )
            eq_df: pd.DataFrame = bt_res["equity_df"]  # type: ignore[assignment]
            metrics_df: pd.DataFrame = bt_res["metrics_df"]  # type: ignore[assignment]
            var_tests_df: pd.DataFrame = bt_res["var_tests_df"]  # type: ignore[assignment]

            fig_eq = go.Figure()
            for col in eq_df.columns:
                fig_eq.add_trace(go.Scatter(x=eq_df.index, y=eq_df[col], mode="lines", name=col))
            fig_eq.update_layout(
                title="Кривые капитала стратегий (начальный капитал = 1.0)",
                xaxis_title="Дата",
                yaxis_title="Стоимость портфеля",
                height=420,
            )
            st.plotly_chart(fig_eq, use_container_width=True)

            st.markdown("**Показатели качества стратегий на бэктесте**")
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)

            st.markdown("**Тесты адекватности VaR (Купик LR_uc и Христофферсен LR_ind)**")
            st.dataframe(var_tests_df, use_container_width=True, hide_index=True)

            csv_bytes = metrics_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="Скачать таблицу метрик (CSV)",
                data=csv_bytes,
                file_name="backtest_metrics.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Ошибка при выполнении бэктеста: {exc}")


if __name__ == "__main__":
    main()
