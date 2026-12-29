"""Pestaña «Casas de apuestas»: el modelo frente a las cuotas y qué pasaría al apostar."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from predictor.common import accuracy
from predictor.web.shared import load_csv, pct


def show():
    st.subheader("Modelo frente a casas de apuestas")
    om = load_csv("odds_matches.csv")
    if om is None:
        st.info("Ejecuta `python -m predictor.markets.compare_odds` para generar la comparación.")
        return
    comparison(om)
    simulated_bets(om)


def comparison(om):
    """Acierto y log-loss del modelo y de la casa en los mismos partidos."""
    y = om["target"].to_numpy()

    def stats(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return accuracy(y, p), -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()

    st.caption(f"{len(om):,} partidos del circuito principal (2024 en adelante) con cuotas. "
               "La probabilidad de la casa se calcula a partir de sus cuotas quitando su margen (método de Shin).")
    k = st.columns(3)
    for col, (lab, colname) in zip(k, [("Casa de apuestas", "p_book"), ("Modelo", "p_model"),
                                       ("Elo", "elo_prob_A")]):
        acc_, ll_ = stats(om[colname].to_numpy())
        col.metric(lab, pct(acc_), f"log-loss {ll_:.4f}", delta_color="off")
    same = (om["p_model"] > 0.5) == (om["p_book"] > 0.5)
    st.markdown(f"El modelo y la casa eligen al mismo favorito en el **{same.mean() * 100:.1f} %** de los partidos. "
                f"Cuando no coinciden ({(~same).sum():,} partidos), acierta el modelo el "
                f"**{((om.loc[~same, 'p_model'] > 0.5) == (om.loc[~same, 'target'] == 1)).mean() * 100:.1f} %**.")
    by = om.groupby("Series").apply(lambda d: pd.Series({
        "Partidos": len(d),
        "Acierto modelo": accuracy(d["target"], d["p_model"]),
        "Acierto casa": accuracy(d["target"], d["p_book"])}), include_groups=False)
    st.dataframe(by.style.format({"Partidos": "{:.0f}", "Acierto modelo": "{:.1%}", "Acierto casa": "{:.1%}"}),
                 width="stretch")


def simulated_bets(om):
    """Beneficio de apostar donde el modelo ve más probabilidad que la cuota."""
    y = om["target"].to_numpy()
    st.markdown("#### Apuestas simuladas")
    st.caption("Ejercicio: apostar 1 unidad cuando el modelo ve más probabilidad que la que implica la cuota. "
               "No es una recomendación de apuesta.")
    edge = st.slider("Ventaja mínima exigida (probabilidad del modelo × cuota − 1)", 0.0, 0.3, 0.05, 0.01)
    pA, oA, oB = om["p_model"].to_numpy(), om["odd_A"].to_numpy(), om["odd_B"].to_numpy()
    betA = pA * oA > 1 + edge
    betB = ((1 - pA) * oB > 1 + edge) & ~betA
    profit = np.where(betA, np.where(y == 1, oA - 1, -1), 0) + np.where(betB, np.where(y == 0, oB - 1, -1), 0)
    bets = betA | betB
    k = st.columns(3)
    k[0].metric("Apuestas", f"{bets.sum():,}")
    k[1].metric("Beneficio", f"{profit.sum():+.1f} u")
    k[2].metric("Rentabilidad (ROI)", f"{profit.sum() / max(bets.sum(), 1) * 100:+.1f} %")
    curve = pd.DataFrame({"Apuesta nº": np.arange(1, bets.sum() + 1), "Beneficio acumulado": profit[bets].cumsum()})
    if len(curve):
        st.altair_chart(alt.Chart(curve).mark_line().encode(x="Apuesta nº:Q", y="Beneficio acumulado:Q")
                        .properties(height=260), width="stretch")
