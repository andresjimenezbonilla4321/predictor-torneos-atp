"""Pantalla «Frente a las casas»: el modelo frente a las cuotas y qué pasaría al apostar."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from predictor.common import accuracy
from predictor.web.shared import load_csv, pct
from predictor.web.style import chart, heading, number


def show():
    heading("El modelo frente a las casas")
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

    st.caption(f"{number(len(om), 0)} partidos del circuito principal (2024 en adelante) con cuotas. "
               "La probabilidad de la casa se calcula a partir de sus cuotas quitando su margen (método de Shin).")
    k = st.columns(3)
    for col, (lab, colname) in zip(k, [("Casa de apuestas", "p_book"), ("Modelo", "p_model"),
                                       ("Elo", "elo_prob_A")]):
        acc_, ll_ = stats(om[colname].to_numpy())
        col.metric(lab, pct(acc_), f"log-loss {number(ll_, 4)}", delta_color="off", delta_arrow="off")
    same = (om["p_model"] > 0.5) == (om["p_book"] > 0.5)
    st.markdown(f"El modelo y la casa eligen al mismo favorito en el **{pct(same.mean())}** de los partidos. "
                f"Cuando no coinciden ({number((~same).sum(), 0)} partidos), acierta el modelo el "
                f"**{pct(((om.loc[~same, 'p_model'] > 0.5) == (om.loc[~same, 'target'] == 1)).mean())}**.")
    by = om.groupby("Series").apply(lambda d: pd.Series({
        "Partidos": len(d),
        "Acierto modelo": accuracy(d["target"], d["p_model"]),
        "Acierto casa": accuracy(d["target"], d["p_book"])}), include_groups=False)
    st.dataframe(by.rename_axis("Categoría").style.format({"Partidos": "{:.0f}", "Acierto modelo": pct, "Acierto casa": pct}),
                 width="stretch")


def simulated_bets(om):
    """Beneficio de apostar donde el modelo ve más probabilidad que la cuota."""
    y = om["target"].to_numpy()
    st.subheader("Apuestas simuladas", anchor=False)
    st.caption("Ejercicio: apostar 1 unidad cuando el modelo ve más probabilidad que la que implica la cuota. "
               "No es una recomendación de apuesta.")
    edge = st.slider("Ventaja mínima exigida (probabilidad del modelo × cuota − 1)", 0.0, 0.3, 0.05, 0.01)
    pA, oA, oB = om["p_model"].to_numpy(), om["odd_A"].to_numpy(), om["odd_B"].to_numpy()
    betA = pA * oA > 1 + edge
    betB = ((1 - pA) * oB > 1 + edge) & ~betA
    profit = np.where(betA, np.where(y == 1, oA - 1, -1), 0) + np.where(betB, np.where(y == 0, oB - 1, -1), 0)
    bets = betA | betB
    k = st.columns(3)
    k[0].metric("Apuestas", number(bets.sum(), 0))
    k[1].metric("Beneficio", f"{number(profit.sum(), 1, '+')} u")
    k[2].metric("Rentabilidad (ROI)", f"{number(100 * profit.sum() / max(bets.sum(), 1), 1, '+')} %")
    curve = pd.DataFrame({"Apuesta nº": np.arange(1, bets.sum() + 1), "Beneficio acumulado": profit[bets].cumsum()})
    if len(curve):
        chart(alt.Chart(curve).mark_line().encode(x="Apuesta nº:Q", y="Beneficio acumulado:Q",
                                                  tooltip=["Apuesta nº:Q", alt.Tooltip("Beneficio acumulado:Q", format=".1f")])
              .properties(height=260))
