"""Pantalla «Fiabilidad»: aciertos en partidos y torneos que no vio al entrenar."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from predictor.web.shared import load_csv, pct
from predictor.web.style import chart, heading, number


def show():
    heading("¿Me puedo fiar del modelo?", "Todo se mide con partidos y torneos de 2024 en adelante que el modelo no vio al entrenar.")
    pb = load_csv("predictions_neural.csv")
    if pb is not None:
        pb = pb[pb["split"] == "test"].copy()
    else:
        pb = load_csv("predictions_best.csv")
    if pb is not None:
        matches(pb)
    bt = load_csv("backtest_tournaments.csv")
    if bt is not None:
        tournaments(bt)


def matches(pb):
    """Acierto por circuito y calibración."""
    main_ = pb["level_source"] == "main"
    k = st.columns(4)
    k[0].metric("Acierto (todos)", pct(pb["hit"].mean()), help=f"{number(len(pb), 0)} partidos de test")
    k[1].metric("Circuito principal", pct(pb.loc[main_, "hit"].mean()))
    k[2].metric("Challenger", pct(pb.loc[~main_, "hit"].mean()))
    conf80 = pb["confidence"] >= 0.8
    k[3].metric("Cuando da ≥ 80 %", pct(pb.loc[conf80, "hit"].mean()),
                help=f"{conf80.mean() * 100:.0f} % de los partidos")
    bins = np.arange(0.5, 1.0001, 0.05)
    pb["tramo"] = pd.cut(pb["confidence"], bins, include_lowest=True)
    cal = pb.groupby("tramo", observed=True).agg(predicho=("confidence", "mean"), real=("hit", "mean"),
                                                 partidos=("hit", "size")).reset_index(drop=True)
    diag = pd.DataFrame({"predicho": [0.5, 1.0], "real": [0.5, 1.0]})
    c1, c2 = st.columns(2)
    with c1:
        chart(
            (alt.Chart(diag).mark_line(strokeDash=[6, 4], strokeWidth=1.5, color="#8a8f98").encode(x="predicho:Q", y="real:Q")
             + alt.Chart(cal).mark_line(point=True).encode(
                 x=alt.X("predicho:Q", title="Probabilidad del favorito según el modelo", axis=alt.Axis(format="%"),
                         scale=alt.Scale(domain=[0.5, 1])),
                 y=alt.Y("real:Q", title="Ganó de verdad", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0.5, 1])),
                 tooltip=[alt.Tooltip("predicho:Q", format=".1%"), alt.Tooltip("real:Q", format=".1%"), "partidos"]))
            .properties(height=320, title="Calibración: los puntos deben caer sobre la diagonal"))
    with c2:
        ths = np.arange(0.5, 0.91, 0.05)
        acc = pd.DataFrame({"umbral": ths,
                            "acierto": [pb.loc[pb["confidence"] >= t, "hit"].mean() for t in ths],
                            "partidos": [(pb["confidence"] >= t).mean() for t in ths]})
        chart(
            alt.Chart(acc).mark_line(point=True).encode(
                x=alt.X("umbral:Q", title="Confianza mínima del modelo", axis=alt.Axis(format="%")),
                y=alt.Y("acierto:Q", title="Acierto", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)),
                tooltip=[alt.Tooltip("umbral:Q", format=".0%"), alt.Tooltip("acierto:Q", format=".1%"),
                         alt.Tooltip("partidos:Q", format=".0%", title="% de partidos")])
            .properties(height=320, title="Cuanto más seguro está, más acierta"))


def tournaments(bt):
    """Probabilidad que daba el modelo a quien acabó ganando cada torneo."""
    st.subheader("Torneos reales simulados antes de jugarse", anchor=False)
    eps = 1e-4
    g = bt.groupby("level").apply(lambda d: pd.Series({
        "Torneos": len(d),
        "Log-loss modelo": -np.log(d["p_champ_model"].clip(lower=eps)).mean(),
        "Log-loss solo Elo": -np.log(d["p_champ_elo"].clip(lower=eps)).mean(),
        "Campeón entre los 4 favoritos": (d["champ_rank_model"] <= 4).mean(),
    }), include_groups=False)
    logs = ["Log-loss modelo", "Log-loss solo Elo"]
    st.dataframe(g.rename_axis("Categoría").style.format({"Torneos": "{:.0f}", "Campeón entre los 4 favoritos": "{:.0%}"})
                 .format(lambda x: number(x, 3), subset=logs), width="stretch")
    st.caption("Log-loss del campeón: cuanto más bajo, más probabilidad le daba el modelo al que acabó ganando.")
    players = load_csv("atp_players.csv", low_memory=False)
    names = dict(zip(players["player_id"], players["name_first"] + " " + players["name_last"]))
    gs = bt[bt["level"] == "Grand Slam"].sort_values("date")
    if len(gs):
        st.markdown("**Grand Slams**")
        st.dataframe(pd.DataFrame({
            "Fecha": gs["date"], "Torneo": gs["tourney_name"], "Campeón": gs["champion"].map(names),
            "Prob. que le daba el modelo": gs["p_champ_model"].map(pct),
            "Era el favorito nº": gs["champ_rank_model"], "Favorito del modelo": gs["favorite"].map(names),
        }), width="stretch", hide_index=True)
