"""Pantalla «Ficha»: nivel actual, evolución y últimos partidos."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from predictor.web.shared import SURF_ES, load_matches
from predictor.web.style import chart, heading, number


def show(pr, ids, labels):
    heading("Ficha de jugador")
    pid = st.selectbox("Jugador", ids, format_func=labels.get, key="pj")
    prof = {s: pr.profile(pid, s) for s in ("Hard", "Clay", "Grass")}
    k = st.columns(6)
    k[0].metric("Elo general", f"{prof['Hard']['elo']:.0f}", f"{prof['Hard']['trend']:+.0f} en 90 días")
    k[1].metric("Elo dura", f"{prof['Hard']['elo_surf']:.0f}")
    k[2].metric("Elo tierra", f"{prof['Clay']['elo_surf']:.0f}")
    k[3].metric("Elo hierba", f"{prof['Grass']['elo_surf']:.0f}")
    rank = prof["Hard"]["rank"]
    k[4].metric("Ranking ATP", "–" if pd.isna(rank) else f"{rank:.0f}")
    k[5].metric("Forma", number(prof["Hard"]["form"], 2), help="Victorias en los últimos 10 partidos, suavizado hacia 0,5")

    mt = load_matches()
    pm = mt[(mt["winner_id"] == pid) | (mt["loser_id"] == pid)].copy()
    if len(pm):
        history(pm, pid)


def history(pm, pid):
    """Evolución del Elo, últimos partidos y balance del último año."""
    won = pm["winner_id"] == pid
    pm["Elo"] = np.where(won, pm["elo_w"], pm["elo_l"])
    pm["Rival"] = np.where(won, pm["loser_name"], pm["winner_name"])
    pm["Resultado"] = np.where(won, "Victoria", "Derrota")
    hist = pm.groupby("tourney_date", as_index=False)["Elo"].first()
    chart(
        alt.Chart(hist).mark_line().encode(
            x=alt.X("tourney_date:T", title=None), y=alt.Y("Elo:Q", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("tourney_date:T", title="Fecha", format="%d/%m/%Y"), alt.Tooltip("Elo:Q", format=".0f")],
        ).properties(height=280, title="Evolución del Elo general (antes de cada torneo)"))
    c1, c2 = st.columns([2, 1])
    with c1:
        st.subheader("Últimos partidos", anchor=False)
        last = pm.sort_values(["tourney_date"], ascending=False).head(20)
        last = last.assign(Fecha=last["tourney_date"].dt.strftime("%d/%m/%Y"), Superficie=last["surface"].map(SURF_ES))
        st.dataframe(last[["Fecha", "tourney_name", "round", "Superficie", "Rival", "Resultado", "score"]]
                     .rename(columns={"tourney_name": "Torneo", "round": "Ronda", "score": "Marcador"}),
                     width="stretch", hide_index=True)
    with c2:
        st.subheader("Último año por superficie", anchor=False)
        recent = pm[pm["tourney_date"] >= pm["tourney_date"].max() - pd.Timedelta(days=365)]
        bal = recent.groupby("surface")["Resultado"].value_counts().unstack(fill_value=0)
        bal.index = bal.index.map(lambda s: SURF_ES.get(s, s)).rename("Superficie")
        st.dataframe(bal, width="stretch")
