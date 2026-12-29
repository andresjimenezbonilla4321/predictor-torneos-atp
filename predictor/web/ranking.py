"""Pantalla «Ranking Elo»: los jugadores ordenados por nivel."""
import altair as alt
import pandas as pd
import streamlit as st

from predictor.data.compute_elo import elo_trend
from predictor.web.style import chart, heading


def show(pr, ids):
    heading("Ranking Elo")
    c1, c2 = st.columns([1, 2])
    sort_by = c1.selectbox("Ordenar por", ["Elo general", "Elo dura", "Elo tierra", "Elo hierba", "Tendencia"])
    search = c2.text_input("Buscar jugador", "")
    rows = []
    for p in ids:
        e = pr.elo
        rows.append({
            "Jugador": pr.name(p), "Elo general": round(pr.current_elo(p)),
            "Elo dura": round(e["srf_r"][(p, "Hard")]) if (p, "Hard") in e["srf_r"] else None,
            "Elo tierra": round(e["srf_r"][(p, "Clay")]) if (p, "Clay") in e["srf_r"] else None,
            "Elo hierba": round(e["srf_r"][(p, "Grass")]) if (p, "Grass") in e["srf_r"] else None,
            "Ranking ATP": pr.rank.get(p), "Partidos": e["gen_n"].get(p, 0),
        })
    rk = pd.DataFrame(rows)
    if sort_by == "Tendencia":
        rk["Tendencia"] = [round(elo_trend(pr.elo.get("hist_d", {}), pr.elo.get("hist_r", {}), p,
                                           pr.current_elo(p), pr.day)) for p in ids]
    rk = rk.sort_values(sort_by, ascending=False, na_position="last").reset_index(drop=True)
    rk.index += 1
    if search:
        rk = rk[rk["Jugador"].str.contains(search, case=False)]
    top20 = rk.dropna(subset=[sort_by]).head(20)
    if len(top20):
        lo, hi = float(top20[sort_by].min()), float(top20[sort_by].max())
        pad = max(10.0, (hi - lo) * 0.05)
        chart(                                     # puntos y no barras: la escala no empieza en 0
            alt.Chart(top20).mark_circle(size=90, opacity=1).encode(
                x=alt.X(f"{sort_by}:Q", scale=alt.Scale(domain=[lo - pad, hi + pad])),
                y=alt.Y("Jugador:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=220, grid=True)),
                tooltip=list(top20.columns)[:6],
            ).properties(height=28 * len(top20)))
    st.dataframe(rk, width="stretch", height=500)
