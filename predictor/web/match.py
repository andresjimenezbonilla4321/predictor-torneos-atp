"""Pestaña «Partido»: quién gana, la comparación de los dos jugadores y qué inclina la balanza."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from predictor.common import FEATURE_NAMES, FEATURES, CalibratedModel, expected, make_features
from predictor.web.shared import SURF_ES, choose_match, pct


def show(pr, ids, labels):
    st.subheader("¿Quién gana?")
    a, b, surface, best_of, is_main = choose_match("m", ids, labels)

    if a == b:
        st.warning("Elige dos jugadores distintos.")
        return

    pa_, pb_ = pr.profile(a, surface), pr.profile(b, surface)
    p = float(pr.pairs_proba([(a, b)], surface, best_of, is_main=int(is_main))[0])
    na, nb = pr.name(a), pr.name(b)

    m1, m2, m3 = st.columns([2, 2, 1])
    m1.metric(na, pct(p))
    m2.metric(nb, pct(1 - p))
    m3.metric("Solo Elo", pct(expected(pa_["elo"], pb_["elo"])), help=f"Probabilidad de {na} según la fórmula del Elo")
    bar = pd.DataFrame({"Jugador": [na, nb], "Probabilidad": [p, 1 - p], "orden": [0, 1]})
    st.altair_chart(
        alt.Chart(bar).mark_bar(height=34).encode(
            x=alt.X("sum(Probabilidad):Q", stack="normalize", axis=alt.Axis(format="%", title=None)),
            color=alt.Color("Jugador:N", sort=[na, nb], legend=alt.Legend(orient="bottom", title=None)),
            order="orden:Q", tooltip=["Jugador", alt.Tooltip("Probabilidad:Q", format=".1%")],
        ).properties(height=70), width="stretch")

    left, right = st.columns([3, 2])
    with left:
        comparison(pr, a, b, surface)
    with right:
        reasons(pr, a, b, surface, best_of, is_main)


def comparison(pr, a, b, surface):
    """Los datos de los dos jugadores, uno al lado del otro."""
    pa_, pb_, na, nb = pr.profile(a, surface), pr.profile(b, surface), pr.name(a), pr.name(b)
    st.markdown("**Comparativa**")
    h2h = pr.hist["h2h"]
    rows = [("Elo general", "elo", "{:.0f}"), (f"Elo en {SURF_ES[surface].lower()}", "elo_surf", "{:.0f}"),
            ("Tendencia Elo (90 días)", "trend", "{:+.0f}"), ("Ranking ATP", "rank", "{:.0f}"),
            ("Puntos ATP", "points", "{:.0f}"), ("Edad", "age", "{:.1f}"),
            ("Forma (últimos 10, suavizada)", "form", "{:.2f}"), ("Días sin jugar", "layoff", "{:.0f}"),
            ("% puntos ganados al saque", "spw", "{:.1%}"), ("% puntos ganados al resto", "rpw", "{:.1%}"),
            ("Partidos en los datos", "n", "{:.0f}")]
    comp = pd.DataFrame(
        [(lab, fmt.format(pa_[k]) if pd.notna(pa_[k]) else "–", fmt.format(pb_[k]) if pd.notna(pb_[k]) else "–")
         for lab, k, fmt in rows] + [("Cara a cara", str(h2h.get((a, b), 0)), str(h2h.get((b, a), 0)))],
        columns=["", na, nb]).set_index("")
    st.dataframe(comp, width="stretch")


def reasons(pr, a, b, surface, best_of, is_main):
    """Cuánto pesa cada factor en la regresión logística."""
    pa_, pb_, na, nb = pr.profile(a, surface), pr.profile(b, surface), pr.name(a), pr.name(b)
    h2h = pr.hist["h2h"]
    st.markdown("**¿Por qué?** Lo que más inclina la balanza")
    if pr.neural is not None:
        p_log = float(pr.logistic_proba(a, b, surface, best_of, int(is_main)))
        st.caption(f"La probabilidad de arriba es de la red neuronal, que no se explica por factores. Este "
                   f"desglose es de la regresión logística, que da un {pct(p_log)} a {na}.")
    model = pr.model
    base = model.base if isinstance(model, CalibratedModel) else model
    if getattr(base, "kind", None) == "logreg":
        A = {k: np.array([pa_[k]], dtype=object if k == "hand" else float) for k in pa_ if k != "id"}
        B = {k: np.array([pb_[k]], dtype=object if k == "hand" else float) for k in pb_ if k != "id"}
        A["h2h"], B["h2h"] = np.array([h2h.get((a, b), 0.0)]), np.array([h2h.get((b, a), 0.0)])
        x = pd.DataFrame(make_features(A, B, [best_of], [int(is_main)]))[FEATURES].iloc[0].to_numpy()
        pipe = base.model
        contrib = pipe[-1].coef_[0] * x / pipe[0].scale_
        cdf = pd.DataFrame({"Factor": [FEATURE_NAMES.get(f, f) for f in FEATURES], "Peso": contrib})
        cdf = cdf.reindex(cdf["Peso"].abs().sort_values(ascending=False).index).head(8)
        cdf["A favor de"] = np.where(cdf["Peso"] > 0, na, nb)
        st.altair_chart(
            alt.Chart(cdf).mark_bar().encode(
                x=alt.X("Peso:Q", title=f"← {nb}   ·   {na} →"),
                y=alt.Y("Factor:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
                color=alt.Color("A favor de:N", sort=[na, nb], legend=None),
                tooltip=["Factor", "A favor de", alt.Tooltip("Peso:Q", format=".2f")],
            ).properties(height=260), width="stretch")
        st.caption("Contribución de cada factor al resultado del modelo (escala logit).")
    else:
        st.info("La explicación por factores solo está disponible con el modelo de regresión logística.")
