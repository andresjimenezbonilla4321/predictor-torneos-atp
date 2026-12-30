"""Pantalla «Partido»: quién gana, sets y juegos, la comparación de los dos jugadores y qué inclina la balanza."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from predictor.common import FEATURE_NAMES, FEATURES, CalibratedModel, expected, make_features
from predictor.web.shared import SURF_ES, choose_match, pct
from predictor.web.style import chart, duel, heading, number


def show(pr, ids, labels):
    heading("¿Quién gana?")
    a, b, surface, best_of, is_main = choose_match("m", ids, labels)

    if a == b:
        st.warning("Elige dos jugadores distintos.")
        return

    pa_, pb_ = pr.profile(a, surface), pr.profile(b, surface)
    expects = pr.forecast(a, b, surface, best_of, int(is_main)) if pr.neural is not None else None
    p = expects.win if expects else float(pr.pairs_proba([(a, b)], surface, best_of, is_main=int(is_main))[0])
    na, nb = pr.name(a), pr.name(b)

    duel(na, nb, p, f"Solo con el Elo, {na} ganaría el {pct(expected(pa_['elo'], pb_['elo']))} de las veces.")

    if expects:
        sets_and_games(expects, na, nb)

    left, right = st.columns([3, 2])
    with left:
        comparison(pr, a, b, surface)
    with right:
        reasons(pr, a, b, surface, best_of, is_main)


# lo medido en reports/scores_report.txt (M-13)
CHECKED = {3: "Comprobado en 21.067 partidos al mejor de 3 de 2024 a junio de 2026: de media, lo previsto y lo que pasó se separan "
              "medio punto como mucho. Por ejemplo, tercer set: previsto 35,9 %, real 35,5 %.",
           5: "Al mejor de 5 hay menos partidos para comprobarlo (1.203) y la red se queda algo corta: preveía más de 3 sets en el 52,8 % "
              "y ocurrió en el 56,2 %."}


def sets_and_games(f, na, nb):
    """Primer set, sets exactos, hándicap y total de juegos, con la cuota justa de cada apuesta."""
    st.subheader("Sets y juegos", anchor=False)
    left, right = st.columns([3, 2])
    with left:
        st.caption("Resultado en sets")
        half = len(f.sets) // 2
        sets = pd.DataFrame([(f"{score if i < half else score[::-1]} {na if i < half else nb}", q, na if i < half else nb)
                             for i, (score, q) in enumerate(f.sets)], columns=["Resultado", "Probabilidad", "Gana"])
        bars = alt.Chart(sets).encode(
            y=alt.Y("Resultado:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
            x=alt.X("Probabilidad:Q", axis=None, scale=alt.Scale(domain=[0, sets["Probabilidad"].max() * 1.25])),
            tooltip=["Resultado", alt.Tooltip("Probabilidad:Q", format=".1%")])
        chart((bars.mark_bar(size=18, cornerRadiusEnd=4).encode(color=alt.Color("Gana:N", sort=[na, nb], legend=None))
               + bars.mark_text(align="left", dx=6, color="#d0d6e0").encode(text=alt.Text("Probabilidad:Q", format=".0%"))
               ).properties(height=36 * len(sets)))
    with right:
        st.caption("Quién gana el primer set")
        odds_table([("Primer set", f.first_set)], na, nb)
    left, right = st.columns(2)
    with left:
        st.caption("Hándicap de juegos: gana quien sume más juegos después de aplicar la línea")
        odds_table([(f"{signed(line)} / {signed(-line)}", q) for line, q in f.handicap], na, nb)
    with right:
        st.caption("Total de juegos del partido")
        odds_table([(number(abs(line)), q) for line, q in f.total], "Más de", "Menos de")
    st.caption(CHECKED[f.best_of])
    st.caption("Entre paréntesis, la cuota justa: la que ni gana ni pierde si la red acierta. Son pronósticos para partidos que se "
               "terminan. Una casa que pague más no asegura ganar: en el primer set, la red no ha superado los precios de bwin "
               "España ni los de Kalshi, y en lo demás no hay ventaja demostrada.")


def signed(line):
    return number(line, 1, "+")


def odds_table(rows, first, second):
    """Una fila por línea: probabilidad y cuota justa de cada lado. En Markdown, que se adapta a pantallas estrechas."""
    side = lambda q: f"{pct(q)} ({number(1 / max(q, 1e-3), 2)})"
    lines = [("", first, second), ("---", "---:", "---:")] + [(name, side(q), side(1 - q)) for name, q in rows]
    st.markdown("\n".join("| " + " | ".join(cells) + " |" for cells in lines))


def comparison(pr, a, b, surface):
    """Los datos de los dos jugadores, uno al lado del otro."""
    pa_, pb_, na, nb = pr.profile(a, surface), pr.profile(b, surface), pr.name(a), pr.name(b)
    st.subheader("Comparativa", anchor=False)
    h2h = pr.hist["h2h"]
    rows = [("Elo general", "elo", 0), (f"Elo en {SURF_ES[surface].lower()}", "elo_surf", 0),
            ("Tendencia Elo (90 días)", "trend", "+"), ("Ranking ATP", "rank", 0),
            ("Puntos ATP", "points", 0), ("Edad", "age", 1),
            ("Forma (últimos 10, suavizada)", "form", 2), ("Días sin jugar", "layoff", 0),
            ("% puntos ganados al saque", "spw", "%"), ("% puntos ganados al resto", "rpw", "%"),
            ("Cómo lo ven las casas (puntos sobre su Elo)", "market", "+"),
            ("Partidos en los datos", "n", 0)]

    def show_value(x, how):
        return "–" if pd.isna(x) else pct(x) if how == "%" else number(x, 0, "+") if how == "+" else number(x, how)

    comp = pd.DataFrame(
        [(lab, show_value(pa_[k], how), show_value(pb_[k], how)) for lab, k, how in rows]
        + [("Cara a cara", str(h2h.get((a, b), 0)), str(h2h.get((b, a), 0)))],
        columns=["", na, nb]).set_index("")
    st.dataframe(comp, width="stretch")


def reasons(pr, a, b, surface, best_of, is_main):
    """Cuánto pesa cada factor en la regresión logística."""
    pa_, pb_, na, nb = pr.profile(a, surface), pr.profile(b, surface), pr.name(a), pr.name(b)
    h2h = pr.hist["h2h"]
    st.subheader("Qué inclina la balanza", anchor=False)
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
        chart(
            alt.Chart(cdf).mark_bar(size=16, cornerRadiusEnd=4).encode(
                x=alt.X("Peso:Q", title=f"← {nb}   ·   {na} →"),
                y=alt.Y("Factor:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
                color=alt.Color("A favor de:N", sort=[na, nb], legend=None),
                tooltip=["Factor", "A favor de", alt.Tooltip("Peso:Q", format=".2f")],
            ).properties(height=260))
        st.caption("Contribución de cada factor al resultado del modelo (escala logit).")
    else:
        st.info("La explicación por factores solo está disponible con el modelo de regresión logística.")
