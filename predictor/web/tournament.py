"""Pantalla «Torneo»: formar un cuadro y simularlo miles de veces."""
import altair as alt
import pandas as pd
import streamlit as st

from predictor.common import ROOT
from predictor.model.simulate_tournament import BYE, days_out, read_draw, simulate_draw, top_players
from predictor.web.shared import SURFACES
from predictor.web.style import chart, heading, number


LONG_OUT = 90              # días sin jugar a partir de los que se propone como baja


def show(pr, ids, labels):
    heading("Simular un torneo")
    mode = st.radio("¿Cómo se forma el cuadro?",
                    ["Los mejores por Elo", "Elegir jugadores", "Cuadro exacto (texto)"], horizontal=True)
    c1, c2, c3, c4 = st.columns(4)
    t_surface = SURFACES[c1.selectbox("Superficie", list(SURFACES), key="t_surf")]
    t_bo = c2.selectbox("Sets", [3, 5], format_func=lambda x: f"Al mejor de {x}", key="t_bo")
    t_main = c3.selectbox("Circuito", ["Principal (ATP)", "Challenger"], key="t_lvl") == "Principal (ATP)"
    sims = c4.selectbox("Simulaciones", [5000, 20000, 50000], index=1, format_func=lambda n: number(n, 0))

    entries, seed_by_elo, error = choose_players(pr, mode, ids, labels)
    if error:
        st.error(error)
    elif st.button("Simular torneo", type="primary", icon=":material/play_arrow:"):
        try:
            with st.spinner("Jugando el torneo miles de veces…"):
                res = simulate_draw(pr, entries, t_surface, t_bo, sims, seed_by_elo, int(t_main))
            st.session_state["sim"] = res
        except ValueError as e:
            st.error(str(e))

    if st.session_state.get("sim"):
        results(st.session_state["sim"])


def choose_players(pr, mode, ids, labels):
    """(jugadores, si se ordenan por Elo, error)."""
    entries, seed_by_elo, error = None, True, None
    if mode == "Los mejores por Elo":
        n_top = st.slider("Número de jugadores (se colocan como cabezas de serie por Elo; huecos = BYE)", 4, 128, 32)
        entries = top_players(pr, n_top, without=absent(pr, n_top))
    elif mode == "Elegir jugadores":
        chosen = st.multiselect("Jugadores (se colocan como cabezas de serie por Elo)", ids,
                                default=ids[:8], format_func=labels.get)
        entries = chosen
    else:
        seed_by_elo = False
        example = ROOT / "draws" / "ejemplo_16_clay.txt"
        default_txt = "\n".join(read_draw(example)) if example.exists() else ""
        txt = st.text_area("Un jugador por línea, en orden de cuadro (1 contra 2, 3 contra 4…). Usa BYE para huecos. "
                           "El total debe ser potencia de 2.", value=default_txt, height=260)
        try:
            entries = [BYE if ln.strip().upper() == "BYE" else pr.find_player(ln.strip())
                       for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        except ValueError as e:
            error = str(e)
    return entries, seed_by_elo, error


def absent(pr, n):
    """Quién no va a jugar. La red no lee noticias: se proponen los que llevan mucho parados, y se pueden quitar o añadir otros."""
    top = top_players(pr, 2 * n)
    out = [p for p in top[:n] if days_out(pr, p) >= LONG_OUT]
    chosen = st.multiselect(
        "Bajas: lesionados o que no van a jugar", top, default=out, key=f"t_out_{pr.date.date()}_{n}",
        format_func=lambda p: f"{pr.name(p)} · {days_out(pr, p)} días desde su último torneo",
        help=f"El modelo no sabe quién está lesionado. Se proponen los que llevan {LONG_OUT} días o más sin jugar; quítalos de la "
             "lista si van a volver.")
    return set(chosen)


def results(res):
    """Probabilidad de cada jugador de llegar a cada ronda."""
    table = res["table"]
    rounds = [c for c in table.columns if c not in ("Jugador", "Elo") and not c.startswith("Elo ")]
    st.subheader(f"{res['n']} jugadores, cuadro de {res['size']}, {number(res['sims'], 0)} simulaciones", anchor=False)
    top = table.head(16)
    chart(
        alt.Chart(top).mark_bar(size=18, cornerRadiusEnd=4).encode(
            x=alt.X("Campeón:Q", title="Probabilidad de ser campeón (%)"),
            y=alt.Y("Jugador:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=220)),
            tooltip=["Jugador", alt.Tooltip("Campeón:Q", format=".1f")],
        ).properties(height=max(200, 28 * len(top))))
    st.dataframe(
        table, width="stretch", height=min(600, 38 + 35 * len(table)),
        column_config={r: st.column_config.ProgressColumn(r, format="%.1f %%", min_value=0, max_value=100)
                       for r in rounds})
    st.download_button("Descargar CSV", table.to_csv(index_label="puesto").encode("utf-8"),
                       "simulacion_torneo.csv", "text/csv")
    with st.expander("Primera ronda"):
        fr = pd.DataFrame([(x, y, "" if p is None else f"{p * 100:.0f} % – {(1 - p) * 100:.0f} %")
                           for x, y, p in res["first_round"]], columns=["Jugador", "Rival", "Probabilidades"])
        st.dataframe(fr, width="stretch", hide_index=True)
