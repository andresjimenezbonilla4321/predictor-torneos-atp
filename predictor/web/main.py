"""La página: barra lateral con la fecha y los jugadores, y una pestaña por archivo de esta carpeta."""
import pandas as pd
import streamlit as st

from predictor.common import newest
from predictor.data.live import last_warnings, update
from predictor.web import bookmakers, match, network, player, ranking, reliability, tournament
from predictor.web.shared import get_predictor, player_options


OLD_DATA = 3               # días a partir de los que se avisa de que faltan partidos


def data_age(pr):
    """Hasta cuándo llegan los datos y el botón que baja los últimos partidos."""
    folder = newest()
    st.caption(f"Último torneo en los datos: empezó el **{pr.data_end:%d-%m-%Y}** · ranking ATP del "
               f"**{pd.Timestamp(str(pr.ranking_date)):%d-%m-%Y}**")
    if folder:
        done = pd.Timestamp((folder / "state" / "sequences.pkl").stat().st_mtime, unit="s", tz="UTC").tz_convert("Europe/Madrid")
        st.caption(f"Puestos al día el **{done:%d-%m-%Y a las %H:%M}**")
        if (days := (pd.Timestamp.now(tz="Europe/Madrid") - done).days) >= OLD_DATA:
            st.warning(f"Han pasado {days} días: faltan los últimos partidos.")
        for problem in last_warnings():
            st.warning(problem[0].upper() + problem[1:])
    else:
        st.warning("Son los datos con los que se mide el modelo, no los de hoy.")
    if st.button("Poner al día los datos", help="Baja los últimos partidos y rehace el Elo y el historial. Tarda unos minutos."):
        with st.status("Bajando los últimos partidos…") as status:
            try:
                update(st.write)
            except (RuntimeError, OSError) as e:
                status.update(label="No se ha podido", state="error")
                st.error(str(e))
                return
        get_predictor.clear()
        st.cache_data.clear()
        st.rerun()


def main():
    st.set_page_config(page_title="Predictor ATP", page_icon="🎾", layout="wide")
    pr0 = get_predictor(None)
    with st.sidebar:
        st.title("🎾 Predictor ATP")
        default_date = max(pr0.date, pr0.data_end).date()
        date = st.date_input("Fecha del partido / torneo", value=default_date, min_value=pr0.data_end.date(),
                             help="Afecta a la edad, el ranking, los días sin jugar y el ajuste por inactividad del Elo.")
        pr = get_predictor(str(date))
        data_age(pr)
        st.caption(f"Modelo: {pr.model_name}")
        include_inactive = st.toggle("Incluir jugadores inactivos", value=False,
                                     help="Por defecto solo aparecen quienes han jugado en el último año.")
        st.divider()
        st.caption("Datos de partidos: Jeff Sackmann (CC BY-NC-SA 4.0) y, desde junio de 2026, TennisMyLife y Kalshi. Cuotas: "
                   "conjunto público de Kaggle. "
                   "Uso no comercial. Las probabilidades son estimaciones, no consejos de apuesta.")

    options = player_options(pr, str(date), include_inactive)
    labels = {p: lab for p, lab in options}
    ids = [p for p, _ in options]

    tabs = st.tabs(["🎾 Partido", "🏆 Torneo", "📈 Ranking Elo", "👤 Jugador", "✅ Fiabilidad del modelo",
                    "💰 Casas de apuestas", "🧠 La red en vivo"])
    with tabs[0]:
        match.show(pr, ids, labels)
    with tabs[1]:
        tournament.show(pr, ids, labels)
    with tabs[2]:
        ranking.show(pr, ids)
    with tabs[3]:
        player.show(pr, ids, labels)
    with tabs[4]:
        reliability.show()
    with tabs[5]:
        bookmakers.show()
    with tabs[6]:
        network.show(pr, str(date), ids, labels)
