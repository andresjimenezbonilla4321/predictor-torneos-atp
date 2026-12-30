"""La web: menú lateral, fecha y estado de los datos, y una pantalla por archivo de esta carpeta."""
import pandas as pd
import streamlit as st

from predictor.betting.paper import DB, Ledger
from predictor.betting.paper_report import settle
from predictor.common import newest
from predictor.data.live import last_warnings, update
from predictor.web import bookmakers, comparator, history, match, network, odds, player, ranking, reliability, style, tournament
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
                if DB.exists() and (n := settle(Ledger())):
                    st.write(f"avisos en papel con resultado nuevo: {n}")
            except (RuntimeError, OSError, ValueError) as e:
                status.update(label="No se ha podido", state="error")
                st.error(str(e))
                return
        get_predictor.clear()
        st.cache_data.clear()
        st.rerun()


def pages(pr, date, ids, labels):
    """Las pantallas, por secciones. Solo se ejecuta la que está abierta."""
    def page(title, icon, path, show, *args, **kw):
        return st.Page(lambda: show(*args), title=title, icon=f":material/{icon}:", url_path=path, **kw)

    return {
        "Pronósticos": [page("Partido", "sports_tennis", None, match.show, pr, ids, labels, default=True),
                        page("Comparador", "compare_arrows", "comparador", comparator.show),
                        page("Cuotas", "sell", "cuotas", odds.show, pr),
                        page("Torneo", "emoji_events", "torneo", tournament.show, pr, ids, labels),
                        page("Historial", "history", "historial", history.show, pr)],
        "Jugadores": [page("Ranking Elo", "leaderboard", "ranking", ranking.show, pr, ids),
                      page("Ficha", "person", "jugador", player.show, pr, ids, labels)],
        "Modelo": [page("Fiabilidad", "fact_check", "fiabilidad", reliability.show),
                   page("Frente a las casas", "balance", "casas", bookmakers.show),
                   page("La red en vivo", "hub", "red", network.show, pr, date, ids, labels)]}


def main():
    st.set_page_config(page_title="Predictor ATP", page_icon=":material/sports_tennis:", layout="wide")
    style.apply()
    pr0 = get_predictor(None)
    with st.sidebar:
        default_date = max(pr0.date, pr0.data_end).date()
        date = st.date_input("Fecha del partido o torneo", value=default_date, min_value=pr0.data_end.date(), format="DD/MM/YYYY",
                             help="Afecta a la edad, el ranking, los días sin jugar y el ajuste por inactividad del Elo.")
        pr = get_predictor(str(date))
        include_inactive = st.toggle("Incluir jugadores inactivos", value=False,
                                     help="Por defecto solo aparecen quienes han jugado en el último año.")
        data_age(pr)
        with st.expander("Sobre los datos"):
            st.caption(f"Modelo: {pr.model_name}")
            st.caption("Partidos: Jeff Sackmann (CC BY-NC-SA 4.0) y, desde junio de 2026, TennisMyLife y Kalshi. Cuotas: conjunto "
                       "público de Kaggle. Uso no comercial. Las probabilidades son estimaciones, no consejos de apuesta.")

    options = player_options(pr, str(date), include_inactive)
    st.navigation(pages(pr, str(date), [p for p, _ in options], dict(options))).run()
