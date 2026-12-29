"""Lo que comparten las pantallas: modelo, tablas, jugadores y controles para elegir un partido."""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import streamlit as st

from predictor.common import TABLES, WTA_SERVE, newest
from predictor.model.predict import Predictor
from predictor.web.style import number

SURFACES = {"Dura": "Hard", "Tierra": "Clay", "Hierba": "Grass"}
SURF_ES = {v: k for k, v in SURFACES.items()} | {"Carpet": "Moqueta"}


@st.cache_resource(show_spinner=False)
def network_thread():
    """
    El único hilo que usa la red. Streamlit abre uno nuevo en cada clic y, con Python 3.15, PyTorch 2.14 cierra el programa
    cuando lo usa un hilo después de que haya terminado otro que también lo usó.
    """
    return ThreadPoolExecutor(1)


class SafeNetwork:
    """La red, pero calculando siempre en network_thread."""

    def __init__(self, network):
        self.network, self.name = network, network.name

    def pairs_proba(self, *args, **kw):
        return network_thread().submit(self.network.pairs_proba, *args, **kw).result()

    def pair_scores(self, *args, **kw):
        return network_thread().submit(self.network.pair_scores, *args, **kw).result()


@st.cache_resource(show_spinner="Cargando modelo y estado de los jugadores…")
def get_predictor(date, wta=False):
    pr = network_thread().submit(Predictor, date=date, folder=newest(wta), wta=wta).result()
    if pr.neural is not None:
        pr.neural = SafeNetwork(pr.neural)
    return pr


@st.cache_data(show_spinner=False)
def load_csv(name, **kw):
    path = TABLES / name
    return pd.read_csv(path, **kw) if path.exists() else None


@st.cache_data(show_spinner="Leyendo el historial de partidos…")
def load_matches(wta=False):
    cols = ["tourney_date", "tourney_name", "tourney_level", "surface", "round", "winner_id", "loser_id",
            "winner_name", "loser_name", "score", "elo_w", "elo_l", "elo_surf_w", "elo_surf_l"]
    folder = newest(wta) or (WTA_SERVE.parent if wta else TABLES)
    return pd.read_csv(folder / "atp_matches_elo.csv", usecols=cols, parse_dates=["tourney_date"])


@st.cache_data(show_spinner=False)
def player_options(_pr, date_key, include_inactive):
    """(id, etiqueta) de los jugadores, ordenados por Elo actual."""
    last = _pr.elo["last_day"]
    ids = [p for p in _pr.elo["gen_r"] if include_inactive or _pr.day - last.get(p, -10**9) <= 365]
    ids.sort(key=lambda p: -_pr.current_elo(p))
    return [(p, f"{_pr.name(p)} · Elo {_pr.current_elo(p):.0f}") for p in ids]


def pct(x):
    return f"{number(100 * x)} %"


def choose_match(key, ids, labels):
    """
    Los controles para elegir un partido: jugadores, superficie, sets y circuito. Streamlit olvida los controles al cambiar de
    pantalla, así que lo elegido se guarda aparte y se conserva entre «Partido» y «La red en vivo».
    """
    saved = st.session_state.get("match", {})
    place = lambda options, name, other=0: options.index(saved[name]) if saved.get(name) in options else other
    levels = ["Principal (ATP)", "Challenger"]
    c1, c2 = st.columns(2)
    a = c1.selectbox("Jugador A", ids, index=place(ids, "a"), format_func=labels.get, key=f"{key}_a")
    b = c2.selectbox("Jugador B", ids, index=place(ids, "b", min(1, len(ids) - 1)), format_func=labels.get, key=f"{key}_b")
    c3, c4, c5 = st.columns(3)
    names = list(SURFACES)
    surface = c3.segmented_control("Superficie", names, default=names[place(names, "surface")], required=True, key=f"{key}_surf")
    best_of = c4.segmented_control("Sets", [3, 5], default=[3, 5][place([3, 5], "best_of")], required=True, key=f"{key}_bo",
                                   format_func=lambda x: f"Al mejor de {x}")
    level = c5.segmented_control("Circuito", levels, default=levels[place(levels, "level")], required=True, key=f"{key}_lvl")
    st.session_state["match"] = {"a": a, "b": b, "surface": surface, "best_of": best_of, "level": level}
    return a, b, SURFACES[surface], best_of, level == levels[0]
