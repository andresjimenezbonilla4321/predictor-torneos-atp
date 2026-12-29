"""Lo que comparten las pestañas: modelo, tablas, jugadores y controles para elegir un partido."""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import streamlit as st

from predictor.common import TABLES, newest
from predictor.model.predict import Predictor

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
def get_predictor(date):
    pr = network_thread().submit(Predictor, date=date, folder=newest()).result()
    if pr.neural is not None:
        pr.neural = SafeNetwork(pr.neural)
    return pr


@st.cache_data(show_spinner=False)
def load_csv(name, **kw):
    path = TABLES / name
    return pd.read_csv(path, **kw) if path.exists() else None


@st.cache_data(show_spinner="Leyendo el historial de partidos…")
def load_matches():
    cols = ["tourney_date", "tourney_name", "tourney_level", "surface", "round", "winner_id", "loser_id",
            "winner_name", "loser_name", "score", "elo_w", "elo_l", "elo_surf_w", "elo_surf_l"]
    return pd.read_csv((newest() or TABLES) / "atp_matches_elo.csv", usecols=cols, parse_dates=["tourney_date"])


@st.cache_data(show_spinner=False)
def player_options(_pr, date_key, include_inactive):
    """(id, etiqueta) de los jugadores, ordenados por Elo actual."""
    last = _pr.elo["last_day"]
    ids = [p for p in _pr.elo["gen_r"] if include_inactive or _pr.day - last.get(p, -10**9) <= 365]
    ids.sort(key=lambda p: -_pr.current_elo(p))
    return [(p, f"{_pr.name(p)} · Elo {_pr.current_elo(p):.0f}") for p in ids]


def pct(x):
    return f"{x * 100:.1f} %"


def choose_match(key, ids, labels):
    """Los controles para elegir un partido: jugadores, superficie, sets y circuito."""
    c1, c2 = st.columns(2)
    a = c1.selectbox("Jugador A", ids, index=0, format_func=labels.get, key=f"{key}_a")
    b = c2.selectbox("Jugador B", ids, index=1 if len(ids) > 1 else 0, format_func=labels.get, key=f"{key}_b")
    c3, c4, c5 = st.columns(3)
    surface = SURFACES[c3.radio("Superficie", list(SURFACES), horizontal=True, key=f"{key}_surf")]
    best_of = c4.radio("Sets", [3, 5], horizontal=True, format_func=lambda x: f"Al mejor de {x}", key=f"{key}_bo")
    is_main = c5.radio("Circuito", ["Principal (ATP)", "Challenger"], horizontal=True, key=f"{key}_lvl") == "Principal (ATP)"
    return a, b, surface, best_of, is_main
