"""
Cómo ve la casa a cada jugador: cuánto más fuerte o más débil que su Elo, según el último precio de sus partidos ANTERIORES
(R-07, y desde S-27 con el cálculo de S-22).

El Elo solo aprende de quién gana. La casa también sabe quién está lesionado, quién viene cansado o quién es mejor de lo que
dicen sus resultados. Del partido que se predice no se usa ningún precio: solo los de los que ya se jugaron.

Con el último precio de cada partido se mira cuántos puntos de Elo separan a los dos según la casa y cuántos según nuestro Elo.
La diferencia se reparte entre los dos jugadores. Cada uno tiene un nivel general y otro en cada superficie, los dos con su
margen de duda (un filtro de Kalman): la duda crece con los días sin precio, y cuanto más se duda, más mueve el precio siguiente.

Precios: la media de bet365, Ladbrokes y Unibet (markets/opening.py), desde 2014, y, al poner los datos al día (live.py), el de
Kalshi 5 minutos antes de empezar. Quien no tiene partidos con precio se queda en 0, que es fiarse del Elo. Los partidos
femeninos llevan los suyos desde T-05, y solo los usa su red: a la masculina no le ayudan (neural.prepare_training).

La llama add_features.py, que escribe market_w, market_l, market_n_w, market_n_l y market_gap_w.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from predictor.common import RESERVE_START, WORK_DIR, round_blocks, save_state, to_day, without_same_day

# Elegidos con partidos hasta 2018, por lo bien que se adivina el siguiente cierre. Las dudas son varianzas, en puntos de Elo²
START, START_SURFACE = 7269.857538199476, 2657.2177126229194       # duda de quien no tiene precios: 85 y 52 puntos
GROW, GROW_SURFACE = 3.9314344532773378, 2.7582173714336826        # lo que crece la duda cada día sin precio
NOISE = 3466.948485270935                                          # lo que baila un precio suelto: 59 puntos
FORGET = 275.7087820729271                                         # días en los que el nivel pierde dos tercios
LEARNED = 0.019311618084565888                                     # parte de lo que se mueve el Elo que ya estaba en el nivel
SURFACE = {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 0}
LIMIT = 500               # puntos de Elo como mucho en un partido
CLIP = (.02, .98)
ELO = 400 / np.log(10)    # puntos de Elo por unidad de logit
# según la carpeta en la que se trabaja: ¿lo llama live.py?, ¿son los partidos femeninos?
LIVE = re.fullmatch(r"live(_wta)?(_nuevo)?", Path(WORK_DIR or "").name) is not None
WTA = re.fullmatch(r"(live_)?wta(_nuevo)?", Path(WORK_DIR or "").name) is not None


def book_close(wta=False):
    """Probabilidad del ganador al cerrar, media de las casas sin margen, una fila por partido. Vacío si no hay archivo de cuotas."""
    from predictor.markets.compare_odds import remove_margin
    from predictor.markets.opening import KEY, MATCHED, MATCHED_WTA, load
    path = MATCHED_WTA if wta else MATCHED
    if not path.exists():
        return pd.DataFrame(columns=[*KEY, "close"])
    o = load(path)
    p = [pd.Series(np.asarray(remove_margin(o[f"{h}_win_close_w"], o[f"{h}_win_close_l"])), index=o.index) for h in ("b365", "lad", "uni")]
    return o[KEY].assign(close=pd.concat(p, axis=1).mean(axis=1)).dropna().drop_duplicates(KEY)


def kalshi_close(m, wta=False):
    """Lo mismo con el punto medio de Kalshi 5 minutos antes de empezar, para los partidos de m: una serie con su posición en m."""
    from predictor.markets import kalshi
    if not (kalshi.DIR / "markets.csv.gz").exists():
        return pd.Series(dtype=float)
    q = kalshi.quotes(kalshi.load_events(("wta",) if wta else ("atp", "challenger"), open_reserve=True), 5)
    mid = (q["bid"] + q["ask"]) / 200
    q = q.assign(close=np.where(q["target"] == 1, mid, 1 - mid), row=kalshi.match_events(q, m))
    return q[(q["row"] >= 0) & q["close"].notna()].drop_duplicates("row").set_index("row")["close"]


def closing(m, live=None, wta=None):
    """Probabilidad que daba el mercado al ganador de cada partido de m justo antes de empezar; NaN si no se sabe."""
    from predictor.markets.opening import KEY
    wta = WTA if wta is None else wta
    p = m[KEY].merge(book_close(wta), on=KEY, how="left")["close"].to_numpy(dtype=float, copy=True)
    if LIVE if live is None else live:
        recent = m[(m["tourney_date"] >= pd.Timestamp(RESERVE_START) - pd.Timedelta(days=30)) & (m["level_source"] != "futures")]
        k = kalshi_close(recent.reset_index(drop=True), wta)
        rows = np.flatnonzero(m.index.isin(recent.index))[k.index.to_numpy(dtype=int)]
        p[rows] = np.where(np.isnan(p[rows]), k.to_numpy(), p[rows])
    return p


def level(state, p, elo, day, surface):
    """
    Cómo ve la casa a un jugador ese día en esa superficie: (puntos de Elo que le suma o le quita, a cuántos partidos con precio
    equivale lo que se sabe de él, y sus dos partes: general y superficie, cada una con su duda).
    """
    s = SURFACE.get(surface, 0)
    if p not in state:
        return 0.0, 0.0, (0.0, START, 0.0, START_SURFACE)
    general, doubt, last, last_elo, on, on_doubt, on_last = state[p]
    # con los días se vuelve a 0 y crece la duda; lo que ya ha subido o bajado el Elo se descuenta
    general = (general - LEARNED * (elo - last_elo)) * np.exp(-(day - last) / FORGET)
    doubt = min(doubt + GROW * (day - last), START)
    ground, ground_doubt = on[s] * np.exp(-(day - on_last[s]) / FORGET), min(on_doubt[s] + GROW_SURFACE * (day - on_last[s]), START_SURFACE)
    known = NOISE * max(1 / (doubt + ground_doubt) - 1 / (START + START_SURFACE), 0)
    return general + ground, known, (general, doubt, ground, ground_doubt)


def _learn(state, p, elo, day, surface, seen, surprise, total):
    """Corrige el nivel de un jugador con lo que ha sorprendido el precio; cuanto más se duda, más se mueve."""
    s, (general, doubt, ground, ground_doubt) = SURFACE.get(surface, 0), seen
    on, on_doubt, on_last = ([*x] for x in state[p][4:]) if p in state else ([0.0] * 3, [START_SURFACE] * 3, [day] * 3)
    on[s], on_doubt[s], on_last[s] = ground + ground_doubt / total * surprise, ground_doubt * (1 - ground_doubt / total), day
    state[p] = (general + doubt / total * surprise, doubt * (1 - doubt / total), day, elo, on, on_doubt, on_last)


def price_gap(m):
    """Puntos de Elo que la casa le da de más al ganador de cada partido, comparada con nuestro Elo; NaN si no hay precio."""
    p = m["close"].clip(*CLIP).to_numpy(dtype=float)
    general = (m["elo_w"] - m["elo_l"]).to_numpy(dtype=float)
    surface = (m["elo_surf_w"] - m["elo_surf_l"]).to_numpy(dtype=float)
    return np.clip(ELO * np.log(p / (1 - p)) - (general + np.where(np.isnan(surface), general, surface)) / 2, -LIMIT, LIMIT)


def run_market(m):
    """
    Recorre los partidos en orden y devuelve (columnas, estado final). m necesita el Elo y `close`. market_gap_w es del propio
    partido, no de antes: la red solo lo lee en los partidos ya jugados del historial.
    """
    W, L, n = m["winner_id"].to_numpy(), m["loser_id"].to_numpy(), len(m)
    elo_w, elo_l = m["elo_w"].to_numpy(dtype=float), m["elo_l"].to_numpy(dtype=float)
    day, ground, gap = to_day(m["tourney_date"].to_numpy()), m["surface"].tolist(), price_gap(m)
    out, state = {c: np.zeros(n) for c in ("market_w", "market_l", "market_n_w", "market_n_l")}, {}
    for block in round_blocks(m):
        for i in block:
            out["market_w"][i], out["market_n_w"][i], _ = level(state, W[i], elo_w[i], day[i], ground[i])
            out["market_l"][i], out["market_n_l"][i], _ = level(state, L[i], elo_l[i], day[i], ground[i])
        for i in block:
            if not np.isnan(gap[i]):
                a, b = level(state, W[i], elo_w[i], day[i], ground[i]), level(state, L[i], elo_l[i], day[i], ground[i])
                total, surprise = NOISE + a[2][1] + a[2][3] + b[2][1] + b[2][3], gap[i] - (a[0] - b[0])
                _learn(state, W[i], elo_w[i], day[i], ground[i], a[2], surprise, total)
                _learn(state, L[i], elo_l[i], day[i], ground[i], b[2], -surprise, total)
    return out | {"market_gap_w": gap}, state


def add(m):
    """Añade a m las columnas market_* y guarda el estado final."""
    out, final = without_same_day(m.assign(close=closing(m)), run_market)
    save_state("market", final)
    return m.assign(**out)
