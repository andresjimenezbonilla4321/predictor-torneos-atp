"""
Añade características de HISTORIAL a cada partido: forma reciente, descanso,
inactividad, cansancio y cara a cara (head-to-head). También cómo ve la casa a
cada jugador, según las cuotas de sus partidos anteriores (market_level.py).

Entrada : atp_matches_elo.csv
Salida  : atp_matches_features.csv
          state/history.pkl  (estado final, para predecir partidos futuros)

Ejecutar:  python -m predictor.data.add_features

Igual que con el Elo: para cada partido se guarda primero lo que se sabía ANTES de
jugarlo y solo después se actualiza el historial con el resultado (sin fuga de datos).

Limitación de los datos: todos los partidos de un torneo tienen la misma fecha
(la de inicio), así que el descanso se mide entre torneos, no entre partidos.
"""
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from predictor.common import (FORM_WINDOW, LAYOFF_CAP, TABLES, history_state, round_blocks, save_state, to_day,
                              total_games, without_same_day)
from predictor.data import market_level

# ------------------------- CONFIGURACIÓN -------------------------
INPUT = "atp_matches_elo.csv"
OUTPUT = "atp_matches_features.csv"
KEEP_DAYS = max(60, LAYOFF_CAP + 1)   # historial de partidos que se guarda por jugador
# -----------------------------------------------------------------


def run_history(m):
    """Recorre los partidos en orden y devuelve (columnas pre-partido, estado final)."""
    day = to_day(m["tourney_date"].to_numpy())
    games = m["score"].apply(total_games).to_numpy()
    W, L = m["winner_id"].to_numpy(), m["loser_id"].to_numpy()
    n = len(m)

    recent = defaultdict(deque)                       # jugador -> [(día, juegos)] del último año
    results = defaultdict(lambda: deque(maxlen=FORM_WINDOW))   # jugador -> últimos resultados (1/0)
    last_day = {}                                     # jugador -> último día jugado (sin límite)
    h2h = defaultdict(int)                            # (a, b) -> victorias de a sobre b

    cols = ["form_w", "form_l", "rest_w", "rest_l", "layoff_w", "layoff_l",
            "games14_w", "games14_l", "h2h_w", "h2h_l"]
    out = {c: np.zeros(n) for c in cols}

    def state(p, d):
        dq = recent[p]
        while dq and d - dq[0][0] > KEEP_DAYS:
            dq.popleft()
        form, rest, layoff, g14 = history_state(dq, results[p], d)
        # si su último partido es anterior a la ventana guardada, la inactividad sigue siendo correcta
        if not dq and p in last_day:
            layoff = min(d - last_day[p], LAYOFF_CAP)
        return form, rest, layoff, g14

    for block in round_blocks(m):
        # ---- 1) Estado ANTES del partido ----
        for i in block:
            w, l, d = W[i], L[i], day[i]
            out["form_w"][i], out["rest_w"][i], out["layoff_w"][i], out["games14_w"][i] = state(w, d)
            out["form_l"][i], out["rest_l"][i], out["layoff_l"][i], out["games14_l"][i] = state(l, d)
            out["h2h_w"][i], out["h2h_l"][i] = h2h[(w, l)], h2h[(l, w)]
        # ---- 2) Actualizar con los resultados de la ronda ----
        for i in block:
            w, l, d = W[i], L[i], day[i]
            recent[w].append((d, games[i]))
            recent[l].append((d, games[i]))
            results[w].append(1)
            results[l].append(0)
            last_day[w] = last_day[l] = d
            h2h[(w, l)] += 1

    # estado final (dicts normales para poder guardarlos con pickle)
    return out, {
        "recent": {p: list(dq) for p, dq in recent.items()},
        "results": {p: list(dq) for p, dq in results.items()},
        "last_day": last_day,
        "h2h": dict(h2h),
    }


def main():
    m = pd.read_csv(TABLES / INPUT, low_memory=False, parse_dates=["tourney_date"])
    assert m["tourney_date"].is_monotonic_increasing, "El archivo debe estar ordenado por fecha"

    out, final = without_same_day(m, run_history)
    for c, v in out.items():
        m[c] = v

    m = market_level.add(m)
    m.to_csv(TABLES / OUTPUT, index=False)
    save_state("history", final)
    print(f"Partidos procesados: {len(m):,}")
    print(m[list(out)].describe().loc[["mean", "min", "max"]].round(2).T.to_string())
    print(f"Archivo guardado: {OUTPUT}")


if __name__ == "__main__":
    main()
