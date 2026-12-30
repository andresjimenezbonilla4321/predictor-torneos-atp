"""
Primer set, sets, hándicap y total de juegos, a partir del marcador que aprende la red (tarea M-13 de docs/registro.md).

La red dice cómo quedaría el marcador si gana cada uno (neural.SCORES). Aquí se juntan los dos casos según la probabilidad de
que gane cada jugador, así que todo cuadra con quién gana. Vale para partidos que se terminan: con retirada, las casas suelen
anular estas apuestas.

Son pronósticos orientativos. Este archivo mide cuánto se desvían en partidos que la red no vio al entrenar.

Entrada : data/tables/atp_matches_serve.csv y models/neural_trainval.pt (entrenada hasta 2023)
Salida  : reports/scores_report.txt

Ejecutar:  python -m predictor.model.scores
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from predictor.common import REPORTS, RESERVE_START, TABLES

# ------------------------- CONFIGURACIÓN -------------------------
LINES = 5                  # líneas de hándicap y de total que se dan, alrededor de la más igualada
CHECK_FROM = "2024-01-01"  # primer partido que neural_trainval no vio al entrenar
TOLERANCE = 0.01           # umbral de M-13: desviación media de un punto, o un IC 95 % que incluya el 0
# -----------------------------------------------------------------


@dataclass(frozen=True)
class Forecast:
    """Lo que se espera de un partido entre A y B. Son probabilidades, siempre desde el lado de A."""
    best_of: int
    win: float
    first_set: float
    sets: list             # [("2–0", p), ("2–1", p), ("1–2", p), ("0–2", p)]
    handicap: list         # [(-3.5, p), …]: A gana en juegos después de sumarle la línea
    total: list            # [(22.5, p), …]: se juegan más juegos que la línea


def combine(p, scores, best_of):
    """
    Junta los dos casos en muchos partidos a la vez. p: probabilidad de que gane A; scores: (partidos, 2, neural.N_SCORES),
    el marcador si gana A y si gana B. Devuelve, por partido: primer set para A, sets de mejor a peor para A, total de juegos
    (desde el valor más bajo de SCORES) y juegos de A menos los de B (de -m a m).
    """
    from predictor.model.neural import SCORE_AT
    p = np.asarray(p, dtype=float)[:, None]
    part = lambda name: (p * scores[:, 0, SCORE_AT[name]], (1 - p) * scores[:, 1, SCORE_AT[name]])
    (a, b), first = part("set1"), slice(None, None, -1)
    set1 = a[:, 1] + b[:, 0]
    a, b = part(f"lost{best_of}")
    sets = np.hstack([a, b[:, first]])
    games = sum(part(f"games{best_of}"))
    a, b = part(f"margin{best_of}")
    low, n = margin_range(best_of)
    margin = np.zeros((len(p), 2 * (low + n - 1) + 1))
    margin[:, -n:] += a
    margin[:, :n] += b[:, first]
    return set1, sets, games, margin


def margin_range(best_of):
    from predictor.model.neural import SCORES
    return SCORES[f"margin{best_of}"]


def set_scores(best_of):
    """Los marcadores en sets en el orden de combine: 2–0, 2–1, 1–2, 0–2."""
    need = best_of // 2 + 1
    return [f"{need}–{k}" for k in range(need)] + [f"{k}–{need}" for k in reversed(range(need))]


def _closest(lines, p):
    """Las LINES líneas seguidas con la más igualada en el centro."""
    start = int(np.clip(np.abs(p - 0.5).argmin() - LINES // 2, 0, len(p) - LINES))
    return [(float(line), float(q)) for line, q in zip(lines[start:start + LINES], p[start:start + LINES])]


def forecast(p, scores, best_of):
    """El pronóstico completo de un partido. p: probabilidad de que gane A; scores: NeuralModel.pair_scores."""
    from predictor.model.neural import SCORES
    set1, sets, games, margin = (x[0] for x in combine([p], scores[None], best_of))
    more = lambda dist: np.clip(1 - np.cumsum(dist)[:-1], 0, 1)                 # por encima de cada valor, menos el último
    low, reach = SCORES[f"games{best_of}"][0], len(margin) // 2
    handicap = (-np.arange(-reach, reach) - 0.5)[::-1]        # A gana con hándicap h si su diferencia de juegos es mayor que -h
    return Forecast(best_of, float(p), float(set1), list(zip(set_scores(best_of), map(float, sets))),
                    _closest(handicap, more(margin)[::-1]), _closest(low + np.arange(len(games) - 1) + 0.5, more(games)))


# ------------------------------- Cuánto se desvían -------------------------------
def markets(p, scores, labels):
    """
    {mercado: (previsto, real)} mirando cada partido desde el favorito. p: probabilidad del ganador real; scores:
    NeuralModel.past_scores; labels: neural.score_labels (-1: no cuenta).
    """
    from predictor.model.neural import SCORES
    favourite = p >= 0.5                                                        # el favorito es quien ganó
    scores = np.where(favourite[:, None, None], scores, scores[:, ::-1])
    p = np.where(favourite, p, 1 - p)
    real = {name: np.where(labels[:, j] >= 0, labels[:, j] + low, np.nan) for j, (name, (low, _)) in enumerate(SCORES.items())}
    out = {}

    def add(name, rows, expected, happened):
        out[name] = (np.flatnonzero(rows), expected[rows], happened[rows].astype(float))

    known = labels[:, 0] >= 0
    add("El favorito gana el primer set", known, combine(p, scores, 3)[0], (real["set1"] == 1) == favourite)
    for best_of, line in ((3, 22.5), (5, 38.5)):
        rows = ~np.isnan(real[f"lost{best_of}"])
        _, sets, games, margin = combine(p, scores, best_of)
        low, reach, need = SCORES[f"games{best_of}"][0], margin.shape[1] // 2, best_of // 2 + 1
        where = f"Al mejor de {best_of}: "
        over = games[:, np.arange(games.shape[1]) + low > line].sum(1)
        add(where + ("hay tercer set" if best_of == 3 else "más de 3 sets"), rows, 1 - sets[:, 0] - sets[:, -1], real[f"lost{best_of}"] > 0)
        add(where + f"más de {line:g} juegos".replace(".", ","), rows, over, real[f"games{best_of}"] > line)
        if best_of == 3:
            add(where + f"el favorito gana {need}–0", rows, sets[:, 0], favourite & (real["lost3"] == 0))
            add(where + "el favorito gana por 4 juegos o más", rows, margin[:, reach + 4:].sum(1), favourite & (real["margin3"] >= 4))
    return out


def report(say):
    from predictor.model.evaluate import loss, paired
    from predictor.model.neural import NeuralModel, prepare
    data, k, _ = prepare(pd.read_csv(TABLES / "atp_matches_serve.csv", low_memory=False, parse_dates=["tourney_date"]))
    rows = np.flatnonzero((k["tourney_date"] >= CHECK_FROM) & (k["tourney_date"] < RESERVE_START))
    net = NeuralModel.load("neural_trainval")
    found = markets(net.winner_proba(data, rows), net.past_scores(data, rows), data["score"][rows])
    tourney = k["tourney_id"].to_numpy()[rows]

    say(f"SETS Y JUEGOS | cuánto se desvía la red en {len(rows):,} partidos que no vio, del {CHECK_FROM} hasta antes del "
        f"{RESERVE_START} | reserva final cerrada")
    say("Diferencia: lo previsto menos lo real, en puntos. Mejora: log-loss frente a decir siempre la frecuencia real. IC 95 %\n")
    say(f"   {'':46s} {'partidos':>8s} {'previsto':>8s} {'real':>6s} {'diferencia':>13s} {'mejora log-loss':>18s}")
    good = 0
    for name, (i, expected, happened) in found.items():
        gap, wide = paired(expected - happened, tourney[i])
        always, said = (loss(np.where(happened == 1, q, 1 - q)) for q in (happened.mean(), expected))
        better, wide_better = paired(always - said, tourney[i])
        ok = abs(gap) <= max(wide, TOLERANCE)
        good += ok
        say(f"   {name:46s} {len(i):8,d} {expected.mean():8.1%} {happened.mean():6.1%} {100 * gap:+6.1f} ± {100 * wide:.1f} "
            f"{better:+9.4f} ± {wide_better:.4f}  {'sí' if ok else 'NO'}")
    say(f"\nCumplen {good} de {len(found)}: diferencia de un punto como mucho, o que puede ser casualidad.")


def main():
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(t)

    report(say)
    (REPORTS / "scores_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
