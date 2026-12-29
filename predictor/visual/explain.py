"""Cuenta con palabras qué es y qué vale cada neurona. Es lo que se lee al pulsar una."""
import hashlib

import numpy as np

from predictor.common import FEATURE_NAMES, NET_FEATURES
from predictor.model.neural import N_STATIC, PAD_SURF

# ------------------------- CONFIGURACIÓN -------------------------
# Entradas de la red, en el orden de neural.static_features y neural.context_features
STATE = ["Elo general", "Elo en la superficie", "Tendencia del Elo", "Ranking ATP", "Puntos ATP", "Edad", "Experiencia",
         "Forma reciente", "Descanso", "Días sin jugar", "Juegos en 14 días", "Puntos ganados al saque",
         "Puntos ganados al resto", "Aces", "Dobles faltas", "Primeros saques dentro", "Cómo lo ven las casas",
         "Partidos con cuota"]
CONTEXT = ["Pista dura", "Tierra", "Hierba", "Circuito principal", "Al mejor de 5", "Circuito femenino"]
GROUND = {0: "en pista dura", 1: "en tierra", 2: "en hierba", 3: "en moqueta"}

# Neuronas de la capa 1 que se entienden: nombre puesto al ver qué las enciende y activación alta habitual (percentil 99 en
# 3.000 partidos del circuito principal, 2024 - junio de 2026). Al reentrenar cambian de sitio: cada lista vale para una sola
# red, que se reconoce por la huella de sus pesos.
NAMED = {
    "4b9f7867f552": {                                                  # neural_trainval, la de docs/red_neuronal
        28: ("Nivel de élite", .84),
        53: ("Gran sacador", 1.06),
        121: ("Poco saque", .15),
        66: ("Veterano sin ritmo", .43),
        30: ("Flojo en hierba", .76),
    },
    "01f37f1069a6": {                                                  # neural_final, la de la web
        58: ("Nivel de élite", 1.31),
        107: ("Gran sacador", 1.11),
        35: ("Buen restador", .43),
        78: ("Veterano sin ritmo", .16),
        24: ("Flojo en hierba", .51),
    },
}
# -----------------------------------------------------------------


def named(net):
    """Las neuronas con nombre, o ninguna si la red no es una de las que se estudiaron."""
    weights = net.unit[0].weight.detach().cpu().numpy().tobytes()
    return NAMED.get(hashlib.sha1(weights).hexdigest()[:12], {})


def number(v, digits=2):
    """1.5 -> '+1,50'"""
    return f"{v:+.{digits}f}".replace(".", ",").replace("-", "−")


def size(v, digits=2):
    """El mismo número, sin signo."""
    return number(abs(v), digits)[1:]


def _match_read(tok, tday, tsurf, today):
    if tsurf == PAD_SURF:
        return "Hueco vacío: el jugador tiene menos partidos"
    won, rival_elo = tok[4] > 0, 1650 + 200 * tok[1]                   # deshace la escala de neural.match_tokens
    result = "Ganó a" if won else "Perdió contra"
    return (f"{result} un rival de Elo {rival_elo:.0f}, {GROUND.get(int(tsurf), 'en pista desconocida')}, "
            f"en un torneo de hace {int(today - tday)} días")


def matches_read(match, s):
    """Qué partido lee cada una de las primeras neuronas del jugador s, del más antiguo al más reciente."""
    past = zip(match["tok"][s][::-1], match["tday"][s][::-1], match["tsurf"][s][::-1])
    return [_match_read(*p, match["day"][0]) for p in past]


def explain_player(p, match, s, names):
    """[nombre, qué vale] de las neuronas de un jugador, en el orden en que las coloca scene.scene."""
    def layer(title, values):
        return [[f"{title}, neurona {j + 1}", f"Vale {number(v)}"] for j, v in enumerate(values)]

    first = layer("Capa 1", p["d1"])
    for j, (name, _) in names.items():
        first[j][0] += f": {name}"
    return [
        *([text, f"Se lleva el {size(100 * a, 1)} % de la atención"] for text, a in zip(matches_read(match, s), p["att"])),
        *layer("Memoria", p["memory"]),
        *([name, f"{number(v, 1)} (0 es lo normal)"] for name, v in zip(STATE, p["extra"])),
        *([name, "Sí" if v else "No"] for name, v in zip(CONTEXT, p["extra"][N_STATIC:])),
        *first,
        *layer("Capa 2", p["d2"]),
    ]


def explain_duel(duel, who, p_a):
    """Lo mismo para el duelo, las diferencias y la respuesta."""
    titles = [f"Duelo, neurona {j + 1}" for j in range(len(duel["out"]))] + [f"Diferencia: {FEATURE_NAMES[f]}" for f in NET_FEATURES]
    push = np.r_[duel["out"], duel["linear"]]
    return [
        *([title, f"Empuja hacia {who[int(v < 0)]} con fuerza {size(v)}"] for title, v in zip(titles, push)),
        *([f"Respuesta: {name}", f"{size(100 * p, 1)} % de ganar"] for name, p in zip(who, (p_a, 1 - p_a))),
    ]
