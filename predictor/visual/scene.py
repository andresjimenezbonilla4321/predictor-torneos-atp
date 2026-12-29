"""Coloca las neuronas en 3D y elige las conexiones que se pintan: con todas no se vería nada."""
import numpy as np

from predictor.model.neural import SEQ_LEN
from predictor.visual.explain import explain_duel, explain_player

# ------------------------- CONFIGURACIÓN -------------------------
STRONGEST = 3                                   # conexiones que se pintan de cada neurona
IN_PANEL = 5                                    # aportaciones que se cuentan al pulsarla
X = (-430, -210, 0, 200, 390, 560)              # posición de cada capa: partidos, memoria, capa 1, capa 2, duelo y respuesta
GAP, STEP = 122, 16                             # separación entre jugadores y entre neuronas
LIT = .25                                       # desde qué parte de su activación alta se da por encendida una neurona con nombre
# -----------------------------------------------------------------


def brightness(v):
    """De 0 a 1, para que unos pocos valores muy altos no apaguen a los demás."""
    v = np.abs(v)
    return np.clip(v / (np.quantile(v, .97) + 1e-9), 0, 1)


def grid(n, x, y, rows=8):
    """n neuronas en una pared perpendicular al avance de la señal, centrada en la altura y."""
    k, cols = np.arange(n), int(np.ceil(n / rows))
    return np.column_stack([np.full(n, float(x)), y + ((rows - 1) / 2 - k % rows) * STEP, (k // rows - (cols - 1) / 2) * STEP])


class Scene:
    """
    Lo que se dibuja:
      nodes  neuronas [x, y, z, brillo, jugador, capa, orden]
      edges  conexiones [desde, hasta, fuerza]
      into   lo que más pesa en cada neurona [[de cuál, % con signo], ...], contando todas sus entradas y no solo las pintadas
    """

    def __init__(self):
        self.nodes, self.edges, self.into = [], [], {}

    def add(self, places, light, side, layer):
        """Añade una capa y devuelve los números de sus neuronas."""
        first, side = len(self.nodes), np.broadcast_to(side, len(places))
        for order, (place, v, s) in enumerate(zip(places, light, side)):
            self.nodes.append([*np.round(place, 1).tolist(), round(float(v), 3), int(s), layer, order])
        return first + np.arange(len(places))

    def edge(self, a, b, w):
        self.edges.append([int(a), int(b), round(float(w), 3)])

    def connect(self, sources, targets, c):
        """Pinta las conexiones más fuertes. c[j, i]: lo que aporta sources[i] a targets[j]."""
        top = np.argsort(-np.abs(c), axis=1)[:, :STRONGEST]
        w = brightness(np.take_along_axis(c, top, 1))
        for j, target in enumerate(targets):
            for k, i in enumerate(top[j]):
                self.edge(sources[i], target, w[j, k])

    def explain(self, sources, targets, c):
        """Apunta qué parte de cada neurona viene de cada una de sus entradas."""
        share = 100 * c / (np.abs(c).sum(1, keepdims=True) + 1e-9)
        for target, row in zip(targets, share):
            top = np.argsort(-np.abs(row))[:IN_PANEL]
            self.into[int(target)] = [[int(sources[i]), round(float(row[i]))] for i in top if abs(row[i]) >= .5]


def _add_player(s, p, side):
    """Las neuronas y conexiones de un jugador. Devuelve los números de su primera y su segunda capa."""
    y = GAP * (1 - 2 * side)
    read = s.add(grid(SEQ_LEN, X[0], y), p["att"] / p["att"].max(), side, 0)
    memory = s.add(grid(len(p["memory"]), X[1], y), brightness(p["memory"]), side, 1)
    extra = s.add(grid(len(p["extra"]), X[1] + 30, y * .27, 2), brightness(p["extra"]), side, 1)
    one = s.add(grid(len(p["d1"]), X[2], y), brightness(p["d1"]), side, 2)
    two = s.add(grid(len(p["d2"]), X[3], y), brightness(p["d2"]), side, 3)

    s.connect(read, memory, p["reading"])
    s.connect(memory, one, p["memory_d1"])
    for i, node in enumerate(extra):                                    # el estado actual: cada dato, a quien más le importa
        s.edge(node, one[np.abs(p["extra_d1"][:, i]).argmax()], .6)
    s.connect(one, two, p["d1_d2"])

    s.explain(read, memory, p["reading"])
    s.explain(np.r_[memory, extra], one, np.hstack([p["memory_d1"], p["extra_d1"]]))
    s.explain(one, two, p["d1_d2"])
    return one, two


def _add_duel(s, duel, second, p_a):
    """El enfrentamiento, las diferencias que van directas y la respuesta."""
    favors = (duel["out"] < 0).astype(int)
    fight = s.add(grid(len(favors), X[4], 0, 10), brightness(duel["out"]), favors, 4)
    for side, c in enumerate(np.hsplit(duel["in"], 2)):
        s.connect(second[side], fight, c)
    direct = s.add(grid(len(duel["linear"]), X[4], -150, 2), brightness(duel["linear"]), (duel["linear"] < 0).astype(int), 4)
    answer = s.add(np.array([[X[5], 70., 0.], [X[5], -70., 0.]]), [p_a, 1 - p_a], np.array([0, 1]), 5)
    for nodes, c in ((fight, duel["out"]), (direct, duel["linear"])):
        for node, v, w in zip(nodes, c, brightness(c)):
            s.edge(node, answer[int(v < 0)], w)

    last = np.r_[duel["out"], duel["linear"]]
    s.explain(np.concatenate(second), fight, duel["in"])
    s.explain(np.r_[fight, direct], answer, np.stack([last, -last]))


def _labels():
    """Los rótulos de las capas [texto, x, y, z, capa]."""
    top = GAP + 5.2 * STEP
    return [[f"{SEQ_LEN} partidos", X[0], top, 0, 0], ["Memoria", X[1], top, 0, 1], ["Capa 1", X[2], top, 0, 2],
            ["Capa 2", X[3], top, 0, 3], ["Duelo", X[4], 6.6 * STEP, 0, 4], ["diferencias", X[4], -150 - 2.2 * STEP, 0, 4]]


def scene(players, duel, p_a, names, match, who):
    """
    Todo lo que necesita la animación de un partido. players, duel: activations.activations; names: explain.named;
    who: nombres de los dos jugadores.
    """
    s, second, tags, info = Scene(), [], [], []
    for side, p in enumerate(players):
        one, two = _add_player(s, p, side)
        second.append(two)
        tags += [[int(one[j]), name, int(p["d1"][j] > LIT * high)] for j, (name, high) in names.items()]
        info += explain_player(p, match, side, names)
    _add_duel(s, duel, second, p_a)
    info += explain_duel(duel, who, p_a)
    return {"nodes": s.nodes, "edges": s.edges, "labels": _labels(), "tags": tags, "info": info, "into": s.into}
