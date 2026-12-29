"""
Dibuja la red neuronal trabajando en partidos reales: docs/red_neuronal.html (en vivo) y docs/red_neuronal.webp
La web (app.py) usa lo mismo para enseñar la red con el partido que se elija.

No es un dibujo genérico. Cada punto es una neurona de la primera de las cinco redes y cada señal que viaja es una
aportación real (peso x activación) en ese partido. Una neurona se enciende cuando le llegan sus señales y solo
entonces las pasa a las siguientes. De cada neurona se pintan sus tres conexiones más fuertes: con todas no se vería
nada. Al pulsar una se ve qué vale, qué la enciende y a quién avisa. La probabilidad final es la del modelo completo; en
la página de docs, el entrenado solo hasta 2023.

Cómo se hace:
  1. Se pasa cada partido por la red y se guarda lo que calcula cada capa.
  2. Se colocan las neuronas en 3D y se eligen las conexiones que más pesan.
  3. Se escriben esos números en network_template.html, que hace la animación en el navegador.
  4. Edge o Chrome, sin ventana, pinta los fotogramas y con ellos se monta la imagen animada del README.

Ejecutar:  python draw_network.py
           python draw_network.py --no-image
"""
import argparse
import base64
import hashlib
import io
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from common import FEATURE_NAMES, FEATURES
from neural import (N_CTX, N_STATIC, PAD_SURF, SEQ_LEN, NeuralModel, context_features, pad_history, prepare, static_features,
                    surface_code)

# ------------------------- CONFIGURACIÓN -------------------------
TEMPLATE, PAGE, IMAGE = Path("network_template.html"), Path("docs/red_neuronal.html"), Path("docs/red_neuronal.webp")
MATCHES = (("Roland Garros", 2025, "F"), ("Wimbledon", 2025, "SF"), ("Australian Open", 2025, "F"))
ROUNDS = {"F": "Final", "SF": "Semifinal", "QF": "Cuartos de final"}
STRONGEST = 3                                                      # conexiones que se pintan de cada neurona
SIZE, FPS, QUALITY = (960, 540), 15, 60                            # de la imagen animada
X = (-430, -210, 0, 200, 390, 560)                                 # posición de cada capa
GAP, STEP = 122, 16                                                # separación entre jugadores y entre neuronas
STEPS = ["Lee los últimos partidos de cada jugador, del más antiguo al más reciente",
         "Cada partido manda su señal a la memoria: los que más importan pesan más",
         "La memoria y el estado actual se juntan en la primera capa",
         "Cada neurona solo pasa la señal cuando la ha recibido",
         "Los dos jugadores se enfrentan: cada neurona se inclina hacia uno",
         "Todas las señales llegan a la respuesta"]
# Neuronas de la capa 1 que se entienden: nombre puesto al ver qué las enciende y activación alta habitual (percentil 99 en
# 3.000 partidos del circuito principal, 2024 - junio de 2026). Al reentrenar cambian de sitio: solo valen para esta red.
NAMED_NET = "ac7bea936a06"
NAMED = {116: ("Nivel de élite", 1.11), 109: ("Gran sacador", .99), 72: ("Buen restador", .62), 45: ("Veterano sin ritmo", .27),
         90: ("Flojo en hierba", .32)}
LIT = .25                                                          # desde qué parte de esa activación se da por encendida
STATE = ["Elo general", "Elo en la superficie", "Tendencia del Elo", "Ranking ATP", "Puntos ATP", "Edad", "Experiencia",
         "Forma reciente", "Descanso", "Días sin jugar", "Juegos en 14 días", "Puntos ganados al saque",
         "Puntos ganados al resto", "Aces", "Dobles faltas", "Primeros saques dentro"]
CONTEXT = ["Pista dura", "Tierra", "Hierba", "Circuito principal", "Al mejor de 5", "Circuito femenino"]
GROUND = {0: "en pista dura", 1: "en tierra", 2: "en hierba", 3: "en moqueta"}
# -----------------------------------------------------------------


# ------------------------------- lo que calcula la red -------------------------------
def past_match(data, row):
    """Lo que recibe la red en un partido ya jugado: A es quien ganó y B quien perdió."""
    ix = data["seq"][row]
    return {"static": np.stack([data["w"][row], data["l"][row]]), "tok": data["tok"][ix], "tday": data["tday"][ix],
            "tsurf": data["tsurf"][ix], "ctx": data["ctx"][[row]], "day": data["day"][[row]], "surf": data["surf"][[row]],
            "diffs": data["diffs"][row]}


def future_match(pr, a, b, surface, best_of, is_main=1):
    """Lo mismo para un partido por jugar. pr: predict.Predictor; a, b: ids de los jugadores."""
    X, ids, state = pr.pair_features([(a, b)], surface, best_of, is_main=is_main)
    tok, tday, tsurf = pad_history([pr.sequences.get(p) for p in ids])
    return {"static": static_features(state), "tok": tok, "tday": tday, "tsurf": tsurf,
            "ctx": context_features([surface], [is_main], [best_of]), "day": np.array([pr.day]), "surf": surface_code(surface),
            "diffs": X.to_numpy(dtype=np.float32)[0]}


@torch.no_grad()
def activations(net, match, scale):
    """Activaciones y aportaciones de cada capa en un partido (past_match o future_match)."""
    dev = next(net.parameters()).device
    T = lambda x: torch.as_tensor(np.asarray(x), device=dev)
    ctx, day, surf = T(match["ctx"]), T(match["day"]), T(match["surf"])
    seen, out, players = {}, [], []
    hooks = [m.register_forward_hook(lambda _, i, o, k=k: seen.__setitem__(k, (i[0], o)))
             for k, m in {"gru": net.gru, "query": net.query, "d1": net.unit[0], "d2": net.unit[3]}.items()]
    for s in (0, 1):
        tsurf = T(match["tsurf"][[s]])
        u = net.player(T(match["static"][[s]]), T(match["tok"][[s]]), T(match["tday"][[s]]), tsurf, day, surf, ctx)
        states = seen["gru"][1][0][0]                                  # del partido más antiguo al más reciente
        pad = torch.flip(tsurf[0] == PAD_SURF, [0])
        att = torch.softmax(((states * seen["query"][1]).sum(-1) / states.shape[-1] ** .5).masked_fill(pad, -1e4), 0)
        x1, x2 = seen["d1"][0][0], seen["d2"][0][0]
        c1 = net.unit[0].weight * x1                                   # aportación de cada entrada a cada neurona
        h, first = states.shape[-1], c1[:, N_STATIC + N_CTX:]
        out.append(u)
        players.append({"att": att, "reading": (att[:, None] * states).T, "memory": att @ states,
                        "gru_d1": first[:, :h] + first[:, h:], "extra": x1[:N_STATIC + N_CTX],
                        "extra_d1": c1[:, :N_STATIC + N_CTX], "d1": x2, "d1_d2": net.unit[3].weight * x2, "d2": u[0]})
    for hook in hooks:
        hook.remove()
    a, b = torch.cat([out[0], out[1], ctx], 1), torch.cat([out[1], out[0], ctx], 1)
    ha, hb, n = F.gelu(net.duel[0](a))[0], F.gelu(net.duel[0](b))[0], out[0].shape[1]
    duel = {"in": net.duel[0].weight[:, :2 * n] * a[0, :2 * n], "out": net.duel[-1].weight[0] * (ha - hb),
            "linear": net.linear.weight[0] * T(match["diffs"] / scale)}
    npy = lambda d: {k: v.cpu().numpy() for k, v in d.items()}
    return [npy(p) for p in players], npy(duel)


def named(net):
    """Las neuronas con nombre, o ninguna si la red no es la que se estudió."""
    if hashlib.sha1(net.unit[0].weight.detach().cpu().numpy().tobytes()).hexdigest()[:len(NAMED_NET)] == NAMED_NET:
        return NAMED
    return {}


# ------------------------------- la escena -------------------------------
def unit(v):
    v = np.abs(v)
    return np.clip(v / (np.quantile(v, .97) + 1e-9), 0, 1)


def grid(n, x, y, rows=8):
    """n neuronas en una pared perpendicular al avance de la señal, centrada en la altura y."""
    k, cols = np.arange(n), int(np.ceil(n / rows))
    return np.column_stack([np.full(n, float(x)), y + ((rows - 1) / 2 - k % rows) * STEP, (k // rows - (cols - 1) / 2) * STEP])


def number(v, digits=2):
    return f"{v:+.{digits}f}".replace(".", ",").replace("-", "−")


def read_matches(match, s):
    """Qué partido lee cada una de las primeras neuronas, del más antiguo al más reciente, contado con lo que ve la red."""
    out = []
    for tok, tday, tsurf in zip(match["tok"][s][::-1], match["tday"][s][::-1], match["tsurf"][s][::-1]):
        if tsurf == PAD_SURF:
            out.append("Hueco vacío: el jugador tiene menos partidos")
            continue
        rival = f" a un rival de Elo {1650 + 200 * tok[1]:.0f}" if tok[4] > 0 else f" contra un rival de Elo {1650 + 200 * tok[1]:.0f}"
        out.append(f"{'Ganó' if tok[4] > 0 else 'Perdió'}{rival}, {GROUND.get(int(tsurf), 'en pista desconocida')}, "
                   f"en un torneo de hace {int(match['day'][0] - tday)} días")
    return out


def scene(players, duel, p_a, names, match, who):
    """
    Neuronas [x, y, z, brillo, jugador, capa, orden], conexiones [desde, hasta, fuerza] y nombres [neurona, nombre, ¿encendida?].
    Para el panel de cada neurona: 'info' [nombre, qué vale] e 'into' [[de cuál, % con signo], ...], lo que más pesa en ella
    contando todas sus entradas, no solo las que se pintan. who: nombres de los dos jugadores.
    """
    nodes, edges, tags, info, into, count = [], [], [], [], {}, 0

    def sources(start_b, c, starts):
        """c[j, i]: aportación a la neurona j de la entrada i, que se dibuja en la neurona starts[i]."""
        share = 100 * c / (np.abs(c).sum(1, keepdims=True) + 1e-9)
        for j, row in enumerate(share):
            into[int(start_b + j)] = [[int(starts[i]), round(float(row[i]))] for i in np.argsort(-np.abs(row))[:STRONGEST + 2]
                                      if abs(row[i]) >= .5]

    def add(at, light, side, layer):
        nonlocal count
        side = np.broadcast_to(side, len(at))
        nodes.extend([*np.round(p, 1).tolist(), round(float(v), 3), int(s), layer, i] for i, (p, v, s) in enumerate(zip(at, light, side)))
        count += len(at)
        return count - len(at)

    def connect(start_a, start_b, c):
        """c[j, i]: lo que aporta la neurona i a la neurona j."""
        top = np.argsort(-np.abs(c), axis=1)[:, :STRONGEST]
        w = unit(np.take_along_axis(c, top, 1))
        edges.extend([int(start_a + i), int(start_b + j), round(float(w[j, k]), 3)] for j in range(len(c)) for k, i in enumerate(top[j]))

    favors = (duel["out"] < 0).astype(int)
    second = []
    for s, p in enumerate(players):
        y = GAP * (1 - 2 * s)
        read = add(grid(SEQ_LEN, X[0], y), p["att"] / p["att"].max(), s, 0)
        memory = add(grid(len(p["memory"]), X[1], y), unit(p["memory"]), s, 1)
        extra = add(grid(len(p["extra"]), X[1] + 30, y * .27, 2), unit(p["extra"]), s, 1)
        one = add(grid(len(p["d1"]), X[2], y), unit(p["d1"]), s, 2)
        two = add(grid(len(p["d2"]), X[3], y), unit(p["d2"]), s, 3)
        tags.extend([int(one + j), name, int(p["d1"][j] > LIT * high)] for j, (name, high) in names.items())
        info += [[text, f"Se lleva el {number(100 * a, 1)[1:]} % de la atención"] for text, a in zip(read_matches(match, s), p["att"])]
        info += [[f"Memoria, neurona {j + 1}", f"Vale {number(v)}"] for j, v in enumerate(p["memory"])]
        info += [[name, f"{number(v, 1)} (0 es lo normal)"] for name, v in zip(STATE, p["extra"])]
        info += [[name, "Sí" if v else "No"] for name, v in zip(CONTEXT, p["extra"][N_STATIC:])]
        info += [[f"Capa 1, neurona {j + 1}" + (f": {names[j][0]}" if j in names else ""), f"Vale {number(v)}"]
                 for j, v in enumerate(p["d1"])]
        info += [[f"Capa 2, neurona {j + 1}", f"Vale {number(v)}"] for j, v in enumerate(p["d2"])]
        sources(memory, p["reading"], read + np.arange(SEQ_LEN))
        sources(one, np.hstack([p["gru_d1"], p["extra_d1"]]),
                np.r_[memory + np.arange(len(p["memory"])), extra + np.arange(len(p["extra"]))])
        sources(two, p["d1_d2"], one + np.arange(len(p["d1"])))
        connect(read, memory, p["reading"])
        connect(memory, one, p["gru_d1"])
        edges.extend([int(extra + i), int(one + np.abs(p["extra_d1"][:, i]).argmax()), .6] for i in range(len(p["extra"])))
        connect(one, two, p["d1_d2"])
        second.append(two)
    fight = add(grid(len(favors), X[4], 0, 10), unit(duel["out"]), favors, 4)
    n = len(players[0]["d2"])
    for s in (0, 1):
        connect(second[s], fight, duel["in"][:, s * n:(s + 1) * n])
    sources(fight, duel["in"], np.concatenate([start + np.arange(n) for start in second]))
    direct = add(grid(len(duel["linear"]), X[4], -150, 2), unit(duel["linear"]), (duel["linear"] < 0).astype(int), 4)
    answer = add(np.array([[X[5], 70., 0.], [X[5], -70., 0.]]), [p_a, 1 - p_a], np.array([0, 1]), 5)
    for start, c in ((fight, duel["out"]), (direct, duel["linear"])):
        edges.extend([int(start + i), int(answer + (v < 0)), round(float(w), 3)] for i, (v, w) in enumerate(zip(c, unit(c))))
    push = [f"Empuja hacia {who[int(v < 0)]} con fuerza {number(abs(v))[1:]}" for v in np.r_[duel["out"], duel["linear"]]]
    info += [[f"Duelo, neurona {j + 1}", text] for j, text in enumerate(push[:len(favors)])]
    info += [[f"Diferencia: {FEATURE_NAMES[f]}", text] for f, text in zip(FEATURES, push[len(favors):])]
    info += [[f"Respuesta: {name}", f"{number(100 * p, 1)[1:]} % de ganar"] for name, p in zip(who, (p_a, 1 - p_a))]
    last = np.r_[duel["out"], duel["linear"]]
    sources(answer, np.stack([last, -last]), np.r_[fight + np.arange(len(favors)), direct + np.arange(len(duel["linear"]))])
    top = GAP + 5.2 * STEP
    labels = [[f"{SEQ_LEN} partidos", X[0], top, 0, 0], ["Memoria", X[1], top, 0, 1],
              ["Capa 1", X[2], top, 0, 2], ["Capa 2", X[3], top, 0, 3],
              ["Duelo", X[4], 6.6 * STEP, 0, 4], ["diferencias", X[4], -150 - 2.2 * STEP, 0, 4]]
    return {"nodes": nodes, "edges": edges, "labels": labels, "tags": tags, "info": info, "into": into}


def picture(model, match, p_a, who, title, verdict):
    """Todo lo que la página necesita de un partido."""
    net = model.nets[0]
    return {**scene(*activations(net, match, model.scale), p_a, named(net), match, who), "names": who, "title": title,
            "answer": [round(p_a, 4), round(1 - p_a, 4)], "steps": STEPS, "verdict": verdict}


def page(pictures):
    found = json.dumps(pictures, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/[]", found)


# ------------------------------- la página y la imagen -------------------------------
def browser():
    options = [shutil.which(n) for n in ("msedge", "chrome", "google-chrome", "chromium")]
    options += [rf"C:\Program Files{x}\{p}" for x in ("", " (x86)")
                for p in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe")]
    return next((o for o in options if o and Path(o).exists()), None)


def capture(page):
    """El navegador pinta los fotogramas en la propia página y los devuelve escritos en ella."""
    program = browser()
    if program is None:
        raise SystemExit("Hace falta Edge o Chrome para la imagen. La página ya está hecha: usa --no-image.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        url = page.resolve().as_uri() + f"#frames={SIZE[0]}x{SIZE[1]}x{FPS}"
        done = subprocess.run([program, "--headless=new", "--disable-gpu", f"--user-data-dir={profile}",
                               "--virtual-time-budget=600000", "--dump-dom", url],
                              capture_output=True, text=True, encoding="utf-8", timeout=600)
    shots = re.findall(r"data:image/webp;base64,([A-Za-z0-9+/=]+)", done.stdout)
    if not shots:
        raise SystemExit(f"El navegador no ha devuelto fotogramas: {done.stderr[-500:]}")
    return [Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB") for s in shots]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-image", action="store_true", help="solo la página")
    args = ap.parse_args()

    data, k, _ = prepare(pd.read_csv("atp_matches_serve.csv", low_memory=False, parse_dates=["tourney_date"]))
    model = NeuralModel.load("neural_trainval")
    if not named(model.nets[0]):
        print("La red ha cambiado: se dibuja sin nombres, porque sus neuronas ya no son las que se estudiaron.")
    out = []
    for tourney, year, rnd in MATCHES:
        hit = (k["tourney_name"].str.lower() == tourney.lower()) & (k["tourney_date"].dt.year == year) & (k["round"] == rnd)
        row = int(np.where(hit)[0][0])
        p_a = float(model.winner_proba(data, np.array([row]))[0])
        names = [k.at[k.index[row], c] for c in ("winner_name", "loser_name")]
        print(f"{tourney} {year}: {names[0]} {p_a:.1%} - {names[1]} {1 - p_a:.1%} (ganó {names[0]})")
        out.append(picture(model, past_match(data, row), p_a, names, f"{ROUNDS.get(rnd, rnd)} de {tourney} {year}",
                           f"Ganó {names[0]}. La red solo conocía partidos anteriores."))
    PAGE.parent.mkdir(exist_ok=True)
    PAGE.write_text(page(out), encoding="utf-8")
    print(f"Guardado: {PAGE} ({PAGE.stat().st_size / 1e6:.1f} MB) | red entrenada hasta {model.trained_until}")
    if not args.no_image:
        frames = capture(PAGE)
        frames[0].save(IMAGE, save_all=True, append_images=frames[1:], duration=round(1000 / FPS), loop=0, quality=QUALITY)
        print(f"Guardado: {IMAGE} ({len(frames)} fotogramas, {IMAGE.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
