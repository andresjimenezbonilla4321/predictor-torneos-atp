"""
Dibuja la red neuronal trabajando en partidos reales: docs/red_neuronal.html (en vivo) y docs/red_neuronal.webp

No es un dibujo genérico. Cada punto es una neurona de la primera de las cinco redes y cada señal que viaja es una
aportación real (peso x activación) en ese partido. Una neurona se enciende cuando le llegan sus señales y solo
entonces las pasa a las siguientes. De cada neurona se pintan sus tres conexiones más fuertes: con todas no se vería
nada. La probabilidad final es la del modelo completo, entrenado solo hasta 2023.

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

from neural import N_CTX, N_STATIC, PAD_SURF, SEQ_LEN, NeuralModel, prepare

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
# -----------------------------------------------------------------


# ------------------------------- lo que calcula la red -------------------------------
@torch.no_grad()
def activations(net, data, row, scale):
    """Activaciones y aportaciones de cada capa en el partido 'row' (A = ganador, B = perdedor)."""
    dev = next(net.parameters()).device
    T = lambda x: torch.as_tensor(np.asarray(x), device=dev)
    ctx, day, surf = T(data["ctx"][[row]]), T(data["day"][[row]]), T(data["surf"][[row]])
    seen, out, players = {}, [], []
    hooks = [m.register_forward_hook(lambda _, i, o, k=k: seen.__setitem__(k, (i[0], o)))
             for k, m in {"gru": net.gru, "query": net.query, "d1": net.unit[0], "d2": net.unit[3]}.items()]
    for s, side in enumerate("wl"):
        ix = data["seq"][row, s]
        tsurf = T(data["tsurf"][ix][None])
        u = net.player(T(data[side][[row]]), T(data["tok"][ix][None]), T(data["tday"][ix][None]), tsurf, day, surf, ctx)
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
            "linear": net.linear.weight[0] * T(data["diffs"][row] / scale)}
    npy = lambda d: {k: v.cpu().numpy() for k, v in d.items()}
    return [npy(p) for p in players], npy(duel)


def named(net):
    """Las neuronas con nombre, o ninguna si la red no es la que se estudió."""
    if hashlib.sha1(net.unit[0].weight.detach().cpu().numpy().tobytes()).hexdigest()[:len(NAMED_NET)] == NAMED_NET:
        return NAMED
    print("La red ha cambiado: se dibuja sin nombres, porque sus neuronas ya no son las que se estudiaron.")
    return {}


# ------------------------------- la escena -------------------------------
def unit(v):
    v = np.abs(v)
    return np.clip(v / (np.quantile(v, .97) + 1e-9), 0, 1)


def grid(n, x, y, rows=8):
    """n neuronas en una pared perpendicular al avance de la señal, centrada en la altura y."""
    k, cols = np.arange(n), int(np.ceil(n / rows))
    return np.column_stack([np.full(n, float(x)), y + ((rows - 1) / 2 - k % rows) * STEP, (k // rows - (cols - 1) / 2) * STEP])


def scene(players, duel, p_a, names):
    """Neuronas [x, y, z, brillo, jugador, capa, orden], conexiones [desde, hasta, fuerza] y nombres [neurona, nombre, ¿encendida?]."""
    nodes, edges, tags, count = [], [], [], 0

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
        connect(read, memory, p["reading"])
        connect(memory, one, p["gru_d1"])
        edges.extend([int(extra + i), int(one + np.abs(p["extra_d1"][:, i]).argmax()), .6] for i in range(len(p["extra"])))
        connect(one, two, p["d1_d2"])
        second.append(two)
    fight = add(grid(len(favors), X[4], 0, 10), unit(duel["out"]), favors, 4)
    n = len(players[0]["d2"])
    for s in (0, 1):
        connect(second[s], fight, duel["in"][:, s * n:(s + 1) * n])
    direct = add(grid(len(duel["linear"]), X[4], -150, 2), unit(duel["linear"]), (duel["linear"] < 0).astype(int), 4)
    answer = add(np.array([[X[5], 70., 0.], [X[5], -70., 0.]]), [p_a, 1 - p_a], np.array([0, 1]), 5)
    for start, c in ((fight, duel["out"]), (direct, duel["linear"])):
        edges.extend([int(start + i), int(answer + (v < 0)), round(float(w), 3)] for i, (v, w) in enumerate(zip(c, unit(c))))
    top = GAP + 5.2 * STEP
    labels = [[f"{SEQ_LEN} partidos", X[0], top, 0, 0], ["Memoria", X[1], top, 0, 1],
              ["Capa 1", X[2], top, 0, 2], ["Capa 2", X[3], top, 0, 3],
              ["Duelo", X[4], 6.6 * STEP, 0, 4], ["diferencias", X[4], -150 - 2.2 * STEP, 0, 4]]
    return {"nodes": nodes, "edges": edges, "labels": labels, "tags": tags}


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
    known, out = named(model.nets[0]), []
    for tourney, year, rnd in MATCHES:
        hit = (k["tourney_name"].str.lower() == tourney.lower()) & (k["tourney_date"].dt.year == year) & (k["round"] == rnd)
        row = int(np.where(hit)[0][0])
        p_a = float(model.winner_proba(data, np.array([row]))[0])
        names = [k.at[k.index[row], c] for c in ("winner_name", "loser_name")]
        print(f"{tourney} {year}: {names[0]} {p_a:.1%} - {names[1]} {1 - p_a:.1%} (ganó {names[0]})")
        out.append({**scene(*activations(model.nets[0], data, row, model.scale), p_a, known), "names": names,
                    "answer": [round(p_a, 4), round(1 - p_a, 4)], "title": f"{ROUNDS.get(rnd, rnd)} de {tourney} {year}",
                    "steps": STEPS, "verdict": f"Ganó {names[0]}. La red solo conocía partidos anteriores."})
    PAGE.parent.mkdir(exist_ok=True)
    found = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    PAGE.write_text(TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/[]", found), encoding="utf-8")
    print(f"Guardado: {PAGE} ({PAGE.stat().st_size / 1e6:.1f} MB) | red entrenada hasta {model.trained_until}")
    if not args.no_image:
        frames = capture(PAGE)
        frames[0].save(IMAGE, save_all=True, append_images=frames[1:], duration=round(1000 / FPS), loop=0, quality=QUALITY)
        print(f"Guardado: {IMAGE} ({len(frames)} fotogramas, {IMAGE.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
