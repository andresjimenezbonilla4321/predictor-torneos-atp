"""
Dibuja la red neuronal trabajando en un partido real: docs/red_neuronal.gif

No es un dibujo genérico. Cada punto es una neurona de la primera de las cinco redes y cada línea una conexión;
su brillo es lo que aporta de verdad en ese partido (peso x activación). La probabilidad final es la del modelo
completo, entrenado solo hasta 2023.

Cómo se hace:
  1. Se pasa el partido por la red y se guarda lo que calcula cada capa.
  2. Se pinta una imagen con todas las conexiones de cada tramo.
  3. En cada fotograma, un frente de luz avanza de izquierda a derecha y decide cuánto se ve cada zona.
  4. Se añade el resplandor (la misma imagen desenfocada) y se juntan los fotogramas en un GIF.

Ejecutar:  python draw_network.py
           python draw_network.py --tourney "Wimbledon" --year 2025
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from neural import N_CTX, N_STATIC, PAD_SURF, SEQ_LEN, NeuralModel, prepare

# ------------------------- CONFIGURACIÓN -------------------------
OUTPUT = Path("docs/red_neuronal.gif")
W, H = 1280, 720
FRAME_MS, COLORS = 60, 200
BACK = np.array([9, 13, 28], dtype=float)
BLUE, ORANGE = np.array([70, 175, 255], dtype=float), np.array([255, 150, 60], dtype=float)     # jugador A y B
X_MATCH, X_GRU, X_D1, X_D2, X_DUEL, X_OUT = 60, 285, 520, 725, 925, 1085
HALVES = ((124, 378), (430, 684))                                     # alto que ocupa cada jugador
READ, LOOK, FLOW, HOLD, FADE = 48, 10, 46, 40, 6                      # fotogramas de cada fase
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
             for k, m in {"inp": net.inp, "gru": net.gru, "query": net.query, "d1": net.unit[0], "d2": net.unit[3]}.items()]
    for s, side in enumerate("wl"):
        ix = data["seq"][row, s]
        tsurf = T(data["tsurf"][ix][None])
        u = net.player(T(data[side][[row]]), T(data["tok"][ix][None]), T(data["tday"][ix][None]), tsurf, day, surf, ctx)
        states = seen["gru"][1][0][0]                                  # del partido más antiguo al más reciente
        pad = torch.flip(tsurf[0] == PAD_SURF, [0])
        att = torch.softmax(((states * seen["query"][1]).sum(-1) / states.shape[-1] ** .5).masked_fill(pad, -1e4), 0)
        x1, x2 = seen["d1"][0][0], seen["d2"][0][0]
        c1 = net.unit[0].weight * x1                                   # aportación de cada entrada a cada neurona
        h = states.shape[-1]
        first, extra = c1[:, N_STATIC + N_CTX:], c1[:, :N_STATIC + N_CTX]
        out.append(u)
        players.append({"read": torch.flip(F.gelu(seen["inp"][1][0]), [0]), "state": states, "att": att,
                        "gru_d1": first[:, :h] + first[:, h:], "extra_d1": extra, "extra": x1[:N_STATIC + N_CTX],
                        "d1": x2, "d1_d2": net.unit[3].weight * x2, "d2": u[0]})
    for hook in hooks:
        hook.remove()
    a, b = torch.cat([out[0], out[1], ctx], 1), torch.cat([out[1], out[0], ctx], 1)
    ha, hb = F.gelu(net.duel[0](a))[0], F.gelu(net.duel[0](b))[0]
    n = out[0].shape[1]
    duel = {"in": net.duel[0].weight[:, :2 * n] * a[0, :2 * n], "h": ha, "out": net.duel[-1].weight[0] * (ha - hb),
            "linear": net.linear.weight[0] * T(data["diffs"][row] / scale)}
    npy = lambda d: {k: v.cpu().numpy() for k, v in d.items()}
    return [npy(p) for p in players], npy(duel)


# ------------------------------- pintura -------------------------------
def column(x, n, top, bottom):
    return np.column_stack([np.full(n, float(x)), np.linspace(top, bottom, n)])


def lines(p, q, strength):
    """Imagen con una línea de cada p[i] a cada q[j]; strength[j, i] es su brillo."""
    strength = np.abs(strength)
    strength = np.clip(strength / (np.quantile(strength, .995) + 1e-9), 0, 1) ** 2.2             # solo destacan las que pesan
    xs = np.arange(int(p[0, 0]), int(q[0, 0]) + 1)
    f = (xs - p[0, 0]) / (q[0, 0] - p[0, 0])
    img = np.zeros(W * H)
    for i in range(len(p)):
        y = p[i, 1] + (q[:, 1] - p[i, 1])[:, None] * f
        steep = np.sqrt(1 + ((q[:, 1] - p[i, 1]) / (q[0, 0] - p[0, 0])) ** 2)
        k = np.floor(y).astype(int)
        w = np.broadcast_to((strength[:, i] * steep)[:, None], y.shape)
        for row, part in ((k, 1 - (y - k)), (k + 1, y - k)):
            img += np.bincount((row * W + xs).ravel(), (w * part).ravel(), W * H)
    img = img.reshape(H, W)
    return img / (np.quantile(img[img > 0], .97) + 1e-9)         # mismo brillo en todos los tramos


def dots(points, light, radius):
    """Neuronas como puntos redondos con el brillo indicado."""
    img, r = np.zeros((H, W)), int(radius * 3)
    for (x, y), v in zip(points, light):
        x0, y0 = int(round(x)), int(round(y))
        yy, xx = np.mgrid[y0 - r:y0 + r + 1, x0 - r:x0 + r + 1]
        img[y0 - r:y0 + r + 1, x0 - r:x0 + r + 1] += v * np.clip(radius + .5 - np.hypot(xx - x, yy - y), 0, 1)
    return img


def unit(v):
    v = np.abs(v)
    return np.clip(v / (np.quantile(v, .97) + 1e-9), 0, 1)


def font(size, bold=False):
    for name in (("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def render(players, duel, names, title, p_a):
    n_h, n_d, n_x = players[0]["state"].shape[1], len(players[0]["d1"]), len(players[0]["extra"])
    colors = (BLUE, ORANGE)
    out = np.array([[X_OUT, H / 2 + 36]])
    duel_at, diff_at = column(X_DUEL, len(duel["h"]), 170, 520), column(X_DUEL, len(duel["linear"]), 560, 660)
    still, flow, nodes = [np.zeros((H, W)) for _ in "ab"], [np.zeros((H, W)) for _ in "ab"], []
    read = []
    for s, (p, (top, bottom)) in enumerate(zip(players, HALVES)):
        at = {"match": column(X_MATCH, SEQ_LEN, top + 6, bottom - 6), "gru": column(X_GRU, n_h, top, top + 188),
              "extra": column(X_GRU, n_x, top + 204, bottom), "d1": column(X_D1, n_d, top, bottom), "d2": column(X_D2, n_d, top, bottom)}
        read.append((at, [lines(at["match"][[k]], at["gru"], p["read"][k][:, None]) for k in range(SEQ_LEN)]))
        parts = [lines(at["gru"], at["d1"], p["gru_d1"]), lines(at["extra"], at["d1"], p["extra_d1"]),
                 lines(at["d1"], at["d2"], p["d1_d2"]), lines(at["d2"], duel_at, duel["in"][:, s * n_d:(s + 1) * n_d])]
        parts = [min(1, 64 / n_d) ** (.5 if k < 3 else 1.5) * part for k, part in enumerate(parts)]     # más líneas, menos brillo
        flow[s] += sum(parts)
        still[s] += sum(parts) + .12 * sum(read[s][1])
        nodes += [(at["extra"], unit(p["extra"]), s), (at["d1"], unit(p["d1"]), s), (at["d2"], unit(p["d2"]), s)]
    for at, c in ((duel_at, duel["out"]), (diff_at, duel["linear"])):         # aquí el color es a quién favorece
        for s, sign in enumerate((1, -1)):
            last = 2.6 * lines(at, out, np.maximum(sign * c, 0)[None])
            flow[s] += last
            still[s] += last
            nodes.append((at, unit(np.maximum(sign * c, 0)), s))

    xs = np.arange(W)
    small, mid, big = font(19), font(24, True), font(46, True)
    total = READ + LOOK + FLOW + HOLD + FADE

    def frame(f):
        step = min(f * SEQ_LEN // READ, SEQ_LEN - 1)
        reading, looking = f < READ, READ <= f < READ + LOOK
        go = np.clip((f - READ - LOOK) / FLOW, 0, 1)
        front = X_GRU - 60 + go * (X_OUT - X_GRU + 130) if f >= READ + LOOK else -999
        wave = np.where(xs < front, .22, 0) + .75 * np.exp(-((xs - front) / 42) ** 2) * (go < 1)
        dim = 1 - np.clip((f - (total - FADE)) / FADE, 0, 1) * .85
        light = [np.zeros((H, W)) for _ in "ab"]
        for s, p in enumerate(players):
            at, by_match = read[s]
            light[s] += .045 * still[s] + flow[s] * wave
            seen = np.zeros(SEQ_LEN)
            if reading:
                for back in range(4):
                    if step - back >= 0:
                        light[s] += .55 * .5 ** back * by_match[step - back]
                        seen[step - back] = .5 ** back
                state = unit(p["state"][step])
            else:                                                     # la atención decide qué partidos pesan más
                seen = p["att"] / p["att"].max()
                strength = .28 if looking else .09
                light[s] += strength * sum(v * img for v, img in zip(seen, by_match))
                state = unit(p["att"] @ p["state"])
            light[s] += dots(at["match"], .25 + 1.6 * seen, min(3.6, 130 / SEQ_LEN)) + dots(at["gru"], .25 + 1.3 * state, 1.9)
        for at, v, s in nodes:
            on = 2.5 * np.interp(at[0, 0], xs, wave)
            light[s] += dots(at, .10 + v * min(3 * on, 1.4), 1.9)
        done = np.clip((go - .93) / .07, 0, 1)
        if done:
            light[0 if p_a >= .5 else 1] += dots(out, [1.6 * done], 11)
        rgb = np.zeros((H, W, 3))
        for img, color in zip(light, colors):
            glow = img + .7 * gaussian_filter(img, 4) + .5 * gaussian_filter(img[::4, ::4], 4).repeat(4, 0).repeat(4, 1)
            core = 1 - np.exp(-.35 * np.clip(img - .7, 0, None))
            rgb += (1 - np.exp(-1.1 * glow * dim))[..., None] * color + (core * dim)[..., None] * 150
        pic = Image.fromarray(np.clip(BACK + rgb, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(pic)
        draw.text((W / 2, 24), title, font=mid, fill=(235, 240, 250), anchor="mm")
        for x, label in ((X_MATCH - 36, f"Últimos {SEQ_LEN} partidos"), (X_GRU - 62, "Memoria (GRU)"), (X_D1 - 34, "Capa 1"),
                         (X_D2 - 34, "Capa 2"), (X_DUEL - 30, "Duelo")):
            draw.text((x, 62), label, font=small, fill=(165, 178, 205), anchor="lm")
        for s, (name, (top, bottom)) in enumerate(zip(names, HALVES)):
            draw.text((X_MATCH - 36, top - 24 if s == 0 else bottom + 20), name, font=mid,
                      fill=tuple(int(c) for c in colors[s]), anchor="lm")
        draw.text((X_GRU, HALVES[1][1] + 20), "+ estado actual", font=small, fill=(165, 178, 205), anchor="mm")
        draw.text((X_DUEL, 680), "diferencias", font=small, fill=(165, 178, 205), anchor="mm")
        if done:
            for s, (y, p) in enumerate(((H / 2 - 40, p_a), (H / 2 + 112, 1 - p_a))):
                c = tuple(int(BACK[k] + (colors[s][k] - BACK[k]) * done * dim) for k in range(3))
                draw.text((X_OUT + 90, y), f"{100 * p:.0f} %", font=big, fill=c, anchor="mm")
                draw.text((X_OUT + 90, y + 38), names[s].split()[-1], font=small, fill=c, anchor="mm")
        return pic

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(frame, range(total)))


def save_gif(frames, path):
    """Una sola paleta para todos los fotogramas: el fondo no parpadea y el fichero ocupa menos."""
    sample = Image.new("RGB", (W, H * 4 + 120))
    for k, c in enumerate((BLUE, ORANGE)):                            # los colores vivos ocupan poco: se asegura su sitio
        sample.paste(tuple(int(v) for v in c), (0, H * 4 + 60 * k, W, H * 4 + 60 * (k + 1)))
    for k, f in enumerate((READ // 2, READ + 4, READ + LOOK + FLOW // 2, len(frames) - FADE - 2)):
        sample.paste(frames[f], (0, H * k))
    palette = sample.quantize(COLORS, method=Image.Quantize.MEDIANCUT)
    flat = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    path.parent.mkdir(exist_ok=True)
    flat[0].save(path, save_all=True, append_images=flat[1:], duration=FRAME_MS, loop=0, optimize=False, disposal=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tourney", default="Roland Garros")
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--round", default="F")
    args = ap.parse_args()

    m = pd.read_csv("atp_matches_serve.csv", low_memory=False, parse_dates=["tourney_date"])
    data, k, _ = prepare(m)
    hit = (k["tourney_name"] == args.tourney) & (k["tourney_date"].dt.year == args.year) & (k["round"] == args.round)
    row = int(np.where(hit)[0][0])
    match = k.iloc[row]
    model = NeuralModel.load("neural_trainval")
    p_a = float(model.winner_proba(data, np.array([row]))[0])
    names = [match["winner_name"], match["loser_name"]]
    print(f"{names[0]} {p_a:.1%} - {names[1]} {1 - p_a:.1%} (ganó {names[0]}) | red entrenada hasta {model.trained_until}")
    players, duel = activations(model.nets[0], data, row, model.scale)
    rounds = {"F": "Final", "SF": "Semifinal", "QF": "Cuartos de final"}
    frames = render(players, duel, names, f"{rounds.get(args.round, args.round)} de {args.tourney} {args.year}", p_a)
    save_gif(frames, OUTPUT)
    print(f"Guardado: {OUTPUT} ({len(frames)} fotogramas, {OUTPUT.stat().st_size / 1e6:.1f} MB)")
    return frames


if __name__ == "__main__":
    main()
