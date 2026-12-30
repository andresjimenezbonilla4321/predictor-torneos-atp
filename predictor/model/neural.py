"""
Red neuronal que lee los últimos partidos de cada jugador.

Para cada jugador combina dos cosas:
  - su estado actual (Elo, ranking, saque, resto, descanso...), igual que la regresión logística;
  - una secuencia con sus últimos SEQ_LEN partidos (rival, resultado, margen, superficie, saque y resto,
    días transcurridos), que resume una GRU con atención según el contexto del partido a predecir.

Propiedades:
  - Antisimétrica: P(A gana) = 1 - P(B gana) por construcción.
  - El mismo código calcula las entradas al entrenar y al predecir partidos futuros.
  - Sin altura, mano ni tipo de entrada como dato de cada jugador: esos huecos se rellenaron años después
    en la fuente y delatan quién acabó teniendo éxito (fuga de datos). Solo entran como diferencias A - B,
    que valen 0 cuando falta el dato de uno de los dos.
  - Aprende con partidos masculinos y femeninos a la vez y al final se afina solo con los masculinos (tarea K-06 del
    README). Para predecir los femeninos hay otra copia, neural_wta, afinada con ellos.
  - Antes de aprender quién gana, practica con historiales de todos los niveles: lee los partidos de un jugador y adivina cómo
    le fue en cada uno sabiendo solo los anteriores y contra quién jugaba (S-12 y S-27).
  - Mientras entrena aprende también cómo queda el marcador (primer set, sets, juegos y diferencia de juegos), porque
    así acierta mejor quién gana (tarea M-10). Esas salidas solo sirven para entrenar: no están bien calibradas (M-08).

La entrena train_neural.py; la usan predict.py, backtest_tournaments.py y compare_odds.py.
"""
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from predictor.common import (FIRST_YEAR, MODELS_DIR, NET_FEATURES, RESERVE_START, UNRANKED_VALUE, WTA_SERVE, CalibratedModel,
                              games_split, net_features, round_blocks, second_that_day, to_day, to_predict)

# ------------------------- CONFIGURACIÓN -------------------------
SEQ_LEN = 96          # partidos anteriores que se leen de cada jugador (con 144 o 192 no mejora)
H_SEQ, H = 96, 128    # tamaño de la memoria (GRU) y de las capas finales
SEEDS = 5             # redes que se promedian
TAU = 12              # años: los partidos recientes pesan más al entrenar (S-08)
EPOCHS, BATCH, LR, WEIGHT_DECAY = 9, 1024, 2e-3, 0.05    # elegidos con 2019-2021 (entrenando hasta 2018)
MEAN_EPOCHS, MEAN_LR = 3, LR / 5                         # vueltas de más a ritmo fijo: se queda la media de sus pesos (S-09)
TUNE_EPOCHS, TUNE_LR = 2, LR / 5                         # afinado final con el circuito que se predice
SURF_CODE = {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3}
NO_SURF, PAD_SURF = -1, -9
N_TOKEN, N_STATIC, N_CTX = 22, 18, 6
N_MARKET = 2                                             # de N_STATIC, las últimas: cómo ve la casa al jugador (R-07)
PRACTICE, PRACTICE_BATCH, PRACTICE_FROM = 400_000, 512, 2003     # historiales con los que practica antes de aprender (S-12)
HIDDEN = [4, 5, 6, 12, 14, 15, 16, 17]                   # de match_tokens, lo que solo se sabe al acabar el partido
SCORE_WEIGHT = 0.3                                       # peso del marcador al entrenar, elegido con 2019-2021 (M-08)
# salidas de marcador, sabiendo quién gana: (valor más bajo, cuántos valores). El 3 y el 5 son al mejor de cuántos sets
SCORES = {"set1": (0, 2), "lost3": (0, 2), "lost5": (0, 3), "games3": (12, 28), "games5": (18, 48), "margin3": (-7, 20),
          "margin5": (-9, 28)}
N_SCORES = sum(n for _, n in SCORES.values())
SCORE_AT = {name: slice(start, start + n) for (name, (_, n)), start in      # dónde está cada una entre las N_SCORES salidas
            zip(SCORES.items(), np.cumsum([0, *(n for _, n in SCORES.values())]))}
# -----------------------------------------------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _z(x, mean, scale):
    """Escala fija; lo que falta queda en 0 (valor medio)."""
    return np.nan_to_num((np.asarray(x, dtype=float) - mean) / scale)


def _rate(num, den):
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    return np.divide(num, den, out=np.full(len(den), np.nan), where=den > 0)


def surface_code(surface):
    return np.array([SURF_CODE.get(s, NO_SURF) for s in np.atleast_1d(surface)])


# ------------------------------- entradas -------------------------------
def match_tokens(m):
    """
    Un vector por (partido, jugador) con lo que hizo en ese partido. La fila 2i es el ganador del partido i,
    la 2i+1 el perdedor y la última es relleno. Devuelve (tokens, días, superficies).
    """
    n = len(m)
    c = lambda name: m[name].to_numpy(dtype=float)
    games = np.array([games_split(s) for s in m["score"]], dtype=float).reshape(n, 2)
    total = np.maximum(games.sum(axis=1), 1)
    margin = (games[:, 0] - games[:, 1]) / total
    surf = surface_code(m["surface"])
    common_cols = [(surf == k).astype(float) for k in range(3)] + [
        (m["level_source"] == "main").to_numpy(float), (m["best_of"] == 5).to_numpy(float),
        c("is_retirement"), c("is_qualifying")]
    gap = c("market_gap_w")                                # lo que la casa le daba de más al ganador (market_level.py)
    won = {s: _rate(c(f"{s}_1stWon") + c(f"{s}_2ndWon"), c(f"{s}_svpt")) for s in "wl"}

    def side(me, rival, result):
        return np.column_stack([
            _z(c(f"elo_{me}"), 1650, 200), _z(c(f"elo_{rival}"), 1650, 200),
            _z(c(f"elo_surf_{me}"), 1600, 180), _z(c(f"elo_surf_{rival}"), 1600, 180),
            np.full(n, result), result * margin, _z(total, 22, 8), *common_cols,
            _z(won[me], .62, .08), _z(1 - won[rival], .38, .08),
            _z(_rate(c(f"{me}_ace"), c(f"{me}_svpt")), .07, .05),
            _z(_rate(c(f"{me}_df"), c(f"{me}_svpt")), .035, .025), c("has_stats"),
            (m["level_source"] == "futures").to_numpy(float), result * np.nan_to_num(gap) / 100, ~np.isnan(gap)])

    tok = np.zeros((2 * n + 1, N_TOKEN), dtype=np.float32)
    tok[0:2 * n:2], tok[1:2 * n:2] = side("w", "l", 1.0), side("l", "w", -1.0)
    day = to_day(m["tourney_date"].to_numpy())
    return tok, np.append(np.repeat(day, 2), 0), np.append(np.repeat(surf, 2), PAD_SURF)


def build_sequences(W, L, blocks=None, length=SEQ_LEN):
    """
    Para cada partido y jugador, índices (en match_tokens) de sus partidos ANTERIORES, del más reciente al más
    antiguo, rellenos con 2n. blocks: ver common.round_blocks. Devuelve también el historial final de cada jugador, para predecir el futuro.
    """
    n = len(W)
    seq = np.full((n, 2, length), 2 * n, dtype=np.int64)
    hist = {}
    for block in blocks or [(i,) for i in range(n)]:
        for i in block:
            for s, p in enumerate((W[i], L[i])):       # primero se lee lo que se sabía antes...
                past = hist.get(p)
                if past:
                    last = past[-length:][::-1]
                    seq[i, s, :len(last)] = last
        for i in block:
            for s, p in enumerate((W[i], L[i])):       # ...y después se añaden los partidos de la ronda
                hist.setdefault(p, []).append(2 * i + s)
    return seq, {p: h[-length:][::-1] for p, h in hist.items()}


def past_matches(m, day):
    """build_sequences sin lo que cada jugador hizo en otro torneo con la misma fecha: no se sabe cuál se jugó antes."""
    seq, last = build_sequences(m["winner_id"].to_numpy(), m["loser_id"].to_numpy(), round_blocks(m))
    code, empty = pd.factorize(m["tourney_id"])[0], 2 * len(m)
    for s, second in enumerate(second_that_day(m).values()):
        for i in np.flatnonzero(second):
            ix = seq[i, s][seq[i, s] < empty]
            ix = ix[(day[ix // 2] != day[i]) | (code[ix // 2] == code[i])]
            seq[i, s] = np.append(ix, np.full(seq.shape[2] - len(ix), empty))
    return seq, last


def practice_histories(m, seq):
    """
    Partidos al azar de cualquier nivel, cada uno con el historial de uno de sus dos jugadores: (historial, día, superficie, fecha
    en años). Sin la reserva final. Solo de quien tiene al menos cinco partidos.
    """
    rng = np.random.default_rng(0)
    ok = np.flatnonzero((m["tourney_date"].dt.year >= PRACTICE_FROM) & (m["tourney_date"] < pd.Timestamp(RESERVE_START)))
    i = rng.choice(ok, min(PRACTICE, len(ok)), replace=False)
    past = seq[i, rng.integers(0, 2, len(i))].astype(np.int32)
    enough = past[:, 4] < 2 * len(m)
    d = m.iloc[i[enough]]
    return (past[enough], to_day(d["tourney_date"].to_numpy()), surface_code(d["surface"].to_numpy()),
            (d["tourney_date"].dt.year + d["tourney_date"].dt.day_of_year / 365.0).to_numpy())


def pad_history(history):
    """Une en tres arrays los historiales (tokens, días, superficies) de varios jugadores, con relleno al final."""
    n = len(history)
    tok = np.zeros((n, SEQ_LEN, N_TOKEN), dtype=np.float32)
    tday, tsurf = np.zeros((n, SEQ_LEN), dtype=np.int64), np.full((n, SEQ_LEN), PAD_SURF)
    for j, h in enumerate(history):
        if h is not None and len(h[0]):
            k = len(h[0])
            tok[j, :k], tday[j, :k], tsurf[j, :k] = h
    return tok, tday, tsurf


def static_features(p):
    """Estado de cada jugador antes del partido. p: dict de arrays con las claves de common.net_features y market_n."""
    f = lambda k: np.asarray(p[k], dtype=float)
    elo = f("elo")
    return np.column_stack([
        _z(elo, 1650, 200), _z(np.where(np.isnan(f("elo_surf")), elo, f("elo_surf")), 1600, 180),
        _z(f("trend"), 0, 80), _z(np.log(np.nan_to_num(f("rank"), nan=UNRANKED_VALUE)), 5, 1.5),
        _z(np.log1p(np.nan_to_num(f("points"))), 5.5, 1.5), _z(f("age"), 26, 4.5), _z(np.log1p(f("n")), 4, 1.3),
        _z(f("form"), .5, .15), _z(f("rest"), 15, 10), _z(np.log1p(f("layoff")), 2.5, 1), _z(f("g14"), 0, 40),
        _z(f("spw"), .62, .04), _z(f("rpw"), .38, .03), _z(f("ace"), .07, .04), _z(f("df"), .035, .012),
        _z(f("fin"), .6, .05), _z(f("market"), 0, 100), _z(np.log1p(f("market_n")), 0, 3)]).astype(np.float32)


def context_features(surface, is_main, best_of, wta=False):
    code = surface_code(surface)
    n = len(code)
    return np.column_stack([*[(code == k).astype(float) for k in range(3)], np.asarray(is_main, dtype=float),
                            (np.asarray(best_of) == 5).astype(float), np.full(n, float(wta))]).astype(np.float32)


def score_labels(k):
    """
    Lo que aprenden las salidas de SCORES en cada partido (-1: no se usa): si el ganador ganó el primer set, sets perdidos,
    juegos totales y diferencia de juegos. Sin partidos a medias, con super tie-break ni con sets a cuatro juegos (Next Gen).
    """
    out = np.full((len(k), len(SCORES)), -1, dtype=np.int64)
    low, count = np.array(list(SCORES.values())).T
    short = k["tourney_name"].astype(str).str.contains("Next ?Gen", case=False)
    for i, (score, best_of, retired, skip) in enumerate(zip(k["score"].astype(str), k["best_of"], k["is_retirement"], short)):
        sets = [(int(a), int(b)) for a, b in re.findall(r"(\d+)-(\d+)", re.sub(r"\(\d+\)|\[[^\]]*\]", "", score))]
        if not sets or skip:
            continue
        a, b = sets[0]
        if a != b and 6 <= max(a, b) <= 7:
            out[i, 0] = a > b
        won = sum(a > b for a, b in sets)
        if retired or "[" in score or best_of not in (3, 5) or won != best_of // 2 + 1 or len(sets) > best_of \
                or any(a == b or max(a, b) < 6 for a, b in sets):
            continue
        sets = [(a, b) if max(a, b) <= 7 else (7, 6) if a > b else (6, 7) for a, b in sets]      # último set sin tie-break
        a, b = np.sum(sets, axis=0)
        columns = [1, 3, 5] if best_of == 3 else [2, 4, 6]
        out[i, columns] = np.clip(np.array([len(sets) - won, a + b, a - b]) - low[columns], 0, count[columns] - 1)
    return out


def prepare(m, wta=False, practice=False):
    """Todo lo que necesita la red a partir de atp_matches_serve.csv. Las filas son (ganador, perdedor). practice: para entrenarla."""
    from predictor.data.build_model_dataset import PLAYER_COLS
    tok, tday, tsurf = match_tokens(m)
    seq, last = past_matches(m, tday[::2])
    keep = ((m["tourney_date"].dt.year >= FIRST_YEAR) & to_predict(m)).to_numpy()
    k = m[keep]
    w, l = ({name: k[cols[s]].to_numpy() for name, cols in PLAYER_COLS.items()} for s in (0, 1))
    main = (k["level_source"] == "main").to_numpy(float)
    diffs = np.column_stack(list(net_features(w, l, k["best_of"].to_numpy(), main).values())).astype(np.float32)
    data = {"tok": tok, "tday": tday, "tsurf": tsurf, "seq": seq[keep], "w": static_features(w), "l": static_features(l),
            "ctx": context_features(k["surface"].to_numpy(), main, k["best_of"].to_numpy(), wta), "diffs": diffs,
            "day": to_day(k["tourney_date"].to_numpy()), "surf": surface_code(k["surface"].to_numpy()), "score": score_labels(k)}
    if practice:
        data["practice"] = practice_histories(m, seq)
    history = {p: (tok[ix], tday[ix], tsurf[ix]) for p, ix in last.items()}
    return data, k, history


def join(a, b):
    """Une los datos de dos circuitos (salidas de prepare). Los historiales no se mezclan: cada uno conserva los suyos."""
    pad = len(a["tday"]) - 1                                   # la última fila de cada uno es el relleno
    out = {c: np.concatenate([a[c][:-1], b[c]]) for c in ("tok", "tday", "tsurf")}
    move = lambda seq: np.where(seq == pad, len(out["tday"]) - 1, seq)
    out["seq"] = np.concatenate([move(a["seq"]), b["seq"] + pad])
    if "practice" in a and "practice" in b:
        (qa, *rest_a), (qb, *rest_b) = a["practice"], b["practice"]
        mixed = np.random.default_rng(0).permutation(len(qa) + len(qb))
        out["practice"] = tuple(np.concatenate(x)[mixed] for x in ((move(qa).astype(np.int32), qb + np.int32(pad)), *zip(rest_a, rest_b)))
    return out | {c: np.concatenate([a[c], b[c]]) for c in ("w", "l", "ctx", "diffs", "day", "surf", "score")}


def without_prices(m):
    """Los mismos partidos, sin lo que dicen las cuotas pasadas de nadie."""
    return m.assign(market_w=0.0, market_l=0.0, market_n_w=0.0, market_n_l=0.0, market_gap_w=np.nan)


def prepare_training(m, women_prices=False):
    """
    Datos para entrenar: los partidos masculinos (m) y, a continuación, los femeninos. En la tabla de partidos, is_wta
    los distingue. El historial final es solo el masculino. women_prices: con las cuotas pasadas de las jugadoras, que mejoran
    la red femenina pero no la masculina (T-05).
    """
    if not WTA_SERVE.exists():
        raise SystemExit("Faltan los partidos femeninos: ejecuta python -m predictor.data.wta")
    data, k, history = prepare(m, practice=True)
    women = pd.read_csv(WTA_SERVE, low_memory=False, parse_dates=["tourney_date"])
    data_w, k_w, _ = prepare(women if women_prices else without_prices(women), wta=True, practice=True)
    return join(data, data_w), pd.concat([k.assign(is_wta=False), k_w.assign(is_wta=True)], ignore_index=True), history


# ------------------------------- red -------------------------------
class SeqNet(nn.Module):
    def __init__(self, h_seq=H_SEQ, h=H):
        super().__init__()
        self.inp = nn.Linear(N_TOKEN + 3, h_seq)
        self.gru = nn.GRU(h_seq, h_seq, batch_first=True)
        self.query = nn.Linear(N_CTX, h_seq)
        self.drop = nn.Dropout(0.2)
        self.unit = nn.Sequential(nn.Linear(N_STATIC + N_CTX + 2 * h_seq, h), nn.GELU(), nn.Dropout(0.3),
                                  nn.Linear(h, h), nn.GELU())
        self.duel = nn.Sequential(nn.Linear(2 * h + N_CTX, h), nn.GELU(), nn.Dropout(0.3), nn.Linear(h, 1))
        self.linear = nn.Linear(len(NET_FEATURES), 1, bias=False)  # equivale a la regresión logística
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.duel[-1].weight)                       # al empezar, la red no corrige nada
        nn.init.zeros_(self.unit[0].weight[:, N_STATIC - N_MARKET:N_STATIC])
        self.score = nn.Sequential(nn.Linear(2 * h + N_CTX + 1, h), nn.GELU(), nn.Dropout(0.3), nn.Linear(h, N_SCORES))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)
        self.register_buffer("score_base", torch.zeros(N_SCORES))  # frecuencias de cada marcador: el punto de partida

    def read(self, tok, tday, tsurf, day, surf):
        """Lo que recuerda la red tras leer cada partido, del más reciente al más antiguo, y cuáles son huecos."""
        pad = tsurf == PAD_SURF
        ago = (day[:, None] - tday).clamp(0, 730).float()
        x = torch.cat([tok, (ago / 60).clamp(max=6)[..., None], torch.exp(-ago / 30)[..., None],
                       (tsurf == surf[:, None]).float()[..., None]], -1) * (~pad)[..., None]
        x = self.drop(F.gelu(self.inp(x)))
        return torch.flip(self.gru(torch.flip(x, [1]))[0], [1]), pad     # lee del más antiguo al más reciente

    def player(self, static, tok, tday, tsurf, day, surf, ctx):
        """Vector que resume a un jugador para un contexto (superficie, circuito, sets)."""
        out, pad = self.read(tok, tday, tsurf, day, surf)
        att = (out * self.query(ctx)[:, None]).sum(-1) / out.shape[-1] ** 0.5
        att = torch.softmax(att.masked_fill(pad, -1e4), 1) * (~pad)
        summary = torch.cat([(att[..., None] * out).sum(1), out[:, 0] * (~pad[:, :1])], -1)
        return self.unit(torch.cat([static, ctx, summary], 1))

    def versus(self, ua, ub, ctx, diffs):
        """Logit de que gane A. Cambia de signo si se intercambian A y B."""
        return (self.linear(diffs) + self.duel(torch.cat([ua, ub, ctx], 1))
                - self.duel(torch.cat([ub, ua, ctx], 1))).squeeze(1)

    def scores(self, uw, ul, ctx, z):
        """Marcador si gana el primero (log-probabilidades sin normalizar). Mira z, pero sin cambiar quién gana."""
        return self.score_base + self.score(torch.cat([uw, ul, ctx, z.detach()[:, None]], 1))


class NeuralModel:
    """Media (en escala logit) de varias SeqNet, con calibración p' = sigmoide(a · logit)."""

    def __init__(self, nets, scale, a=1.0, trained_until=""):
        self.nets, self.scale, self.a, self.trained_until = nets, np.asarray(scale, dtype=np.float32), float(a), trained_until
        self.name = f"Red neuronal con secuencias ({len(nets)} semillas, a={self.a:.3f})"

    # ---------- entrenamiento ----------
    @classmethod
    def fit(cls, data, rows, years, tune=None, seeds=SEEDS, trained_until=""):
        """
        rows: índices de los partidos de entrenamiento | years: fecha de cada partido en años (peso por recencia)
        tune: índices con los que se afina al final (los del circuito que se va a predecir)
        """
        scale = data["diffs"][rows].std(axis=0) + 1e-9
        t = _to_device(data, scale)
        w = np.exp((years - years[rows].max()) / TAU)
        w = torch.as_tensor((w / w[rows].mean()).astype(np.float32), device=DEVICE)
        base, nets, practice = score_base(data["score"][rows]), [], None
        if "practice" in data:                              # solo con lo jugado hasta el último partido de entrenamiento
            *x, when = data["practice"]
            known = np.flatnonzero(when <= years[rows].max())[:PRACTICE]
            practice = [torch.as_tensor(v[known], device=DEVICE) for v in x]
        for seed in range(seeds):
            torch.manual_seed(seed)
            net = SeqNet().to(DEVICE)
            net.score_base.copy_(base)
            if practice is not None:
                _practice(net, t, practice)
            _train(net, t, w, rows, EPOCHS, LR)
            _train(net, t, w, rows, MEAN_EPOCHS, MEAN_LR, mean=True)
            if tune is not None:
                _train(net, t, w, tune, TUNE_EPOCHS, TUNE_LR)
            nets.append(net.eval())
        return cls(nets, scale, trained_until=trained_until)

    # ---------- predicción ----------
    @torch.no_grad()
    def winner_proba(self, data, rows, calibrated=True):
        """Probabilidad que se daba al ganador real de cada partido histórico."""
        t = _to_device(data, self.scale)
        idx = torch.as_tensor(rows, device=DEVICE)
        z = torch.stack([torch.cat([_forward(n, t, i) for i in idx.split(4096)]) for n in self.nets]).mean(0)
        return self._proba(z, calibrated)

    @torch.no_grad()
    def past_scores(self, data, rows):
        """
        Cómo se esperaba el marcador de cada partido histórico: (partidos, 2, N_SCORES) probabilidades, primero si gana el
        ganador real y después si hubiera ganado el otro. scores.py las junta en primer set, sets y juegos.
        """
        t = _to_device(data, self.scale)
        out = []
        for i in torch.as_tensor(rows, device=DEVICE).split(4096):
            out.append(torch.stack([torch.stack([_score_proba(s) for s in _forward(n, t, i, with_score="both")[1]], 1)
                                    for n in self.nets]).mean(0))
        return torch.cat(out).double().cpu().numpy()

    def first_set_if_won(self, data, rows):
        """
        Dos columnas por partido: probabilidad de que el ganador real se lleve el primer set si gana el partido, y lo mismo
        para el perdedor si lo hubiera ganado él. Con p = probabilidad de ganar de A, la de que A gane el primer set es
        p · (la suya) + (1 - p) · (1 - la del rival).
        """
        return self.past_scores(data, rows)[:, :, SCORE_AT["set1"]][:, :, 1]

    def _read(self, static, history, surface, is_main, best_of, day, wta=False):
        """Cada red con la ficha que hace de cada jugador, que se lee una sola vez, y lo que se sabe del partido."""
        n = len(static)
        ctx = _tensor(np.repeat(context_features([surface], [is_main], [best_of], wta), n, axis=0))
        args = [_tensor(x) for x in (static, *pad_history(history), np.full(n, day), np.repeat(surface_code(surface), n))]
        for net in self.nets:
            yield net, net.player(*args, ctx), ctx

    @torch.no_grad()
    def pairs_proba(self, static, history, ia, ib, diffs, surface, is_main, best_of, day, calibrated=True, wta=False):
        """
        Probabilidad de que ia[k] gane a ib[k] en un mismo torneo. static: (jugadores, N_STATIC);
        history: lista de (tokens, días, superficies) de cada jugador; diffs: net_features de cada pareja.
        """
        pairs = [x.split(65536) for x in (_tensor(ia), _tensor(ib), _tensor(np.asarray(diffs, dtype=np.float32) / self.scale))]
        zs = [torch.cat([net.versus(u[a], u[b], ctx[a], d) for a, b, d in zip(*pairs)])
              for net, u, ctx in self._read(static, history, surface, is_main, best_of, day, wta)]
        return self._proba(torch.stack(zs).mean(0), calibrated)

    @torch.no_grad()
    def pair_scores(self, static, history, diffs, surface, is_main, best_of, day, wta=False):
        """Lo mismo que past_scores para un partido por jugar entre los dos jugadores de static: (2, N_SCORES)."""
        d, out = _tensor(np.asarray(diffs, dtype=np.float32) / self.scale).reshape(1, -1), []
        for net, u, ctx in self._read(static, history, surface, is_main, best_of, day, wta):
            a, b = u[:1], u[1:]
            z = net.versus(a, b, ctx[:1], d)
            out.append(torch.cat([_score_proba(net.scores(a, b, ctx[:1], z)), _score_proba(net.scores(b, a, ctx[:1], -z))]))
        return torch.stack(out).mean(0).double().cpu().numpy()

    def _proba(self, z, calibrated):
        p = torch.sigmoid(z.double()).cpu().numpy()
        return CalibratedModel.apply(p, self.a) if calibrated else p

    # ---------- guardar y cargar ----------
    def save(self, name):
        MODELS_DIR.mkdir(exist_ok=True)
        torch.save({"nets": [{k: v.cpu() for k, v in n.state_dict().items()} for n in self.nets],
                    "scale": torch.as_tensor(self.scale), "a": self.a, "trained_until": self.trained_until,
                    "features": NET_FEATURES}, MODELS_DIR / f"{name}.pt")

    @classmethod
    def load(cls, name):
        b = torch.load(MODELS_DIR / f"{name}.pt", map_location=DEVICE, weights_only=True)
        first = b["nets"][0]
        if b["features"] != NET_FEATURES or "score_base" not in first or first["inp.weight"].shape[1] != N_TOKEN + 3:
            raise ValueError(f"{name}.pt se entrenó con otra versión de la red: ejecuta python -m predictor.model.train_neural")
        nets = []
        for sd in b["nets"]:
            net = SeqNet().to(DEVICE)
            net.load_state_dict(sd)
            nets.append(net.eval())
        return cls(nets, b["scale"].cpu().numpy(), b["a"], b["trained_until"])


def _tensor(x):
    return torch.as_tensor(np.asarray(x), device=DEVICE)


def _score_proba(scores):
    """De las salidas de marcador a probabilidades: las de cada grupo de SCORES suman 1."""
    return torch.cat([torch.softmax(part, 1) for part in scores.split([n for _, n in SCORES.values()], 1)], 1)


def score_base(labels):
    """Logaritmo de la frecuencia de cada valor en los partidos de entrenamiento."""
    out = []
    for j, (_, n) in enumerate(SCORES.values()):
        h = np.bincount(labels[labels[:, j] >= 0, j], minlength=n) + 0.5
        out.append(np.log(h / h.sum()))
    return torch.as_tensor(np.concatenate(out).astype(np.float32))


def _practice(net, t, practice):
    """
    Ejercicio previo, una pasada: en cada historial adivina el resultado, el margen y los puntos al saque y al resto de cada
    partido, con lo que se sabía antes de jugarlo. Aprende la parte que lee los partidos; la salida que adivina se tira.
    """
    (q, day, surf), known = practice, [j for j in range(N_TOKEN) if j not in HIDDEN]
    head = nn.Sequential(nn.Linear(net.gru.hidden_size + len(known), 128), nn.GELU(), nn.Linear(128, 4)).to(DEVICE)
    params, steps = [*net.inp.parameters(), *net.gru.parameters(), *head.parameters()], len(q) // PRACTICE_BATCH
    if not steps:
        return
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WEIGHT_DECAY, fused=DEVICE == "cuda")
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps + 1, pct_start=0.1)
    net.train()
    for i in torch.randperm(len(q), device=DEVICE)[:steps * PRACTICE_BATCH].split(PRACTICE_BATCH):
        ix = q[i].long()
        tok = t["tok"][ix]
        out, pad = net.read(tok, t["tday"][ix], t["tsurf"][ix], day[i], surf[i])
        real = ~pad[:, 1:]                                                   # lo recordado hasta el partido anterior a cada uno
        y = tok[:, :-1][real]
        guess = head(torch.cat([out[:, 1:], tok[:, :-1][..., known]], -1))[real].float()
        serve = (y[:, 18] * ((guess[:, 2] - y[:, 14]) ** 2 + (guess[:, 3] - y[:, 15]) ** 2)).sum() / y[:, 18].sum().clamp(min=1)
        loss = F.binary_cross_entropy_with_logits(guess[:, 0], (y[:, 4] > 0).float()) + F.mse_loss(guess[:, 1], y[:, 5]) + serve / 4
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()


def _train(net, t, w, rows, epochs, lr, mean=False):
    """Unas pasadas de entrenamiento por los partidos `rows`, con pesos w. mean: a ritmo fijo y quedándose con la media de los pesos."""
    rows = torch.as_tensor(rows, device=DEVICE)
    steps = max(len(rows) // BATCH, 1)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=WEIGHT_DECAY, fused=DEVICE == "cuda")
    if mean:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda n: min(1.0, (n + 1) / (0.1 * epochs * steps)))
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps + 1, pct_start=0.2)
    params, seen = [*net.parameters()], 0
    average = [p.detach().clone() for p in params] if mean else None
    net.train()
    for _ in range(epochs):
        order = rows[torch.randperm(len(rows), device=DEVICE)]
        for k in range(steps):
            i = order[k * BATCH:(k + 1) * BATCH]
            z, score = _forward(net, t, i, with_score=True)
            loss = (w[i] * F.softplus(-z)).mean()                        # la fila es (ganador, perdedor)
            for j, part in enumerate(score.split([n for _, n in SCORES.values()], 1)):
                loss = loss + SCORE_WEIGHT * (w[i] * F.cross_entropy(part, t["score"][i, j], ignore_index=-1, reduction="none")).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if mean:
                seen += 1
                torch._foreach_lerp_(average, [p.detach() for p in params], 1 / seen)
    if mean:
        with torch.no_grad():
            torch._foreach_copy_(params, average)


def _to_device(data, scale):
    t = {k: torch.as_tensor(v, device=DEVICE) for k, v in data.items() if k not in ("diffs", "practice")}
    t["diffs"] = torch.as_tensor(data["diffs"] / np.asarray(scale, dtype=np.float32), device=DEVICE)
    return t


def _forward(net, t, i, with_score=False):
    """Logit de que gane el primero de cada fila y, si se pide, cómo queda el marcador ganando él ("both": y ganando el otro)."""
    n = len(i)
    ix = t["seq"][i].transpose(0, 1).flatten(0, 1)       # los dos jugadores de cada partido, en una sola pasada
    both = lambda k: torch.cat([t[k][i], t[k][i]])
    u = net.player(torch.cat([t["w"][i], t["l"][i]]), t["tok"][ix], t["tday"][ix], t["tsurf"][ix], both("day"),
                   both("surf"), both("ctx"))
    z = net.versus(u[:n], u[n:], t["ctx"][i], t["diffs"][i])
    if not with_score:
        return z
    won = net.scores(u[:n], u[n:], t["ctx"][i], z)
    return z, (won, net.scores(u[n:], u[:n], t["ctx"][i], -z)) if with_score == "both" else won
