"""Guarda la red y uno o varios partidos en el archivo que lee neuralT."""
import json

import numpy as np

from predictor.common import FEATURE_NAMES, NET_FEATURES
from predictor.model.neural import H, H_SEQ, N_CTX, N_STATIC, N_TOKEN, PAD_SURF, SCORES, SEQ_LEN
from predictor.visual.explain import CONTEXT, STATE, matches_read, named

# ------------------------- CONFIGURACIÓN -------------------------
VERSION = "predictor-atp-2"
# Lo que se sabe de cada partido pasado, en el orden de neural.match_tokens y SeqNet.player
PAST = ["Su Elo", "Elo del rival", "Su Elo en la superficie", "Elo del rival en ella", "Ganó o perdió", "Diferencia de juegos",
        "Juegos jugados", "Pista dura", "Tierra", "Hierba", "Circuito principal", "Al mejor de 5", "Hubo retirada", "Fase previa",
        "Puntos al saque", "Puntos al resto", "Aces", "Dobles faltas", "Hay estadísticas", "Torneo menor",
        "Lo que la casa le daba de más", "Había cuota", "Tiempo desde entonces", "Muy reciente", "Misma superficie"]
# -----------------------------------------------------------------


def flat(x):
    """Lista de números con seis cifras: de sobra para que la probabilidad salga igual."""
    return [float(f"{v:.6g}") for v in np.asarray(x, dtype=float).ravel()]


def weights(net):
    """Los pesos de una red (neural.SeqNet), por filas."""
    w = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    return {
        "inp_w": flat(w["inp.weight"]), "inp_b": flat(w["inp.bias"]),
        "gru_wi": flat(w["gru.weight_ih_l0"]), "gru_wh": flat(w["gru.weight_hh_l0"]),
        "gru_bi": flat(w["gru.bias_ih_l0"]), "gru_bh": flat(w["gru.bias_hh_l0"]),
        "query_w": flat(w["query.weight"]), "query_b": flat(w["query.bias"]),
        "one_w": flat(w["unit.0.weight"]), "one_b": flat(w["unit.0.bias"]),
        "two_w": flat(w["unit.3.weight"]), "two_b": flat(w["unit.3.bias"]),
        "duel_w": flat(w["duel.0.weight"]), "duel_b": flat(w["duel.0.bias"]),
        "out_w": flat(w["duel.3.weight"]), "direct_w": flat(w["linear.weight"]),
        "score_w": flat(w["score.0.weight"]), "score_b": flat(w["score.0.bias"]),
        "marks_w": flat(w["score.3.weight"]), "marks_b": flat(w["score.3.bias"] + w["score_base"]),
    }


def past_inputs(match, s):
    """Lo que entra en la red de cada partido pasado del jugador s, del más antiguo al más reciente (como SeqNet.player)."""
    tok, tday, tsurf = (match[k][s] for k in ("tok", "tday", "tsurf"))
    ago = np.clip(match["day"][0] - tday, 0, 730)
    x = np.column_stack([tok, np.minimum(ago / 60, 6), np.exp(-ago / 30), tsurf == match["surf"][0]])
    return (x * (tsurf != PAD_SURF)[:, None])[::-1]


def one_match(match, scale, f, who, title, note):
    """match: activations.past_match o future_match; f: lo que esperan las cinco redes juntas (scores.Forecast)."""
    players = [{
        "name": who[s],
        "past": flat(past_inputs(match, s)),
        "today": flat(np.r_[match["static"][s], match["ctx"][0]]),
        "padding": int((match["tsurf"][s] == PAD_SURF).sum()),
        "read": matches_read(match, s),
    } for s in (0, 1)]
    return {"title": title, "note": note, "best_of": f.best_of, "everyone": f.win, "direct": flat(match["diffs"] / scale),
            "forecast": {"first_set": f.first_set, "sets": [q for _, q in f.sets], "handicap": f.handicap, "total": f.total},
            "players": players}


def document(model, matches):
    """
    Todo lo que necesita neuralT. model: neural.NeuralModel; matches: lista de (partido, scores.Forecast, nombres, título, nota).
    Se dibuja la primera de las cinco redes, como en la web.
    """
    net = model.nets[0]
    return {
        "version": VERSION,
        "sizes": {"steps": SEQ_LEN, "inputs": N_TOKEN + 3, "memory": H_SEQ, "state": N_STATIC, "context": N_CTX, "layer": H,
                  "differences": len(NET_FEATURES)},
        "calibration": model.a,
        "scores": [{"name": name, "low": low, "count": count} for name, (low, count) in SCORES.items()],
        "weights": weights(net),
        "names": {"past": PAST, "today": STATE + CONTEXT, "direct": [FEATURE_NAMES[f] for f in NET_FEATURES],
                  "one": [{"index": j, "name": name, "high": high} for j, (name, high) in named(net).items()]},
        "matches": [one_match(match, model.scale, *rest) for match, *rest in matches],
    }


def save(path, model, matches):
    path.write_text(json.dumps(document(model, matches), ensure_ascii=False), encoding="utf-8")
    return path
