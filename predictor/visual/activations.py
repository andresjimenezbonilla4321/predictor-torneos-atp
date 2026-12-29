"""Pasa un partido por la red y guarda lo que calcula cada capa."""
import numpy as np
import torch
import torch.nn.functional as F

from predictor.model.neural import (N_CTX, N_STATIC, PAD_SURF, context_features, pad_history, static_features,
                                    surface_code)


# ------------------------------- lo que recibe la red -------------------------------
def past_match(data, row):
    """Un partido ya jugado, de los datos de neural.prepare. A es quien ganó y B quien perdió."""
    ix = data["seq"][row]
    return {
        "static": np.stack([data["w"][row], data["l"][row]]),
        "tok": data["tok"][ix],
        "tday": data["tday"][ix],
        "tsurf": data["tsurf"][ix],
        "ctx": data["ctx"][[row]],
        "day": data["day"][[row]],
        "surf": data["surf"][[row]],
        "diffs": data["diffs"][row],
    }


def future_match(pr, a, b, surface, best_of, is_main=1):
    """Un partido por jugar. pr: predict.Predictor; a, b: ids de los jugadores."""
    diffs, ids, state = pr.pair_features([(a, b)], surface, best_of, is_main=is_main)
    tok, tday, tsurf = pad_history([pr.sequences.get(p) for p in ids])
    return {
        "static": static_features(state),
        "tok": tok,
        "tday": tday,
        "tsurf": tsurf,
        "ctx": context_features([surface], [is_main], [best_of]),
        "day": np.array([pr.day]),
        "surf": surface_code(surface),
        "diffs": diffs.to_numpy(dtype=np.float32)[0],
    }


# ------------------------------- lo que calcula -------------------------------
def _player(net, seen, u, tsurf):
    """Lo que calcula la red al leer a un jugador. seen: entradas y salidas de cada capa, apuntadas por los ganchos."""
    states = seen["gru"][1][0][0]                                      # del partido más antiguo al más reciente
    padding = torch.flip(tsurf[0] == PAD_SURF, [0])
    score = (states * seen["query"][1]).sum(-1) / states.shape[-1] ** .5
    attention = torch.softmax(score.masked_fill(padding, -1e4), 0)

    inputs, one = seen["d1"][0][0], seen["d2"][0][0]
    into_one = net.unit[0].weight * inputs                             # aportación de cada entrada a cada neurona
    n_extra, n_memory = N_STATIC + N_CTX, states.shape[-1]
    summary = into_one[:, n_extra:]                                    # resumen de todos los partidos y, detrás, el último
    return {
        "att": attention,
        "reading": (attention[:, None] * states).T,
        "memory": attention @ states,
        "memory_d1": summary[:, :n_memory] + summary[:, n_memory:],
        "extra": inputs[:n_extra],
        "extra_d1": into_one[:, :n_extra],
        "d1": one,
        "d1_d2": net.unit[3].weight * one,
        "d2": u[0],
    }


def _duel(net, ua, ub, ctx, diffs):
    """Lo que calcula la red al enfrentar a los dos. Positivo: a favor de A."""
    a, b = torch.cat([ua, ub, ctx], 1), torch.cat([ub, ua, ctx], 1)
    lit_a, lit_b = F.gelu(net.duel[0](a))[0], F.gelu(net.duel[0](b))[0]
    both = 2 * ua.shape[1]
    return {
        "in": net.duel[0].weight[:, :both] * a[0, :both],
        "out": net.duel[-1].weight[0] * (lit_a - lit_b),
        "linear": net.linear.weight[0] * diffs,
    }


@torch.no_grad()
def activations(net, match, scale):
    """
    Activaciones y aportaciones de cada capa en un partido (past_match o future_match): una lista con los dos jugadores y
    el duelo. scale: NeuralModel.scale.
    """
    device = next(net.parameters()).device

    def tensor(x):
        return torch.as_tensor(np.asarray(x), device=device)

    layers = {"gru": net.gru, "query": net.query, "d1": net.unit[0], "d2": net.unit[3]}
    seen, summaries, players = {}, [], []
    hooks = [layer.register_forward_hook(lambda _, i, o, name=name: seen.__setitem__(name, (i[0], o)))
             for name, layer in layers.items()]
    ctx, day, surf = tensor(match["ctx"]), tensor(match["day"]), tensor(match["surf"])
    try:
        for s in (0, 1):
            static, tok, tday, tsurf = (tensor(match[k][[s]]) for k in ("static", "tok", "tday", "tsurf"))
            u = net.player(static, tok, tday, tsurf, day, surf, ctx)
            summaries.append(u)
            players.append(_player(net, seen, u, tsurf))
    finally:
        for hook in hooks:
            hook.remove()

    duel = _duel(net, *summaries, ctx, tensor(match["diffs"] / scale))
    players = [{k: v.cpu().numpy() for k, v in p.items()} for p in players]
    return players, {k: v.cpu().numpy() for k, v in duel.items()}
