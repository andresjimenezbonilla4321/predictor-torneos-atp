"""neuralT hace en C++ las mismas cuentas que la red en PyTorch, también al fijar neuronas a mano."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neural import N_STATIC, NeuralModel  # noqa: E402
from predictor.visual.activations import activations  # noqa: E402
from predictor.visual.neuralt.build import PROGRAM  # noqa: E402
from predictor.visual.neuralt.export import PAST, document, past_inputs, save  # noqa: E402
from predictor.visual.neuralt.program import calculate  # noqa: E402
from test_network import WHO, case  # noqa: E402, F401

compiled = pytest.mark.skipif(not PROGRAM.exists(), reason="neuralT no está compilado: python -m predictor.visual.neuralt --build")
EMBED, MEMORY, TODAY, ONE, TWO, DUEL, DIRECT = 1, 2, 4, 5, 6, 7, 8                  # capas en tennis/net.h


@pytest.fixture(scope="module")
def saved(case, tmp_path_factory):  # noqa: F811
    model, match, _ = case
    # en el procesador: la tarjeta gráfica redondea la memoria cien veces peor que neuralT (1e-4 frente a 1e-6)
    model = NeuralModel([copy.deepcopy(model.nets[0]).cpu()], model.scale, a=1.07)
    return model, match, save(tmp_path_factory.mktemp("neuralt") / "partido.json", model, [(match, .6, WHO, "Prueba", "")])


def _logit(model, match, hooks=(), direct=None):
    """El mismo partido en PyTorch. hooks: (capa de la red, función que cambia su salida); se avisa del jugador que se lee."""
    net, side = model.nets[0], {"now": 0}
    t = lambda x: torch.as_tensor(np.asarray(x))
    handles = [layer.register_forward_hook(lambda _, i, o, change=change: change(o, side["now"])) for layer, change in hooks]
    u = []
    try:
        with torch.no_grad():
            for s in (0, 1):
                side["now"] = s
                player = (t(match[k][[s]]) for k in ("static", "tok", "tday", "tsurf"))
                u.append(net.player(*player, *(t(match[k]) for k in ("day", "surf", "ctx"))))
            diffs = np.array(match["diffs"] / model.scale, dtype=np.float32)
            if direct:
                diffs[direct[0]] = direct[1]
            return float(net.versus(*u, t(match["ctx"]), t(diffs[None]))[0])
    finally:
        for h in handles:
            h.remove()


def test_the_file_has_what_the_network_reads(saved):
    model, match, _ = saved
    d = document(model, [(match, .6, WHO, "Prueba", "")])
    x = past_inputs(match, 0)
    assert x.shape == (96, len(PAST)) and np.allclose(x[-1, :20], match["tok"][0, 0])      # el último que lee es el más reciente
    assert x[-1, 20] == pytest.approx(7 / 60) and x[-1, 21] == pytest.approx(np.exp(-7 / 30))
    assert [p["padding"] for p in d["matches"][0]["players"]] == [0, 93]
    assert not past_inputs(match, 1)[:93].any()


@compiled
def test_neuralt_calculates_the_same(saved):
    model, match, path = saved
    found = calculate(path)[0]
    players, duel = activations(model.nets[0], match, model.scale)
    for p, q in zip(players, found["players"]):
        np.testing.assert_allclose(q["attention"], p["att"], atol=1e-5)
        np.testing.assert_allclose(q["summary"][:96], p["memory"], atol=1e-5)
        np.testing.assert_allclose(q["one"], p["d1"], atol=2e-5)
        np.testing.assert_allclose(q["two"], p["d2"], atol=2e-5)
    out = model.nets[0].duel[-1].weight[0].detach().cpu().numpy()
    np.testing.assert_allclose(out * (np.array(found["players"][0]["duel"]) - found["players"][1]["duel"]), duel["out"], atol=1e-4)
    z = _logit(model, match)
    assert found["logit"] == pytest.approx(z, abs=2e-4)
    assert found["probability"] == pytest.approx(1 / (1 + np.exp(-1.07 * z)), abs=1e-4)


@compiled
def test_changing_a_neuron_changes_the_same(saved):
    model, match, path = saved
    net = model.nets[0]

    def fix(player, j, value, undo=lambda v: v):
        def change(o, s):
            if s == player:
                o = o.clone()
                o[..., j] = undo(value)
            return o
        return change

    for layer, module in ((ONE, net.unit[1]), (TWO, net.unit[4])):                         # después de GELU
        z = _logit(model, match, [(module, fix(1, 5, .7))])
        assert calculate(path, [(layer, 1, 5, .7)])[0]["logit"] == pytest.approx(z, abs=2e-4)
        assert abs(z - _logit(model, match)) > 1e-3
    assert calculate(path, [(DIRECT, 0, 2, 1.5)])[0]["logit"] == pytest.approx(_logit(model, match, direct=(2, 1.5)), abs=2e-4)
    changed = match | {"static": match["static"].copy()}
    changed["static"][0, 3] = -1.2
    assert calculate(path, [(TODAY, 0, 3, -1.2)])[0]["logit"] == pytest.approx(_logit(model, changed), abs=2e-4)
    grass = match | {"ctx": match["ctx"].copy()}
    grass["ctx"][0, 1] = 0
    assert calculate(path, [(TODAY, 1, N_STATIC + 1, 0)])[0]["logit"] == pytest.approx(_logit(model, grass), abs=2e-4)
    # la primera capa: se fija la señal ya transformada, así que se busca antes la entrada de GELU que da ese valor
    z = _logit(model, match, [(net.inp, fix(0, 8, 0., lambda v: 0.))])
    assert F.gelu(torch.tensor(0.)) == 0 and calculate(path, [(EMBED, 0, 8, 0)])[0]["logit"] == pytest.approx(z, abs=2e-4)


@compiled
def test_a_wrong_file_is_refused(tmp_path):
    (tmp_path / "x.json").write_text('{"version": "otra"}')
    with pytest.raises(RuntimeError, match="not a Predictor ATP match file"):
        calculate(tmp_path / "x.json")
