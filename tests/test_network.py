"""Lo que enseña la animación tiene que ser lo que calcula la red."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import FEATURES  # noqa: E402
from predictor.visual.activations import activations  # noqa: E402
from predictor.visual.page import page, picture  # noqa: E402
from neural import DEVICE, N_STATIC, N_TOKEN, NeuralModel, SeqNet, context_features, pad_history, surface_code  # noqa: E402

WHO = ["Ana </script>", "Beto"]


@pytest.fixture(scope="module")
def case():
    """Una red al azar y un partido inventado: un jugador con 96 partidos y otro con 3."""
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    net = SeqNet().to(DEVICE).eval()
    torch.nn.init.normal_(net.duel[-1].weight)
    torch.nn.init.normal_(net.linear.weight)
    past = [(rng.normal(size=(n, N_TOKEN)).astype(np.float32), 9000 - 7 * np.arange(n), rng.integers(0, 3, n)) for n in (96, 3)]
    tok, tday, tsurf = pad_history(past)
    match = {"static": rng.normal(size=(2, N_STATIC)).astype(np.float32), "tok": tok, "tday": tday, "tsurf": tsurf,
             "ctx": context_features(["Clay"], [1], [3]), "day": np.array([9007]), "surf": surface_code("Clay"),
             "diffs": rng.normal(size=len(FEATURES)).astype(np.float32)}
    return NeuralModel([net], np.ones(len(FEATURES))), match, past


def test_the_picture_adds_up_to_the_prediction(case):
    model, match, past = case
    _, duel = activations(model.nets[0], match, model.scale)
    shown = 1 / (1 + np.exp(-(duel["out"].sum() + duel["linear"].sum())))
    p = model.pairs_proba(match["static"], past, [0], [1], match["diffs"][None], "Clay", 1, 3, 9007)[0]
    assert shown == pytest.approx(p, abs=1e-4)


def test_every_neuron_has_its_panel(case):
    model, match, _ = case
    s = picture(model, match, .6, WHO, "Prueba", "")
    n, info = len(s["nodes"]), s["info"]
    assert len(info) == n == 2 * (96 + 96 + 22 + 128 + 128) + 128 + len(FEATURES) + 2
    layer = [v[5] for v in s["nodes"]]
    assert sum("Hueco vacío" in name for name, _ in info) == 93
    assert info[95][0].endswith("hace 7 días")                                      # el último que lee es el más reciente
    assert info[n - 1][0] == "Respuesta: Beto" and info[n - 1][1] == "40,0 % de ganar"
    for j, found in s["into"].items():
        assert found and all(layer[i] < layer[j] or layer[j] == 2 and layer[i] == 1 for i, _ in found)


def test_names_cannot_break_the_page(case):
    model, match, _ = case
    html = page([picture(model, match, .6, WHO, "Prueba", "")])
    assert html.count("</script>") == 1 and "/*DATA*/" not in html
