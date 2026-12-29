"""Junta la escena y la plantilla en una sola página, que se abre sin internet ni instalar nada."""
import json
from pathlib import Path

from predictor.visual.activations import activations
from predictor.visual.explain import named
from predictor.visual.scene import scene

TEMPLATE = Path(__file__).parent / "template"
STEPS = ["Lee los últimos partidos de cada jugador, del más antiguo al más reciente",
         "Cada partido manda su señal a la memoria: los que más importan pesan más",
         "La memoria y el estado actual se juntan en la primera capa",
         "Cada neurona solo pasa la señal cuando la ha recibido",
         "Los dos jugadores se enfrentan: cada neurona se inclina hacia uno",
         "Todas las señales llegan a la respuesta"]


def picture(model, match, p_a, who, title, verdict):
    """Lo que la página necesita de un partido. p_a: probabilidad de A según el modelo completo (las cinco redes)."""
    net = model.nets[0]
    players, duel = activations(net, match, model.scale)
    return {
        **scene(players, duel, p_a, named(net), match, who),
        "names": who,
        "title": title,
        "answer": [round(p_a, 4), round(1 - p_a, 4)],
        "steps": STEPS,
        "verdict": verdict,
    }


def page(pictures):
    """El HTML completo, con uno o varios partidos (picture)."""
    data = json.dumps(pictures, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    script = "\n".join(p.read_text(encoding="utf-8") for p in sorted((TEMPLATE / "js").glob("*.js")))
    html = (TEMPLATE / "index.html").read_text(encoding="utf-8")
    html = html.replace("/*STYLE*/", (TEMPLATE / "style.css").read_text(encoding="utf-8"))
    return html.replace("/*SCRIPT*/", script).replace("/*DATA*/[]", data)
