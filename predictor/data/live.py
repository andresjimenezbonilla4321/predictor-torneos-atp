"""
Pone los datos al día: qué ha hecho cada jugador hasta hoy.

  python -m predictor.data.live      # unos minutos; también lo hace el botón «Poner al día» de la web

Repite los pasos de datos con los partidos más recientes (data_set.py --live) y lo guarda todo en data/live/. No vuelve a
entrenar: la red es la misma, pero conoce los últimos resultados, el Elo de hoy y quién lleva tiempo sin jugar.

Va en su propia carpeta para que las tablas con las que se mide el modelo no cambien. Los partidos posteriores a junio de 2026
son el examen final (ver README): aquí solo sirven como historial de cada jugador y no se mide nada con ellos.
"""
import os
import shutil
import subprocess
import sys

import pandas as pd

from predictor.common import LIVE_DIR, ROOT, TABLES, save_state
from predictor.data.data_set import WARNING

STEPS = ("data_set", "clean_matches", "compute_elo", "add_features", "add_serve_stats")
NEW = LIVE_DIR.with_name("live_nuevo")            # se prepara aparte: si algo falla, siguen valiendo los datos anteriores


def sequences():
    """El historial que lee la red de cada jugador, sin entrenarla (lo mismo que guarda train_neural.py)."""
    from predictor.model.neural import prepare
    m = pd.read_csv(TABLES / "atp_matches_serve.csv", low_memory=False, parse_dates=["tourney_date"])
    save_state("sequences", prepare(m)[2])


def update(say=print):
    """Ejecuta los pasos y cambia los datos anteriores por los nuevos. say: a quién se cuenta el avance. Devuelve los avisos."""
    shutil.rmtree(NEW, ignore_errors=True)
    NEW.mkdir(parents=True)
    env = os.environ | {"PREDICTOR_WORK_DIR": str(NEW)}
    for step in (*STEPS, "live"):
        extra = {"data_set": ["--live"], "live": ["--sequences"]}.get(step, [])
        with open(NEW / f"{step}.log", "w", encoding="utf-8") as log:
            order = [sys.executable, "-X", "utf8", "-m", f"predictor.data.{step}", *extra]
            done = subprocess.run(order, cwd=ROOT, env=env, stdout=log, stderr=log)
        if done.returncode:
            raise RuntimeError(f"Falló {step}: mira {NEW / f'{step}.log'}. Se siguen usando los datos anteriores.")
        say(f"{step}: hecho")
    shutil.rmtree(LIVE_DIR, ignore_errors=True)
    NEW.rename(LIVE_DIR)
    return last_warnings()


def last_warnings():
    """Lo que no se pudo bajar la última vez que se pusieron los datos al día."""
    log = LIVE_DIR / "data_set.log"
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return [line.removeprefix(WARNING) for line in lines if line.startswith(WARNING)]


def main():
    if "--sequences" in sys.argv:
        sequences()
        return
    try:
        problems = update(lambda text: print(f"  {text}", flush=True))
    except RuntimeError as e:
        sys.exit(str(e))
    print("\n".join([f"Aviso: {p}" for p in problems] + [f"Datos al día en {LIVE_DIR}"]))


if __name__ == "__main__":
    main()
