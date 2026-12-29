"""
Pone los datos al día: qué ha hecho cada jugador hasta hoy.

  python -m predictor.data.live      # unos minutos; también lo hace el botón «Poner al día» de la web

Repite los pasos de datos con los partidos más recientes (data_set.py --live) y lo guarda todo en data/live/. A la vez hace lo
mismo con los femeninos (wta.py --live) en data/live_wta/. No vuelve a entrenar: las redes son las mismas, pero conocen los
últimos resultados, el Elo de hoy y quién lleva tiempo sin jugar.

Va en su propia carpeta para que las tablas con las que se mide el modelo no cambien. Los partidos posteriores a junio de 2026
son el examen final (ver README): aquí solo sirven como historial de cada jugador y no se mide nada con ellos.
"""
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from predictor.common import LIVE_DIR, LIVE_WTA, ROOT, TABLES, save_state
from predictor.data.data_set import WARNING

STEPS = ("clean_matches", "compute_elo", "add_features", "add_serve_stats", "live")
NEW, NEW_WTA = (d.with_name(f"{d.name}_nuevo") for d in (LIVE_DIR, LIVE_WTA))     # aparte: si algo falla, valen los de antes
WOMEN_OLD = "no se han podido poner al día los partidos femeninos"


def sequences():
    """El historial que lee la red de cada jugador, sin entrenarla (lo mismo que guarda train_neural.py)."""
    from predictor.model.neural import prepare
    m = pd.read_csv(TABLES / "atp_matches_serve.csv", low_memory=False, parse_dates=["tourney_date"])
    save_state("sequences", prepare(m)[2])


def rebuild(folder, new, first, say):
    """Ejecuta los pasos, empezando por `first`, en la carpeta `new` y, si todos funcionan, la cambia por `folder`."""
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir(parents=True)
    env = os.environ | {"PREDICTOR_WORK_DIR": str(new)}
    for step in (first, *STEPS):
        extra = {first: ["--live"], "live": ["--sequences"]}.get(step, [])
        with open(new / f"{step}.log", "w", encoding="utf-8") as log:
            order = [sys.executable, "-X", "utf8", "-m", f"predictor.data.{step}", *extra]
            done = subprocess.run(order, cwd=ROOT, env=env, stdout=log, stderr=log)
        if done.returncode:
            raise RuntimeError(f"Falló {step}: mira {new / f'{step}.log'}. Se siguen usando los datos anteriores.")
        say(f"{step}: hecho")
    shutil.rmtree(folder, ignore_errors=True)
    new.rename(folder)


def update(say=print):
    """
    Pone al día los partidos masculinos y, a la vez, los femeninos. Si fallan los femeninos solo se avisa. say: a quién se cuenta
    el avance. Devuelve los avisos.
    """
    with ThreadPoolExecutor(1) as pool:
        women = pool.submit(rebuild, LIVE_WTA, NEW_WTA, "wta", lambda _: None)
        rebuild(LIVE_DIR, NEW, "data_set", say)
        if women.exception() is None:
            say("partidos femeninos: hecho")
    return last_warnings()


def last_warnings():
    """Lo que no se pudo bajar la última vez que se pusieron los datos al día."""
    logs = [LIVE_DIR / "data_set.log", LIVE_WTA / "wta.log"]
    lines = [line for log in logs if log.exists() for line in log.read_text(encoding="utf-8").splitlines()]
    when = [log.stat().st_mtime if log.exists() else 0 for log in logs]
    old = [WOMEN_OLD] if when[0] - when[1] > 3600 else []
    return [line.removeprefix(WARNING) for line in lines if line.startswith(WARNING)] + old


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
