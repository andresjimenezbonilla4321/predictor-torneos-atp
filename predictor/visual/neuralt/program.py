"""Usa neuralT ya compilado: lo abre, saca una imagen o pregunta qué calcula."""
import json
import subprocess

from predictor.visual.neuralt.build import PROGRAM, SOURCE

NO_CONSOLE = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def show(path):
    """Abre la ventana y sigue sin esperar a que se cierre."""
    return subprocess.Popen([str(PROGRAM), str(path)], cwd=SOURCE, creationflags=NO_CONSOLE)


def calculate(path, changes=()):
    """Lo que calcula neuralT en cada partido. changes: neuronas fijadas a mano (capa, jugador, orden, valor)."""
    command = [str(PROGRAM), "--check", str(path)]
    if changes:
        command += ["--change", ";".join(",".join(map(str, c)) for c in changes)]
    done = subprocess.run(command, cwd=SOURCE, capture_output=True, text=True, encoding="utf-8", creationflags=NO_CONSOLE)
    if done.returncode:
        raise RuntimeError(done.stderr.strip())
    return json.loads(done.stdout)


def picture(path, image, position, select=None, clicks=(), size=(1920, 1080)):
    """Guarda en image (PPM) lo que se vería en un momento de la animación, tras pulsar en clicks, sin abrir la ventana."""
    command = [str(PROGRAM), str(path), "--capture", str(image), "--position", str(position), "--size", f"{size[0]}x{size[1]}"]
    if select:
        command += ["--select", ",".join(map(str, select))]
    if clicks:
        command += ["--click", ";".join(f"{x},{y}" for x, y in clicks)]
    done = subprocess.run(command, cwd=SOURCE, check=True, capture_output=True, text=True, creationflags=NO_CONSOLE)
    return done.stdout.strip()
