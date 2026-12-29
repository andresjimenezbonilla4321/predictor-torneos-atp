"""Saca los fotogramas de la imagen animada: Edge o Chrome, sin ventana, los pinta y los deja escritos en la página."""
import base64
import io
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

SIZE, FPS, QUALITY = (960, 540), 15, 60


def browser():
    options = [shutil.which(name) for name in ("msedge", "chrome", "google-chrome", "chromium")]
    options += [rf"C:\Program Files{x}\{program}" for x in ("", " (x86)")
                for program in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe")]
    return next((o for o in options if o and Path(o).exists()), None)


def frames(page):
    """Los fotogramas del primer partido de la página."""
    program = browser()
    if program is None:
        raise SystemExit("Hace falta Edge o Chrome para la imagen. La página ya está hecha: usa --no-image.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        url = page.resolve().as_uri() + f"#frames={SIZE[0]}x{SIZE[1]}x{FPS}"
        done = subprocess.run([program, "--headless=new", "--disable-gpu", f"--user-data-dir={profile}",
                               "--virtual-time-budget=600000", "--dump-dom", url],
                              capture_output=True, text=True, encoding="utf-8", timeout=600)
    shots = re.findall(r"data:image/webp;base64,([A-Za-z0-9+/=]+)", done.stdout)
    if not shots:
        raise SystemExit(f"El navegador no ha devuelto fotogramas: {done.stderr[-500:]}")
    return [Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB") for s in shots]


def save_image(page, path):
    """Monta la imagen animada y devuelve cuántos fotogramas tiene."""
    shots = frames(page)
    shots[0].save(path, save_all=True, append_images=shots[1:], duration=round(1000 / FPS), loop=0, quality=QUALITY)
    return len(shots)
