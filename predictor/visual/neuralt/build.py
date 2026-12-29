"""
Descarga neuralT y lo que necesita, le aplica nuestros cambios (neuralt.patch) y lo compila en Windows.

Todo queda en external/, que no se sube a GitHub: neuralT/ es el clon y tools/, el compilador y las librerías. Cada descarga
viene de su página oficial, con la versión fijada y la huella comprobada.
"""
import hashlib
import io
import os
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

# ------------------------- CONFIGURACIÓN -------------------------
ROOT = Path(__file__).resolve().parents[3]
EXTERNAL = ROOT / "external"
SOURCE, TOOLS = EXTERNAL / "neuralT", EXTERNAL / "tools"
PROGRAM = SOURCE / "neuralT.exe"
PATCH = Path(__file__).with_name("neuralt.patch")

REPO, COMMIT = "https://github.com/justdieblondie/neuralT.git", "ed7bc17"      # licencia MIT
ZIG = "ziglang==0.17.1"                                                        # compilador de C++, de PyPI
TARGET = ("-target", "x86_64-windows-gnu")
LIBRARIES = {                                                                  # carpeta: (dirección, SHA-256)
    "imgui": ("https://github.com/ocornut/imgui/archive/refs/tags/v1.93.1.zip",
              "46995be2b3185c6132491673635945b0b18b22a4d28f31ef0e6f331ac165a267"),
    "glfw": ("https://github.com/glfw/glfw/releases/download/3.5.1/glfw-3.5.1.bin.WIN64.zip",
              "34c6766043e09ad9c6e88b5636a5f34d1f2857aae828768c5bf2016dc8821a93"),
    "glew": ("https://github.com/nigels-com/glew/releases/download/glew-2.3.1/glew-2.3.1.zip",
              "09e0083ae46930aba9b53e72c92ee1a557e24ed393526fec26cb0ebabd834720"),
    "json": ("https://github.com/nlohmann/json/releases/download/v3.12.0/include.zip",
              "b8cb0ef2dd7f57f18933997c9934bb1fa962594f701cd5a8d3c2c80541559372"),
}
# -----------------------------------------------------------------


def run(*command, **options):
    subprocess.run([str(c) for c in command], check=True, **options)


# ------------------------------- descargas -------------------------------
def library(name):
    """La carpeta de una librería; la primera vez, la descarga."""
    folder = TOOLS / name
    if not folder.exists():
        url, expected = LIBRARIES[name]
        with urllib.request.urlopen(url, timeout=120) as answer:
            data = answer.read()
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected:
            raise SystemExit(f"{name}: la descarga no es la esperada (huella {digest})")
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extractall(folder)
    inside = list(folder.iterdir())
    return inside[0] if len(inside) == 1 and inside[0].name != "include" else folder


def compiler():
    """El compilador, en su propia carpeta para no tocar las librerías del proyecto."""
    folder = TOOLS / "zig"
    if not folder.exists():
        run(sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--target", folder, ZIG)
    return folder / "ziglang" / "zig.exe"


def source():
    """El clon de neuralT con nuestros cambios, en la rama predictor-atp."""
    if not SOURCE.exists():
        run("git", "clone", "--quiet", "--config", "core.autocrlf=false", REPO, SOURCE)
        run("git", "switch", "--quiet", "-c", "predictor-atp", COMMIT, cwd=SOURCE)
        run("git", "apply", "--whitespace=nowarn", PATCH, cwd=SOURCE)
    return SOURCE


# ------------------------------- compilar -------------------------------
def build():
    """Compila neuralT.exe. Cada archivo se compila una sola vez, salvo que haya cambiado."""
    src, zig = source(), compiler()
    imgui, glfw, glew, json = (library(name) for name in LIBRARIES)
    objects = TOOLS / "objects"
    objects.mkdir(parents=True, exist_ok=True)
    env = os.environ | {"ZIG_GLOBAL_CACHE_DIR": str(TOOLS / "cache"), "ZIG_LOCAL_CACHE_DIR": str(TOOLS / "cache")}
    include = [f"-I{p}" for p in (imgui, imgui / "backends", glfw / "include", glew / "include", json / "include", src)]
    flags = ["-O2", "-DNDEBUG", *TARGET, "-DGLEW_STATIC", "-DUSE_IMGUI", "-DIMGUI_IMPL_OPENGL_LOADER_GLEW", *include]

    files = [
        src / "main.cpp", *sorted((src / "tennis").glob("*.cpp")),
        *(imgui / f"{name}.cpp" for name in ("imgui", "imgui_draw", "imgui_tables", "imgui_widgets")),
        *(imgui / "backends" / f"{name}.cpp" for name in ("imgui_impl_glfw", "imgui_impl_opengl3")),
        glew / "src" / "glew.c",
    ]
    headers = max(p.stat().st_mtime for p in (*src.glob("*.h"), *src.glob("tennis/*.h")))
    jobs, done = [], []
    for file in files:
        out = objects / f"{file.stem}.o"
        done.append(out)
        newest = max(file.stat().st_mtime, headers if src in file.parents else 0)
        if not out.exists() or out.stat().st_mtime < newest:
            language = ["cc"] if file.suffix == ".c" else ["c++", "-std=c++17"]
            jobs.append((file, subprocess.Popen([str(c) for c in (zig, *language, *flags, "-c", file, "-o", out)], env=env)))
    failed = [file.name for file, job in jobs if job.wait()]
    if failed:
        raise SystemExit(f"No se ha podido compilar: {', '.join(failed)}")
    run(zig, "c++", *TARGET, "-s", *done, glfw / "lib-mingw-w64" / "libglfw3.a",
        "-lopengl32", "-lgdi32", "-luser32", "-lshell32", "-limm32", "-ldwmapi", "-o", PROGRAM, env=env)
    return PROGRAM


if __name__ == "__main__":
    print(f"Compilado: {build()}")
