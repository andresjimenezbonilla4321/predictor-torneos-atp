"""Dibuja la red en tres partidos que no vio al entrenar: docs/red_neuronal.html (en vivo) y docs/red_neuronal.webp"""
import argparse

from predictor.common import ROOT
from predictor.visual.capture import save_image
from predictor.visual.explain import named
from predictor.visual.matches import played
from predictor.visual.page import page, picture

PAGE, IMAGE = ROOT / "docs" / "red_neuronal.html", ROOT / "docs" / "red_neuronal.webp"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-image", action="store_true", help="solo la página")
    args = ap.parse_args()

    model, matches = played()
    if not named(model.nets[0]):
        print("La red ha cambiado: se dibuja sin nombres, porque sus neuronas ya no son las que se estudiaron.")
    html = page([picture(model, match, f.win, *rest) for match, f, *rest in matches])
    PAGE.parent.mkdir(exist_ok=True)
    PAGE.write_text(html, encoding="utf-8")
    print(f"Guardado: {PAGE} ({PAGE.stat().st_size / 1e6:.1f} MB) | red entrenada hasta {model.trained_until}")
    if not args.no_image:
        n = save_image(PAGE, IMAGE)
        print(f"Guardado: {IMAGE} ({n} fotogramas, {IMAGE.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
