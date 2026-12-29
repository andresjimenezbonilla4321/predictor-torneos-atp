"""
Abre neuralT con nuestra red. La primera vez lo descarga y lo compila (unos 2 minutos).

  python -m predictor.visual.neuralt "Sinner" "Alcaraz" --surface Clay --best-of 5   # un partido futuro
  python -m predictor.visual.neuralt                                                 # tres partidos ya jugados
  python -m predictor.visual.neuralt --build                                         # solo compilar
"""
import argparse

from predictor.visual.neuralt.build import PROGRAM, SOURCE, build
from predictor.visual.neuralt.export import save
from predictor.visual.neuralt.program import show


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("players", nargs="*", metavar="jugador", help="los dos jugadores")
    ap.add_argument("--surface", default="Hard", choices=["Hard", "Clay", "Grass", "Carpet"])
    ap.add_argument("--best-of", type=int, default=3, choices=[3, 5])
    ap.add_argument("--challenger", action="store_true", help="partido de un torneo Challenger")
    ap.add_argument("--date", help="fecha del partido (AAAA-MM-DD)")
    ap.add_argument("--build", action="store_true", help="solo descargar y compilar")
    args = ap.parse_args()
    if len(args.players) not in (0, 2):
        ap.error("hacen falta dos jugadores, o ninguno")

    if args.build or not PROGRAM.exists():
        print(f"Compilado: {build()}")
    if args.build:
        return

    from predictor.visual.matches import future, played
    if args.players:
        from predictor.common import newest
        from predictor.model.predict import Predictor
        pr = Predictor(date=args.date, folder=newest())
        a, b = map(pr.find_player, args.players)
        f = pr.forecast(a, b, args.surface, args.best_of, int(not args.challenger))
        model, matches = pr.neural, [future(pr, a, b, args.surface, not args.challenger, f)]
        print(f"{pr.name(a)} {f.win:.1%} - {pr.name(b)} {1 - f.win:.1%}")
    else:
        model, matches = played()
    show(save(SOURCE / "partido.json", model, matches))
    print("neuralT abierto: Espacio para pausar, Esc para salir.")


if __name__ == "__main__":
    main()
