"""
Ejecuta todo el pipeline en orden.

  python -m predictor.pipeline                  # todo, incluida la descarga
  python -m predictor.pipeline --skip-download  # usa los CSV ya descargados
  python -m predictor.pipeline --live           # solo pone los datos al día, sin entrenar, y cierra las apuestas en papel
  python -m predictor.pipeline --from compute_elo
  python -m predictor.pipeline --no-neural      # sin red neuronal (no necesita PyTorch; predice la logística)
  python -m predictor.pipeline --baseline       # incluye también train_baseline (comparativa de features)
  python -m predictor.pipeline --backtest       # al final, simula los torneos reales de test (≈ 2-3 min)
  python -m predictor.pipeline --odds           # al final, compara con las casas de apuestas
"""
import argparse
import subprocess
import sys
import time

from predictor.common import ROOT

STEPS = {
    "data_set": "data", "clean_matches": "data", "compute_elo": "data", "add_features": "data", "add_serve_stats": "data",
    "build_model_dataset": "data", "train_best": "model", "wta": "data", "train_neural": "model",
}
OPTIONAL = {"live": "data", "train_baseline": "model", "backtest_tournaments": "model", "compare_odds": "markets",
            "paper_report": "betting"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-download", action="store_true", help="no volver a descargar los datos")
    ap.add_argument("--live", action="store_true", help="solo poner los datos al día (predictor.data.live)")
    ap.add_argument("--from", dest="start", choices=STEPS, help="empezar en este paso")
    ap.add_argument("--baseline", action="store_true", help="ejecutar también train_baseline")
    ap.add_argument("--backtest", action="store_true", help="ejecutar también backtest_tournaments al final")
    ap.add_argument("--odds", action="store_true", help="ejecutar también compare_odds al final")
    ap.add_argument("--no-neural", action="store_true", help="no entrenar la red neuronal")
    args = ap.parse_args()

    steps = ["live"] if args.live else list(STEPS)
    if args.start and not args.live:
        steps = steps[steps.index(args.start):]
    if args.skip_download and "data_set" in steps:
        steps.remove("data_set")
    if args.no_neural:
        steps = [s for s in steps if s not in ("wta", "train_neural")]        # los partidos femeninos solo entrenan la red
    if args.baseline:
        steps.insert(steps.index("train_best") if "train_best" in steps else len(steps), "train_baseline")
    if args.backtest:
        steps.append("backtest_tournaments")
    if args.odds:
        steps.append("compare_odds")
    if args.live and (ROOT / "paper" / "bets.db").exists():
        steps.append("paper_report")          # cierra las apuestas en papel y escribe el informe semanal

    t_all = time.time()
    for step in steps:
        module = f"predictor.{(STEPS | OPTIONAL)[step]}.{step}"
        print(f"\n{'=' * 70}\n>>> {module}\n{'=' * 70}", flush=True)
        t = time.time()
        res = subprocess.run([sys.executable, "-m", module], cwd=ROOT)
        if res.returncode != 0:
            sys.exit(f"\nFalló {step} (código {res.returncode}). Se detiene el pipeline.")
        print(f"--- {step} terminado en {time.time() - t:.0f} s", flush=True)
    print(f"\nPipeline completo en {time.time() - t_all:.0f} s.")
    print('Prueba:  python -m predictor.model.predict "Jannik Sinner" "Carlos Alcaraz" --surface Clay --best-of 5')
    print("Web:     python -m streamlit run app.py")


if __name__ == "__main__":
    main()
