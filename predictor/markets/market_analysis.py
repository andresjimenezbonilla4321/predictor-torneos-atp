"""
Diagnóstico frente al mercado: qué sabe la cuota, qué añade el modelo y qué cuesta apostar.

  python -m predictor.markets.market_analysis                        # reproduce el diagnóstico del README
  python -m predictor.markets.market_analysis --candidate otro.csv   # cuánto añade otro modelo (formato de predictions_neural.csv)

Usa los partidos del circuito principal con cuota. Todo lo que se ajusta se ajusta con 2022-2023 y se examina en
2024 - junio de 2026. La reserva final no se carga.

Salida: market_report.txt
"""
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from predictor.common import REPORTS, TABLES, close_reserve
from predictor.markets.compare_odds import load_odds, match_with_odds, model_predictions, remove_margin
from predictor.model.evaluate import KEY, loss, paired

BANDS = [(1.0, 1.3), (1.3, 1.6), (1.6, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, 10.0), (10.0, 1000.0)]


# ------------------------------- modelo + cuota -------------------------------
def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_weights(columns, y):
    """Pesos de cada fuente en escala logit (Benter, 1994). Devuelve los pesos y el semiancho de su IC 95 %."""
    X = np.column_stack([logit(c) for c in columns]) * np.where(np.asarray(y) == 1, 1.0, -1.0)[:, None]
    w = minimize(lambda w: np.logaddexp(0, -X @ w).mean(), np.full(X.shape[1], 1 / X.shape[1]), method="BFGS").x
    p = 1 / (1 + np.exp(-X @ w))
    return w, 1.96 * np.sqrt(np.diag(np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X)))


def combine(columns, w):
    return 1 / (1 + np.exp(-np.column_stack([logit(c) for c in columns]) @ w))


def won(p, y):
    return np.where(np.asarray(y) == 1, p, 1 - np.asarray(p))


def two_stage(val, test, col="p_model"):
    """Ajusta cuota sola y cuota + modelo con validación; mejora de log-loss en test y su IC 95 %."""
    w1, _ = fit_weights([val["p_book"]], val["target"])
    w2, _ = fit_weights([val["p_book"], val[col]], val["target"])
    alone = won(combine([test["p_book"]], w1), test["target"])
    both = won(combine([test["p_book"], test[col]], w2), test["target"])
    return w2, loss(alone).mean(), loss(both).mean(), paired(loss(alone) - loss(both))


# ------------------------------- apuestas -------------------------------
def profits(bet_a, bet_b, d):
    """Beneficio de cada apuesta de 1 unidad a A o a B."""
    y, a, b = d["target"].to_numpy(), np.asarray(bet_a, bool), np.asarray(bet_b, bool)
    return np.r_[np.where(y == 1, d["odd_A"], 0)[a] - 1, np.where(y == 0, d["odd_B"], 0)[b] - 1]


def roi(r):
    if len(r) < 2:
        return "sin apuestas"
    mean, half = paired(r)
    return f"{100 * mean:+6.1f} % ± {100 * half:.1f} ({len(r):,} apuestas)"


def bets_needed(edge, odd=1.90, power_z=0.8416):
    """Apuestas para distinguir un ROI del 0 con IC 95 % y potencia del 80 %."""
    p = (1 + edge) / odd
    return ((1.96 + power_z) * odd * np.sqrt(p * (1 - p)) / edge) ** 2


# ------------------------------- informe -------------------------------
def load(split, odds, players):
    d, _ = match_with_odds(close_reserve(model_predictions(split), "match_date"), odds, players)
    return d.reset_index(drop=True)


def report(say, val, test):
    names = {"2022-2023": val, "2024 - jun. 2026": test}
    say("1) ¿QUÉ SABE LA CUOTA Y QUÉ AÑADE LA RED? Peso de cada una al combinarlas (IC 95 %)")
    for name, d in names.items():
        w, h = fit_weights([d["p_book"], d["p_model"]], d["target"])
        say(f"   {name:18s} {len(d):6,d} partidos   cuota {w[0]:.2f} ± {h[0]:.2f}   red {w[1]:.2f} ± {h[1]:.2f}")
    w, alone, both, (m, h) = two_stage(val, test)
    say(f"   Combinación ajustada en 2022-2023 (cuota {w[0]:.2f}, red {w[1]:.2f}) y examinada después:")
    say(f"   cuota sola {alone:.4f} → cuota + red {both:.4f}   mejora {m:+.5f} ± {h:.5f}")

    say("\n2) ¿SE APUESTA MEJOR QUE SIN MODELO? ROI con 1 unidad por apuesta (IC 95 %)")
    for name, d in names.items():
        p, a, b = d["p_model"], d["odd_A"], d["odd_B"]
        fav, value = a < b, p * a > 1
        say(f"   {name}")
        say(f"      red, donde ve valor         {roi(profits(value, ((1 - p) * b > 1) & ~value, d))}")
        say(f"      siempre al favorito         {roi(profits(fav, b < a, d))}")
        say(f"      a los dos jugadores         {roi(profits(a > 0, b > 0, d))}")

    say("\n3) EL PRECIO")
    for name, d in names.items():
        margin = 1 / d["odd_A"] + 1 / d["odd_B"] - 1
        lls = {k: loss(won(remove_margin(d["odd_A"], d["odd_B"], k), d["target"])).mean() for k in ("proportional", "power", "shin")}
        say(f"   {name:18s} margen medio {margin.mean():.1%} | log-loss de la casa: proporcional {lls['proportional']:.4f}, "
            f"potencia {lls['power']:.4f}, Shin {lls['shin']:.4f}")
    say("   ROI de apostar siempre según la cuota:")
    say(f"   {'cuota':>10s}" + "".join(f" {n:>36s}" for n in names))
    for lo, hi in BANDS:
        cell = [roi(profits((d["odd_A"] >= lo) & (d["odd_A"] < hi), (d["odd_B"] >= lo) & (d["odd_B"] < hi), d)) for d in names.values()]
        say(f"   {f'{lo:.1f}-{hi:.1f}' if hi < 100 else f'> {lo:.0f}':>10s}" + "".join(f" {c:>36s}" for c in cell))

    say("\n4) APUESTAS PARA DEMOSTRAR UNA VENTAJA (cuota 1,90, IC 95 %, potencia 80 %)")
    say("   " + " | ".join(f"ROI {e:.0%}: ≈ {round(bets_needed(e), -2):,.0f}" for e in (.05, .03, .02)))


def candidate_report(say, path, val, test):
    c = pd.read_csv(path, usecols=KEY + ["prob_A"]).drop_duplicates(KEY).rename(columns={"prob_A": "candidate"})
    val, test = (d.merge(c, on=KEY, how="inner", validate="m:1") for d in (val, test))
    say(f"\n¿CUÁNTO AÑADE A LA CUOTA? {path} ({len(val):,} partidos para ajustar y {len(test):,} para examinar)")
    for name, col in (("red vigente", "p_model"), ("candidato", "candidate")):
        if len(test):
            w, alone, both, (m, h) = two_stage(val, test, col)
            say(f"   {name:12s} peso junto a la cuota {w[1]:.2f} | {alone:.4f} → {both:.4f}   mejora {m:+.5f} ± {h:.5f}")
        w, h = fit_weights([val["p_book"], val[col]], val["target"])
        say(f"   {'':12s} en 2022-2023: cuota {w[0]:.2f} ± {h[0]:.2f}, modelo {w[1]:.2f} ± {h[1]:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", help="CSV con otras predicciones")
    args = ap.parse_args()
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    players = pd.read_csv(TABLES / "atp_players.csv", low_memory=False)
    odds = load_odds()
    val, test = load("val", odds, players), load("test", odds, players)
    if args.candidate:
        candidate_report(say, args.candidate, val, test)
        return
    say("DIAGNÓSTICO FRENTE AL MERCADO | circuito principal con cuota | reserva final cerrada\n")
    report(say, val, test)
    with open(REPORTS / "market_report.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\nGuardado: market_report.txt")


if __name__ == "__main__":
    main()
