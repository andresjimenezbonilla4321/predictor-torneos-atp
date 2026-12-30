"""
¿Gana la red si se apuesta a mejor precio? Repite las apuestas simuladas con el precio de cada casa (tarea K-07 de docs/registro.md).

  python -m predictor.betting.bookmakers

Los archivos se bajan a mano, porque la web pide que no entren programas: ATP (hombres), de 2022 a 2026, desde
http://www.tennis-data.co.uk/alldata.php a odds/tennis_data/. No se suben a GitHub.

Precios: bet365; la mejor cuota del mercado según Oddsportal, con casas que pueden no operar en España; y Betfair Exchange
desde agosto de 2025, restando la comisión de lo ganado. Pinnacle, la casa con menos margen, solo sirve de referencia.
Es un ejercicio: no se sabe a qué hora se tomó cada precio ni cuánto dinero admitía.

Retiradas: cada casa tiene su regla cuando un jugador abandona, así que el ROI se da de las dos formas, contando el
resultado y devolviendo la apuesta. Las cuotas de Kaggle (compare_odds.py) son estas mismas de bet365, pero sin retiradas.

Entrada : odds/tennis_data/*.xlsx y las predicciones de la red | Salida: bookmakers_report.txt
"""
import numpy as np
import pandas as pd

from predictor.common import REPORTS, TABLES, close_reserve
from predictor.markets.compare_odds import ODDS_DIR, match_with_odds, model_predictions, odds_key, remove_margin
from predictor.markets.market_analysis import combine, fit_weights
from predictor.model.evaluate import paired

DIR = ODDS_DIR / "tennis_data"
YEARS = range(2022, 2027)
HOUSES = {"B365": "bet365", "Max": "mejor cuota del mercado", "BFE": "Betfair Exchange"}
COMMISSION = {"BFE": 0.05}         # sobre la ganancia; supuesto, sin confirmar para España
TESTS = 5                          # comparaciones nuevas fijadas en el registro
Z = 2.5758 / 1.96                  # ensancha el IC 95 % para las cinco (Bonferroni: 1 % cada una)


def tidy(raw, open_reserve=False):
    """Formato de load_odds(), con una pareja de columnas por casa. Los jugadores van por orden alfabético, no ganador primero."""
    d = close_reserve(raw.assign(Date=pd.to_datetime(raw["Date"])), "Date", open_reserve).reset_index(drop=True)
    w, x = d["Winner"].astype(str).str.strip(), d["Loser"].astype(str).str.strip()
    first = w < x
    o = pd.DataFrame({"Date": d["Date"], "k1": w.where(first, x).map(odds_key), "k2": x.where(first, w).map(odds_key),
                      "p1_won": first.astype(int)})
    for house in (*HOUSES, "PS"):
        a, b = (pd.to_numeric(d[house + side], errors="coerce") if house + side in d else pd.Series(np.nan, d.index) for side in "WL")
        ok = (a > 1) & (b > 1)
        cut = COMMISSION.get(house, 0)
        o[f"{house}_1"], o[f"{house}_2"] = (1 + (v.where(ok) - 1) * (1 - cut) for v in (a.where(first, b), b.where(first, a)))
    o = o[o["B365_1"].notna()].reset_index(drop=True)
    o["Odd_1"], o["Odd_2"] = o["B365_1"], o["B365_2"]
    o["p1_book"] = remove_margin(o["Odd_1"], o["Odd_2"])
    return o


def read_files():
    missing = [f"{y}.xlsx" for y in YEARS if not (DIR / f"{y}.xlsx").exists()]
    if missing:
        raise SystemExit(f"Faltan {', '.join(missing)} en {DIR}. Hay que bajarlos a mano: lo explica el principio de bookmakers.py")
    return pd.concat([pd.read_excel(DIR / f"{y}.xlsx") for y in YEARS], ignore_index=True)


def load(split, odds, players):
    """Partidos con la predicción de la red, el resultado y los precios de A y B en cada casa."""
    d, _ = match_with_odds(close_reserve(model_predictions(split), "match_date"), odds, players)
    d = d.reset_index(drop=True)
    a_is_1 = d["kA"] == d["k1"]
    for house in (*HOUSES, "PS"):
        d[f"{house}_A"] = d[f"{house}_1"].where(a_is_1, d[f"{house}_2"])
        d[f"{house}_B"] = d[f"{house}_2"].where(a_is_1, d[f"{house}_1"])
    ok = d["PS_A"].notna()
    d.loc[ok, "p_pinnacle"] = remove_margin(d.loc[ok, "PS_A"], d.loc[ok, "PS_B"])
    return d


def bets(d, house, p=None):
    """Una fila por apuesta de 1 unidad: donde la probabilidad p ve valor o, sin p, a los dos jugadores."""
    d = d[d[f"{house}_A"].notna()]
    rows = []
    for side in "AB":
        q = None if p is None else (d[p] if side == "A" else 1 - d[p])
        odds, won = d[f"{house}_{side}"], d["target"] if side == "A" else 1 - d["target"]
        fair = d["p_pinnacle"] if side == "A" else 1 - d["p_pinnacle"]
        rows.append(pd.DataFrame({"tourney": d["tourney_id"], "date": d["Date"], "odds": odds, "profit": won * odds - 1,
                                  "edge": odds * fair - 1, "retired": d["is_retirement"], "value": True if q is None else q * odds > 1}))
    b = pd.concat(rows)
    return b[b["value"]].reset_index(drop=True)


def cell(values, groups, wide=1.0):
    ok = values.notna()
    if groups[ok].nunique() < 5:
        return "sin datos"
    mean, half = paired(values[ok], groups[ok])
    return f"{100 * mean:+5.1f} % ± {100 * half * wide:.1f}"


def passes(b):
    """Umbral de K-07: ROI y precio frente a Pinnacle, los dos por encima de 0 con su IC."""
    roi, half = paired(b["profit"], b["tourney"])
    e = b[b["edge"].notna()]
    edge = paired(e["edge"], e["tourney"]) if len(e) else (np.nan, np.nan)
    return bool(roi - half * Z > 0 and edge[0] - edge[1] > 0)


def main():
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    players = pd.read_csv(TABLES / "atp_players.csv", low_memory=False)
    odds = tidy(read_files())
    val, test = load("val", odds, players), load("test", odds, players)
    w, _ = fit_weights([val["p_book"], val["p_model"]], val["target"])
    for d in (val, test):
        d["p_both"] = combine([d["p_book"], d["p_model"]], w)

    say("APUESTAS SIMULADAS SEGÚN LA CASA | 1 unidad donde probabilidad × cuota > 1 | reserva final cerrada")
    say(f"Combinación: cuota de bet365 {w[0]:.2f} + red {w[1]:.2f}, ajustada en 2022-2023. IC 95 % por torneos")
    for name, d in (("2022-2023 (solo informativo: aquí se ajustó la combinación)", val), ("2024 - jun. 2026", test)):
        say(f"\n{name}: {len(d):,} partidos")
        say(f"   {'precio':26s} {'margen':>7s}  {'apuesta':22s} {'n':>6s} {'ROI':>16s} {'IC corregido':>13s} "
            f"{'sin retiradas':>16s} {'frente a Pinnacle':>18s}")
        for house, label in HOUSES.items():
            if d[f"{house}_A"].notna().sum() == 0:
                continue
            margin = (1 / d[f"{house}_A"] + 1 / d[f"{house}_B"] - 1).mean()
            for p, what in ((None, "a los dos (sin modelo)"), ("p_model", "red"), ("p_both", "cuota + red")):
                b = bets(d, house, p)
                half, end = paired(b["profit"], b["tourney"])[1] * Z, b[~b["retired"].astype(bool)]
                say(f"   {label if p is None else '':26s} {f'{margin:.1%}' if p is None else '':>7s}  {what:22s} {len(b):6,d} "
                    f"{cell(b['profit'], b['tourney']):>16s} {f'± {100 * half:.1f}':>13s} "
                    f"{cell(end['profit'], end['tourney']):>16s} {cell(b['edge'], b['tourney']):>18s}")

    say("\nUMBRAL (2024 - jun. 2026): ROI con IC corregido y precio frente a Pinnacle por encima de 0")
    for house, p in (("B365", "p_both"), ("Max", "p_model"), ("Max", "p_both"), ("BFE", "p_model"), ("BFE", "p_both")):
        b = bets(test, house, p)
        ok = [passes(x) for x in (b, b[~b["retired"].astype(bool)])]
        say(f"   {HOUSES[house]:26s} {'red' if p == 'p_model' else 'cuota + red':12s} {'CUMPLE' if all(ok) else 'no cumple'}")
    with open(REPORTS / "bookmakers_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
