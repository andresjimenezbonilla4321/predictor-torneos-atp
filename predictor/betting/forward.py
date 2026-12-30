"""
Prueba en papel con partidos nuevos en casas españolas (tarea V-04 de docs/registro.md). No apuesta dinero.

  python -m predictor.betting.forward              # pone los datos al día, baja los precios y actualiza el informe
  python -m predictor.betting.forward --no-update  # lo mismo sin volver a bajar los partidos

La regla, los pesos y las dos redes se fijaron el 30-12-2026, antes de que empezara: están en el registro y no se cambian. Por
eso se puede ejecutar cuando se quiera, y las predicciones salen igual que si se hubieran hecho antes de cada partido: solo leen
los anteriores. Solo cuentan torneos que empiezan el 1 de enero de 2027 o después, así que la reserva final sigue cerrada.

Se decide dos veces, con las primeras apuestas por orden de fecha en Betway: el precio a las 200 y la ganancia a las 1.160. Todo
lo demás es informativo. Gasta una consulta de OddsPapi por cada 9 días de partidos; el histórico de precios no gasta.

Entrada : data/live/ y data/live_wta/ (live.py), models/papel_2027/
Salida  : odds/papel/ (precios y apuestas, no se suben) y forward_report.txt
"""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from predictor.betting import first_hours
from predictor.betting.best_price import closing
from predictor.betting.spain import KEY, SHARP, cell, orient
from predictor.common import LIVE_DIR, LIVE_WTA, MODELS_DIR, REPORTS, ROOT
from predictor.markets import oddspapi
from predictor.markets.oddspapi import HOUSES, TENNIS, WINNER
from predictor.model.evaluate import paired

START = "2027-01-01"
DIR = ROOT / "odds" / "papel"
MAIN = ("betway.es",)
FOUR = ("bwin.es", "betway.es", "leovegas.es", "codere.es")       # la regla 1 de docs/reserva.md
WEIGHTS = np.array([.7188, .2707])                                 # cuota y red, con datos hasta 2025
NETS = {False: ("neural_final", "842292d827ac3fc53814f75984d70c5e008421b5f410d7a2b35f4f996ec75c08"),
        True: ("neural_wta", "603b30aea56d99a89d55ebb56db9e8a38722abbb54c41e8d8c77cb6b81a98d09")}     # ¿femenina?
PRICE_AT, PROFIT_AT = 200, 1160    # apuestas a las que se decide el precio y la ganancia


# ------------------------------- red -------------------------------
def network(wta):
    """La red fijada para la prueba. Se niega a usar otra."""
    from predictor.model.neural import NeuralModel         # aquí, para que los tests no necesiten la red
    name, seal = NETS[wta]
    path = MODELS_DIR / "papel_2027" / f"{name}.pt"
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != seal:
        raise SystemExit(f"{path} no es la red con la que se escribió la regla: no se puede seguir la prueba")
    return NeuralModel.load(f"papel_2027/{name}")


def games(wta, net, folder=None, first=START, until=None, calibrated=None):
    """
    (partidos con la probabilidad de la red para el ganador, todos los que sirven para enlazar), de torneos que empiezan en `first`
    o después. Los hombres van calibrados y las mujeres no, como cuando se midió la regla,
    salvo que se diga otra cosa en `calibrated`.
    """
    from predictor.model.neural import prepare, without_prices
    folder = folder or (LIVE_WTA if wta else LIVE_DIR)
    m = pd.read_csv(folder / "atp_matches_serve.csv", low_memory=False, parse_dates=["tourney_date"])
    in_test = lambda t: (t["tourney_date"] >= first) & (t["tourney_date"] < (until or "2100"))
    others = m[in_test(m) & (m["level_source"] != "futures")].reset_index(drop=True)
    if others.empty:
        return None, others
    # la red femenina de la prueba aprendió sin cuotas pasadas: tampoco las ve ahora, aunque estén en los datos desde T-05
    data, k, _ = prepare(without_prices(m) if wta else m, wta=wta)
    rows = np.flatnonzero(in_test(k).to_numpy())
    d = k.iloc[rows][[*KEY, "winner_name", "loser_name", "is_retirement", "score", "best_of"]]
    return d.assign(p_w=net.winner_proba(data, rows, calibrated=not wta if calibrated is None else calibrated)).drop_duplicates(KEY), others


# ------------------------------- precios -------------------------------
def closed_windows(now, first=START):
    """Tramos de DAYS días que ya terminaron hace al menos uno: cada lista de partidos se pide una sola vez."""
    a, step = pd.Timestamp(first), pd.Timedelta(days=oddspapi.DAYS)
    while a + step <= now - pd.Timedelta(days=1):
        yield a, a + step
        a += step


def fixtures(client, now):
    raw = []
    for a, b in closed_windows(now):
        path = DIR / f"fixtures_{a:%Y-%m-%d}.json"
        if not path.exists():
            got = client.get("fixtures", sportId=TENNIS, statusId=2, **{"from": f"{a:%Y-%m-%dT%H:%M:%SZ}", "to": f"{b:%Y-%m-%dT%H:%M:%SZ}"})
            DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(got or [], ensure_ascii=False), encoding="utf-8")
        raw += json.loads(path.read_text(encoding="utf-8"))
    return raw


def table(raw, ours, others, wta, until):
    """Los partidos de OddsPapi que son también nuestros, desde el lado de su primer jugador."""
    f = oddspapi.link(oddspapi.tidy_fixtures(raw, wta, until), others)
    names = others.loc[f["row"], KEY].reset_index(drop=True)
    d = pd.concat([f.reset_index(drop=True).drop(columns="round"), names], axis=1)
    d = d.merge(ours.assign(set_if_w=np.nan, set_if_l=np.nan, set_w=-1), on=KEY, how="inner", validate="one_to_one")
    return orient(d)


# ------------------------------- apuestas -------------------------------
def bets(d, prices, houses):
    """La regla B de R-09 usando solo esas casas, por orden de fecha."""
    snaps = first_hours.snapshots(d, prices, houses=houses)
    b, _ = first_hours.first_bets(d, snaps, closing(d, prices, WINNER), "B", WEIGHTS, houses)
    return b.sort_values(["date", "t"], ascending=[True, False], kind="stable")


def decision(b):
    """Lo que dicen las dos decisiones escritas en el registro, o cuánto falta para cada una."""
    out = []
    for name, n in (("precio", PRICE_AT), ("ganancia", PROFIT_AT)):
        if len(b) < n:
            out.append(f"{name}: van {len(b):,} apuestas de {n:,}; todavía no se decide")
            continue
        x = b.head(n)
        if name == "precio":
            mean, half = paired(x["edge"].dropna(), x.loc[x["edge"].notna(), "tourney"])
            ok, text = mean - half > 0, cell(x["edge"], x["tourney"])
        else:
            parts = [x, x[~x["retired"]]]
            ok = all(np.subtract(*paired(y["profit"], y["tourney"])) > 0 for y in parts)
            text = " y sin retiradas ".join(cell(y["profit"], y["tourney"]) for y in parts)
        out.append(f"{name}, con las primeras {n:,}: {text} -> {'CUMPLE' if ok else 'no cumple'}")
    return out


def report(all_d, prices, say):
    def row(name, b):
        if len(b):
            end = b[~b["retired"]]
            say(f"   {name:26s} {len(b):6,d} {b['odds'].median():6.2f} {b['profit'].sum():+8.1f} u {cell(b['profit'], b['tourney']):>17s} "
                f"{cell(end['profit'], end['tourney']):>17s} {cell(b['edge'], b['tourney']):>17s}")
        else:
            say(f"   {name:26s} {0:6d}")

    main_bets = bets(all_d, prices, MAIN)
    say(f"\n{'':29s} {'n':>6s} {'cuota':>6s} {'ganado':>10s} {'ROI':>17s} {'sin retiradas':>17s} {'a Pinnacle':>17s}")
    row("Betway (la que decide)", main_bets)
    for name, tours in (("  hombres", ("ATP", "Challenger")), ("  mujeres", ("WTA", "WTA 125K"))):
        row(name, main_bets[main_bets["tour"].isin(tours)])
    row("cuatro casas juntas", bets(all_d, prices, FOUR))
    for house in (h for h in HOUSES if h not in (SHARP, *MAIN)):
        row(f"solo {house}", bets(all_d, prices, (house,)))
    say("\nDECISIONES, solo con Betway")
    for text in decision(main_bets):
        say(f"   {text}")
    return main_bets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-update", action="store_true", help="no vuelve a bajar los partidos")
    args = ap.parse_args()
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    if not list(closed_windows(now)):
        first_end = pd.Timestamp(START) + pd.Timedelta(days=oddspapi.DAYS + 1)
        raise SystemExit(f"La prueba empieza el {pd.Timestamp(START):%d-%m-%Y}. Los primeros resultados, a partir del {first_end:%d-%m-%Y}")
    if not args.no_update:
        from predictor.data import live
        for problem in live.update():
            print(f"Aviso: {problem}")
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    client = oddspapi.Client(oddspapi.read_key())
    raw, until = fixtures(client, now), now.normalize()
    parts = []
    for wta in (False, True):
        ours, others = games(wta, network(wta))
        if ours is not None:
            parts.append(table(raw, ours, others, wta, until))
    d = pd.concat(parts, ignore_index=True)
    path = DIR / "prices.jsonl.gz"
    oddspapi.fetch(client, oddspapi.pending(d["id"], oddspapi.read_lines(path)), d.set_index("id")["start"], path)
    prices = oddspapi.load_prices(path)
    d = d[d["id"].isin(prices)].reset_index(drop=True)
    say("PRUEBA EN PAPEL CON PARTIDOS NUEVOS (V-04) | 1 unidad por apuesta | reserva final cerrada")
    say(f"{len(d):,} partidos con precios, del {d['start'].min():%d-%m-%Y} al {d['start'].max():%d-%m-%Y}: "
        f"{d['tour'].value_counts().to_dict()}")
    say("IC 95 % por torneos. Una unidad es lo que se apuesta cada vez")
    report(d, prices, say).to_csv(DIR / "bets.csv", index=False)
    with open(REPORTS / "forward_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
