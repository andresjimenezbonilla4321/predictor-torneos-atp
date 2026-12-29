"""
¿Se puede ganar a bwin España? Apuestas simuladas en ganador y primer set (tarea V-05 del README).

  python spain.py

Dos señales, escritas en el registro antes de descargar los precios:
  1. Red: 30 minutos antes de empezar se apuesta 1 unidad donde probabilidad × cuota > 1.
  2. Pinnacle, sin modelo: el primer momento, entre 24 horas y 30 minutos antes, en que bwin paga más que la cuota justa de
     Pinnacle y lo sigue haciendo 5 minutos después. Una apuesta por partido y mercado, al precio de esos 5 minutos después.

La red es la entrenada hasta 2023, sin reajustar. Es un ejercicio: no se sabe cuánto dinero admitía cada precio, y si
OddsPapi tarda en ver un cambio, la señal 2 puede comprar un precio que ya no estaba.

Entrada : odds/oddspapi/ (oddspapi.py), atp_matches_serve.csv, atp_matches_clean.csv y models/neural_trainval.pt
Salida  : spain_report.txt
"""
import numpy as np
import pandas as pd

from common import close_reserve
from compare_odds import remove_margin
from evaluate import paired
from kalshi import same_player, tokens
from oddspapi import FIRST_SET, SIDES, WINNER, link, load_fixtures, load_prices, our_matches

HOUSE, SHARP = "bwin.es", "pinnacle"
MARKETS = {WINNER: "ganador", FIRST_SET: "primer set"}
BEFORE = 30                        # minutos antes de empezar: precio de la señal 1 y última hora para la señal 2
FIRST = 24 * 60                    # la señal 2 empieza a mirar 24 horas antes
HOLD = 5                           # minutos que tiene que aguantar el precio en la señal 2
TESTS = 4                          # dos mercados × dos señales, fijadas en el registro
Z = 2.4977 / 1.96                  # ensancha el IC 95 % para las cuatro (Bonferroni: 1,25 % cada una)
KEY = ["tourney_id", "round", "winner_id", "loser_id"]


# ------------------------------- precios -------------------------------
def price_at(quotes, minute):
    """
    Último precio visto cuando faltaban `minute` minutos: (cuota, minutos que llevaba sin cambiar). NaN si no había o si la
    casa lo tenía cerrado. quotes: [[minutos antes del inicio, cuota, abierta], ...] del más antiguo al más reciente.
    """
    last = None
    for q in quotes or ():
        if q[0] < minute:
            break
        last = q
    return (last[1], last[0] - minute) if last is not None and last[2] else (np.nan, np.nan)


def pair_at(houses, house, market, minute):
    """Las dos cuotas (A, B) de una casa y la antigüedad del precio más viejo. Sin las dos no hay precio."""
    book = houses.get(house, {}).get(market, {})
    (a, age_a), (b, age_b) = (price_at(book.get(s), minute) for s in SIDES[market])
    return (np.nan,) * 3 if np.isnan(a) or np.isnan(b) else (a, b, max(age_a, age_b))


def fair(a, b):
    """Probabilidad de A sin margen (Shin); NaN donde falte alguna cuota."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    out, ok = np.full(len(a), np.nan), (a > 1) & (b > 1)
    if ok.any():
        out[ok] = remove_margin(a[ok], b[ok])
    return out


def moments(houses, market):
    """Minutos en los que cambia algún precio de cualquiera de las dos casas, dentro del plazo de la señal 2."""
    times = {q[0] for h in (HOUSE, SHARP) for s in SIDES[market] for q in houses.get(h, {}).get(market, {}).get(s, ())}
    return sorted({t for t in times if BEFORE <= t <= FIRST} | ({FIRST} if any(t > FIRST for t in times) else set()), reverse=True)


# ------------------------------- señales -------------------------------
def snapshot(d, prices, market):
    """Precios de bwin 30 minutos antes y última cuota justa de Pinnacle antes de empezar, una fila por partido."""
    rows = [(*pair_at(prices[i], HOUSE, market, BEFORE), *pair_at(prices[i], SHARP, market, 0)[:2]) for i in d["id"]]
    s = pd.DataFrame(rows, columns=["odds_A", "odds_B", "age", "sharp_A", "sharp_B"], index=d.index)
    return s.assign(close=fair(s["sharp_A"], s["sharp_B"]))


def settle(d, market, side_a, odds, close):
    """Una fila por apuesta. Se devuelve (y no cuenta) si no llegó a acabar el set por el que se apuesta."""
    result = d["target"] if market == WINNER else d["set_A"]
    won = np.where(side_a, result, 1 - result)
    b = pd.DataFrame({"tourney": d["tourney_id"], "tour": d["tour"], "date": d["start"], "odds": odds, "profit": won * odds - 1,
                      "edge": odds * np.where(side_a, close, 1 - close) - 1, "retired": d["is_retirement"].astype(bool)})
    return b[b["profit"].notna()]


def both_sides(d, market, s):
    return pd.concat([settle(d, market, np.full(len(d), a), s["odds_A" if a else "odds_B"], s["close"]) for a in (True, False)])


def model_bets(d, market, s):
    """Señal 1: donde la red ve valor con el precio de 30 minutos antes."""
    p = d["p_A"] if market == WINNER else d["set_p_A"]
    out = []
    for a in (True, False):
        odds = s["odds_A" if a else "odds_B"]
        b = settle(d, market, np.full(len(d), a), odds, s["close"])
        b = b[((p if a else 1 - p) * odds > 1).loc[b.index]]
        out.append(b.assign(age=s["age"].loc[b.index]))
    return pd.concat(out)


def sharp_bets(d, prices, market, close):
    """Señal 2: la primera vez que bwin paga más de lo justo según Pinnacle y el precio aguanta HOLD minutos."""
    rows = []
    for k, i in zip(d.index, d["id"]):
        if HOUSE in prices[i] and SHARP in prices[i]:
            for t in moments(prices[i], market):
                rows.append((k, t, *pair_at(prices[i], HOUSE, market, t)[:2], *pair_at(prices[i], SHARP, market, t)[:2],
                             *pair_at(prices[i], HOUSE, market, t - HOLD), *pair_at(prices[i], SHARP, market, t - HOLD)[:2]))
    c = pd.DataFrame(rows, columns=["k", "t", "a0", "b0", "sa0", "sb0", "a1", "b1", "age", "sa1", "sb1"])
    p0, p1 = fair(c["sa0"], c["sb0"]), fair(c["sa1"], c["sb1"])
    up_a = (p0 * c["a0"] > 1) & (p1 * c["a1"] > 1)
    up_b = ((1 - p0) * c["b0"] > 1) & ((1 - p1) * c["b1"] > 1)
    c = c.assign(side_a=up_a)[up_a | up_b].drop_duplicates("k")          # ya van del momento más temprano al más tardío
    e = d.loc[c["k"]]
    side, odds = c["side_a"].to_numpy(), np.where(c["side_a"], c["a1"], c["b1"])
    b = settle(e, market, side, odds, close.loc[c["k"]].to_numpy())
    extra = pd.DataFrame({"age": c["age"].to_numpy(), "t": c["t"].to_numpy()}, index=e.index)
    return b.join(extra)


# ------------------------------- datos -------------------------------
def orient(d):
    """El jugador A es el primero de OddsPapi: pasa a su punto de vista lo que está escrito como ganador y perdedor."""
    names = zip(d["player_A"].map(tokens), d["winner_name"].map(tokens), d["loser_name"].map(tokens))
    a_won = np.array([same_player(a, w) > same_player(a, x) for a, w, x in names])
    set_w = d["set_w"].where(d["set_w"] >= 0).astype(float)               # -1: el primer set no se terminó
    p_set = d["p_w"] * d["set_if_w"] + (1 - d["p_w"]) * (1 - d["set_if_l"])
    view = lambda x: np.where(a_won, x, 1 - x)
    return d.assign(target=a_won.astype(float), set_A=view(set_w), p_A=view(d["p_w"]), set_p_A=view(p_set))


def load():
    from neural import NeuralModel, prepare      # aquí, para que los tests no necesiten la red
    matches = our_matches()
    f = link(load_fixtures(), matches)
    prices = load_prices()
    f = f[f["id"].isin(prices)]
    names = matches.loc[f["row"], [*KEY, "winner_name", "loser_name"]].reset_index(drop=True)
    d = pd.concat([f.reset_index(drop=True).drop(columns="round"), names], axis=1)
    data, k, _ = prepare(pd.read_csv("atp_matches_serve.csv", low_memory=False, parse_dates=["tourney_date"]))
    rows = np.where((k["tourney_date"] >= "2025-12-20").to_numpy())[0]
    rows = rows[close_reserve(k.iloc[rows].assign(at=np.arange(len(rows))), "tourney_date")["at"].to_numpy()]
    net = NeuralModel.load("neural_trainval")
    q = net.first_set_if_won(data, rows)
    p = k.iloc[rows][[*KEY, "is_retirement", "is_qualifying"]].assign(
        p_w=net.winner_proba(data, rows), set_if_w=q[:, 0], set_if_l=q[:, 1], set_w=data["score"][rows, 0])
    d = d.merge(p[p["is_qualifying"] == 0].drop_duplicates(KEY), on=KEY, how="inner", validate="one_to_one")
    return orient(d), prices


# ------------------------------- informe -------------------------------
def cell(values, groups, wide=1.0):
    ok = values.notna()
    if groups[ok].nunique() < 5:
        return "sin datos"
    mean, half = paired(values[ok], groups[ok])
    return f"{100 * mean:+5.1f} % ± {100 * half * wide:.1f}"


def passes(b):
    """Umbral de V-05: ROI con IC corregido por encima de 0, con y sin retiradas, y precio mejor que el cierre de Pinnacle."""
    e = b[b["edge"].notna()]
    if e["tourney"].nunique() < 5:
        return False
    for x in (b, b[~b["retired"]]):
        roi, half = paired(x["profit"], x["tourney"])
        if roi - half * Z <= 0:
            return False
    edge, half = paired(e["edge"], e["tourney"])
    return bool(edge - half > 0)


def main():
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    def row(name, b):
        if b.empty:
            return say(f"   {name:34s} {0:6d}")
        end = b[~b["retired"]]
        say(f"   {name:34s} {len(b):6,d} {b['odds'].median():7.2f} {cell(b['profit'], b['tourney'], Z):>16s} "
            f"{cell(end['profit'], end['tourney'], Z):>16s} {cell(b['edge'], b['tourney']):>16s} {b['edge'].notna().mean():8.0%}")

    d, prices = load()
    say("APUESTAS SIMULADAS EN BWIN ESPAÑA | 1 unidad por apuesta | reserva final cerrada")
    say(f"{len(d):,} partidos del cuadro principal, {d['start'].min():%d-%m-%Y} a {d['start'].max():%d-%m-%Y}: "
        f"{d['tour'].value_counts().to_dict()}")
    say(f"ROI con IC 95 % por torneos corregido para {TESTS} pruebas; frente a Pinnacle, IC 95 % sin corregir")
    verdict = []
    for market, label in MARKETS.items():
        s = snapshot(d, prices, market)
        ok = s["odds_A"].notna()
        margin, sharp = (1 / s["odds_A"] + 1 / s["odds_B"] - 1).median(), (1 / s["sharp_A"] + 1 / s["sharp_B"] - 1).median()
        say(f"\n{label.upper()}: {ok.sum():,} partidos con precio de bwin 30 minutos antes (margen {margin:.1%})")
        say(f"   y {s['close'].notna().sum():,} con precio de cierre de Pinnacle (margen {sharp:.1%})")
        say(f"   {'':34s} {'n':>6s} {'cuota':>7s} {'ROI':>16s} {'sin retiradas':>16s} {'a Pinnacle':>16s} {'con dato':>8s}")
        row("a los dos (sin modelo)", both_sides(d, market, s))
        for name, b in (("red", model_bets(d, market, s)), ("Pinnacle", sharp_bets(d, prices, market, s["close"]))):
            row(f"señal: {name}", b)
            verdict.append(f"   {label:12s} {name:10s} {'CUMPLE' if passes(b) else 'no cumple'}")
            for tour in ("ATP", "Challenger"):
                row(f"    {tour}", b[b["tour"] == tour])
            row("    precio visto hace menos de 1 h", b[b["age"] <= 60])
    say("\nUMBRAL: ROI corregido > 0 con y sin retiradas, y mejor precio que el cierre de Pinnacle (las líneas de detalle no cuentan)")
    for v in verdict:
        say(v)
    with open("spain_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
