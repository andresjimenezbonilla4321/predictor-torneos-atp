"""
Cuánto apostar en papel: un cuarto de Kelly con topes por apuesta y por día. Y cuánto riesgo de ruina deja.

  python -m predictor.betting.staking           # simula 1.000 apuestas 10.000 veces, también suponiendo que no hay ninguna ventaja

paper.py usa next_stake() para proponer la cantidad de cada apuesta en papel.

Kelly es la fracción del capital que más lo hace crecer si la probabilidad es exacta: (p × cuota − 1) / (cuota − 1). Como
nunca lo es, y equivocarse por exceso arruina, se usa un cuarto y, además, topes. El capital es ficticio: nada de esto apuesta.

Ruina: perder la mitad del capital en algún momento.

Entrada : las cuotas (compare_odds.py), los precios de Kalshi y las predicciones de la red
Salida  : staking_report.txt
"""
import numpy as np
import pandas as pd

from predictor.common import REPORTS, TABLES

# ------------------------- CONFIGURACIÓN -------------------------
KELLY = 0.25                # parte de Kelly que se apuesta
MAX_BET = 0.0025            # tope por apuesta, en parte del capital
MAX_DAY = 0.05              # tope por día (los dos, elegidos con 2022-2023)
BANK = 100                  # capital ficticio al empezar, en unidades
RUIN = 0.5                  # parte del capital por debajo de la cual se considera ruina
BETS, RUNS = 1000, 10000    # apuestas de cada simulación y simulaciones
LIMIT = 0.01                # ruina máxima aceptable
GRID_BET = (0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02)
GRID_DAY = (0.01, 0.02, 0.03, 0.05)
# -----------------------------------------------------------------


def kelly(p, odds):
    """Fracción del capital que recomienda Kelly con probabilidad p y cuota decimal. 0 si no hay valor."""
    p, odds = np.asarray(p, dtype=float), np.asarray(odds, dtype=float)
    return np.maximum((p * odds - 1) / (odds - 1), 0)


def fractions(p, odds, day=None, max_bet=MAX_BET, max_day=MAX_DAY):
    """
    Parte del capital para cada apuesta. Con `day`, van en orden y sin saber cuántas vendrán después: la que llega al tope
    del día se recorta y las siguientes de ese día se quedan a 0.
    """
    f = np.minimum(KELLY * kelly(p, odds), max_bet)
    if day is None:
        return f
    total = pd.Series(f).groupby(np.asarray(day)).cumsum().to_numpy()
    return np.maximum(np.minimum(total, max_day) - np.minimum(total - f, max_day), 0)


def capital(ledger):
    """Capital ficticio según el registro: el inicial más lo ganado y perdido en las apuestas cerradas que cuentan."""
    bets, done = ledger.read("bet"), ledger.read("settle")
    if bets.empty or done.empty:
        return float(BANK)
    done = done[~done["late"].astype(bool)]
    return float(BANK + (done["bet"].map(bets.set_index("row")["stake"]) * (done["paid"] - 1)).sum())


def next_stake(ledger, p, odds, start):
    """Unidades para una apuesta nueva, contando lo ya apuntado para ese día (UTC). 0: no hay valor o el día está lleno."""
    bets, total = ledger.read("bet"), capital(ledger)
    used = 0.0
    if len(bets):
        days = pd.to_datetime(bets["start"], utc=True).dt.date
        used = float(bets.loc[days == pd.Timestamp(start).tz_convert("UTC").date(), "stake"].sum())
    return round(max(min(float(fractions(p, odds)) * total, MAX_DAY * total - used), 0), 3)


def simulate(bets, max_bet=MAX_BET, max_day=MAX_DAY, runs=RUNS, n=BETS, seed=0):
    """
    Repite `runs` veces una serie de n apuestas y devuelve (probabilidad de ruina, capital final de cada una, partiendo de 1).
    bets: date, p, odds y, o bien won (lo que pasó), o bien truth (probabilidad real: el resultado se sortea).
    Se sacan al azar semanas enteras, para conservar las rachas y los días con muchas apuestas a la vez.
    """
    rng = np.random.default_rng(seed)
    b = bets.assign(day=bets["date"].dt.normalize()).sort_values("day", kind="stable").reset_index(drop=True)
    b["f"] = fractions(b["p"], b["odds"], b["day"], max_bet, max_day)
    b = b[b["f"] > 1e-9]
    week = b["day"].dt.to_period("W").factorize()[0]
    slot = b.groupby("day").cumcount().to_numpy()
    shape = (week.max() + 1, 7, slot.max() + 1)
    at = (week, b["day"].dt.day_of_week.to_numpy(), slot)

    def table(values):
        t = np.zeros(shape, dtype=np.float32)
        t[at] = values
        return t

    stake, odds = table(b["f"]), table(b["odds"])
    chance = table(b["won"] if "won" in b else b["truth"])
    count = np.bincount(week, minlength=shape[0])
    lowest, final = np.empty(runs), np.empty(runs)
    size = max(1, min(runs, int(4e7 / (shape[1] * shape[2] * (2 * n / count.mean() + 20)))))
    for k in range(0, runs, size):
        m = min(size, runs - k)
        pick = rng.integers(0, shape[0], (m, int(2 * n / count.mean()) + 20))
        done = np.cumsum(count[pick], axis=1) - count[pick]              # apuestas hechas antes de cada semana
        c = chance[pick]
        hit = c if "won" in b else rng.random(c.shape, dtype=np.float32) < c
        day = 1 + (stake[pick] * (odds[pick] * hit - 1)).sum(axis=3)
        day = np.where((done < n)[:, :, None], day, 1).reshape(m, -1)
        capital = np.cumprod(day, axis=1)
        lowest[k:k + m], final[k:k + m] = capital.min(axis=1), capital[:, -1]
    return float((lowest <= RUIN).mean()), final


# ------------------------------- apuestas históricas -------------------------------
def book_bets(split):
    """
    Casas, circuito principal: las apuestas donde la red ve valor. truth: la cuota sin margen, es decir, ninguna ventaja.
    El día es el del partido (`Date`, de las cuotas): `match_date` es el inicio del torneo y juntaría todas sus apuestas.
    """
    from predictor.markets.compare_odds import load_odds
    from predictor.markets.market_analysis import load
    d = load(split, load_odds(), pd.read_csv(TABLES / "atp_players.csv", low_memory=False))
    a = d["p_model"] * d["odd_A"] > 1
    b = ((1 - d["p_model"]) * d["odd_B"] > 1) & ~a
    sides = [pd.DataFrame({"date": d["Date"], "p": d["p_model"], "odds": d["odd_A"], "won": d["target"], "truth": d["p_book"]})[a],
             pd.DataFrame({"date": d["Date"], "p": 1 - d["p_model"], "odds": d["odd_B"], "won": 1 - d["target"],
                           "truth": 1 - d["p_book"]})[b]]
    # no se sabe la hora de cada partido: orden al azar dentro del día
    return pd.concat(sides).sample(frac=1, random_state=0).sort_values("date", kind="stable").reset_index(drop=True)


def kalshi_bets():
    """Las apuestas del simulador realista. truth_close: precio de cierre; truth_open: precio medio al apostar (ninguna ventaja)."""
    from predictor.betting import clv
    from predictor.betting import simulator
    events, prices = clv.load()
    events["payout"] = events["target"].astype(float)
    d = simulator.signals(events, prices)
    d["guess"] = clv.expected_close(d)
    o = simulator.execute(simulator.orders(d, d["guess"].to_numpy()), prices)
    side = lambda x: np.where(o["side_a"], x, 1 - x)
    return pd.DataFrame({"date": o["start"].to_numpy(), "p": side(o["guess"]), "odds": 1 / (o["price"] + clv.fee(o["price"])),
                         "won": o["payout"].to_numpy(), "truth_close": o["final"].to_numpy(), "truth_open": side(o["open"])})


def choose(bets):
    """Topes más altos de la lista con ruina inferior al 0,5 %, con los resultados reales y sin ninguna ventaja."""
    rows = []
    for mb in GRID_BET:
        for md in GRID_DAY:
            if md >= mb:
                risk = [simulate(bets.drop(columns=c), mb, md, runs=2000)[0] for c in ("truth", "won")]
                rows.append((mb, md, *risk))
    good = [r[:2] for r in rows if max(r[2:]) < 0.005]
    return max(good, default=None), rows


# ------------------------------- informe -------------------------------
def upper(share, runs=RUNS):
    """Extremo superior del IC 95 % (Wilson) de una proporción: con 0 casos en 10.000 no se puede afirmar que sea 0."""
    z2 = 1.96 ** 2
    return (share + z2 / (2 * runs) + 1.96 * np.sqrt(share * (1 - share) / runs + z2 / (4 * runs ** 2))) / (1 + z2 / runs)


def main():
    lines = []

    def say(t=""):
        print(t, flush=True)
        lines.append(str(t))

    say(f"CUÁNTO APOSTAR | un cuarto de Kelly, como mucho {MAX_BET:.2%} del capital por apuesta y {MAX_DAY:.2%} por día")
    say(f"Ruina = perder la mitad del capital en algún momento de {BETS:,} apuestas")
    val = book_bets("val")
    best, rows = choose(val)
    say(f"\nELECCIÓN DE LOS TOPES (2022-2023, {len(val):,} apuestas). Ruina con los resultados reales / sin ninguna ventaja")
    say("   por apuesta" + "".join(f"{f'{d:.0%} al día':>18s}" for d in GRID_DAY))
    for mb in GRID_BET:
        cell = {r[1]: f"{r[2]:.1%} / {r[3]:.1%}" for r in rows if r[0] == mb}
        say(f"   {mb:11.2%}" + "".join(f"{cell.get(d, '-'):>18s}" for d in GRID_DAY))
    say(f"   Los más altos con menos del 0,5 % de ruina: {best[0]:.2%} por apuesta y {best[1]:.2%} por día")

    book, kal = book_bets("test"), kalshi_bets()
    say(f"\nPRUEBA (2024 - jun. 2026, {RUNS:,} simulaciones de {BETS:,} apuestas)")
    say(f"   Se sacan de {len(book):,} apuestas en casas y {len(kal):,} en Kalshi")
    say(f"   {'':44s} {'ruina':>7s} {'como mucho':>11s} {'capital final (partiendo de 100)':>34s}")
    ok = True
    for name, bets in (("casas, con los resultados reales", book.drop(columns="truth")),
                       ("casas, sin ninguna ventaja", book.drop(columns="won")),
                       ("Kalshi, si el precio de cierre es exacto", kal.assign(truth=kal["truth_close"]).drop(columns="won")),
                       ("Kalshi, sin ninguna ventaja", kal.assign(truth=kal["truth_open"]).drop(columns="won"))):
        risk, final = simulate(bets)
        low, mid, high = 100 * np.percentile(final, [5, 50, 95])
        ok &= upper(risk) < LIMIT
        say(f"   {name:44s} {risk:7.2%} {upper(risk):11.2%} {f'{mid:.0f} (entre {low:.0f} y {high:.0f})':>34s}")
    say(f"   Ruina inferior al {LIMIT:.0%} en los cuatro casos: {'sí' if ok else 'NO'}")
    say("\nLos topes evitan la ruina, no dan ventaja: sin ventaja se sigue perdiendo, solo que despacio.")
    with open(REPORTS / "staking_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
