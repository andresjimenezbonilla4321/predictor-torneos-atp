"""Pantalla «Comparador»: en qué casa con licencia se cobra más con la misma apuesta. Las cuotas se pueden escribir a mano. No apuesta."""
from html import escape

import pandas as pd
import streamlit as st

from predictor.betting.comparator import compare, margin, read_odds
from predictor.markets import upcoming
from predictor.web.style import heading, number

BY_HAND = "Otro partido: escribo yo las cuotas"
OLD = 30                           # minutos a partir de los que se pide repasar las cuotas


def show():
    heading("¿En qué casa se cobra más?", "Compara lo que paga cada casa por el mismo partido. Esta pantalla no apuesta.")
    last = upcoming.latest()
    game, stake = choose(last)
    if game:
        a, b = game["player_A"], game["player_B"]
        seen = {h: p for h, p in last["prices"][game["id"]].items() if h in upcoming.SPANISH}
        age(last, seen)
    else:
        c1, c2 = st.columns(2)
        a = c1.text_input("Primer jugador", placeholder="Carlos Alcaraz").strip() or "Jugador 1"
        b = c2.text_input("Segundo jugador", placeholder="Jannik Sinner").strip() or "Jugador 2"
        seen = {}
    odds = table(a, b, seen, game["id"] if game else "mano")
    d = compare(odds)
    if d is None:
        st.info("Escribe en la tabla las dos cuotas de una casa, o mejor de varias.")
    else:
        result(d, odds, (a, b), stake)
    explanation()


def choose(last):
    """El partido elegido, o None si se escribe a mano, y los euros de la apuesta."""
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    games = {g["id"]: g for g in (last["games"] if last else ())
             if pd.Timestamp(g["start"]) > now and any(h in upcoming.SPANISH for h in last["prices"].get(g["id"], ()))}

    def label(i):
        if i not in games:
            return BY_HAND
        g = games[i]
        when = pd.Timestamp(g["start"], tz="UTC").tz_convert("Europe/Madrid")
        return f"{g['player_A']} – {g['player_B']} · {g['tournament']} · {when:%d/%m %H:%M}"

    n_houses = [sum(h in upcoming.SPANISH for h in last["prices"][i]) for i in games]
    first = next((k for k, n in enumerate(n_houses) if n > 1), 0)          # el primero con algo que comparar
    c1, c2 = st.columns([4, 1.2])
    pick = c1.selectbox("Partido", [*games, BY_HAND], index=first, format_func=label)
    if not games:
        c1.caption("No hay cuotas descargadas de próximos partidos. Se piden en la pantalla «Cuotas», o las escribes tú.")
    return games.get(pick), c2.number_input("Apuesta (€)", min_value=1.0, value=10.0, step=5.0, format="%.2f")


def age(last, seen):
    """Avisa de lo viejas que son las cuotas descargadas."""
    first = min(pd.Timestamp(p[3], tz="UTC") for p in seen.values())
    minutes = (pd.Timestamp.now(tz="UTC") - first).total_seconds() / 60
    text = f"Cuotas vistas el {first.tz_convert('Europe/Madrid'):%d/%m a las %H:%M}."
    if minutes > OLD:
        st.warning(f"{text} Pueden haber cambiado: compruébalas en cada casa y corrige la tabla.")
    else:
        st.caption(text)


def table(a, b, seen, key):
    """La tabla de cuotas, que se puede corregir. {casa: (cuota de A, cuota de B)}"""
    st.subheader("Cuotas de cada casa", anchor=False)
    # la cuota va como texto: en una columna de números, un navegador en español lee «1.55» como 155
    t = pd.DataFrame({"Casa": list(upcoming.SPANISH.values())} | {f"q{k}": pd.array(
        [number(seen[h][k], 2) if h in seen else None for h in upcoming.SPANISH], dtype="string") for k in (0, 1)})
    column = lambda name: st.column_config.TextColumn(name, max_chars=6, validate=r"^\s*\d{1,3}([.,]\d{1,3})?\s*$")
    t = st.data_editor(t, hide_index=True, width="stretch", key=f"odds_{key}", disabled=["Casa"], placeholder="–",
                       column_config={"q0": column(a), "q1": column(b)})
    st.caption("Pulsa en una cuota para escribirla o corregirla, con punto o con coma. Las casas sin las dos cuotas no cuentan.")
    return {r.Casa: tuple(read_odds(q) if pd.notna(q) else float("nan") for q in (r.q0, r.q1)) for r in t.itertuples()}


def result(d, odds, names, stake):
    st.subheader("Dónde se cobra más", anchor=False)
    cards = []
    for name, r in zip(names, d.itertuples()):
        note = (f"Ganas {number(stake * (r.best - 1), 2)} € limpios si aciertas" if r.houses == 1 else
                f"{number(stake * (r.best - r.mean), 2)} € más que en la media de las {r.houses} casas y "
                f"{number(stake * (r.best - r.worst), 2)} € más que en la peor")
        cards.append(f'<div class="alert"><div>Si gana <b>{escape(name)}</b>: {escape(" o ".join(r.where))}, a {number(r.best, 2)}'
                     f'<div class="note">{note}</div></div><div class="more"><b>{number(stake * r.best, 2)} €</b>'
                     f'<div class="note">cobras por {number(stake, 2)} €</div></div></div>')
    st.html("".join(cards))
    best = margin(*d["best"])
    if best < 0:
        st.warning("Estas cuotas juntas pagan más de lo que se apuesta. Casi siempre es que alguna ya ha cambiado o está mal escrita: "
                   "repásalas.")
        return
    kept = {h: margin(*q) for h, q in odds.items() if all(x > 1 for x in q)}
    if len(kept) > 1:
        low, high = min(kept, key=kept.get), max(kept, key=kept.get)
        st.caption(f"Lo que se queda la casa de cada 100 €: {number(100 * kept[low])} € en {low}, la más barata, y "
                   f"{number(100 * kept[high])} € en {high}, la más cara. Cogiendo la mejor cuota de cada jugador, {number(100 * best)} €.")
    else:
        st.caption("Con una sola casa no hay nada que comparar: añade otra.")


def explanation():
    with st.expander("Cuánto ayuda comparar, y qué no hace"):
        st.markdown(
            "Lo hemos medido con 4.653 partidos de enero a junio de 2026, en cinco casas con licencia en España:\n\n"
            "- La casa que más paga da un **3,7 % más que la media** y casi un 8 % más que la peor.\n"
            "- Apostando a ciegas 100 €, en una sola casa se pierden de media entre 7 y 10 €. Eligiendo siempre la mejor, unos **5 €**.\n"
            "- Con tres casas (Betway, LeoVegas y Winamax) ya se consigue casi toda la mejora.")
        st.caption("Comparar hace que pierdas menos, no que ganes: aun con la mejor cuota, lo normal a la larga es perder dinero. No se "
                   "sabe cuánto dinero admite cada casa a ese precio. bet365 no está en esa medida: no hay "
                   "histórico de su web española.")
    st.caption("Solo para mayores de 18 años. Jugar puede crear adicción: ayuda gratuita en el 900 200 225 (FEJAR).")
