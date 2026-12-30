"""Pantalla «Cuotas»: los próximos partidos, lo que paga cada casa y un aviso cuando una paga de más. No apuesta."""
from html import escape

import pandas as pd
import streamlit as st

from predictor.betting.overpay import RULES, board, record, surface_of
from predictor.betting.paper import Ledger
from predictor.common import MODELS_DIR, newest
from predictor.markets import upcoming
from predictor.markets.oddspapi import Client, read_key
from predictor.web.shared import SURFACES, get_predictor, load_matches
from predictor.web.style import heading, number


def show(pr):
    heading("¿Qué casa paga de más?", "Los próximos partidos masculinos y femeninos. Esta pantalla solo avisa: no apuesta.")
    ready = newest(wta=True) and (MODELS_DIR / "neural_wta.pt").exists()
    women = get_predictor(str(pr.date.date()), wta=True) if ready else None
    last = upcoming.latest()
    ask(last, women)
    if last is None:
        st.info("Todavía no se han pedido cuotas. Elige las casas y pulsa «Actualizar cuotas».")
        explanation()
        return
    surfaces = choose_surfaces(last)
    d, unknown = board(last, pr, surfaces, women=women)
    ledger = Ledger()
    if st.session_state.pop("record", False):
        try:
            record(ledger, d, last, {False: pr, True: women})
        except ValueError as e:
            st.error(f"No se han apuntado los avisos: {e}")
    summary(last, d)
    if d.empty:
        st.info("No hay partidos por empezar con cuotas en lo último que se descargó. Pulsa «Actualizar cuotas».")
    else:
        alerts(d[d["alert"]].sort_values("value", ascending=False))
        notebook(ledger)
        everything(last, d)
    if unknown:
        with st.expander(f"Sin pronóstico: {len(unknown)} partidos con algún jugador que no se reconoce"):
            st.caption(" · ".join(unknown))
    explanation()


def ask(last, women):
    """Las casas y los circuitos que se miran y el botón que pide las cuotas, con lo que cuesta."""
    c1, c2 = st.columns(2)
    houses = c1.multiselect("Casas con licencia en España", list(upcoming.SPANISH), upcoming.DEFAULT, format_func=upcoming.NAMES.get)
    options = [t for t in upcoming.TOURS if women or t not in upcoming.WOMEN]
    tours = c2.multiselect("Circuitos", options, default=options[:3])
    text, button = st.columns([4, 1.2], vertical_alignment="center")
    if button.button("Actualizar cuotas", type="primary", disabled=not houses or not tours, width="stretch"):
        try:
            with st.status("Pidiendo cuotas…") as status:
                upcoming.download(Client(read_key()), houses, tours, say=lambda now: status.update(label=now))
            st.session_state["record"] = True
            st.rerun()
        except (RuntimeError, SystemExit) as e:
            st.error(str(e))
    n_groups = len(upcoming.groups([g for g in last["games"] if g["tour"] in tours])) if last else 2
    cost, limit = upcoming.cost(len(houses) + 1, max(n_groups, 1)), last["limit"] if last else 250
    dates = (f"Último torneo femenino en los datos: empezó el {women.data_end:%d-%m-%Y}. En los WTA 125 no hay avisos, porque a sus "
             "jugadoras les faltan partidos del verano." if women else
             "Para ver los partidos femeninos, pulsa «Poner al día los datos» en el menú.")
    text.caption(f"Cada vez gasta unas {cost} de las {limit} consultas gratuitas del mes. Pinnacle se pide siempre, porque es la "
                 f"referencia. {dates}")


def known_surfaces(games):
    """{torneo: superficie de su última edición, o None}."""
    return {name: surface_of(name, tour, load_matches(wta=tour in upcoming.WOMEN))
            for name, tour in dict.fromkeys((g["tournament"], g["tour"]) for g in games)}


def choose_surfaces(last):
    """{torneo: superficie}. Sale de la última edición; si el torneo es nuevo, se puede elegir."""
    found = known_surfaces(last["games"])
    new = [name for name, surface in found.items() if surface not in SURFACES.values()]
    if new:
        with st.expander(f"Torneos sin superficie conocida: {len(new)}. Se cuentan como pista dura si no la cambias"):
            for name in new:
                found[name] = SURFACES[st.selectbox(name, list(SURFACES), key=f"surface_{name}")]
    return found


def summary(last, d):
    seen = pd.Timestamp(last["time"], tz="UTC")
    minutes = (pd.Timestamp.now(tz="UTC") - seen).total_seconds() / 60
    hours = minutes / 60
    ago = "hace " + (f"{minutes:.0f} min" if hours < 1.5 else f"{hours:.0f} h" if hours < 48 else f"{hours / 24:.0f} días")
    k = st.columns(4)
    k[0].metric("Partidos con cuotas", len(d))
    k[1].metric("Avisos", int(d["alert"].sum()) if len(d) else 0)
    k[2].metric("Cuotas vistas", ago, help=f"{seen.tz_convert('Europe/Madrid'):%d/%m/%Y a las %H:%M}")
    k[3].metric("Consultas que quedan", last["limit"] - last["used"], help="Vuelven a 250 el día 1 de cada mes")
    if minutes > 60 and len(d):
        st.warning("Estas cuotas ya son viejas: actualízalas antes de hacer caso a un aviso.")
    for problem in last["problems"]:
        st.warning(problem)
    silent = [upcoming.NAMES[h] for h in last["houses"] if len(d) and not any(upcoming.fresh(last, i, h) for i in d["id"])]
    if silent:
        st.warning(f"OddsPapi no ha dado cuotas de {', '.join(silent)}. Le pasa a ratos: prueba otra vez en unos minutos.")


def alerts(d):
    st.subheader("Avisos", anchor=False)
    if d.empty:
        st.caption(f"Ninguna casa paga ahora más de un {RULES['A']:.0%} por encima del precio justo. Es lo normal.".replace("%", " %"))
        return
    cards = []
    for r in d.itertuples():
        when = r.start.tz_localize("UTC").tz_convert("Europe/Madrid")
        cards.append(f'<div class="alert"><div><b>{escape(r.pick)}</b> a {number(r.odds, 2)} en {escape(upcoming.NAMES[r.house])}'
                     f'<div class="note">{escape(r.player_A)} – {escape(r.player_B)} · {escape(r.tournament)} · {when:%d/%m a las %H:%M}, '
                     f'dentro de {r.hours:.0f} h</div></div><div class="more"><b>+{number(100 * r.value, 0)} %</b>'
                     f'<div class="note">precio justo {number(r.fair, 2)}</div></div></div>')
    st.html("".join(cards))


def notebook(ledger):
    """Cuántos avisos y pronósticos hay apuntados en papel."""
    bets, done, seen = (len(ledger.read(kind)) for kind in ("bet", "settle", "forecasts"))
    games = sum(map(len, ledger.read("forecasts")["games"])) if seen else 0
    st.caption(f"Cada aviso se apunta solo en papel, sin dinero, al actualizar las cuotas: {bets} apuntados y {done} con resultado. "
               f"También se guarda antes de jugarse lo que dice la red de cada partido: {games} hasta ahora.")


def everything(last, d):
    """Todos los partidos, con la cuota de cada casa."""
    st.subheader("Todos los partidos", anchor=False)
    prices = last["prices"]

    def pair(i, h):
        mark = "" if upcoming.fresh(last, i, h) else " *"
        return " / ".join(number(q, 2) for q in prices[i][h][:2]) + mark if h in prices[i] else "–"

    t = pd.DataFrame({"Empieza": d["start"].dt.tz_localize("UTC").dt.tz_convert("Europe/Madrid").dt.strftime("%d/%m %H:%M"),
                      "Partido": d["player_A"] + " – " + d["player_B"], "Red": [f"{100 * p:.0f} / {100 - 100 * p:.0f} %" for p in d["net"]]}
                     | {upcoming.NAMES[h]: [pair(i, h) for i in d["id"]] for h in last["houses"]}
                     | {"Mejor pagado": d["pick"].fillna("–"), "Precio justo": [number(x, 2) if x == x else "–" for x in d["fair"]],
                        "De más": [f"{number(100 * v, 1, '+')} %" if v == v else "–" for v in d["value"]], "Torneo": d["tournament"]})
    st.dataframe(t, width="stretch", hide_index=True, height=min(640, 37 + 35 * len(t)),
                 column_config={"De más": st.column_config.TextColumn(help="Cuánto paga por encima (+) o por debajo (−) del precio justo"),
                                "Red": st.column_config.TextColumn(help="Probabilidad de ganar de cada jugador según la red")})
    st.caption("En cada casa, la cuota del primer jugador y la del segundo. El precio justo necesita otras dos casas con cuota. "
               f"* Precio de una descarga anterior, de hace menos de {upcoming.MEMORY} horas.")


def explanation():
    with st.expander("Cómo se calcula y qué fiabilidad tiene"):
        st.markdown(
            "1. Se juntan las cuotas de las **demás casas** y se les quita su margen.\n"
            "2. Se mezclan con lo que dice **la red**, a partes casi iguales. De ahí sale el **precio justo**.\n"
            "3. Si una casa paga **más de un 10 %** por encima, ese precio se acaba de ver y faltan **3 horas o más**, aparece un "
            "aviso.\n\n"
            "Ejemplo: si el precio justo es 2,00 y una casa paga 2,30, paga un 15 % de más.")
        st.caption("Está en prueba. Con los precios de salida de bet365 entre 2022 y junio de 2026, esta regla habría ganado sobre el "
                   "papel, en partidos masculinos y femeninos. En cinco casas españolas solo se ha probado en los masculinos, entre "
                   "enero y junio de 2026, y no se ha demostrado que gane: +3,5 % en 431 apuestas, con un margen de error de 15 "
                   "puntos. Además, las casas suelen limitar a quien gana. Un aviso no es un consejo de apuesta.")
