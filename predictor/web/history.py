"""Pantalla «Historial»: cada pronóstico guardado antes del partido y lo que pasó después. Salen todos, también los fallos."""
import pandas as pd
import streamlit as st

from predictor.betting import history
from predictor.betting.paper import Ledger
from predictor.common import MODELS_DIR, newest
from predictor.markets.oddspapi import Client, read_key
from predictor.web.odds import known_surfaces
from predictor.web.shared import get_predictor, pct
from predictor.web.style import heading, number

FEW = 100                          # partidos por debajo de los que el acierto dice poco
SHOW = {"Todos": None, "Con resultado": [history.PLAYED, history.RETIRED], "Pendientes": [history.WAITING],
        "Sin resultado": [history.UNPLAYED, history.MISSING]}


def show(pr):
    heading("¿Acierta de verdad?", "Cada pronóstico se guarda antes del partido y no se puede cambiar. Salen todos, también los fallos.")
    ledger = Ledger()
    if problems := ledger.verify():
        st.error("El registro está alterado y estas cifras no valen: " + "; ".join(problems))
        return
    history.settle(ledger)
    more(pr, ledger)
    d = history.table(ledger)
    if d.empty:
        st.info("Todavía no hay pronósticos guardados. Pulsa «Guardar los próximos».")
    else:
        metrics(history.summary(d))
        everything(d)
    explanation()


def more(pr, ledger):
    """El botón que guarda los próximos partidos."""
    text, button = st.columns([4, 1.2], vertical_alignment="center")
    if button.button("Guardar los próximos", type="primary", width="stretch"):
        ready = newest(wta=True) and (MODELS_DIR / "neural_wta.pt").exists()
        models = {False: pr} | ({True: get_predictor(str(pr.date.date()), wta=True)} if ready else {})
        try:
            with st.spinner("Buscando los próximos partidos…"):
                n = history.collect(ledger, Client(read_key()), models, known_surfaces)
            st.toast(f"Pronósticos nuevos guardados: {n}")
        except (RuntimeError, SystemExit, ValueError) as e:
            st.error(str(e))
    text.caption("Guarda lo que dice la red de los partidos de los próximos días que aún no estaban. Gasta 1 consulta del mes. Los "
                 "resultados se buscan solos al abrir esta pantalla. Para tener los últimos, pulsa antes «Poner al día los datos».")


def metrics(s):
    k = st.columns(4)
    k[0].metric("Guardados", number(s["saved"], 0))
    k[1].metric("Con resultado", number(s["played"], 0))
    k[2].metric("Acierto", pct(s["rate"]) if s["played"] else "–", help=f"{s['hits']} de {s['played']}")
    k[3].metric("Esperado", pct(s["expected"]) if s["played"] else "–",
                help="El acierto que esperaba la propia red: la media de la probabilidad que daba a sus favoritos. "
                     "Si es de fiar, las dos cifras se acercan con el tiempo.")
    if s["played"] < FEW:
        st.caption(f"Con menos de {FEW} partidos el acierto dice muy poco: puede ser suerte, buena o mala.")
    if s["both"]:
        st.caption(f"En los {s['both']} partidos con cuota de Pinnacle, la red acierta el {pct(s['both_net'])} y la casa, "
                   f"el {pct(s['both_house'])}.")


def everything(d):
    st.subheader("Todos los pronósticos", anchor=False)
    c1, c2 = st.columns(2)
    which = c1.segmented_control("Ver", list(SHOW), default="Todos", required=True)
    tour = c2.segmented_control("Tenis", ["Todos", "Masculino", "Femenino"], default="Todos", required=True)
    d = d[d["how"].isin(SHOW[which] or d["how"].unique())]
    d = d[d["wta"].astype(bool) == (tour == "Femenino")] if tour != "Todos" else d
    if d.empty:
        st.caption("No hay ninguno.")
        return
    local = lambda x: x.dt.tz_localize("UTC").dt.tz_convert("Europe/Madrid").dt.strftime("%d/%m/%Y %H:%M")
    d = d.sort_values("start", ascending=False)

    def result(r):
        if r.hit != r.hit:
            return r.how.capitalize()
        return f"{'✓ Acierto' if r.hit else '✗ Fallo'}: ganó {r.winner}" + (" por retirada" if r.how == history.RETIRED else "")

    st.dataframe(pd.DataFrame({
        "Partido": d["A"] + " – " + d["B"], "Favorito de la red": d["favourite"], "Probabilidad": d["confidence"].map(pct),
        "Resultado": [result(r) for r in d.itertuples()], "Empieza": local(d["start"]), "Guardado": local(d["saved"]),
        "Torneo": d["tournament"].fillna("–"), "Fila": d["row"]}), width="stretch", hide_index=True, height=min(640, 37 + 35 * len(d)),
        column_config={"Fila": st.column_config.NumberColumn(help="Fila del registro donde está guardado")})


def explanation():
    with st.expander("Por qué te puedes fiar, y qué falta"):
        st.markdown(
            "- De cada partido cuenta **el primer pronóstico guardado**, y solo si fue antes de la hora de inicio.\n"
            "- Cada fila lleva una huella que depende de la anterior: cambiar, borrar o colar una **se nota**.\n"
            "- Los partidos que no se jugaron no cuentan. Las retiradas, sí.\n"
            "- Si pasan 7 días y no se encuentra el resultado, sale como «sin resultado»: no se esconde.")
        st.caption("Para que otra persona lo pueda comprobar, las huellas tienen que estar publicadas antes de jugarse los partidos. Un "
                   "acierto alto no significa ganar dinero: las cuotas de los favoritos ya son bajas.")
