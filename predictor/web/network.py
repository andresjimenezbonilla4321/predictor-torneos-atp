"""Pestaña «La red en vivo»: el partido elegido, neurona a neurona, y el botón que lo abre en neuralT."""
import streamlit as st

from predictor.visual.neuralt.build import PROGRAM, SOURCE
from predictor.web.shared import choose_match, network_thread


def show(pr, date, ids, labels):
    st.subheader("La red neuronal, neurona a neurona")
    a, b, surface, best_of, is_main = choose_match("n", ids, labels)
    if pr.neural is None:
        st.info("Hace falta la red neuronal: ejecuta `python -m predictor.model.train_neural`.")
    elif a == b:
        st.warning("Elige dos jugadores distintos.")
    else:
        if PROGRAM.exists() and st.button("Abrir en neuralT", help="La misma red en otro programa, que deja apagar neuronas."):
            open_neuralt(pr, a, b, surface, best_of, is_main)
            st.toast("neuralT se está abriendo. Espacio para pausar, Esc para salir.")
        st.iframe(network_page(pr, date, a, b, surface, best_of, is_main), height=640)
        st.caption("Cada punto es una neurona de la primera de las cinco redes, con lo que calcula en este partido. Pulsa una para "
                   "ver qué vale, qué la enciende y a quién avisa. La probabilidad final es la media de las cinco.")


@st.cache_data(show_spinner="Pasando el partido por la red…", max_entries=20)
def network_page(_pr, date_key, a, b, surface, best_of, is_main):
    """La página animada con lo que calcula la red en ese partido."""
    p = float(_pr.pairs_proba([(a, b)], surface, best_of, is_main=int(is_main))[0])

    def draw():                                # PyTorch se carga aquí, dentro de su único hilo (ver network_thread)
        from predictor.visual.matches import future
        from predictor.visual.page import page, picture
        return page([picture(_pr.neural.network, *future(_pr, a, b, surface, best_of, is_main, p))])

    return network_thread().submit(draw).result()


def open_neuralt(pr, a, b, surface, best_of, is_main):
    """Abre el mismo partido en neuralT, en este ordenador."""
    p = float(pr.pairs_proba([(a, b)], surface, best_of, is_main=int(is_main))[0])

    def start():
        from predictor.visual.matches import future
        from predictor.visual.neuralt.export import save
        from predictor.visual.neuralt.program import show as open_window
        open_window(save(SOURCE / "partido.json", pr.neural.network, [future(pr, a, b, surface, best_of, is_main, p)]))

    network_thread().submit(start).result()
