"""La página: barra lateral con la fecha y los jugadores, y una pestaña por archivo de esta carpeta."""
import streamlit as st

from predictor.web import bookmakers, match, network, player, ranking, reliability, tournament
from predictor.web.shared import get_predictor, player_options


def main():
    st.set_page_config(page_title="Predictor ATP", page_icon="🎾", layout="wide")
    pr0 = get_predictor(None)
    with st.sidebar:
        st.title("🎾 Predictor ATP")
        default_date = pr0.date.date()
        date = st.date_input("Fecha del partido / torneo", value=default_date, min_value=pr0.data_end.date(),
                             help="Afecta a la edad, el ranking, los días sin jugar y el ajuste por inactividad del Elo.")
        pr = get_predictor(str(date))
        st.caption(f"Datos hasta **{pr.data_end.date()}** · ranking ATP del **{pr.ranking_date}**")
        st.caption(f"Modelo: {pr.model_name}")
        include_inactive = st.toggle("Incluir jugadores inactivos", value=False,
                                     help="Por defecto solo aparecen quienes han jugado en el último año.")
        st.divider()
        st.caption("Datos de partidos: Jeff Sackmann (CC BY-NC-SA 4.0). Cuotas: conjunto público de Kaggle. "
                   "Uso no comercial. Las probabilidades son estimaciones, no consejos de apuesta.")

    options = player_options(pr, str(date), include_inactive)
    labels = {p: lab for p, lab in options}
    ids = [p for p, _ in options]

    tabs = st.tabs(["🎾 Partido", "🏆 Torneo", "📈 Ranking Elo", "👤 Jugador", "✅ Fiabilidad del modelo",
                    "💰 Casas de apuestas", "🧠 La red en vivo"])
    with tabs[0]:
        match.show(pr, ids, labels)
    with tabs[1]:
        tournament.show(pr, ids, labels)
    with tabs[2]:
        ranking.show(pr, ids)
    with tabs[3]:
        player.show(pr, ids, labels)
    with tabs[4]:
        reliability.show()
    with tabs[5]:
        bookmakers.show()
    with tabs[6]:
        network.show(pr, str(date), ids, labels)
