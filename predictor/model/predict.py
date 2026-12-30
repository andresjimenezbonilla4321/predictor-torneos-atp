"""
Predice partidos FUTUROS con el modelo final y el estado actual de cada jugador.

Necesita haber ejecutado el pipeline (python -m predictor.pipeline), que deja:
  state/elo.pkl, state/history.pkl, state/serve.pkl, state/sequences.pkl
  models/neural_final.pt (red neuronal) y models/best_model.joblib (regresión logística)
  atp_players.csv, atp_rankings.csv

Uso:
  python -m predictor.model.predict "Jannik Sinner" "Carlos Alcaraz" --surface Clay --best-of 5
  python -m predictor.model.predict Sinner Alcaraz --surface Grass --date 2026-06-29

Antes, para conocer los últimos resultados:  python -m predictor.data.live

Desde Python:
  from predictor.model.predict import Predictor
  pr = Predictor(date="2026-06-08")          # con folder=common.newest(), los datos hasta hoy
  pr.match_proba("Sinner", "Alcaraz", surface="Clay", best_of=5)

Las características se calculan con las MISMAS funciones de common.py que se usaron
para entrenar, a partir del estado de cada jugador al final de los datos.

La probabilidad la da la red neuronal. Con --logistic (o si la red no está entrenada) la da la logística.
"""
import argparse
import unicodedata

import joblib
import numpy as np
import pandas as pd

from predictor.common import (LAYOFF_CAP, MODELS_DIR, START_RATING, TABLES, expected, history_state, inactivity_shrink,
                              load_state, net_features, newest, serve_state, to_day)
from predictor.data import market_level
from predictor.data.compute_elo import elo_trend

SURFACES = ("Hard", "Clay", "Grass", "Carpet")
DEFAULT_DAYS_AFTER_DATA = 7    # sin --date ni datos al día: la semana siguiente al último torneo


def normalize(text):
    """Minúsculas y sin tildes: 'Núñez' -> 'nunez'."""
    text = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in text if not unicodedata.combining(c)).lower().strip()


class Predictor:
    def __init__(self, date=None, model_path=MODELS_DIR / "best_model.joblib", use_neural=True, folder=None, wta=False):
        """
        folder: common.newest() para usar los datos hasta hoy; sin ella, los de medir el modelo, hasta junio de 2026.
        wta: partidos femeninos, con su red y con folder=common.newest(wta=True).
        """
        self.wta, network = wta, "neural_wta" if wta else "neural_final"
        self.elo, self.hist, self.serve, self.market = (load_state(name, folder) for name in ("elo", "history", "serve", "market"))
        bundle = joblib.load(model_path)
        self.model, self.features, self.model_name = bundle["model"], bundle["features"], bundle["name"]
        self.neural = None
        if use_neural and (MODELS_DIR / f"{network}.pt").exists():
            from predictor.model.neural import NeuralModel
            self.neural, self.sequences = NeuralModel.load(network), load_state("sequences", folder)
            self.model_name = self.neural.name

        self.data_end = pd.Timestamp(self.elo["last_date"])
        today = pd.Timestamp.today().normalize() if folder else self.data_end + pd.Timedelta(days=DEFAULT_DAYS_AFTER_DATA)
        self.date = pd.Timestamp(date) if date else today
        if self.date < self.data_end:
            print(f"Aviso: la fecha {self.date.date()} es anterior al fin de los datos ({self.data_end.date()}); "
                  "el estado de los jugadores ya incluye partidos posteriores.")
        self.day = int(to_day([self.date.to_datetime64()])[0])

        # jugadores
        p = pd.read_csv((folder or TABLES) / "atp_players.csv", low_memory=False)
        p["name"] = (p["name_first"].fillna("") + " " + p["name_last"].fillna("")).str.strip()
        p["key"] = p["name"].map(normalize)
        p["n_matches"] = p["player_id"].map(self.elo["gen_n"]).fillna(0).astype(int)
        self.players = p.set_index("player_id")

        # ranking: la última semana publicada antes de la fecha
        r = pd.read_csv((folder or TABLES) / "atp_rankings.csv")
        date_int = int(self.date.strftime("%Y%m%d"))
        last = r.loc[r["ranking_date"] <= date_int, "ranking_date"].max()
        self.ranking_date = last
        week = r[r["ranking_date"] == last].drop_duplicates("player").set_index("player")
        self.rank = week["rank"].to_dict()
        self.points = week["points"].to_dict()

    # ------------------------- buscar jugadores -------------------------
    def find_player(self, query):
        """Devuelve el player_id que mejor encaja con el nombre (o el id si se pasa un número)."""
        if isinstance(query, (int, np.integer)) or str(query).isdigit():
            return int(query)
        q = normalize(query)
        p = self.players
        cand = p[p["key"] == q]
        if cand.empty:
            words = q.split()
            mask = np.ones(len(p), dtype=bool)
            for w in words:
                mask &= p["key"].str.contains(w, regex=False).to_numpy()
            cand = p[mask]
        if cand.empty:
            raise ValueError(f"No encuentro al jugador '{query}'")
        # si hay varios, primero quien está en el ranking de esa semana (sigue en activo) y después quien más partidos tiene
        cand = cand.assign(active=cand.index.isin(list(self.rank))).sort_values(["active", "n_matches"], ascending=False)
        # solo se avisa si otro candidato también tiene bastantes partidos
        if len(cand) > 1 and cand["n_matches"].iloc[1:].max() >= max(1, 0.2 * cand["n_matches"].iloc[0]):
            others = ", ".join(cand["name"].iloc[1:4])
            print(f"Aviso: '{query}' es ambiguo; uso {cand['name'].iloc[0]} (otros: {others})")
        return int(cand.index[0])

    def name(self, pid):
        return self.players.at[pid, "name"] if pid in self.players.index else str(pid)

    # ------------------------- estado de un jugador -------------------------
    def current_elo(self, pid):
        """Elo general del jugador en la fecha de la predicción (con el ajuste por inactividad)."""
        e, prm = self.elo, self.elo["params"]
        last = e["last_day"].get(pid)
        gap = self.day - last if last is not None else 0
        return inactivity_shrink(e["gen_r"].get(pid, START_RATING), gap, prm["min_days"], prm["shrink"])

    def profile(self, pid, surface):
        """Valores del jugador el día de la predicción (lo mismo que ve el modelo al entrenar)."""
        d = self.day
        e = self.elo
        prm = e["params"]
        last = e["last_day"].get(pid)
        gap = d - last if last is not None else 0

        elo = inactivity_shrink(e["gen_r"].get(pid, START_RATING), gap, prm["min_days"], prm["shrink"])
        if surface in SURFACES and (pid, surface) in e["srf_r"]:
            elo_surf = inactivity_shrink(e["srf_r"][(pid, surface)], gap, prm["min_days"], prm["shrink"])
        elif surface in SURFACES:
            elo_surf = elo if prm["surf_init"] else e["first"].get(pid, START_RATING)
        else:
            elo_surf = np.nan

        recent = [(dd, g) for (dd, g) in self.hist["recent"].get(pid, []) if d - dd <= LAYOFF_CAP + 1]
        form, rest, layoff, g14 = history_state(recent, self.hist["results"].get(pid, []), d)
        if not recent and pid in self.hist["last_day"]:
            layoff = min(d - self.hist["last_day"][pid], LAYOFF_CAP)

        spw, rpw, ace, df, fin, ns = serve_state(self.serve["hist"].get(pid, []), self.serve["prior"])

        market, market_n = market_level.level(self.market, pid, elo, d, surface)[:2]

        info = self.players.loc[pid] if pid in self.players.index else None
        dob = pd.to_datetime(str(int(info["dob"])), format="%Y%m%d", errors="coerce") \
            if info is not None and pd.notna(info["dob"]) else pd.NaT
        age = (self.date - dob).days / 365.25 if pd.notna(dob) else np.nan
        ht = float(info["height"]) if info is not None and pd.notna(info["height"]) else np.nan
        hand = info["hand"] if info is not None and info["hand"] in ("L", "R") else np.nan

        trend = elo_trend(e.get("hist_d", {}), e.get("hist_r", {}), pid, elo, d, e.get("trend_days", 90))

        return {"id": pid, "elo": elo, "elo_surf": elo_surf, "trend": trend,
                "rank": self.rank.get(pid, np.nan), "points": self.points.get(pid, np.nan),
                "age": age, "ht": ht if 160 <= ht <= 215 else np.nan, "hand": hand,
                "n": e["gen_n"].get(pid, 0), "form": form, "rest": rest, "layoff": layoff, "g14": g14,
                "spw": spw, "rpw": rpw, "ace": ace, "df": df, "fin": fin, "n_serve": ns,
                "market": market, "market_n": market_n}

    # ------------------------- probabilidades -------------------------
    def pair_features(self, pairs, surface, best_of, profiles=None, is_main=1):
        """Lo que recibe el modelo: diferencias de cada pareja, ids de los jugadores y estado de cada uno para la red."""
        profiles = profiles or {}
        for pid in {x for pair in pairs for x in pair}:
            if pid not in profiles:
                profiles[pid] = self.profile(pid, surface)
        keys = ["elo", "elo_surf", "trend", "rank", "points", "age", "ht", "hand", "n", "form", "rest",
                "layoff", "g14", "spw", "rpw", "ace", "df", "fin", "market", "market_n"]
        A = {k: np.array([profiles[a][k] for a, _ in pairs], dtype=object if k == "hand" else float) for k in keys}
        B = {k: np.array([profiles[b][k] for _, b in pairs], dtype=object if k == "hand" else float) for k in keys}
        h2h = self.hist["h2h"]
        A["h2h"] = np.array([h2h.get((a, b), 0) for a, b in pairs], dtype=float)
        B["h2h"] = np.array([h2h.get((b, a), 0) for a, b in pairs], dtype=float)
        X = pd.DataFrame(net_features(A, B, np.full(len(pairs), best_of), np.full(len(pairs), is_main)))
        ids = list(dict.fromkeys(x for pair in pairs for x in pair))
        return X, ids, {k: [profiles[p][k] for p in ids] for k in keys if k != "hand"}

    def pairs_proba(self, pairs, surface, best_of, profiles=None, is_main=1):
        """Probabilidad de que gane el primero en cada pareja (a_id, b_id). is_main=0 para Challenger."""
        X, ids, state = self.pair_features(pairs, surface, best_of, profiles, is_main)
        if self.neural is None:
            return self.model.predict(X[self.features])
        from predictor.model.neural import static_features
        pos, static = {pid: i for i, pid in enumerate(ids)}, static_features(state)
        return self.neural.pairs_proba(
            static, [self.sequences.get(p) for p in ids], [pos[a] for a, _ in pairs], [pos[b] for _, b in pairs],
            X.to_numpy(), surface, is_main, best_of, self.day, wta=self.wta)

    def forecast(self, a, b, surface, best_of, is_main=1):
        """Quién gana, primer set, sets, hándicap y total de juegos (scores.Forecast), desde el lado de a. Solo con la red."""
        from predictor.model.neural import static_features
        from predictor.model.scores import forecast
        X, ids, state = self.pair_features([(a, b)], surface, best_of, is_main=is_main)
        scores = self.neural.pair_scores(static_features(state), [self.sequences.get(p) for p in ids], X.to_numpy(), surface,
                                         is_main, best_of, self.day, wta=self.wta)
        return forecast(self.pairs_proba([(a, b)], surface, best_of, is_main=is_main)[0], scores, best_of)

    def logistic_proba(self, a, b, surface, best_of, is_main=1):
        """La misma predicción con la regresión logística, que sí se puede desglosar por factores."""
        neural, self.neural = self.neural, None
        try:
            return self.pairs_proba([(a, b)], surface, best_of, is_main=is_main)[0]
        finally:
            self.neural = neural

    def match_proba(self, player_a, player_b, surface="Hard", best_of=3, is_main=1):
        a, b = self.find_player(player_a), self.find_player(player_b)
        return float(self.pairs_proba([(a, b)], surface, best_of, is_main=is_main)[0])


def main():
    ap = argparse.ArgumentParser(description="Probabilidad de victoria en un partido ATP futuro")
    ap.add_argument("player_a")
    ap.add_argument("player_b")
    ap.add_argument("--surface", default="Hard", choices=["Hard", "Clay", "Grass", "Carpet"])
    ap.add_argument("--best-of", type=int, default=3, choices=[3, 5])
    ap.add_argument("--challenger", action="store_true", help="partido de un torneo Challenger")
    ap.add_argument("--logistic", action="store_true", help="usar la regresión logística en vez de la red neuronal")
    ap.add_argument("--date", help="fecha del partido (AAAA-MM-DD). Por defecto: hoy")
    args = ap.parse_args()

    pr = Predictor(date=args.date, use_neural=not args.logistic, folder=newest())
    a, b = pr.find_player(args.player_a), pr.find_player(args.player_b)
    p = float(pr.pairs_proba([(a, b)], args.surface, args.best_of, is_main=0 if args.challenger else 1)[0])
    pa, pb = pr.profile(a, args.surface), pr.profile(b, args.surface)
    na, nb = pr.name(a), pr.name(b)

    print(f"\n{na} vs {nb}  |  {args.surface}, al mejor de {args.best_of}  |  fecha {pr.date.date()}")
    print(f"Modelo: {pr.model_name}  |  datos hasta {pr.data_end.date()}  |  ranking del {pr.ranking_date}\n")
    rows = [("Elo general", "elo", "{:.0f}"), (f"Elo {args.surface}", "elo_surf", "{:.0f}"),
            ("Ranking ATP", "rank", "{:.0f}"), ("Puntos ATP", "points", "{:.0f}"),
            ("Tendencia Elo (90 días)", "trend", "{:+.0f}"), ("Forma (últ. 10, suavizada)", "form", "{:.2f}"),
            ("Días sin jugar", "layoff", "{:.0f}"), ("% puntos ganados al saque", "spw", "{:.3f}"),
            ("% puntos ganados al resto", "rpw", "{:.3f}"), ("Partidos en los datos", "n", "{:.0f}")]
    print(f"  {'':28s} {na[:22]:>22s} {nb[:22]:>22s}")
    for label, k, fmt in rows:
        fa = fmt.format(pa[k]) if pd.notna(pa[k]) else "-"
        fb = fmt.format(pb[k]) if pd.notna(pb[k]) else "-"
        print(f"  {label:28s} {fa:>22s} {fb:>22s}")
    print(f"  {'Cara a cara (victorias)':28s} {pr.hist['h2h'].get((a, b), 0):>22d} {pr.hist['h2h'].get((b, a), 0):>22d}")
    print(f"\n  Solo Elo:  {na} {expected(pa['elo'], pb['elo']) * 100:.1f} %")
    print(f"  MODELO:    {na} {p * 100:.1f} %   |   {nb} {(1 - p) * 100:.1f} %")
    if pr.neural is not None:
        print_scores(pr.forecast(a, b, args.surface, args.best_of, 0 if args.challenger else 1), na, nb)


def print_scores(f, na, nb):
    line = lambda x: f"{x:+.1f}".replace(".", ",").replace("-", "−")
    print("\n  Sets y juegos (orientativo, si el partido se termina)")
    print(f"  Primer set:        {na} {f.first_set:.1%}   |   {nb} {1 - f.first_set:.1%}")
    print("  Sets:              " + "   ".join(f"{score} {p:.1%}" for score, p in f.sets) + f"   (los de {na}, primero)")
    print(f"  Hándicap de {na}: " + "   ".join(f"{line(h)} juegos {p:.1%}" for h, p in f.handicap))
    print("  Total de juegos:   " + "   ".join(f"más de {line(x)[1:]} {p:.1%}" for x, p in f.total))


if __name__ == "__main__":
    main()
