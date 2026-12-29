"""
Funciones y configuración compartidas por todo el proyecto.

Todo lo que se usa en más de un script vive aquí, para que el pipeline de
entrenamiento y la predicción de partidos futuros (predict.py) calculen las
características EXACTAMENTE igual.
"""
import os
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------- CONFIGURACIÓN GLOBAL -------------------------
ROOT = Path(__file__).resolve().parents[1]
WORK_DIR = os.environ.get("PREDICTOR_WORK_DIR")         # wta.py repite el cálculo en su propia carpeta
TABLES = Path(WORK_DIR or ROOT / "data" / "tables")     # tablas de partidos y predicciones: una por paso
REPORTS = Path(WORK_DIR or ROOT / "reports")            # informes
STATE_DIR = Path(WORK_DIR or ROOT) / "state"            # estado final de cada jugador, para predecir el futuro
LIVE_DIR = ROOT / "data" / "live"                       # lo mismo que TABLES y STATE_DIR, con los partidos hasta hoy (live.py)
LIVE_WTA = ROOT / "data" / "live_wta"                   # y los femeninos
MODELS_DIR = ROOT / "models"                            # modelos entrenados
WTA_SERVE = ROOT / "data" / "wta" / "atp_matches_serve.csv"    # partidos femeninos

START_RATING = 1500.0
FIRST_YEAR = 2005        # años anteriores = "calentamiento" del Elo y del historial
TRAIN_END_YEAR = 2021    # train: FIRST_YEAR..2021
VAL_END_YEAR = 2023      # val: 2022-2023 | test: 2024 hasta RESERVE_START
RESERVE_START = "2026-06-08"   # reserva final: partidos que no se miran hasta cerrar una fase (ver README)
UNRANKED_VALUE = 1500    # ranking que se asigna a quien no tiene ranking ATP

# historial (add_features.py)
FORM_WINDOW = 10         # forma = % de victorias en los últimos N partidos
FORM_PRIOR = 5           # "partidos imaginarios" al 50% para no fiarse de 1-2 partidos
FATIGUE_DAYS = 14        # ventana para contar juegos jugados recientemente
REST_CAP = 30            # días de descanso máximos que consideramos
LAYOFF_CAP = 365         # días de inactividad máximos que consideramos

# saque y resto (add_serve_stats.py)
SERVE_WINDOW = 20        # últimos N partidos con estadísticas
SHRINK_PTS = 300         # "puntos imaginarios" con la media del circuito (~4 partidos)

# Características que usa el modelo (todas son diferencias A - B: cambian de signo
# si se intercambian A y B, lo que permite un modelo simétrico)
FEATURES = ["elo_diff", "elo_surf_diff", "elo_diff_bo5", "elo_diff_main", "elo_trend_diff",
            "log_rank_diff", "log_points_diff", "age_diff", "ht_diff",
            "lefty_diff", "exp_diff", "form_diff", "rest_diff", "layoff_diff", "games14_diff",
            "h2h_diff", "spw_diff", "rpw_diff", "ace_diff", "df_diff", "fin_diff"]
FEATURE_NAMES = {
    "elo_diff": "Elo general", "elo_surf_diff": "Elo en la superficie", "elo_diff_bo5": "Elo × mejor de 5",
    "elo_diff_main": "Elo × circuito principal", "elo_trend_diff": "Tendencia del Elo (90 días)",
    "log_rank_diff": "Ranking ATP", "log_points_diff": "Puntos ATP", "age_diff": "Edad", "ht_diff": "Altura",
    "lefty_diff": "Zurdo", "exp_diff": "Experiencia", "form_diff": "Forma reciente", "rest_diff": "Descanso",
    "layoff_diff": "Días sin jugar", "games14_diff": "Juegos en 14 días (cansancio)", "h2h_diff": "Cara a cara",
    "spw_diff": "Puntos ganados al saque", "rpw_diff": "Puntos ganados al resto", "ace_diff": "Aces",
    "df_diff": "Dobles faltas", "fin_diff": "Primeros saques dentro", "market_diff": "Cómo los ven las casas",
}
NET_FEATURES = [*FEATURES, "market_diff"]        # la red recibe además cómo ha visto la casa a cada uno (market_level.py)
# -----------------------------------------------------------------------

DAY0 = np.datetime64("2000-01-01")


def to_day(dates):
    """Fecha(s) -> nº de días desde 2000-01-01 (entero)."""
    return (np.asarray(dates, dtype="datetime64[D]") - DAY0).astype(int)


def to_predict(m):
    """Partidos que se predicen y se evalúan: el cuadro final de ATP y Challenger. Las previas y los Futures solo son historial."""
    return (m["is_qualifying"] == 0) & (m["level_source"] != "futures")


def round_blocks(m):
    """
    Filas seguidas que son la misma ronda del mismo torneo. Se tratan como simultáneas: primero se lee el estado de
    todas y después se actualiza. En una fase de grupos cada jugador juega varias veces y los datos no dicen en qué
    orden, así que usar un partido del grupo para predecir otro podría ser mirar el futuro.
    """
    key = m[["tourney_date", "tourney_id", "round_order"]]
    starts = np.flatnonzero((key != key.shift()).any(axis=1))
    return [range(a, b) for a, b in zip(starts, [*starts[1:], len(m)])]


def second_that_day(m):
    """
    ({"w": ..., "l": ...}) Partidos en los que ese jugador tiene, antes en la tabla, otro torneo con la misma fecha de inicio.
    La tabla no dice cuál se jugó primero, así que lo que hizo en el otro no se puede usar.
    """
    t = pd.concat([m[["tourney_date", "tourney_id"]].assign(p=m[c], at=np.arange(len(m))) for c in ("winner_id", "loser_id")])
    t = t.sort_values("at", kind="stable").drop_duplicates(["p", "tourney_id", "tourney_date"])
    again = pd.MultiIndex.from_frame(t.loc[t.duplicated(["p", "tourney_date"]), ["p", "tourney_id"]])
    return {s: pd.MultiIndex.from_arrays([m[c], m["tourney_id"]]).isin(again) for s, c in (("w", "winner_id"), ("l", "loser_id"))}


def without_same_day(m, run):
    """
    run(m) devuelve (columnas de antes de cada partido, estado final) recorriendo la tabla en orden. Donde un jugador tiene otro
    torneo anterior con la misma fecha, se toma lo que sale al recorrer los torneos de cada fecha al revés: así no lo ha visto.
    """
    out, state = run(m)
    second = second_that_day(m)
    if any(k.any() for k in second.values()):
        order = np.lexsort((np.arange(len(m)), -pd.factorize(m["tourney_id"])[0], m["tourney_date"]))
        back, place = run(m.iloc[order].reset_index(drop=True))[0], np.argsort(order)
        for c, v in out.items():
            k = second[c[-1]]
            v[k] = back[c][place[k]]
    return out, state


def total_games(score):
    """Juegos totales de un marcador tipo '6-4 3-6 7-6(5) [10-8]' (el super tie-break no cuenta)."""
    s = re.sub(r"\[.*?\]", "", str(score))
    return sum(int(a) + int(b) for a, b in re.findall(r"(\d+)-(\d+)", s))


def games_split(score):
    """(juegos del ganador, juegos del perdedor) de un marcador; el ganador va siempre primero."""
    s = re.sub(r"\[.*?\]", "", str(score))
    pairs = re.findall(r"(\d+)-(\d+)", s)
    return sum(int(a) for a, _ in pairs), sum(int(b) for _, b in pairs)


# ------------------------------- Elo -------------------------------
def expected(r_a, r_b):
    """Probabilidad de que A gane a B según la diferencia de Elo."""
    return 1.0 / (1.0 + 10 ** ((np.asarray(r_b) - np.asarray(r_a)) / 400.0))


def inactivity_shrink(rating, gap_days, min_days, shrink):
    """
    Tras una ausencia larga el Elo se acerca a la media (1500): el jugador vuelve
    con menos ritmo y su nivel es más incierto.
    """
    if shrink <= 0 or gap_days <= min_days:
        return rating
    frac = shrink * min(gap_days / 365.0, 1.0)
    return rating - frac * (rating - START_RATING)


# ---------------------- Historial (forma, descanso) ----------------------
def history_state(recent, results, d):
    """
    recent : lista/deque de (día, juegos) de los partidos del jugador (más antiguos primero)
    results: lista/deque con sus últimos resultados (1 = victoria, 0 = derrota)
    d      : día del partido a predecir
    Devuelve (forma, descanso, inactividad, juegos_en_14_días).
    """
    g14 = sum(g for (dd, g) in recent if 0 <= d - dd < FATIGUE_DAYS)   # incluye rondas previas del torneo
    prev = [dd for (dd, g) in recent if dd < d]                          # torneos anteriores
    last = max(prev) if prev else None
    rest = min(d - last, REST_CAP) if last is not None else REST_CAP
    layoff = min(d - last, LAYOFF_CAP) if last is not None else LAYOFF_CAP
    form = (sum(results) + FORM_PRIOR * 0.5) / (len(results) + FORM_PRIOR)
    return form, rest, layoff, g14


# ---------------------- Saque y resto ----------------------
def serve_state(hist, prior):
    """
    hist : lista de tuplas (svpt, sv_ganados, pts_resto, resto_ganados, aces, dobles, primeros_in)
    prior: medias del circuito (dict con spw, rpw, ace, df, fin)
    Devuelve [spw, rpw, ace, df, fin, n_partidos] suavizados hacia la media.
    """
    if not len(hist):
        return [prior["spw"], prior["rpw"], prior["ace"], prior["df"], prior["fin"], 0]
    sv, won, rt, rwon, ace, df, fin = np.asarray(hist, dtype=float).sum(axis=0)
    k = SHRINK_PTS
    return [
        (won + k * prior["spw"]) / (sv + k),
        (rwon + k * prior["rpw"]) / (rt + k),
        (ace + k * prior["ace"]) / (sv + k),
        (df + k * prior["df"]) / (sv + k),
        (fin + k * prior["fin"]) / (sv + k),
        len(hist),
    ]


# ---------------------- Características del modelo ----------------------
def make_features(A, B, best_of, is_main=1):
    """
    A, B: dicts con los valores de cada jugador (arrays o escalares):
          elo, elo_surf, trend, rank, points, age, ht, hand, n, form, rest, layoff, g14, h2h,
          spw, rpw, ace, df, fin   (h2h = victorias de ese jugador sobre el otro)
    best_of: 3 o 5 | is_main: 1 = circuito principal, 0 = Challenger
    Devuelve un dict {feature: array} con las diferencias A - B.
    La usan build_model_dataset.py (histórico) y predict.py (futuro): mismas fórmulas.
    """
    f = lambda d, k: np.asarray(d[k], dtype=float)
    rank_a = np.nan_to_num(f(A, "rank"), nan=UNRANKED_VALUE)
    rank_b = np.nan_to_num(f(B, "rank"), nan=UNRANKED_VALUE)
    bo5 = (np.asarray(best_of, dtype=float) == 5).astype(float)
    main = np.asarray(is_main, dtype=float)
    elo_diff = f(A, "elo") - f(B, "elo")
    h2h_a, h2h_b = f(A, "h2h"), f(B, "h2h")
    out = {
        "elo_diff": elo_diff,
        # sin superficie conocida -> se usa el Elo general
        "elo_surf_diff": np.where(np.isnan(f(A, "elo_surf")), f(A, "elo"), f(A, "elo_surf"))
                         - np.where(np.isnan(f(B, "elo_surf")), f(B, "elo"), f(B, "elo_surf")),
        # al mejor de 5 sets el favorito gana más a menudo: el modelo aprende cuánto
        "elo_diff_bo5": elo_diff * bo5,
        # en el circuito principal el Elo puede pesar distinto que en los Challenger
        "elo_diff_main": elo_diff * main,
        # tendencia: cuánto ha subido (o bajado) el Elo de cada uno en los últimos meses
        "elo_trend_diff": f(A, "trend") - f(B, "trend"),
        # logaritmo: pasar del puesto 1 al 10 pesa más que del 101 al 110
        "log_rank_diff": np.log(rank_a) - np.log(rank_b),
        # puntos ATP (más finos que el puesto); sin ranking = 0 puntos
        "log_points_diff": np.log1p(np.nan_to_num(f(A, "points"), nan=0.0))
                           - np.log1p(np.nan_to_num(f(B, "points"), nan=0.0)),
        # alturas/edades que faltan -> diferencia 0 ("sin información")
        "age_diff": np.nan_to_num(f(A, "age") - f(B, "age"), nan=0.0),
        "ht_diff": np.nan_to_num(f(A, "ht") - f(B, "ht"), nan=0.0),
        "lefty_diff": (np.asarray(A["hand"]) == "L").astype(float) - (np.asarray(B["hand"]) == "L").astype(float),
        # experiencia: cuánto se puede fiar del Elo de cada uno
        "exp_diff": np.log1p(f(A, "n")) - np.log1p(f(B, "n")),
        "form_diff": f(A, "form") - f(B, "form"),
        "rest_diff": f(A, "rest") - f(B, "rest"),
        "layoff_diff": np.log1p(f(A, "layoff")) - np.log1p(f(B, "layoff")),
        "games14_diff": f(A, "g14") - f(B, "g14"),
        # cara a cara suavizado: (victorias de A - victorias de B) / (total + 2)
        "h2h_diff": (h2h_a - h2h_b) / (h2h_a + h2h_b + 2),
        "spw_diff": f(A, "spw") - f(B, "spw"),
        "rpw_diff": f(A, "rpw") - f(B, "rpw"),
        "ace_diff": f(A, "ace") - f(B, "ace"),
        "df_diff": f(A, "df") - f(B, "df"),
        "fin_diff": f(A, "fin") - f(B, "fin"),
    }
    assert list(out) == FEATURES
    return out


def net_features(A, B, best_of, is_main=1):
    """Las diferencias de make_features y las que solo usa la red, en el orden de NET_FEATURES. A y B llevan además market."""
    market = (np.asarray(A["market"], dtype=float) - np.asarray(B["market"], dtype=float)) / 100
    return make_features(A, B, best_of, is_main) | {"market_diff": market}


def close_reserve(df, date_col, open_reserve=False):
    """Quita los partidos de la reserva final. Solo se conservan si se pide de forma explícita."""
    if open_reserve is True:
        return df
    return df[pd.to_datetime(df[date_col]) < pd.Timestamp(RESERVE_START)]


# ---------------------- Métricas ----------------------
def accuracy(y, p):
    """Porcentaje de favoritos que ganan. Un 50 % exacto (cuotas iguales) cuenta como medio acierto."""
    y, p = np.asarray(y) == 1, np.asarray(p, dtype=float)
    return float(np.where(p == 0.5, 0.5, (p > 0.5) == y).mean())


def logloss(y, p):
    y, p = np.asarray(y, dtype=float), np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def brier(y, p):
    return float(((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2).mean())


def calibration_table(y, p, bins=(0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0001)):
    """
    Calibración: de los partidos en los que el favorito tenía p en [a, b),
    ¿cuántos ganó de verdad? Si el modelo está bien calibrado, 'real' ≈ 'predicho'.
    """
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    fav_p = np.maximum(p, 1 - p)
    fav_won = np.where(p >= 0.5, y == 1, y == 0)
    rows = []
    for a, b in zip(bins[:-1], bins[1:]):
        mk = (fav_p >= a) & (fav_p < b)
        if mk.sum():
            rows.append((a, min(b, 1.0), int(mk.sum()), float(fav_p[mk].mean()), float(fav_won[mk].mean())))
    return rows


# ---------------------- Guardar / cargar estado ----------------------
def save_state(name, obj):
    STATE_DIR.mkdir(exist_ok=True)
    with open(STATE_DIR / f"{name}.pkl", "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)


def newest(wta=False):
    """La carpeta con los datos hasta hoy, si live.py la ha preparado; si no, None: los de medir el modelo, hasta junio de 2026."""
    folder = LIVE_WTA if wta else LIVE_DIR
    ready = all((folder / "state" / f"{name}.pkl").exists() for name in ("market", "sequences"))
    return folder if ready else None


def load_state(name, folder=None):
    path = (folder / "state" if folder else STATE_DIR) / f"{name}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}. Ejecuta antes el pipeline: python -m predictor.pipeline")
    with open(path, "rb") as fh:
        return pickle.load(fh)


# ---------------------- Modelo simétrico ----------------------
class SymmetricModel:
    """
    Envuelve un clasificador de sklearn para que P(A gana) = 1 - P(B gana) siempre:
    se promedia la predicción del partido y la del partido 'en espejo' (features con signo cambiado).
    kind = "logreg" (regresión logística sin intercepto) o "hgb" (gradient boosting con datos espejo).
    """

    def __init__(self, name, kind, params=None, features=FEATURES, tau=None):
        self.name, self.kind, self.params, self.features = name, kind, params, list(features)
        self.tau = tau   # años: si se indica, los partidos recientes pesan más al entrenar

    def _weights(self, df):
        if not self.tau or "match_date" not in df:
            return None
        years = df["match_date"].dt.year + df["match_date"].dt.dayofyear / 365.0
        return np.exp((years - years.max()).to_numpy() / self.tau)

    def fit(self, df):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        X = df[self.features].to_numpy(dtype=float)
        y = df["target"].to_numpy()
        w = self._weights(df)
        if self.kind == "logreg":
            self.model = make_pipeline(StandardScaler(with_mean=False),
                                       LogisticRegression(fit_intercept=False, max_iter=2000))
            self.model.fit(X, y, logisticregression__sample_weight=w)
        else:
            depth, lr, it, leaf = self.params
            self.model = HistGradientBoostingClassifier(max_depth=depth, learning_rate=lr, max_iter=it,
                                                        min_samples_leaf=leaf, l2_regularization=5.0,
                                                        random_state=0)
            self.model.fit(np.vstack([X, -X]), np.concatenate([y, 1 - y]),
                           sample_weight=None if w is None else np.concatenate([w, w]))
        return self

    def predict(self, df):
        X = df[self.features].to_numpy(dtype=float) if hasattr(df, "columns") else np.asarray(df, dtype=float)
        return (self.model.predict_proba(X)[:, 1] + 1 - self.model.predict_proba(-X)[:, 1]) / 2


class CalibratedModel:
    """
    Corrige el exceso (o falta) de confianza: p' = sigmoide(a · logit(p)).
    a < 1 suaviza las probabilidades hacia 50 %. Sigue siendo simétrico (logit(1-p) = -logit(p)).
    'a' se ajusta en VALIDACIÓN con fit_scale, nunca en test.
    """

    def __init__(self, base, a=1.0):
        self.base, self.a = base, a
        self.name = f"{base.name} (calibrado, a={a:.3f})"
        self.features = base.features

    @staticmethod
    def apply(p, a):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return 1.0 / (1.0 + np.exp(-a * np.log(p / (1 - p))))

    @staticmethod
    def fit_scale(y, p, grid=np.arange(0.70, 1.301, 0.005)):
        return float(min(grid, key=lambda a: logloss(y, CalibratedModel.apply(p, a))))

    def fit(self, df):
        self.base.fit(df)
        return self

    def predict(self, df):
        return self.apply(self.base.predict(df), self.a)


class EnsembleModel:
    """Media de varios SymmetricModel (sigue siendo simétrica)."""

    def __init__(self, name, members, weights=None):
        self.name, self.members = name, members
        self.weights = weights or [1.0 / len(members)] * len(members)
        self.features = members[0].features

    def fit(self, df):
        for m in self.members:
            m.fit(df)
        return self

    def predict(self, df):
        return sum(w * m.predict(df) for w, m in zip(self.weights, self.members))
