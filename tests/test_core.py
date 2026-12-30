"""
Tests rápidos (no necesitan los datos descargados).
Ejecutar:  python -m pytest -q
"""
import os

import numpy as np
import pandas as pd
import pytest

from predictor.common import (FEATURES, NET_FEATURES, START_RATING, CalibratedModel, SymmetricModel, accuracy, calibration_table,
                              expected, games_split, history_state, inactivity_shrink, logloss, make_features,
                              serve_state, total_games)
from predictor.data.build_model_dataset import assign_split, main_draw_only
from predictor.data.compute_elo import elo_trend
from predictor.markets.compare_odds import blend, odds_key, player_key
from predictor.model.backtest_tournaments import BracketError, build_bracket
from predictor.model.simulate_tournament import BYE, bracket_order, round_names, simulate


# ---------------- marcadores ----------------
@pytest.mark.parametrize("score, games", [
    ("6-4 6-3", 19),
    ("7-6(5) 6-7(3) 6-4", 36),
    ("6-4 3-6 [10-8]", 19),        # el super tie-break no cuenta como juegos
    ("6-2 3-1 RET", 12),
    ("W/O", 0),
    (None, 0),
])
def test_total_games(score, games):
    assert total_games(score) == games


# ---------------- Elo ----------------
def test_expected_is_symmetric():
    assert expected(1500, 1500) == pytest.approx(0.5)
    assert expected(1800, 1600) + expected(1600, 1800) == pytest.approx(1.0)
    assert expected(1900, 1500) == pytest.approx(1 / (1 + 10 ** (-400 / 400)))


def test_inactivity_shrink():
    assert inactivity_shrink(2000, 30, 120, 0.2) == 2000              # ausencia corta: nada
    assert inactivity_shrink(2000, 365, 120, 0.2) == pytest.approx(2000 - 0.2 * 500)
    assert inactivity_shrink(2000, 2000, 120, 0.2) == pytest.approx(1900)   # tope de 1 año
    assert inactivity_shrink(1300, 365, 120, 0.2) > 1300              # los de abajo suben hacia 1500
    assert inactivity_shrink(START_RATING, 365, 120, 0.2) == START_RATING


# ---------------- historial ----------------
def test_history_state():
    recent = [(100, 20), (110, 25), (120, 30)]   # (día, juegos)
    form, rest, layoff, g14 = history_state(recent, [1, 1, 0], d=120)
    assert form == pytest.approx((2 + 2.5) / (3 + 5))
    assert rest == 10           # el partido del día 120 es del mismo torneo: no cuenta como descanso
    assert layoff == 10
    assert g14 == 25 + 30       # día 110 y 120 están dentro de 14 días


def test_history_state_new_player():
    form, rest, layoff, g14 = history_state([], [], d=500)
    assert form == 0.5 and g14 == 0


def test_serve_state_shrinks_to_prior():
    prior = {"spw": 0.62, "rpw": 0.38, "ace": 0.07, "df": 0.04, "fin": 0.6}
    assert serve_state([], prior)[:5] == [0.62, 0.38, 0.07, 0.04, 0.6]
    # un partido perfecto al saque no debería dar 100 %: se suaviza hacia la media
    spw = serve_state([(50, 50, 50, 10, 5, 0, 30)], prior)[0]
    assert 0.62 < spw < 0.75


# ---------------- características ----------------
def _player(**kw):
    base = dict(elo=1800.0, elo_surf=1750.0, trend=30.0, rank=20.0, points=2000.0, age=25.0, ht=185.0, hand="R", n=100.0, form=0.6,
                rest=7.0, layoff=7.0, g14=40.0, h2h=2.0, spw=0.65, rpw=0.38, ace=0.08, df=0.03, fin=0.6)
    base.update(kw)
    return {k: np.array([v], dtype=object if k == "hand" else float) for k, v in base.items()}


def test_make_features_antisymmetric():
    A = _player()
    B = _player(elo=1700.0, elo_surf=np.nan, trend=-40.0, rank=np.nan, points=np.nan, age=np.nan, hand="L",
                h2h=5.0, layoff=200.0)
    fab, fba = make_features(A, B, [5]), make_features(B, A, [5])
    assert list(fab) == FEATURES
    for k in FEATURES:
        assert fab[k][0] == pytest.approx(-fba[k][0]), k
        assert np.isfinite(fab[k][0]), k
    assert fab["elo_diff_bo5"][0] == fab["elo_diff"][0]
    assert make_features(A, B, [3])["elo_diff_bo5"][0] == 0


# ---------------- modelos ----------------
def _toy_dataset(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(FEATURES)))
    p = 1 / (1 + np.exp(-(X[:, 0] * 1.5 + X[:, 1] * 0.5)))
    df = pd.DataFrame(X, columns=FEATURES)
    df["target"] = (rng.random(n) < p).astype(int)
    return df


@pytest.mark.parametrize("kind, params", [("logreg", None), ("hgb", (3, 0.1, 50, 20))])
def test_symmetric_model(kind, params):
    df = _toy_dataset()
    m = SymmetricModel("t", kind, params).fit(df)
    p = m.predict(df)
    p_flip = m.predict(-df[FEATURES])
    assert np.allclose(p + p_flip, 1.0)
    assert accuracy(df["target"], p) > 0.65


def test_calibration_keeps_symmetry_and_helps():
    y = np.array([1, 0] * 500)
    p = np.where(y == 1, 0.9, 0.3)              # demasiado confiado en los aciertos
    a = CalibratedModel.fit_scale(y, p)
    assert logloss(y, CalibratedModel.apply(p, a)) <= logloss(y, p)
    assert CalibratedModel.apply(0.7, 0.8) + CalibratedModel.apply(0.3, 0.8) == pytest.approx(1.0)
    assert len(calibration_table(y, p)) > 0


# ---------------- simulador ----------------
def test_bracket_order():
    assert bracket_order(2) == [1, 2]
    assert bracket_order(8) == [1, 8, 4, 5, 2, 7, 3, 6]
    order = bracket_order(32)
    assert sorted(order) == list(range(1, 33))
    assert order.index(1) < 16 <= order.index(2)          # 1 y 2 en mitades distintas


def test_round_names():
    assert round_names(16) == ["R16", "QF", "SF", "F", "Campeón"]
    assert round_names(2) == ["F", "Campeón"]


def test_simulate_deterministic_and_byes():
    # el jugador 0 siempre gana, el 1 siempre gana a 2
    prob = np.array([[0.5, 1.0, 1.0], [0.0, 0.5, 1.0], [0.0, 0.0, 0.5]])
    slots = np.array([0, BYE, 1, 2])
    reach = simulate(prob, slots, sims=1000, rng=np.random.default_rng(0)) / 1000
    assert reach[0].tolist() == [1, 1, 1]       # pasa el BYE, gana la final
    assert reach[1].tolist() == [1, 1, 0]
    assert reach[2].tolist() == [1, 0, 0]


def test_simulate_probabilities_sum():
    n = 8
    rng = np.random.default_rng(1)
    raw = rng.uniform(0.2, 0.8, size=(n, n))
    prob = np.triu(raw, 1) + np.tril(1 - raw.T, -1) + np.eye(n) * 0.5
    reach = simulate(prob, np.arange(n), sims=4000, rng=rng) / 4000
    assert reach[:, -1].sum() == pytest.approx(1.0)     # siempre hay exactamente un campeón
    assert reach[:, 1].sum() == pytest.approx(n / 2)


# ---------------- reconstrucción de cuadros (backtest) ----------------


def test_build_bracket_full_draw():
    rows = [("QF", 1, 8), ("QF", 4, 5), ("QF", 2, 7), ("QF", 3, 6),
            ("SF", 1, 4), ("SF", 3, 2), ("F", 3, 1)]
    slots, rounds, reached = build_bracket(rows)
    assert rounds == ["QF", "SF", "F"]
    assert slots == [3, 6, 2, 7, 1, 8, 4, 5]          # 3 y 6 se cruzan en QF, su ganador con el de 2-7...
    pairs = {frozenset(slots[i:i + 2]) for i in range(0, 8, 2)}
    assert pairs == {frozenset(p) for p in [(1, 8), (4, 5), (2, 7), (3, 6)]}
    assert reached == {3: 3, 1: 2, 2: 1, 4: 1, 8: 0, 5: 0, 7: 0, 6: 0}


def test_build_bracket_with_byes():
    # 6 jugadores: 1 y 2 empiezan en semis (BYE en cuartos)
    rows = [("QF", 3, 4), ("QF", 5, 6), ("SF", 1, 3), ("SF", 2, 5), ("F", 2, 1)]
    slots, rounds, reached = build_bracket(rows)
    assert len(slots) == 8 and slots.count(BYE) == 2
    assert sorted(s for s in slots if s != BYE) == [1, 2, 3, 4, 5, 6]
    assert reached[2] == 3 and reached[1] == 2 and reached[4] == 0
    # al simular con probabilidad 1 para el de menor id, gana el 1
    players = [s for s in slots if s != BYE]
    pos = {p: i for i, p in enumerate(players)}
    prob = np.array([[0.5 if a == b else float(a < b) for b in players] for a in players])
    sl = np.array([BYE if s == BYE else pos[s] for s in slots])
    reach = simulate(prob, sl, sims=200, rng=np.random.default_rng(0)) / 200
    assert reach[pos[1], -1] == 1.0


@pytest.mark.parametrize("rows", [
    [("RR", 1, 2), ("F", 1, 3)],                    # liguilla
    [("QF", 1, 2), ("F", 1, 3)],                    # faltan las semifinales
    [("SF", 1, 2), ("SF", 1, 3), ("F", 1, 4)],      # el mismo jugador gana dos semis
])
def test_build_bracket_rejects_bad_structures(rows):
    with pytest.raises(BracketError):
        build_bracket(rows)


# ---------------- Elo mejorado y cuotas ----------------


def test_games_split():
    assert games_split("6-1 6-1") == (12, 2)
    assert games_split("7-6(5) 6-7(3) 7-6(8)") == (20, 19)
    assert games_split("6-4 3-6 [10-8]") == (9, 10)       # el ganador puede tener menos juegos
    assert games_split("W/O") == (0, 0)


def test_elo_trend():
    hist_d = {1: [0, 50, 100, 150]}
    hist_r = {1: [1500, 1550, 1600, 1650]}
    assert elo_trend(hist_d, hist_r, 1, 1700, d=200, days=90) == 1700 - 1600   # Elo del día 100 (<= 110)
    assert elo_trend(hist_d, hist_r, 1, 1700, d=60, days=90) == 0.0           # sin historial tan antiguo
    assert elo_trend(hist_d, hist_r, 2, 1700, d=200, days=90) == 0.0          # jugador sin historial


@pytest.mark.parametrize("name, key", [
    ("Sinner J.", "sinner_j"),
    ("De Minaur A.", "deminaur_a"),
    ("Auger-Aliassime F.", "augeraliassime_f"),
    ("Etcheverry T.M.", "etcheverry_t"),
])
def test_odds_key(name, key):
    assert odds_key(name) == key


def test_player_key_matches_odds_key():
    assert player_key("Alex", "De Minaur") == odds_key("De Minaur A.")
    assert player_key("Félix", "Auger Aliassime") == odds_key("Auger-Aliassime F.")


def test_blend_extremes():
    pm, pb = np.array([0.7]), np.array([0.6])
    assert blend(pm, pb, 1.0)[0] == pytest.approx(0.7)
    assert blend(pm, pb, 0.0)[0] == pytest.approx(0.6)
    assert 0.6 < blend(pm, pb, 0.5)[0] < 0.7


# ---------------- división de los datos ----------------
def test_assign_split_protects_reserve():
    dates = pd.Series(pd.to_datetime(["2021-12-31", "2022-01-03", "2023-12-31", "2024-01-01", "2026-06-07",
                                      "2026-06-08", "2027-01-04"]))
    assert list(assign_split(dates)) == ["train", "val", "val", "test", "test", "reserva", "reserva"]


def test_qualifying_is_history_only():
    m = pd.DataFrame({"round": ["Q1", "Q3", "R32", "F", "SF"], "is_qualifying": [1, 1, 0, 0, 0],
                      "level_source": ["main", "challenger_qual", "main", "challenger_qual", "futures"]})
    assert list(main_draw_only(m)["round"]) == ["R32", "F"]


# ---------------- red neuronal ----------------
torch = pytest.importorskip("torch")


def _toy_matches(n=60, players=8, seed=0):
    """Partidos inventados con las columnas de atp_matches_serve.csv que usa la red."""
    rng = np.random.default_rng(seed)
    pairs = np.array([rng.choice(players, 2, replace=False) for _ in range(n)])
    m = pd.DataFrame({
        "winner_id": pairs[:, 0], "loser_id": pairs[:, 1], "tourney_date": pd.date_range("2020-01-06", periods=n, freq="W"),
        "tourney_id": [f"T{i}" for i in range(n)], "tourney_name": "Toy", "round_order": 11,
        "surface": rng.choice(["Hard", "Clay", "Grass"], n), "level_source": "main", "best_of": rng.choice([3, 5], n),
        "is_retirement": 0, "is_qualifying": 0, "has_stats": 1, "score": rng.choice(["6-4 6-3", "7-6(5) 3-6 6-2"], n)})
    for o in ("winner", "loser"):
        m[f"{o}_name"], m[f"{o}_hand"] = m[f"{o}_id"].astype(str), "R"
        for c, (lo, hi) in {"rank": (1, 300), "rank_points": (50, 9000), "age": (18, 36), "ht": (170, 200)}.items():
            m[f"{o}_{c}"] = rng.uniform(lo, hi, n)
    ranges = {"elo": (1500, 2100), "elo_surf": (1500, 2000), "trend": (-50, 50), "n": (0, 300), "form": (.2, .8),
              "rest": (1, 30), "layoff": (1, 90), "games14": (0, 60), "h2h": (0, 5), "spw": (.5, .7), "rpw": (.3, .45),
              "ace": (.02, .15), "df": (.02, .06), "fin": (.5, .7), "market": (-150, 150), "market_n": (0, 90)}
    m["market_gap_w"] = np.where(rng.random(n) < .7, rng.uniform(-200, 200, n), np.nan)
    for s in "wl":
        for c, (lo, hi) in ranges.items():
            m[f"{c}_{s}"] = rng.uniform(lo, hi, n)
        m[f"{s}_svpt"] = 80
        for c, v in {"1stWon": 35, "2ndWon": 15, "ace": 6, "df": 3}.items():
            m[f"{s}_{c}"] = rng.integers(v - 3, v + 4, n)
    return m


def _untrained_model(seeds=2):
    """Red con pesos al azar (sin las capas a cero del inicio), suficiente para comprobar sus propiedades."""
    from predictor.model.neural import DEVICE, NeuralModel, SeqNet
    nets = []
    for s in range(seeds):
        torch.manual_seed(s)
        net = SeqNet().to(DEVICE)
        for w in (net.linear.weight, net.duel[-1].weight):
            torch.nn.init.normal_(w, std=0.3)
        nets.append(net.eval())
    return NeuralModel(nets, np.ones(len(NET_FEATURES)), a=0.9)


def test_sequences_only_use_the_past():
    from predictor.model.neural import build_sequences
    W, L = np.array([1, 2, 1, 3]), np.array([2, 3, 3, 1])
    seq, last = build_sequences(W, L, length=2)
    assert (seq[0] == 8).all()                       # primer partido: nadie tiene historial
    assert list(seq[2, 0]) == [0, 8]                 # el jugador 1 solo había jugado el partido 0 (ganó)
    assert list(seq[3, 1]) == [4, 0]                 # del más reciente al más antiguo
    assert list(last[3]) == [6, 5]


def test_neural_inputs_ignore_future_results():
    """Cambiar lo que pasa a partir del partido k no puede alterar las entradas de los partidos hasta k."""
    from predictor.model.neural import prepare
    m, k = _toy_matches(), 40
    other = m.copy()
    late = other.index >= k
    other.loc[late, "score"] = "6-0 6-0"
    other.loc[late, ["w_1stWon", "l_1stWon", "w_ace"]] = 1
    a, b = prepare(m)[0], prepare(other)[0]
    for i in range(k + 1):
        for s in (0, 1):
            np.testing.assert_array_equal(a["tok"][a["seq"][i, s]], b["tok"][b["seq"][i, s]])


def test_neural_is_antisymmetric_and_matches_history():
    """Predecir una pareja suelta da lo mismo que predecirla como partido histórico, y P(A) = 1 - P(B)."""
    from predictor.model.neural import SEQ_LEN, prepare
    m = _toy_matches()
    data, k, _ = prepare(m)
    model, pad = _untrained_model(), len(data["tok"]) - 1
    hist = model.winner_proba(data, np.arange(len(k)))
    assert hist.std() > 0.01
    for i in (0, 25, 59):
        past = []
        for s in (0, 1):
            ix = data["seq"][i, s][data["seq"][i, s] != pad]
            assert len(ix) <= SEQ_LEN
            past.append((data["tok"][ix], data["tday"][ix], data["tsurf"][ix]))
        static, r = np.stack([data["w"][i], data["l"][i]]), m.iloc[i]
        d = data["diffs"][i]
        p = model.pairs_proba(static, past, [0, 1], [1, 0], np.stack([d, -d]), r["surface"], 1, r["best_of"], data["day"][i])
        assert p[0] == pytest.approx(hist[i], abs=1e-5)
        assert p[0] + p[1] == pytest.approx(1.0, abs=1e-6)


def test_score_labels():
    from predictor.model.neural import SCORES, score_labels
    low = {name: first for name, (first, _) in SCORES.items()}

    def labels(score, best_of=3, retired=0, name="Toy"):
        k = pd.DataFrame([{"score": score, "best_of": best_of, "is_retirement": retired, "tourney_name": name}])
        return {c: v + low[c] for c, v in zip(SCORES, score_labels(k)[0]) if v >= 0}

    assert labels("7-6(5) 3-6 6-2") == {"set1": 1, "lost3": 1, "games3": 30, "margin3": 2}
    assert labels("4-6 6-3 6-4 6-4", best_of=5) == {"set1": 0, "lost5": 1, "games5": 39, "margin5": 5}
    assert labels("6-7(4) 6-4 9-7") == {"set1": 0, "lost3": 1, "games3": 36, "margin3": 2}      # el set largo cuenta como 7-6
    assert labels("6-4 3-2", retired=1) == {"set1": 1}                       # solo vale el set que terminó
    assert labels("6-4 4-6 [10-8]") == {"set1": 1}                           # super tie-break
    assert labels("4-2 4-1", name="Next Gen Finals") == {} and labels("W/O") == {}


def test_score_outputs_only_help_to_train():
    """El marcador del partido no puede cambiar quién gana, ni la red mirarlo al predecir."""
    from predictor.model.neural import _forward, _to_device, prepare
    data, k, _ = prepare(_toy_matches())
    model, rows = _untrained_model(1), np.arange(len(k))
    other = data | {"score": np.full_like(data["score"], -1)}
    np.testing.assert_array_equal(model.winner_proba(data, rows), model.winner_proba(other, rows))
    net = model.nets[0].train()
    z, score = _forward(net, _to_device(data, model.scale), torch.as_tensor(rows, device=net.score_base.device), with_score=True)
    assert score.shape == (len(k), len(net.score_base))
    score.sum().backward()
    assert net.linear.weight.grad is None and net.duel[-1].weight.grad is None         # no toca las capas que deciden quién gana


@pytest.mark.parametrize("best_of", [3, 5])
def test_sets_and_games_agree_with_who_wins(best_of):
    """Primer set, sets, hándicap y total salen de la misma cuenta y cambian de lado si se cambian los jugadores."""
    from predictor.model.neural import SCORE_AT, SCORES, N_SCORES
    from predictor.model.scores import combine, forecast
    rng = np.random.default_rng(1)
    scores = rng.random((1, 2, N_SCORES))
    for at in SCORE_AT.values():
        scores[:, :, at] /= scores[:, :, at].sum(2, keepdims=True)
    assert [at.stop - at.start for at in SCORE_AT.values()] == [n for _, n in SCORES.values()]
    p = 0.7
    (set1,), (sets,), (games,), (margin,) = combine([p], scores, best_of)
    assert sets.sum() == pytest.approx(1) and games.sum() == pytest.approx(1) and margin.sum() == pytest.approx(1)
    assert sets[:best_of // 2 + 1].sum() == pytest.approx(p)                                       # quién gana no cambia
    won, lost = scores[0, 0, SCORE_AT["set1"]], scores[0, 1, SCORE_AT["set1"]]
    assert set1 == pytest.approx(p * won[1] + (1 - p) * lost[0])
    other = combine([1 - p], scores[:, ::-1], best_of)
    assert other[0][0] == pytest.approx(1 - set1)
    for x, y in zip((sets, margin), (other[1][0], other[3][0])):
        np.testing.assert_allclose(x, y[::-1])
    np.testing.assert_allclose(games, other[2][0])

    f, low, reach = forecast(p, scores[0], best_of), SCORES[f"games{best_of}"][0], len(margin) // 2
    for line, q in f.handicap:
        assert q == pytest.approx(sum(v for i, v in enumerate(margin) if i - reach + line > 0))
    for line, q in f.total:
        assert q == pytest.approx(sum(v for i, v in enumerate(games) if low + i > line))
    assert len(f.handicap) == len(f.total) == 5 and [k for k, _ in f.sets][0] == f"{best_of // 2 + 1}–0"


def test_live_data_replace_the_old_ones_only_if_every_step_works(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from predictor.data import live
    monkeypatch.setattr(live, "LIVE_DIR", tmp_path / "live")
    monkeypatch.setattr(live, "NEW", tmp_path / "nuevo")
    monkeypatch.setattr(live, "LIVE_WTA", tmp_path / "live_wta")
    monkeypatch.setattr(live, "NEW_WTA", tmp_path / "nuevo_wta")
    (tmp_path / "live").mkdir()
    (tmp_path / "live" / "antes.txt").write_text("sí")
    fails = {("nuevo", "add_features")}

    def run(order, cwd, env, stdout, **_):
        step = order[4].split(".")[-1]
        folder = env["PREDICTOR_WORK_DIR"].removeprefix(str(tmp_path)).strip("/\\")
        assert folder in ("nuevo", "nuevo_wta")                                      # nunca en las tablas con las que se mide
        if step == "data_set":
            print("Partidos: 3\nAVISO: no se ha podido bajar 2027.csv", file=stdout, flush=True)
        return SimpleNamespace(returncode=int((folder, step) in fails))

    monkeypatch.setattr(live.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="add_features"):
        live.update(lambda _: None)
    assert (tmp_path / "live" / "antes.txt").exists()
    fails.clear()
    assert live.update(lambda _: None) == ["no se ha podido bajar 2027.csv"]            # si falta algo, se dice
    assert not (tmp_path / "live" / "antes.txt").exists() and (tmp_path / "live_wta" / "wta.log").exists()
    fails.add(("nuevo_wta", "clean_matches"))                                           # sin los femeninos se sigue, pero se avisa
    os.utime(tmp_path / "live_wta" / "wta.log", (0, 0))
    assert live.update(lambda _: None)[-1] == live.WOMEN_OLD


def test_two_players_never_share_a_ranking():
    from predictor.data.tennismylife import rankings_from_matches
    old = pd.DataFrame({"ranking_date": 20260601, "rank": [1, 2, 3], "player": [10, 20, 30], "points": [900, 800, 700]})
    m = pd.DataFrame({"tourney_date": [20260629, 20261115], "winner_id": [10, 20], "winner_rank": [1, 1], "winner_rank_points": [900, 950],
                      "loser_id": [40, 40], "loser_rank": [5, 4], "loser_rank_points": [500, 550]})
    new = rankings_from_matches(old, m).query("ranking_date == 20261115").set_index("player")["rank"]
    assert new.to_dict() == {20: 1, 10: 2, 30: 3, 40: 4}                  # el 10 era el primero en junio y no ha vuelto a jugar


def test_download_accepts_a_file_with_an_encoding_mark(tmp_path, monkeypatch):
    import io

    from predictor.data import tennismylife as t
    monkeypatch.setattr(t, "DIR", tmp_path)
    monkeypatch.setattr(t.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"\xef\xbb\xbftourney_id,score\n1,6-0\n"))
    assert t.download(2026, 2026) == [] and (tmp_path / "2026.csv").read_bytes().startswith(b"tourney_id")
    monkeypatch.setattr(t, "MAX_AGE_HOURS", -1)
    monkeypatch.setattr(t.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"<html>"))
    assert len(t.download(2026, 2026)) == 3 and (tmp_path / "2026.csv").read_bytes().startswith(b"tourney_id")      # sigue la copia


def test_injured_players_can_be_left_out():
    from types import SimpleNamespace

    from predictor.model.simulate_tournament import days_out, top_players
    pr = SimpleNamespace(day=1000, elo={"gen_r": {1: 2300, 2: 2200, 3: 2100, 4: 2400}, "last_day": {1: 800, 2: 990, 3: 990, 4: 100}},
                         current_elo=lambda p: pr.elo["gen_r"][p])
    assert top_players(pr, 2) == [1, 2] and days_out(pr, 1) == 200                     # el 4 lleva más de un año fuera
    assert top_players(pr, 2, without={1}) == [2, 3]


def test_joined_circuits_do_not_mix():
    """Al unir los partidos masculinos y femeninos, cada partido conserva sus entradas y su historial."""
    from predictor.model.neural import join, prepare
    m = _toy_matches()
    other = m[:45].assign(winner_id=m["winner_id"][:45] + 1, score="6-0 6-0")
    a, b = prepare(m)[0], prepare(other, wta=True)[0]
    both, model = join(a, b), _untrained_model()
    assert both["ctx"][:len(m), -1].max() == 0 and both["ctx"][len(m):, -1].min() == 1
    for d, rows in ((a, np.arange(len(m))), (b, len(m) + np.arange(len(other)))):
        for i, r in enumerate(rows):
            for c in ("tok", "tday", "tsurf"):
                np.testing.assert_array_equal(both[c][both["seq"][r]], d[c][d["seq"][i]])
        np.testing.assert_allclose(model.winner_proba(both, rows), model.winner_proba(d, np.arange(len(rows))), atol=1e-6)


def test_wta_levels_and_impossible_stats():
    from predictor.data import wta
    good = {"ace": 3, "df": 2, "svpt": 60, "1stIn": 40, "1stWon": 30, "2ndWon": 10}
    row = {"tourney_id": "x", "score": "6-4 6-4", "round": "R32", "file": "qual_itf", "winner_seed": "7", "tourney_level": "15"}
    row |= {f"{s}_{c}": v for s in "wl" for c, v in good.items()}
    m = wta.convert(pd.DataFrame([row, row | {"tourney_level": "PM", "file": "main"}, row | {"tourney_level": "100.0", "w_svpt": 1957},
                                  row | {"tourney_level": "G", "round": "Q1", "l_df": np.nan}, row | {"round": "Q4"}]))
    assert m["level_source"].tolist() == ["futures", "main", "challenger_qual", "challenger_qual"]
    assert m["w_svpt"].notna().tolist() == [True, True, False, False] and m["winner_seed"].tolist() == [7, 7, 7, 7]


def test_find_player_prefers_active_players(capsys):
    """Con solo el apellido, gana quien sigue en el ranking aunque el retirado tenga más partidos."""
    from predictor.model.predict import Predictor
    pr = Predictor.__new__(Predictor)
    names = ["Mischa Zverev", "Alexander Zverev", "Roger Federer"]
    pr.players = pd.DataFrame({"name": names, "key": [n.lower() for n in names], "n_matches": [900, 800, 1500]}, index=[1, 2, 3])
    pr.rank = {2: 3}
    assert pr.find_player("Zverev") == 2 and "ambiguo" in capsys.readouterr().out
    assert pr.find_player("Mischa Zverev") == 1 and pr.find_player("federer") == 3


def test_neural_save_and_load(tmp_path, monkeypatch):
    from predictor.model import neural
    monkeypatch.setattr(neural, "MODELS_DIR", tmp_path)
    data, k, _ = neural.prepare(_toy_matches())
    model = _untrained_model()
    model.save("x")
    again = neural.NeuralModel.load("x")
    np.testing.assert_allclose(again.winner_proba(data, np.arange(len(k))), model.winner_proba(data, np.arange(len(k))))


# ---------------- evaluación ----------------
def test_reserve_stays_closed_unless_asked():
    from predictor.common import RESERVE_START, close_reserve
    from predictor.model.evaluate import yearly_rows
    day = pd.Timestamp(RESERVE_START)
    df = pd.DataFrame({"tourney_date": [day - pd.Timedelta(days=1), day, day + pd.Timedelta(days=30)], "is_retirement": 0})
    assert len(close_reserve(df, "tourney_date")) == 1
    assert len(close_reserve(df, "tourney_date", open_reserve="sí")) == 1      # solo vale True, no cualquier valor
    assert len(close_reserve(df, "tourney_date", open_reserve=True)) == 3
    assert list(yearly_rows(df, day.year)[1]) == [0]


def test_yearly_rows_train_on_the_past_and_keep_retirements():
    from predictor.model.evaluate import yearly_rows
    k = pd.DataFrame({"tourney_date": pd.to_datetime(["2013-05-01", "2014-05-01", "2014-06-01", "2015-01-05", "2015-02-01", "2016-01-01"]),
                      "is_retirement": [0, 1, 0, 0, 1, 0]})
    train, test = yearly_rows(k, 2015)
    assert list(train) == [0, 2] and list(test) == [3, 4]


def test_paired_interval_accounts_for_tournaments():
    from predictor.model.evaluate import paired
    x = np.random.default_rng(0).normal(0.1, 1, 400)
    mean, half = paired(x)
    assert mean == pytest.approx(x.mean()) and half == pytest.approx(1.96 * x.std(ddof=1) / 20)
    same, wide = paired(np.repeat(x, 4), np.repeat(np.arange(400), 4))     # 4 copias no son 4 veces más información
    assert same == pytest.approx(mean) and wide == pytest.approx(half, rel=0.01)


def test_calibration_only_looks_back():
    from predictor.model.evaluate import calibrate_forward
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"year": np.repeat([2015, 2016, 2017], 300), "logistic": rng.uniform(.2, .95, 900),
                      "neural": rng.uniform(.2, .95, 900)})
    other = d.copy()
    other.loc[other["year"] == 2017, ["logistic", "neural"]] = 0.9
    a, b = calibrate_forward(d), calibrate_forward(other)
    np.testing.assert_array_equal(a[a["year"] < 2017], b[b["year"] < 2017])
    np.testing.assert_array_equal(a.loc[a["year"] == 2015, "neural"], d.loc[d["year"] == 2015, "neural"])


def test_accuracy_counts_even_odds_as_half():
    assert accuracy([1, 0, 1, 0], [0.5, 0.5, 0.8, 0.7]) == 0.5
    assert accuracy([1, 1], [0.5, 0.5]) == accuracy([0, 0], [0.5, 0.5]) == 0.5


def test_odds_only_match_main_tour():
    """Los mismos jugadores en un Challenger y, días después, en un torneo con cuota no son el mismo partido."""
    from predictor.markets.compare_odds import match_with_odds, player_key
    players = pd.DataFrame({"player_id": [1, 2], "name_first": ["Ana", "Luz"], "name_last": ["Uno", "Dos"]})
    d = pd.DataFrame({"player_A_id": [1, 1], "player_B_id": [2, 2], "target": [1, 1], "level_source": ["challenger_qual", "main"],
                      "match_date": pd.to_datetime(["2025-06-02", "2025-06-09"])})
    o = pd.DataFrame({"k1": [player_key("Ana", "Uno")], "k2": [player_key("Luz", "Dos")], "Date": pd.to_datetime(["2025-06-11"]),
                      "p1_book": [0.6], "Odd_1": [1.6], "Odd_2": [2.4], "p1_won": [1]})
    assert list(match_with_odds(d, o, players)[0]["level_source"]) == ["main"]
    assert len(match_with_odds(d[:1], o, players)[0]) == 0


# ---------------- TennisMyLife ----------------
def _two_sources():
    """Tres partidos comunes a las dos fuentes y otros dos posteriores que solo están en la nueva."""
    players = pd.DataFrame([(1, "Ana", "Uno", "19950101"), (2, "Luz", "Dos", "19960101"), (3, "Eva", "Tres", "19970101"),
                            (4, "Sol", "Cuatro", "19980101")], columns=["player_id", "name_first", "name_last", "dob"])
    age = {"A": 30.0, "B": 29.0, "C": 28.0, "D": 27.09, "ZZ": 18.0}
    names = {"A": "Ana Uno", "B": "Luz Dos", "C": "E. Tres", "D": "Sol Cuatro", "ZZ": "Nueva Jugadora"}
    code = {"A": 1, "B": 2, "C": 3, "D": 4}
    rows = [("2025-10", "SF", "A", "B", "6-1 6-2", "2025-01-06"), ("2025-20", "SF", "A", "C", "6-3 6-2", "2025-01-13"),
            ("2025-30", "F", "B", "A", "7-5 7-5", "2025-01-20"), ("2025-40", "SF", "D", "A", "6-0 6-0", "2025-02-03"),
            ("2025-40", "F", "D", "ZZ", "6-4 6-0", "2025-02-05")]
    t = pd.DataFrame(rows, columns=["key", "round", "winner_id", "loser_id", "score", "match_date"])
    t["match_date"] = pd.to_datetime(t["match_date"])
    t["start"], t["kind"], t["tourney_level"], t["tourney_name"] = t.groupby("key")["match_date"].transform("min"), "main", "250", "X"
    for s in ("winner", "loser"):
        t[f"{s}_name"], t[f"{s}_age"] = t[f"{s}_id"].map(names), t[f"{s}_id"].map(age)
        t[f"{s}_ht"], t[f"{s}_hand"], t[f"{s}_ioc"] = 199.0, "R", "ESP"
    base = t[:3].assign(tourney_id=t["key"], tourney_date=t["start"].dt.strftime("%Y%m%d").astype(int), winner_ht=170.0, loser_ht=np.nan)
    base["winner_id"], base["loser_id"] = base["winner_id"].map(code), base["loser_id"].map(code)
    return t, base, players


def test_tennismylife_player_ids():
    from predictor.data.tennismylife import NEW_ID, map_players, new_id
    ids = map_players(*_two_sources())["player_id"]
    assert ids[["A", "B", "C", "D"]].tolist() == [1, 2, 3, 4]
    assert ids["ZZ"] == new_id("ZZ") > NEW_ID


def test_tennismylife_only_adds_later_tournaments(monkeypatch, tmp_path):
    from predictor.data import tennismylife as T
    t, base, players = _two_sources()
    (tmp_path / "2025.csv").write_text("x")
    monkeypatch.setattr(T, "DIR", tmp_path)
    monkeypatch.setattr(T, "load", lambda first, last: t)
    out, _ = T.extend(base, players)
    assert len(out) == 5 and out[:3]["score"].tolist() == base["score"].tolist()
    new = out[3:]
    assert set(new["tourney_level"]) == {"A"} and set(new["tourney_date"]) == {20250203}     # inicio del torneo, no día del partido
    # altura: la que ya constaba; la de la fuente nueva, solo si la jugadora es nueva
    assert new["loser_ht"].iloc[0] == 170.0 and new["loser_ht"].iloc[1] == 199.0


# ---------------- mercado ----------------
@pytest.mark.parametrize("method", ["proportional", "power", "shin"])
def test_remove_margin(method):
    from predictor.markets.market_analysis import remove_margin
    a, b = np.array([1.90, 1.25, 1.01, 8.0]), np.array([1.90, 4.00, 26.0, 1.08])
    p = remove_margin(a, b, method)
    assert p[0] == pytest.approx(0.5)
    np.testing.assert_allclose(p + remove_margin(b, a, method), 1)
    fair = remove_margin(1 / np.array([.3, .8]), 1 / np.array([.7, .2]), method)      # sin margen, nada que quitar
    np.testing.assert_allclose(fair, [.3, .8], atol=1e-6)
    if method != "proportional":      # al favorito se le resta menos margen
        assert p[1] > remove_margin(a, b, "proportional")[1]
    if method == "shin":              # el que se usa si no se dice otra cosa
        np.testing.assert_array_equal(p, remove_margin(a, b))


def test_two_stage_weights():
    """Si la cuota ya lo sabe todo, el modelo no pesa; si el modelo sabe algo más, sí y mejora el log-loss."""
    from predictor.markets.market_analysis import fit_weights, two_stage
    rng = np.random.default_rng(0)
    z, extra = rng.normal(0, 1, 40000), rng.normal(0, 0.7, 40000)
    s = lambda x: 1 / (1 + np.exp(-x))
    y = (rng.random(40000) < s(z)).astype(int)
    w, h = fit_weights([s(z), s(z + extra)], y)
    assert abs(w[0] - 1) < 2 * h[0] and abs(w[1]) < 2 * h[1]
    d = pd.DataFrame({"p_book": s(z), "p_model": s(z + extra), "target": (rng.random(40000) < s(z + extra)).astype(int)})
    _, alone, both, (gain, half) = two_stage(d[:20000], d[20000:])
    assert gain > half > 0 and both < alone


def test_profits_and_bets_needed():
    from predictor.markets.market_analysis import bets_needed, profits
    d = pd.DataFrame({"odd_A": [2.0, 3.0], "odd_B": [1.8, 1.4], "target": [1, 0]})
    assert profits([True, True], [False, True], d) == pytest.approx([1.0, -1.0, 0.4])
    assert bets_needed(0.05) == pytest.approx(2800, rel=0.01)


def test_futures_debut_and_weight():
    """Quien debuta en un Futures empieza con menos Elo, y ese partido mueve menos el Elo."""
    from predictor.data.compute_elo import PARAMS, run_elo
    m = _toy_matches(2).assign(winner_id=[1, 1], loser_id=[2, 3], score="6-4 6-4", best_of=3)
    out, state = run_elo(m.assign(level_source=["futures", "main"]))
    assert out["elo_w"][0] == out["elo_l"][0] == PARAMS["futures_start"] and out["elo_l"][1] == 1500
    plain, _ = run_elo(m)
    gain = lambda o: o["elo_w"][1] - o["elo_w"][0]
    assert gain(out) == pytest.approx(PARAMS["futures_weight"] * gain(plain)) and state["first"] == {1: 1300.0, 2: 1300.0, 3: 1500.0}


def test_women_prices_reach_only_their_network(tmp_path, monkeypatch):
    """Las cuotas pasadas de las jugadoras ayudan a la red femenina y no a la masculina (T-05): hay que pedirlas."""
    from predictor.model import neural
    m = _toy_matches()
    m.to_csv(tmp_path / "wta.csv", index=False)
    monkeypatch.setattr(neural, "WTA_SERVE", tmp_path / "wta.csv")
    (men, k, _), (both, _, _) = neural.prepare_training(m), neural.prepare_training(m, women_prices=True)
    wta, half = k["is_wta"].to_numpy(), 2 * len(m)
    gap = [c for c in range(men["tok"].shape[1]) if not np.array_equal(men["tok"][:, c], both["tok"][:, c])]
    assert len(gap) == 2 and (men["tok"][half:, gap] == 0).all() and (both["tok"][half:, gap] != 0).any()
    np.testing.assert_array_equal(men["tok"][:half], both["tok"][:half])                   # los hombres no cambian
    for c in ("w", "l", "diffs"):
        np.testing.assert_array_equal(men[c][~wta], both[c][~wta])
        assert (men[c][wta] != both[c][wta]).any()


@pytest.mark.parametrize("folder, live, wta", [("live", True, False), ("live_nuevo", True, False), ("live_wta", True, True),
                                               ("live_wta_nuevo", True, True), ("wta", False, True), ("tables", False, False)])
def test_prices_of_each_folder(folder, live, wta, monkeypatch):
    """Cada circuito usa sus cuotas, y Kalshi solo al poner los datos al día."""
    from importlib.util import module_from_spec, spec_from_file_location

    from predictor import common
    from predictor.data import market_level
    monkeypatch.setattr(common, "WORK_DIR", f"C:/datos/{folder}")
    spec = spec_from_file_location("market_level_de_prueba", market_level.__file__)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert (mod.LIVE, mod.WTA) == (live, wta)
