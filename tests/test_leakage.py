"""
Fugas de datos: lo que se sabe antes de un partido no puede depender de ese partido, de los de su misma ronda ni de
los posteriores. Se recorre todo el cálculo (Elo, historial, saque y secuencias de la red) con partidos inventados y
se comprueba también que el detector funciona: tiene que fallar con cada una de las fugas de LEAKS.
"""
from functools import lru_cache
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from predictor import common
from predictor.common import round_blocks
from predictor.data.build_model_dataset import PLAYER_COLS
from predictor.data.clean_matches import ROUND_ORDER, sort_matches

PRIOR = {"spw": .63, "rpw": .37, "ace": .08, "df": .035, "fin": .61}
STATS = ["svpt", "1stIn", "1stWon", "2ndWon", "ace", "df"]
PLAYER = ["id", "name", "hand", "rank", "rank_points", "age", "ht"]


@lru_cache(maxsize=1)
def _season():
    """Doce torneos: diez eliminatorias de 8 jugadores y dos con fase de grupos, con parones, retiradas y huecos."""
    rng = np.random.default_rng(3)
    static = {c: rng.uniform(lo, hi, 9) for c, (lo, hi) in
              {"rank": (1, 300), "rank_points": (50, 9000), "age": (18, 36), "ht": (170, 200)}.items()}
    dates = pd.Timestamp("2020-01-06") + pd.to_timedelta([0, 7, 14, 28, 42, 190, 197, 204, 330, 337, 344, 358], unit="D")
    rows = []
    for t, date in enumerate(dates):
        players = list(rng.permutation(9)[:8])
        games = []
        if t in (4, 10):                                   # dos grupos de cuatro: cada jugador juega tres partidos
            for g in (players[:4], players[4:]):
                games += [("RR", g[a], g[b]) for a, b in ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2))]
            players = [players[0], players[1], players[4], players[5]]
        while len(players) > 1:
            name = {8: "QF", 4: "SF", 2: "F"}[len(players)]
            pairs = [(players[i], players[i + 1]) for i in range(0, len(players), 2)]
            pairs = [p if rng.random() < .5 else p[::-1] for p in pairs]
            games += [(name, w, l) for w, l in pairs]
            players = [w for w, _ in pairs]
        surface, best_of = rng.choice(["Hard", "Clay", "Grass"]), int(rng.choice([3, 5]))
        for i, (name, w, l) in enumerate(games):
            r = {"tourney_id": f"T{t:02d}", "tourney_name": f"T{t:02d}", "tourney_date": date, "round": name,
                 "match_num": 300 - i, "best_of": best_of,
                 "surface": surface if t != 7 else np.nan, "level_source": "main" if t % 3 else "challenger", "is_qualifying": 0,
                 "score": rng.choice(["6-4 6-3", "7-6(5) 3-6 6-2", "6-1 6-0"]), "is_retirement": int(rng.random() < .1),
                 "has_stats": int(rng.random() < .8)}
            for side, short, p in (("winner", "w", w), ("loser", "l", l)):
                r |= {f"{side}_id": 100 + p, f"{side}_name": f"J{p}", f"{side}_hand": "L" if p == 4 else "R"}
                r |= {f"{side}_{c}": v[p] for c, v in static.items()}
                r |= {f"{short}_{c}": float(v + rng.integers(-3, 4)) if r["has_stats"] else np.nan
                      for c, v in zip(STATS, (80, 50, 36, 15, 6, 4))}
            rows.append(r)
    m = sort_matches(pd.DataFrame(rows))
    return m.assign(close=np.where(rng.random(len(m)) < .8, rng.uniform(.2, .9, len(m)), np.nan))


def _flip(m, k):
    """El mismo calendario, pero en el partido k gana el otro jugador, con otro marcador y otras estadísticas."""
    m = m.copy()
    pairs = [(f"winner_{c}", f"loser_{c}") for c in PLAYER] + [(f"w_{c}", f"l_{c}") for c in STATS]
    for a, b in pairs:
        va, vb = m.at[k, a], m.at[k, b]
        m[a], m[b] = m[a].astype(object), m[b].astype(object)
        m.at[k, a], m.at[k, b] = vb, va
    m = m.infer_objects()
    m.loc[k, "close"] = .97
    m.loc[k, ["score", "is_retirement", "has_stats"]] = ["6-0 6-0", 1 - m.at[k, "is_retirement"], 1]
    for short in "wl":
        m.loc[k, [f"{short}_{c}" for c in STATS]] = [90., 40., 20., 9., 1., 9.]
    return m


def _known_before(m, mods):
    """Todo lo que ven los modelos antes de cada partido. Primero el jugador de menor id, para que no dependa de quién gana."""
    m = m.copy()
    for run in (mods["compute_elo"].run_elo, mods["add_features"].run_history, mods["market_level"].run_market,
                lambda x: mods["add_serve_stats"].run_serve(x, PRIOR)):
        out, _ = common.without_same_day(m, run)
        for c, v in out.items():
            m[c] = v
    first = (m["winner_id"] < m["loser_id"]).to_numpy()
    raw = [np.where(first, m[cols[s]], m[cols[1 - s]])
           for name, cols in PLAYER_COLS.items() if name not in ("name", "hand") for s in (0, 1)]
    data, _, _ = mods["neural"].prepare(m)
    sign = np.where(first, 1.0, -1.0)[:, None]
    side = np.where(first, 0, 1)
    rows = np.arange(len(m))
    parts = [np.column_stack(raw).astype(float), data["diffs"] * sign, data["ctx"]]
    parts += [np.where(first[:, None], data[a], data[b]) for a, b in (("w", "l"), ("l", "w"))]
    for s in (side, 1 - side):
        ix = data["seq"][rows, s]
        parts += [data["tok"][ix].reshape(len(m), -1), data["tday"][ix], data["tsurf"][ix]]
    return np.hstack(parts)


def _check(mods):
    m = _season()
    base = _known_before(m, mods)
    for block in round_blocks(m):
        end = block[-1] + 1
        np.testing.assert_array_equal(_known_before(m[:end], mods), base[:end], err_msg=f"depende de partidos posteriores al {end - 1}")
        for k in block:
            changed = _known_before(_flip(m, k), mods)
            np.testing.assert_array_equal(changed[:end], base[:end], err_msg=f"el resultado del partido {k} se ve antes de tiempo")
            later = m[end:].index[m.loc[end:, ["winner_id", "loser_id"]].isin(m.loc[k, ["winner_id", "loser_id"]].tolist()).any(axis=1)]
            assert not len(later) or (changed[later[0]] != base[later[0]]).any(), "el cambio no llega a los partidos siguientes"


MODULES = {name: find_spec(f"predictor.{folder}.{name}").origin for folder, name in
           (("data", "compute_elo"), ("data", "add_features"), ("data", "market_level"), ("data", "add_serve_stats"), ("model", "neural"))}


def _module(name, old=None, new=None):
    """El módulo tal cual o, si se indica, con un trozo de su código cambiado."""
    src = Path(MODULES[name]).read_text(encoding="utf-8")
    if old:
        assert src.count(old) == 1, f"el código de {name}.py ha cambiado: actualiza esta fuga de ejemplo"
        src = src.replace(old, new)
    mod = module_from_spec(spec_from_file_location(name, MODULES[name]))
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


def test_nothing_looks_ahead():
    _check({name: _module(name) for name in MODULES})


ONE_BY_ONE = "    for block in [(i,) for i in range(n)]:\n"      # sin agrupar los partidos de una misma ronda
LEAKS = {
    "Elo ya actualizado con el partido": ("compute_elo", "            gen_n[w], gen_n[l] = nw + 1, nl + 1\n",
        "            gen_n[w], gen_n[l] = nw + 1, nl + 1\n            out['elo_w'][i], out['elo_l'][i] = gen_r[w], gen_r[l]\n"),
    "Elo de superficie ya actualizado": ("compute_elo", "                srf_n[(w, s)], srf_n[(l, s)] = snw + 1, snl + 1\n",
        "                srf_n[(w, s)], srf_n[(l, s)] = snw + 1, snl + 1\n                out['elo_surf_w'][i] = srf_r[(w, s)]\n"),
    "partidos de toda la carrera": ("compute_elo", "    last_day = {}  ",
        "    gen_n = pd.Series(np.r_[W, L]).value_counts().to_dict()\n    last_day = {}  "),
    "Elo: otro partido del grupo": ("compute_elo", "    for block in blocks:\n", ONE_BY_ONE),
    "forma con el propio partido": ("add_features", "            results[l].append(0)\n",
        "            results[l].append(0)\n            out['form_w'][i] = np.mean(results[w])\n"),
    "cara a cara con el propio partido": ("add_features", "            h2h[(w, l)] += 1\n",
        "            h2h[(w, l)] += 1\n            out['h2h_w'][i] = h2h[(w, l)]\n"),
    "historial: otro partido del grupo": ("add_features", "    for block in round_blocks(m):\n", ONE_BY_ONE),
    "mercado con la cuota del propio partido": ("market_level", "a[2], surprise, total)\n",
        "a[2], surprise, total)\n                out['market_w'][i] = level(state, W[i], elo_w[i], day[i], ground[i])[0]\n"),
    "mercado: otro partido del grupo": ("market_level", "    for block in round_blocks(m):\n", ONE_BY_ONE),
    "saque del propio partido": ("add_serve_stats", "                hist[L[i]].append(",
        "                out['spw_w'][i] = serve_state(hist[W[i]], prior)[0]\n                hist[L[i]].append("),
    "saque: otro partido del grupo": ("add_serve_stats", "    for block in round_blocks(m):\n", ONE_BY_ONE),
    "secuencia con el propio partido": ("neural", "                past = hist.get(p)\n",
        "                past = hist.get(p, []) + [2 * i + s]\n"),
    "secuencia: otro partido del grupo": ("neural", "m[\"loser_id\"].to_numpy(), round_blocks(m))", "m[\"loser_id\"].to_numpy())"),
}


@pytest.mark.parametrize("leak", LEAKS)
def test_detector_catches(leak):
    name, old, new = LEAKS[leak]
    with pytest.raises(AssertionError, match="depende de partidos posteriores|se ve antes de tiempo"):
        _check({n: _module(n, old, new) if n == name else _module(n) for n in MODULES})


def test_another_tournament_with_the_same_date_is_not_read():
    """Dos torneos que empiezan el mismo día y un jugador en los dos: no se sabe cuál jugó antes, así que ninguno ve al otro."""
    m = _season()
    first, second = m.loc[m["tourney_date"] == m["tourney_date"].iloc[-1]].index[0], len(m) - 1
    extra = m.iloc[[first]].assign(tourney_id="zz", winner_id=m.at[first, "winner_id"], loser_id=999, round="R32", match_num=1)
    m = sort_matches(pd.concat([m, extra], ignore_index=True).drop(columns="round_order"))
    mods = {name: _module(name) for name in MODULES}
    a, b = m.index[m["tourney_id"] != "zz"][-1], m.index[m["tourney_id"] == "zz"][0]
    assert common.second_that_day(m)["w"][b] and not common.second_that_day(m)["l"][b] and second < b
    base = _known_before(m, mods)
    for k in m.index[(m["tourney_date"] == m["tourney_date"].iloc[-1]) & (m["tourney_id"] != "zz")]:
        np.testing.assert_array_equal(_known_before(_flip(m, k), mods)[b], base[b], err_msg="lee otro torneo de la misma fecha")
    np.testing.assert_array_equal(_known_before(_flip(m, b), mods)[: a + 1], base[: a + 1])


def test_round_blocks():
    m = pd.DataFrame({"tourney_date": 1, "tourney_id": list("aaabbb"), "round_order": [3, 3, 11, 11, np.nan, np.nan]})
    assert [list(b) for b in common.round_blocks(m)] == [[0, 1], [2], [3], [4], [5]]


def test_matches_are_sorted_by_date_and_round():
    m = _season()
    shuffled = sort_matches(m.sample(frac=1, random_state=0).drop(columns="round_order"))
    pd.testing.assert_frame_equal(shuffled[m.columns], m)
    assert m["tourney_date"].is_monotonic_increasing
    assert all(g["round"].map(ROUND_ORDER).is_monotonic_increasing for _, g in m.groupby("tourney_id"))
