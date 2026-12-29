"""El registro de apuestas en papel: solo se puede añadir y cualquier cambio se nota."""
import json
import random
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from predictor.betting import paper_report
from predictor.betting.paper import Ledger, digest
from predictor.common import ROOT
from predictor.markets import kalshi

NOW = datetime(2030, 1, 1, tzinfo=timezone.utc)


def _bet(i=0, **changes):
    return {"pick": f"A{i}", "rival": f"B{i}", "start": (NOW + timedelta(days=9, hours=i)).isoformat(), "where": "prueba",
            "odds": 1.9, "p": 0.55, "stake": 1.0, "model": {"sha256": "x"}} | changes


def _filled(path, n):
    ledger = Ledger(path)
    for i in range(n):
        ledger.append("bet", _bet(i), NOW + timedelta(minutes=i))
    return ledger


def _alter(con, rng, n):
    """Un cambio al azar hecho por fuera, quitando antes las protecciones de la base de datos."""
    for name in ("no_update", "no_delete", "only_next"):
        con.execute(f"DROP TRIGGER {name}")
    i, how = rng.randint(1, n), rng.choice(["dato", "columna", "borrar", "final", "orden", "colar"])
    t, kind, data, mark = con.execute("SELECT time, kind, data, hash FROM log WHERE id = ?", (i,)).fetchone()
    if how == "dato":
        d = json.loads(data)
        key = rng.choice(sorted(d))
        d[key] = {"otro": 1} if isinstance(d[key], dict) else d[key] + ("x" if isinstance(d[key], str) else 0.01)
        con.execute("UPDATE log SET data = ? WHERE id = ?", (json.dumps(d, ensure_ascii=False, sort_keys=True), i))
    elif how == "columna":
        column, value = rng.choice([("time", t.replace("2030", "2029")), ("kind", kind + "x"), ("hash", mark[::-1])])
        con.execute(f"UPDATE log SET {column} = ? WHERE id = ?", (value, i))
    elif how == "borrar":
        con.execute("DELETE FROM log WHERE id = ?", (i,))
    elif how == "final":
        con.execute("DELETE FROM log WHERE id > ?", (n - rng.randint(1, n),))
    elif how == "orden":
        j = i % n + 1
        other = con.execute("SELECT time, kind, data, hash FROM log WHERE id = ?", (j,)).fetchone()
        con.execute("UPDATE log SET time = ?, kind = ?, data = ?, hash = ? WHERE id = ?", (*other, i))
        con.execute("UPDATE log SET time = ?, kind = ?, data = ?, hash = ? WHERE id = ?", (t, kind, data, mark, j))
    else:                                      # una fila nueva en medio, con los números corridos
        con.execute("UPDATE log SET id = -id - 1 WHERE id >= ?", (i,))
        con.execute("UPDATE log SET id = -id WHERE id < 0")
        con.execute("INSERT INTO log VALUES (?, ?, ?, ?, ?)", (i, t, kind, data, digest("", i, t, kind, data)))
    return how


def test_every_alteration_is_detected(tmp_path, tries=40, n=12):
    original, rng, seen = _filled(tmp_path / "a.db", n), random.Random(0), set()
    assert original.verify() == [] and len(original.read("bet")) == n
    copy = tmp_path / "b.db"
    for _ in range(tries):
        shutil.copy(original.path, copy)
        shutil.copy(original.seal, tmp_path / "b.seal.csv")
        with closing(sqlite3.connect(copy)) as con:
            how = _alter(con, rng, n)
            con.commit()
        seen.add(how)
        changed = Ledger(copy)
        assert changed.verify(), f"no se ha detectado: {how}"
        with pytest.raises(ValueError, match="alterado"):
            changed.append("bet", _bet(99), NOW + timedelta(days=1))
    assert len(seen) == 6


def test_rewriting_everything_is_detected_by_the_seal(tmp_path):
    """Quien rehace el registro entero con huellas correctas sigue sin coincidir con las que ya se habían copiado."""
    ledger = _filled(tmp_path / "a.db", 5)
    kept = ledger.seal.read_text(encoding="utf-8")
    ledger.path.unlink()
    ledger.seal.unlink()
    for i in range(6):
        ledger = Ledger(tmp_path / "a.db")
        ledger.append("bet", _bet(i, odds=2.5), NOW + timedelta(minutes=i))
    ledger.seal.write_text(kept, encoding="utf-8", newline="\n")
    assert "no coincide con su huella" in ledger.verify()[0]


def test_database_refuses_changes(tmp_path):
    ledger = _filled(tmp_path / "a.db", 3)
    with closing(sqlite3.connect(ledger.path)) as con:
        row = con.execute("SELECT * FROM log WHERE id = 2").fetchone()
        for sql, values in (("UPDATE log SET time = 'x'", ()), ("DELETE FROM log", ()), ("DELETE FROM log WHERE id = 3", ()),
                            ("INSERT OR REPLACE INTO log VALUES (?, ?, ?, ?, ?)", row),
                            ("INSERT INTO log VALUES (9, 't', 'k', 'd', 'h')", ())):
            with pytest.raises(sqlite3.DatabaseError):
                con.execute(sql, values)
    assert ledger.verify() == []


@pytest.mark.parametrize("changes, message", [
    ({"start": NOW.isoformat()}, "ya ha empezado"), ({"start": "2030-02-01T10:00"}, "zona horaria"), ({"odds": 1.0}, "cuota"),
    ({"p": 1.2}, "probabilidad"), ({"stake": 0}, "cantidad"), ({"pick": "B0", "rival": "A0"}, "ya está apuntada")])
def test_bad_bets_are_rejected(tmp_path, changes, message):
    ledger = _filled(tmp_path / "a.db", 1)
    with pytest.raises(ValueError, match=message):
        ledger.append("bet", _bet(0, **changes), NOW + timedelta(hours=1))
    incomplete = _bet(5)
    del incomplete["model"]
    with pytest.raises(ValueError, match="le falta: model"):
        ledger.append("bet", incomplete, NOW + timedelta(hours=1))
    with pytest.raises(ValueError, match="reloj"):
        ledger.append("bet", _bet(5), NOW - timedelta(hours=1))
    assert len(ledger.read()) == 1 and ledger.verify() == []


def test_two_processes_at_once(tmp_path):
    code = ("import sys; from datetime import datetime, timedelta, timezone; from predictor.betting.paper import Ledger\n"
            "for i in range(8):\n"
            "    Ledger(sys.argv[1]).append('bet', dict(pick=sys.argv[2] + str(i), rival='r', start='2999-01-01T00:00+00:00', where='w',"
            " odds=2.0, p=0.5, stake=1, model={}))")
    jobs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path / "a.db"), who], cwd=ROOT) for who in "xyz"]
    assert [j.wait(timeout=120) for j in jobs] == [0, 0, 0]
    ledger = Ledger(tmp_path / "a.db")
    assert ledger.verify() == [] and ledger.read()["pick"].nunique() == 24
    assert len(ledger.seal.read_text(encoding="utf-8").splitlines()) == 25


# ---------------- cierre automático e informe ----------------
def _market(monkeypatch, tmp_path):
    """Cuatro partidos de Kalshi: gana A, gana B, uno que no se jugó (pagó 0,40 a A) y otro sin precios."""
    monkeypatch.setattr(kalshi, "DIR", tmp_path)
    markets, matches, lines = [], [], []
    for n, (a, b, result, paid, prices) in enumerate([
            ("Ana Uno", "Bea Dos", "yes", 1.0, [[300, 50, 52, None, 0], [6, 60.0, 62.0, 61, 9], [3, 90.0, 92.0, 91, 9]]),
            ("Cid Tres", "Dan Cuatro", "no", 0.0, [[40, 30.0, 34.0, None, 0]]),
            ("Eva Cinco", "Fe Seis", "scalar", 0.4, [[40, 39.0, 41.0, None, 0]]), ("Gil Siete", "Hugo Ocho", "yes", 1.0, [])]):
        event = f"KXATPMATCH-{n}"
        for ticker, name, res, value in ((f"{event}-A", a, result, paid),
                                         (f"{event}-B", b, {"yes": "no", "no": "yes"}.get(result, result), 1 - paid)):
            markets.append({"ticker": ticker, "event_ticker": event, "yes_sub_title": name, "open_time": "2030-01-01T00:00:00Z",
                            "close_time": "2030-01-12T00:00:00Z", "result": res, "settlement_value_dollars": value, "volume_fp": 1})
        matches.append({"event_ticker": event, "start": f"2030-01-10T1{n}:00:00Z", "end": None, "round": "Final", "tournament": f"T{n}",
                        "tour": "ATP", "updated": 0})
        lines.append(json.dumps({"event": event, "ticker": f"{event}-A", "start": 0, "prices": prices}, separators=(",", ":")))
    pd.DataFrame(markets).to_csv(tmp_path / "markets.csv.gz", index=False)
    pd.DataFrame(matches).to_csv(tmp_path / "matches.csv.gz", index=False)
    (tmp_path / "prices_atp.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _play(ledger, pick, rival, where="Casa", hour=10, when=NOW, odds=2.0):
    start = datetime(2030, 1, 10, hour, 30, tzinfo=timezone.utc).isoformat()
    return ledger.append("bet", _bet(0, pick=pick, rival=rival, where=where, start=start, odds=odds), when)


def test_bets_close_by_themselves(tmp_path, monkeypatch):
    _market(monkeypatch, tmp_path)
    ledger, before = Ledger(tmp_path / "a.db"), NOW + timedelta(days=5)
    rows = [_play(ledger, "Ana Uno", "Bea Dos"), _play(ledger, "Cid Tres", "Dan Cuatro", hour=11),
            _play(ledger, "D. Cuatro", "C. Tres", "Otra", 11),
            _play(ledger, "Fe Seis", "Eva Cinco", hour=12), _play(ledger, "Fe Seis", "Eva Cinco", "Kalshi", 12),
            _play(ledger, "Gil Siete", "Hugo Ocho", hour=13), _play(ledger, "Nadie", "Ninguno", hour=13)]
    assert paper_report.settle(ledger, offline=True, now=before) == 0            # aún no se han jugado
    late = _play(ledger, "Bea Dos", "Ana Uno", "Tarde", 11, when=datetime(2030, 1, 10, 10, 5, tzinfo=timezone.utc))
    after = datetime(2030, 1, 20, tzinfo=timezone.utc)
    assert paper_report.settle(ledger, offline=True, now=after) == 7
    assert paper_report.settle(ledger, offline=True, now=after) == 0             # no se cierran dos veces

    d = ledger.read("settle").set_index("bet")
    assert d.loc[rows[:5], "close"].tolist() == pytest.approx([0.61, 0.32, 0.68, 0.60, 0.60])       # 5 minutos antes, no después
    assert d.loc[rows[:6], "paid"].tolist() == pytest.approx([2.0, 0.0, 2.0, 1.0, 1.2, 2.0])        # una casa devuelve, Kalshi no
    assert pd.isna(d.at[rows[5], "close"]) and rows[6] not in d.index and d.at[late, "late"]
    x = paper_report.results(ledger).set_index("row")
    assert late not in x.index and x.at[rows[0], "clv"] == pytest.approx(0.22) and x.at[rows[1], "profit"] == -1
    said = []
    paper_report.report(ledger, said.append, after)
    text = "\n".join(said)
    assert "Registro intacto" in text and "1 apuestas de hace más de 4 días" in text and "6 de 1,000" in text


def test_settle_by_hand_only_once(tmp_path):
    ledger, after = _filled(tmp_path / "a.db", 2), NOW + timedelta(days=30)
    done = {"bet": 1, "close": 0.5, "paid": 0.0, "start": _bet(0)["start"], "late": False, "group": "x", "source": "a mano"}
    with pytest.raises(ValueError, match="no ha empezado"):
        ledger.append("settle", done, NOW + timedelta(days=1))
    ledger.append("settle", done, after)
    with pytest.raises(ValueError, match="ya está cerrada"):
        ledger.append("settle", done, after)
    with pytest.raises(ValueError, match="no hay ninguna apuesta"):
        ledger.append("settle", done | {"bet": 3}, after)
    said = []
    paper_report.report(Ledger(tmp_path / "vacio.db"), said.append, after)
    assert "Todavía no hay apuestas cerradas" in said[-1]
