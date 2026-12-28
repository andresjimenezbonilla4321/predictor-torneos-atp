"""El registro de apuestas en papel: solo se puede añadir y cualquier cambio se nota."""
import json
import random
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest

from common import ROOT
from paper import Ledger, digest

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
    code = ("import sys; from datetime import datetime, timedelta, timezone; from paper import Ledger\n"
            "for i in range(8):\n"
            "    Ledger(sys.argv[1]).append('bet', dict(pick=sys.argv[2] + str(i), rival='r', start='2999-01-01T00:00+00:00', where='w',"
            " odds=2.0, p=0.5, stake=1, model={}))")
    jobs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path / "a.db"), who], cwd=ROOT) for who in "xyz"]
    assert [j.wait(timeout=120) for j in jobs] == [0, 0, 0]
    ledger = Ledger(tmp_path / "a.db")
    assert ledger.verify() == [] and ledger.read()["pick"].nunique() == 24
    assert len(ledger.seal.read_text(encoding="utf-8").splitlines()) == 25
