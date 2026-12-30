"""
Registro de apuestas EN PAPEL: apunta qué se habría apostado y a qué precio. No apuesta dinero ni se conecta a ninguna casa.

  python -m predictor.betting.paper add "Sinner" "Alcaraz" --odds 1.85 --where "Casa X" --start "2027-01-05 15:00" --surface Hard
  python -m predictor.betting.paper show        # lo apuntado
  python -m predictor.betting.paper verify      # comprueba que nadie lo ha cambiado
  python -m predictor.betting.paper settle 7 --result won --close 1.75 2.15    # a mano, solo si paper_report.py no encuentra el partido

La apuesta es siempre por el primer jugador. La probabilidad la da la red en ese momento, no se escribe a mano. Los avisos de la
pantalla «Cuotas» se apuntan solos (overpay.py).

Solo se puede añadir. Cada fila guarda una huella calculada con sus datos y con la huella de la fila anterior, así que
cambiar, borrar o colar una fila rompe la cadena. Además, las huellas se copian en paper/bets.seal.csv, que se sube a GitHub
(no contiene precios): así se nota también si se quitan las últimas filas o se rehace el registro entero.

Salida : paper/bets.db (el registro) y paper/bets.seal.csv (las huellas)
"""
import argparse
import hashlib
import json
import sqlite3
import subprocess
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from predictor.common import MODELS_DIR, ROOT

DB = ROOT / "paper" / "bets.db"
BET_FIELDS = {"pick", "rival", "start", "where", "odds", "p", "stake", "model"}
MAX_DATA_AGE = 14             # días entre el último dato y el partido a partir de los que se avisa

SCHEMA = """
CREATE TABLE IF NOT EXISTS log (id INTEGER PRIMARY KEY, time TEXT NOT NULL, kind TEXT NOT NULL, data TEXT NOT NULL, hash TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS no_update BEFORE UPDATE ON log BEGIN SELECT RAISE(ABORT, 'el registro no se puede modificar'); END;
CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON log BEGIN SELECT RAISE(ABORT, 'el registro no se puede borrar'); END;
CREATE TRIGGER IF NOT EXISTS only_next BEFORE INSERT ON log WHEN NEW.id IS NOT (SELECT COALESCE(MAX(id), 0) + 1 FROM log)
BEGIN SELECT RAISE(ABORT, 'solo se puede añadir al final'); END;
"""


def digest(previous, number, time, kind, data):
    return hashlib.sha256(json.dumps([previous, number, time, kind, data], ensure_ascii=False).encode()).hexdigest()


def utc_now():
    return datetime.now(timezone.utc)


class Ledger:
    """Registro al que solo se puede añadir. `append` se niega a escribir si lo anterior está alterado."""

    def __init__(self, path=DB):
        self.path = Path(path)
        self.seal = self.path.with_suffix(".seal.csv")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._open()) as con:
            con.executescript(SCHEMA)

    def _open(self):
        return sqlite3.connect(self.path, timeout=30, isolation_level=None)

    @staticmethod
    def _rows(con):
        return con.execute("SELECT id, time, kind, data, hash FROM log ORDER BY id").fetchall()

    def _seals(self):
        return self.seal.read_text(encoding="utf-8").splitlines()[1:] if self.seal.exists() else []

    def _problems(self, rows):
        out, previous, before = [], "", ""
        for n, (i, time, kind, data, mark) in enumerate(rows, 1):
            if i != n:
                out.append(f"falta o sobra una fila antes de la {i}")
                break
            if mark != digest(previous, i, time, kind, data):
                out.append(f"la fila {i} o su orden ha cambiado")
                break
            if time < before:
                out.append(f"la fila {i} es anterior a la que tiene delante")
            previous, before = mark, time
        seals = self._seals()
        if len(seals) > len(rows):
            out.append(f"faltan filas al final: hay {len(rows)} y {len(seals)} huellas en {self.seal.name}")
        for r, s in zip(rows, seals):
            if s != f"{r[0]},{r[4]}":
                out.append(f"la fila {r[0]} no coincide con su huella en {self.seal.name}")
                break
        return out

    def verify(self):
        """Lista de problemas. Vacía si nadie ha tocado el registro."""
        with closing(self._open()) as con:
            return self._problems(self._rows(con))

    def append(self, kind, data, now=None):
        """Añade una fila y devuelve su número."""
        with closing(self._open()) as con:
            con.execute("BEGIN IMMEDIATE")              # un solo proceso a la vez; si algo falla, no se escribe nada
            now = now or utc_now()                      # la hora, una vez que toca el turno
            if kind == "bet":
                check_bet(data, now)
            rows = self._rows(con)
            if kind == "settle":
                check_settle(data, rows, now)
            if kind == "results":
                check_results(data, rows, now)
            problems = self._problems(rows)
            if problems:
                raise ValueError("El registro está alterado y no se escribe en él: " + "; ".join(problems))
            time, text = now.isoformat(timespec="seconds"), json.dumps(data, ensure_ascii=False, sort_keys=True)
            if rows and time < rows[-1][1]:
                raise ValueError("El reloj del ordenador va por detrás de la última fila del registro")
            if kind == "bet" and any(k == "bet" and same_bet(json.loads(d), data) for _, _, k, d, _ in rows):
                raise ValueError("Esa apuesta ya está apuntada")
            mark = digest(rows[-1][4] if rows else "", len(rows) + 1, time, kind, text)
            con.execute("INSERT INTO log VALUES (?, ?, ?, ?, ?)", (len(rows) + 1, time, kind, text, mark))
            con.execute("COMMIT")
            self._stamp(con)
        return len(rows) + 1

    def _stamp(self, con):
        """Copia las huellas que falten. Va después de guardar la fila: si se corta aquí, se copian la próxima vez."""
        con.execute("BEGIN IMMEDIATE")
        rows, new = self._rows(con), not self.seal.exists()
        with open(self.seal, "a", encoding="utf-8", newline="\n") as fh:
            if new:
                fh.write("row,sha256\n")
            fh.writelines(f"{r[0]},{r[4]}\n" for r in rows[len(self._seals()):])
        con.execute("COMMIT")

    def read(self, kind=None):
        """Las filas como tabla, con una columna por dato."""
        with closing(self._open()) as con:
            rows = [{"row": i, "time": t, "kind": k, **json.loads(d)} for i, t, k, d, _ in self._rows(con)]
        return pd.DataFrame([r for r in rows if kind in (None, r["kind"])])


def check_bet(bet, now):
    """Una apuesta en papel solo vale si se apunta completa y antes de que empiece el partido."""
    if missing := BET_FIELDS - set(bet):
        raise ValueError(f"A la apuesta le falta: {', '.join(sorted(missing))}")
    start = datetime.fromisoformat(bet["start"])
    if start.tzinfo is None:
        raise ValueError("La hora de inicio tiene que llevar zona horaria")
    if start <= now:
        raise ValueError("El partido ya ha empezado: no se puede apuntar")
    if not (bet["odds"] > 1 and 0 < bet["p"] < 1 and bet["stake"] > 0):
        raise ValueError("La cuota tiene que ser mayor que 1, la probabilidad estar entre 0 y 1 y la cantidad ser positiva")


def check_settle(data, rows, now):
    """El resultado y el cierre de una apuesta se apuntan una sola vez y con el partido ya empezado."""
    bet = next((json.loads(d) for i, _, kind, d, _ in rows if i == data["bet"] and kind == "bet"), None)
    if bet is None:
        raise ValueError(f"En la fila {data['bet']} no hay ninguna apuesta")
    if any(kind == "settle" and json.loads(d)["bet"] == data["bet"] for _, _, kind, d, _ in rows):
        raise ValueError(f"La apuesta de la fila {data['bet']} ya está cerrada")
    if datetime.fromisoformat(data["start"]) > now:
        raise ValueError("El partido todavía no ha empezado")


def check_results(data, rows, now):
    """El resultado de un pronóstico se apunta una sola vez y con el partido ya empezado."""
    games = lambda want: (g for _, _, kind, d, _ in rows if kind == want for g in json.loads(d)["games"])
    start, done = {}, {g["fixture"] for g in games("results")}
    for g in games("forecasts"):
        start.setdefault(g["fixture"], g["start"])
    for g in data["games"]:
        if g["fixture"] not in start:
            raise ValueError(f"No hay ningún pronóstico del partido {g['fixture']}")
        if g["fixture"] in done:
            raise ValueError(f"El partido {g['fixture']} ya tiene resultado")
        if datetime.fromisoformat(start[g["fixture"]]) > now:
            raise ValueError(f"El partido {g['fixture']} todavía no ha empezado")
        done.add(g["fixture"])


def same_bet(a, b):
    """El mismo partido en el mismo sitio, aunque se apueste por el otro jugador."""
    return {a["pick"], a["rival"]} == {b["pick"], b["rival"]} and a["start"][:10] == b["start"][:10] and a["where"] == b["where"]


def model_version(predictor):
    """Con qué se predijo: huella del archivo del modelo, versión del código y hasta cuándo llegan los datos."""
    network = "neural_wta.pt" if getattr(predictor, "wta", False) else "neural_final.pt"
    file = MODELS_DIR / (network if predictor.neural is not None else "best_model.joblib")
    try:
        code = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        code = "?"
    return {"file": file.name, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()[:16], "code": code,
            "data_until": str(predictor.data_end.date())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=DB, help="otro registro, por ejemplo para practicar")
    sub = ap.add_subparsers(dest="action", required=True)
    add = sub.add_parser("add", help="apuntar una apuesta en papel por el primer jugador")
    add.add_argument("pick")
    add.add_argument("rival")
    add.add_argument("--odds", type=float, required=True, help="cuota decimal, por ejemplo 1.85")
    add.add_argument("--where", required=True, help="dónde se ha visto ese precio")
    add.add_argument("--start", required=True, help="inicio del partido, hora de este ordenador: AAAA-MM-DD HH:MM")
    add.add_argument("--surface", required=True, choices=["Hard", "Clay", "Grass", "Carpet"])
    add.add_argument("--best-of", type=int, default=3, choices=[3, 5])
    add.add_argument("--challenger", action="store_true")
    add.add_argument("--stake", type=float, help="unidades (por defecto, las que calcula staking.py con un capital ficticio de 100)")
    settle = sub.add_parser("settle", help="cerrar una apuesta a mano")
    settle.add_argument("row", type=int, help="fila de la apuesta")
    settle.add_argument("--result", required=True, choices=["won", "lost", "void"], help="ganada, perdida o anulada (se devuelve)")
    settle.add_argument("--close", nargs=2, type=float, metavar=("CUOTA", "CUOTA_RIVAL"), help="cuotas justo antes de empezar")
    sub.add_parser("show", help="ver lo apuntado")
    sub.add_parser("verify", help="comprobar que nadie lo ha cambiado")
    args = ap.parse_args()
    ledger = Ledger(args.file)

    if args.action == "add":
        from predictor.common import newest
        from predictor.model.predict import Predictor
        from predictor.betting.staking import next_stake
        start = datetime.fromisoformat(args.start).astimezone(timezone.utc)
        pr = Predictor(date=str(start.date()), folder=newest())
        a, b = pr.find_player(args.pick), pr.find_player(args.rival)
        p = float(pr.pairs_proba([(a, b)], args.surface, args.best_of, is_main=0 if args.challenger else 1)[0])
        stake = args.stake if args.stake is not None else next_stake(ledger, p, args.odds, start)
        if args.stake is None and not stake:
            raise SystemExit(f"No se apunta: la red le da {p:.1%} y a {args.odds:.2f} no hay valor, o ya se ha llegado al tope de ese día. "
                             "Para apuntarla igualmente, indica --stake")
        bet = {"pick": pr.name(a), "rival": pr.name(b), "start": start.isoformat(timespec="minutes"), "where": args.where,
               "odds": args.odds, "p": round(p, 4), "stake": stake, "surface": args.surface, "best_of": args.best_of,
               "main": not args.challenger, "model": model_version(pr)}
        try:
            row = ledger.append("bet", bet)
        except ValueError as e:
            raise SystemExit(str(e)) from None
        print(f"Apuntada en la fila {row}: {stake:g} unidades a {bet['pick']} a {args.odds:.2f} | la red le da {p:.1%} | "
              f"valor esperado {p * args.odds - 1:+.1%}")
        if (age := (start.date() - pr.data_end.date()).days) > MAX_DATA_AGE:
            print(f"Aviso: los datos son de hace {age} días. Para apuntar partidos actuales, "
                  "ejecuta antes: python -m predictor.data.live")
    elif args.action == "settle":
        from predictor.markets.compare_odds import remove_margin
        bets = ledger.read("bet")
        bet = bets[bets["row"] == args.row].iloc[0] if len(bets) and (bets["row"] == args.row).any() else None
        if bet is None:
            raise SystemExit(f"En la fila {args.row} no hay ninguna apuesta")
        close = float(remove_margin([args.close[0]], [args.close[1]])[0]) if args.close else None
        paid = {"won": float(bet["odds"]), "lost": 0.0, "void": 1.0}[args.result]
        try:
            ledger.append("settle", {"bet": args.row, "close": close, "paid": paid, "start": bet["start"], "late": False,
                                     "group": bet["start"][:10], "source": "a mano"})
        except ValueError as e:
            raise SystemExit(str(e)) from None
        print(f"Cerrada la apuesta de la fila {args.row}")
    elif args.action == "show":
        d = ledger.read()
        d = d.drop(columns=["model", "surface", "best_of", "main"], errors="ignore")
        print("Todavía no hay nada apuntado" if d.empty else d.to_string(index=False))
    problems = ledger.verify()
    print("Registro intacto" if not problems else "REGISTRO ALTERADO: " + "; ".join(problems))
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
