"""Cuenta los éxitos (peduncle_held) de corridas de run_policy_trials.py y compara con Fisher exacto.

    python scripts/xarm5/analysis/tally_trials.py full_noocc_cut_a4rscdm_s1_30k_1128 'pos8*_cut_a4rscdm_s1_*'
    python scripts/xarm5/analysis/tally_trials.py RUN_A RUN_B --vs RUN_REF --pos 4-15
    python scripts/xarm5/analysis/tally_trials.py RUN_A RUN_B --pairs          # A vs B, C vs D, ...

Cada corrida es una carpeta de --trials (acepta glob); se usa su trials.csv más reciente. Columnas: éxitos/n,
%, y con --pos el mismo conteo solo en esas posiciones (pos_idx, p. ej. 4-15 = sin la fila 1 del robot real).
--vs compara cada corrida con la de referencia; --pairs, de a dos en el orden dado. Salida en tabla markdown.
"""
import argparse
import csv
import glob
import os

from scipy.stats import fisher_exact

TRIALS = os.path.expanduser("~/data/policy_trials")


def latest_csv(run: str, root: str) -> str | None:
    files = sorted(glob.glob(os.path.join(root, run, "*", "trials.csv")))
    return files[-1] if files else None


def count(path: str, pos: set[int] | None) -> tuple[int, int, int, int]:
    rows = list(csv.DictReader(open(path)))
    ok = lambda r: r.get("peduncle_held") in ("1", "True", "true")
    sub = [r for r in rows if pos and int(r["pos_idx"]) in pos]
    return sum(map(ok, rows)), len(rows), sum(map(ok, sub)), len(sub)


def parse_pos(s: str | None) -> set[int] | None:
    if not s:
        return None
    out = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


def fisher(a: tuple[int, int], b: tuple[int, int]) -> float:
    return fisher_exact([[a[0], a[1] - a[0]], [b[0], b[1] - b[0]]])[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--vs", help="corrida de referencia para Fisher")
    ap.add_argument("--pairs", action="store_true", help="Fisher de a pares en el orden dado")
    ap.add_argument("--pos", help="posiciones, p. ej. 4-15 o 0-3,8")
    ap.add_argument("--trials", default=TRIALS)
    a = ap.parse_args()
    pos = parse_pos(a.pos)
    runs = []
    for r in a.runs:
        names = sorted({os.path.basename(p) for p in glob.glob(os.path.join(a.trials, r))}) or [r]
        runs += names
    res = {}
    for r in runs + ([a.vs] if a.vs else []):
        p = latest_csv(r, a.trials)
        res[r] = count(p, pos) if p else None
    head = ["corrida", "éxitos", "%"] + ([f"pos {a.pos}"] if pos else []) + (["p (Fisher)"] if a.vs or a.pairs else [])
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for i, r in enumerate(runs):
        c = res[r]
        if c is None:
            print(f"| {r} | sin trials.csv |")
            continue
        row = [r, f"{c[0]}/{c[1]}", f"{100 * c[0] / max(c[1], 1):.0f}"]
        if pos:
            row.append(f"{c[2]}/{c[3]}")
        ref = res.get(a.vs) if a.vs else (res.get(runs[i - 1]) if a.pairs and i % 2 else None)
        if a.vs or a.pairs:
            row.append(f"{fisher(c[:2], ref[:2]):.3g}" if ref and r != a.vs else "")
        print("| " + " | ".join(row) + " |")
    if a.vs and res.get(a.vs):
        c = res[a.vs]
        print(f"\nreferencia {a.vs}: {c[0]}/{c[1]}" + (f", pos {a.pos} {c[2]}/{c[3]}" if pos else ""))


if __name__ == "__main__":
    main()
