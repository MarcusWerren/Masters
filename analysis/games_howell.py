"""Games-Howell pairwise comparison of per-run accuracy, from the stored run predictions,
as described in the methodology chapter of the dissertation (pairwise statistical comparison).

Usage (from the repository root):
    uv run python analysis/games_howell.py EXP SUB
"""
import sys, math, itertools
from scipy.stats import studentized_range
from results_from_runs import runs, MODELS, metrics

def per_run(e, s):
    return {n: [metrics(p)["acc"] for p in runs(e, s, d)] for d, n in MODELS}

def gh(a, b, k):
    na, nb = len(a), len(b)
    ma, mb = sum(a) / na, sum(b) / nb
    va = sum((x - ma) ** 2 for x in a) / (na - 1); vb = sum((x - mb) ** 2 for x in b) / (nb - 1)
    se = math.sqrt(va / na + vb / nb)
    t = (ma - mb) / se if se else float("inf")
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)) if se else float("inf")
    p = studentized_range.sf(abs(t) * math.sqrt(2), k, df) if se else 0.0
    sp = math.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    g = (ma - mb) / sp * (1 - 3 / (4 * (na + nb) - 9)) if sp else float("inf")
    return ma - mb, p, g

if __name__ == "__main__":
    e, s = int(sys.argv[1]), int(sys.argv[2])
    r = per_run(e, s)
    for a, b in itertools.combinations(r, 2):
        d, p, g = gh(r[a], r[b], len(r))
        print(f"{a:12s} {b:12s} diff={d:+7.2f} p={p:.4f} g={g:+.2f}")

def appendix_rows(e, s):
    """Rows in the layout of the appendix pairwise tables (means as fractions)."""
    r = per_run(e, s)
    names = sorted(r, key=lambda n: (n == "MLP", n))
    out = []
    for a, b in itertools.combinations(names, 2):
        A = [x / 100 for x in r[a]]; B = [x / 100 for x in r[b]]
        na, nb = len(A), len(B); ma, mb = sum(A) / na, sum(B) / nb
        va = sum((x - ma) ** 2 for x in A) / (na - 1); vb = sum((x - mb) ** 2 for x in B) / (nb - 1)
        se = math.sqrt(va / na + vb / nb)
        t = (ma - mb) / se
        df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
        _, p, g = gh(r[a], r[b], len(r))
        out.append(f"{a} & {b} & {ma:.2f} & {mb:.2f} & {ma-mb:.2f} & {se:.2f} & {t:.2f} & {df:.2f} & {p:.4f} & {g:.2f} \\\\")
    return out
