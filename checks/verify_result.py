"""Check the published seven-queens result from its data files alone, without either engine.

    python3 checks/verify_result.py

Reads results/queens7.json (P, D, the cyclotomic exponents of D, the witnesses), results/a_q7_M3360.txt (the
engine's coefficients a(0..3359)) and checks/oeis_A178721.txt, then checks:

  1. D = (1 - x)^15 * prod_{m >= 2} Phi_m^e over the stated exponents (so D(0) = 1), of degree 197.
  2. deg P < deg D, and the power series of P/D equals a(0..3359) term for term.
  3. a(1..20) equal the terms listed in OEIS A178721 (direct counts by others).
  4. a(n) for n <= 9 equal a direct backtracking count (independent of everything else here).
  5. For every factor Phi_m of D, the witness (p, r, v) has Phi_m(r) = 0 mod p and P(r) = v != 0 mod p, so Phi_m
     does not divide P (Lemma 4 of the paper). With 1 this shows P/D is in lowest terms, so the least order of a
     linear recurrence for a(n) is 197 (Lemma 1).

What this does not check: that a(0..3359) are the true counts beyond the directly counted ones. That is the
content of the paper's method and of the two independent engines (cpp/ and python/). Pure Python, exact integers,
no dependencies.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def poly_mul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return out


def poly_divexact(a, b):
    """Exact division a / b of integer polynomials (b monic up to sign); raises if not exact."""
    a = list(a)
    q = [0] * (len(a) - len(b) + 1)
    for k in range(len(q) - 1, -1, -1):
        c, r = divmod(a[k + len(b) - 1], b[-1])
        assert r == 0
        q[k] = c
        for j, y in enumerate(b):
            a[k + j] -= c * y
    assert not any(a), "division not exact"
    return q


def cyclotomic(m, cache={}):
    """Phi_m as an integer coefficient list, from x^m - 1 = prod_{d | m} Phi_d."""
    if m not in cache:
        p = [-1] + [0] * (m - 1) + [1]
        for d in range(1, m):
            if m % d == 0:
                p = poly_divexact(p, cyclotomic(d))
        cache[m] = p
    return cache[m]


def evalmod(p, r, mod):
    v = 0
    for c in reversed(p):
        v = (v * r + c) % mod
    return v


def series(P, D, n):
    """First n coefficients of P/D, with D[0] = +-1."""
    assert D[0] in (1, -1)
    a = []
    for k in range(n):
        s = P[k] if k < len(P) else 0
        for j in range(1, min(k, len(D) - 1) + 1):
            s -= D[j] * a[k - j]
        a.append(s * D[0])  # D[0] = +-1 is its own inverse
    return a


def brute_force(q, n):
    """Placements of q nonattacking queens on an n x n board, by backtracking over rows."""
    count = 0

    def place(row, left, cols, d1, d2):
        nonlocal count
        if left == 0:
            count += 1
            return
        if n - row < left:
            return
        place(row + 1, left, cols, d1, d2)  # no queen in this row
        for c in range(n):
            if not (cols >> c) & 1 and not (d1 >> (row + c)) & 1 and not (d2 >> (row - c + n)) & 1:
                place(row + 1, left - 1, cols | 1 << c, d1 | 1 << (row + c), d2 | 1 << (row - c + n))

    place(0, q, 0, 0, 0)
    return count


def main():
    data = json.loads((ROOT / "results" / "queens7.json").read_text())
    P = [int(x) for x in data["P"]]
    D = [int(x) for x in data["D"]]
    exps = {int(m): e for m, e in data["denominator"].items()}
    a = [int(x) for x in (ROOT / "results" / "a_q7_M3360.txt").read_text().split()]

    # 1. D is the stated product of cyclotomic powers.
    prod = [1]
    for m, e in sorted(exps.items()):
        for _ in range(e):
            prod = poly_mul(prod, [1, -1] if m == 1 else cyclotomic(m))  # (1 - x) = -Phi_1, so that D(0) = 1
    ok1 = prod == D and D[0] == 1
    print(f"1. D = (1-x)^{exps[1]} * prod Phi_m^e over {dict(sorted(exps.items()))}, D(0) = 1: {ok1}; deg D = {len(D) - 1}")

    # 2. Series of P/D equals the engine's coefficients.
    s = series(P, D, len(a))
    ok2 = len(P) < len(D) and s == a
    print(f"2. deg P = {len(P) - 1} < deg D, and P/D gives a(0..{len(a) - 1}) exactly: {ok2}")

    # 3. OEIS A178721 (offset 1).
    text = (ROOT / "checks" / "oeis_A178721.txt").read_text()
    oeis = []
    for line in text.splitlines():
        if re.match(r"%[STU] A178721 ", line):
            oeis += [int(x) for x in line.split(" ", 2)[2].split(",") if x.strip()]
    ok3 = len(oeis) >= 20 and all(a[n] == oeis[n - 1] for n in range(1, len(oeis) + 1))
    print(f"3. a(1..{len(oeis)}) equal OEIS A178721: {ok3}")

    # 4. Direct count.
    bf = [brute_force(7, n) for n in range(10)]
    ok4 = bf == a[:10]
    print(f"4. a(0..9) equal a direct backtracking count {bf}: {ok4}")

    # 5. Witnesses.
    ok5 = True
    for mm, (p, r, v) in sorted(((int(k), w) for k, w in data["witnesses"].items())):
        good = evalmod(cyclotomic(mm), r, p) == 0 and evalmod(P, r, p) == v and v % p != 0
        ok5 &= good
    ok5 &= sorted(int(k) for k in data["witnesses"]) == sorted(exps)
    print(f"5. a witness for every factor Phi_m: Phi_m(r) = 0 and P(r) != 0 mod p: {ok5}")

    allok = ok1 and ok2 and ok3 and ok4 and ok5
    print("ALL CHECKS PASSED: least recurrence order 197" if allok else "SOME CHECK FAILED")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
