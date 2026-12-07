"""Cross-check our exact q=7 coefficients against OEIS A178721 (Kotesovec).

Usage:
    python3 check_q7_vs_oeis.py                 # check the OEIS entry is self-consistent
    python3 check_q7_vs_oeis.py a_q7_M450.txt   # also check our coefficients against it
    python3 check_q7_vs_oeis.py --selftest      # run the checker on synthetic data

Our coefficient file (written by route_b_cpp_v3) has one integer per line: a(0), a(1), ..., a(M-1).
The OEIS entry is saved locally as oeis_A178721.txt (public data, offset 1).

Checks:
  1. OEIS internal consistency: the listed denominator is a product of cyclotomic polynomials,
     has degree 197, and expands to exactly 1 - sum c_i x^i for the listed recurrence.
  2. Our a(0..20) equal the OEIS terms (independent of our brute-force check, which stops at n=9).
  3. P = D * A mod x^M: where Kotesovec's recurrence starts holding on our terms, and on how many.
  4. Independent reduction in exact Python integers: which cyclotomic factors of D divide P, and the
     reduced denominator degree. This repeats the C++ engine's final step without sharing its code.

Pure Python, exact integer arithmetic, no dependencies.
"""

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OEIS_FILE = HERE / "oeis_A178721.txt"


# ---------- polynomial helpers (lists of ints, index = degree) ----------

def trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def mul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return trim(out)


def divmod_monic(p, d):
    """Divide p by monic d; return (quotient, remainder)."""
    p = list(p)
    n = len(d) - 1
    if len(p) - 1 < n:
        return [0], trim(p)
    q = [0] * (len(p) - n)
    for k in range(len(p) - 1, n - 1, -1):
        c = p[k]
        if c:
            q[k - n] = c
            for i in range(n + 1):
                p[k - n + i] -= c * d[i]
    return trim(q), trim(p[:n] if n else [0])


_cyc_cache = {}


def cyclotomic(m):
    if m not in _cyc_cache:
        num = [-1] + [0] * (m - 1) + [1]  # x^m - 1
        for k in range(1, m):
            if m % k == 0:
                num, r = divmod_monic(num, cyclotomic(k))
                assert r == [0]
        _cyc_cache[m] = num
    return _cyc_cache[m]


def parse_poly(s):
    """Parse a polynomial in x like 'x^4-x^3+x^2-x+1' into a coefficient list."""
    s = s.replace(" ", "")
    if s[0] not in "+-":
        s = "+" + s
    coeffs = {}
    for sign, coef, var, exp in re.findall(r"([+-])(\d*)(x?)(?:\^(\d+))?", s):
        if not coef and not var:
            continue
        c = int(coef) if coef else 1
        e = (int(exp) if exp else 1) if var else 0
        coeffs[e] = coeffs.get(e, 0) + (c if sign == "+" else -c)
    deg = max(coeffs)
    return trim([coeffs.get(i, 0) for i in range(deg + 1)])


# ---------- OEIS entry ----------

def load_oeis():
    text = OEIS_FILE.read_text()
    terms = []
    for tag in ("%S", "%T", "%U"):
        for line in text.splitlines():
            if line.startswith(tag + " A178721 "):
                terms += [int(t) for t in line.split(" ", 2)[2].strip().strip(",").split(",") if t]
    den_line = next(l for l in text.splitlines() if "Denominator of G.f.:" in l)
    rec_line = next(l for l in text.splitlines() if "Recurrence: a(n) =" in l)

    factors = []
    for poly, exp in re.findall(r"\(([^()]*)\)\^(\d+)", den_line.split(":", 1)[1]):
        factors.append((parse_poly(poly), int(exp)))

    rhs = rec_line.split("=", 1)[1].strip().rstrip(".")
    rec = {}
    for sign, coef, lag in re.findall(r"([+-]?)\s*(\d*)a\(n-\s*(\d+)\)", rhs):
        c = int(coef) if coef else 1
        rec[int(lag)] = -c if sign == "-" else c
    return terms, factors, rec  # terms are a(1), a(2), ... (offset 1)


def check_oeis(factors, rec):
    ok = True
    cyc_exps = {}
    D = [1]
    for poly, e in factors:
        m = next((m for m in range(1, 200) if len(cyclotomic(m)) == len(poly)
                  and (cyclotomic(m) == poly or [-c for c in cyclotomic(m)] == poly)), None)
        if m is None:
            print(f"  [FAIL] factor {poly} is not a cyclotomic polynomial")
            ok = False
            continue
        cyc_exps[m] = cyc_exps.get(m, 0) + e
        for _ in range(e):
            D = mul(D, cyclotomic(m))
    if D[0] < 0:
        D = [-c for c in D]
    print(f"  denominator: {dict(sorted(cyc_exps.items()))}, degree {len(D) - 1}")
    if len(D) - 1 != 197:
        print("  [FAIL] denominator degree is not 197")
        ok = False

    R = [1] + [-rec.get(i, 0) for i in range(1, max(rec) + 1)]
    print(f"  recurrence: order {max(rec)}, {len(rec)} nonzero coefficients")
    if trim(R) == D:
        print("  [OK] recurrence coefficients = expanded denominator, exactly")
    else:
        print("  [FAIL] recurrence does not match the expanded denominator")
        ok = False

    # Compare with the conjectured closed form D_q (Fibonacci/cyclotomic pattern) at q = 7.
    F = [1, 1, 1, 2, 3, 5, 8, 13]  # F[k] with F_1 = F_2 = 1 indexing used in the plan (F_7 = 13)
    expected = {1: 15}
    for k in range(3, 8):
        for m in range(F[k - 1] + 1, F[k] + 1):
            expected[m] = 2 * (7 - k + 1)
    if expected == cyc_exps:
        print("  [OK] matches the plan's closed-form D_7")
    else:
        print(f"  [FAIL] differs from closed-form D_7 {expected}")
        ok = False
    return ok, D, cyc_exps


# ---------- our coefficients ----------

def check_ours(a, oeis_terms, D, cyc_exps, check_terms=True):
    ok = True
    M = len(a)
    print(f"\nOur coefficients: a(0..{M - 1})")

    if check_terms:
        if a[0] != 0:
            print(f"  [FAIL] a(0) = {a[0]}, expected 0")
            ok = False
        n_cmp = min(len(oeis_terms), M - 1)
        bad = [n for n in range(1, n_cmp + 1) if a[n] != oeis_terms[n - 1]]
        if bad:
            ok = False
            for n in bad[:5]:
                print(f"  [FAIL] a({n}) = {a[n]}, OEIS has {oeis_terms[n - 1]}")
        else:
            print(f"  [OK] a(1..{n_cmp}) match OEIS A178721 exactly")

    P = trim(mul(D, a)[:M])
    degP = len(P) - 1
    tail = M - 1 - degP
    deg_D = len(D) - 1
    print(f"  D * A mod x^{M}: deg P = {degP}, trailing zeros = {tail}")
    if tail < 10:
        print("  [FAIL] Kotesovec's denominator does not annihilate our series within x^M")
        return False
    start = max(degP + 1, deg_D)
    print(f"  [OK] Kotesovec's recurrence holds on our terms for n = {start}..{M - 1} "
          f"({M - start} values)")
    if degP >= deg_D:
        print(f"  note: deg P = {degP} >= {deg_D}, so the recurrence only holds from n = {degP + 1}")

    # Independent reduction: strip cyclotomic factors that divide P.
    red = dict(cyc_exps)
    Pr = P
    for m in sorted(red):
        while red[m] > 0:
            q, r = divmod_monic(Pr, cyclotomic(m))
            if r == [0]:
                Pr, red[m] = q, red[m] - 1
            else:
                break
    red = {m: e for m, e in red.items() if e}
    deg_red = sum(e * (len(cyclotomic(m)) - 1) for m, e in red.items())
    cancelled = {m: cyc_exps[m] - red.get(m, 0) for m in cyc_exps if cyc_exps[m] != red.get(m, 0)}
    print(f"  reduced denominator: degree {deg_red}, exponents {dict(sorted(red.items()))}")
    if cancelled:
        print(f"  cancelled factors: {cancelled}  -> least order would be {deg_red}, not 197")
    else:
        print("  [OK] no cyclotomic factor of D divides P: reduced degree 197 (given D annihilates A)")
    print("  caveat: this checks the conjectured D against our terms up to x^M. Whether D provably")
    print("  annihilates A is settled by the engine's RIGOROUS MODE line, not by this script.")
    return ok


def selftest():
    print("Self-test on synthetic series A = P/D with known structure")
    _, factors, rec = load_oeis()
    _, D, cyc = check_oeis(factors, rec)
    M = 450
    # Series of P/D for a P coprime to D, and for P with an extra Phi_13 factor (should cancel).
    def series(P):
        a = [0] * M
        for n in range(M):
            s = P[n] if n < len(P) else 0
            for i in range(1, min(n, len(D) - 1) + 1):
                s -= D[i] * a[n - i]
            a[n] = s  # D[0] = 1
        return a
    P1 = [(-1) ** i * (i % 7 + 1) for i in range(197)]
    print("\n[case 1: generic P, expect reduced degree 197]")
    check_ours(series(P1), [], D, cyc, check_terms=False)
    P2 = mul(cyclotomic(13), [i * i + 3 for i in range(150)])
    print("\n[case 2: P divisible by Phi_13, expect degree 197 - 12 = 185]")
    check_ours(series(P2), [], D, cyc, check_terms=False)


def main():
    if "--selftest" in sys.argv:
        selftest()
        return
    terms, factors, rec = load_oeis()
    print(f"OEIS A178721: {len(terms)} terms a(1..{len(terms)})")
    ok, D, cyc = check_oeis(factors, rec)
    if len(sys.argv) > 1:
        a = [int(l) for l in Path(sys.argv[1]).read_text().split()]
        ok = check_ours(a, terms, D, cyc) and ok
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
