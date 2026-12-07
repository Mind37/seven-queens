"""Independent q = 7 cross-check with the pure-Python Route B engine (exact rationals, Elliott/MacMahon only,
no primal cones), run orbit by orbit in parallel worker processes.

Each orbit's contribution to A(z) is a dict {(z_exp, den_tuple): coeff} of short univariate rational terms. Omega is
linear, so it is applied per orbit; each result is pickled to py_q7/orbit_XXXX.pkl, so the run resumes after a stop.
`merge` sums the shards and runs the same exact reduction as run_q6_route_b.py (M chosen from the denominator bound,
so the result is rigorous by construction), then compares with the C++ result.

Usage (from this directory):
    python3 run_q7_python.py time 0 693          # time single orbits (no shard written)
    python3 run_q7_python.py run [workers]       # compute every missing orbit shard
    python3 run_q7_python.py merge               # combine shards, reduce, compare with a_q7_M3360.txt
"""

import os
import pickle
import sys
import time
from collections import defaultdict

import numpy as np
from multiprocessing import Pool

from phase2_route_b_prototype import d4_orbit_reps, enumerate_positive_flats
from phase2_route_b_exact_gf import (
    split_connected_blocks, block_bivariate_gf, multiply_short_gfs, canon_den, omega_ge0_and_eq0_in_t,
    combine_short_univariate, taylor_coeffs, find_modular_coprimality_witness,
)
from run_q6_route_b import swap_biv, fast_count_queens

Q = int(os.environ.get("QUEENS_Q", "7"))  # override only to test the driver on smaller q
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, f"py_q{Q}")
_cache = {}


# ---- Fast exact combine: same mathematics as combine_short_univariate (denominator bound, M, reduction), but the
# Taylor expansion runs in numpy modulo eight 31-bit primes and is recovered by CRT. ----
PRIMES = [2147483647, 2147483629, 2147483587, 2147483579, 2147483563, 2147483549, 2147483543, 2147483497]


def _strided_cumsum_mod(buf, d, p):
    """buf[i] += buf[i - d] for i = d..M-1 (in order), modulo p, vectorized by residue class."""
    M = buf.shape[0]
    L = -(-M // d) * d
    tmp = np.zeros(L, dtype=np.int64)
    tmp[:M] = buf
    tmp = tmp.reshape(-1, d)
    # cumulative sums over at most M/d rows of values < p < 2^31 stay below 2^63
    tmp = np.cumsum(tmp, axis=0) % p
    return tmp.reshape(-1)[:M]


def fast_combine(short_dict):
    from phase2_route_b_exact_gf import cyclotomic_poly, poly_mul, poly_divmod_monic, poly_trim
    max_cyc = defaultdict(int)
    max_d, max_excess = 1, 0
    by_den = defaultdict(list)
    for (z_exp, den), c in short_dict.items():
        if c == 0:
            continue
        assert z_exp >= 0, "negative z-exponent"
        by_den[den].append((z_exp, c))
        max_excess = max(max_excess, z_exp - sum(den))
    for den in by_den:
        term = defaultdict(int)
        for d in den:
            max_d = max(max_d, d)
            for m in range(1, d + 1):
                if d % m == 0:
                    term[m] += 1
        for m, e in term.items():
            max_cyc[m] = max(max_cyc[m], e)
    phis = {m: cyclotomic_poly(m) for m in range(1, max_d + 1)}
    D_full = [1]
    for m, e in sorted(max_cyc.items()):
        for _ in range(e):
            D_full = poly_mul(D_full, phis[m])
    if D_full[0] < 0:
        D_full = [-c for c in D_full]
    M = max(1, len(D_full) - 1 + max_excess + 1)
    print(f"  [fast_combine] unique_dens={len(by_den)}, max_d={max_d}, deg(D_full)={len(D_full) - 1}, M={M}", flush=True)

    # |a(n)| <= C(n^2, q) < n^(2q) / q!; the CRT range must exceed twice that.
    prod = 1
    for p in PRIMES:
        prod *= p
    assert 2 * (M ** (2 * Q)) < prod, "too few CRT primes for this M"

    totals = []
    for p in PRIMES:
        tot = np.zeros(M, dtype=np.int64)
        for den, terms in by_den.items():
            buf = np.zeros(M, dtype=np.int64)
            for z_exp, c in terms:
                if z_exp < M:
                    buf[z_exp] = (buf[z_exp] + c % p) % p
            for d in den:
                buf = _strided_cumsum_mod(buf, d, p)
            tot = (tot + buf) % p
        totals.append(tot)
    a = []
    for n in range(M):
        x, mod = 0, 1
        for p, tot in zip(PRIMES, totals):
            r = int(tot[n])
            # combine x (mod mod) with r (mod p)
            t = ((r - x) * pow(mod, -1, p)) % p
            x += mod * t
            mod *= p
        if x > mod // 2:
            x -= mod
        a.append(x)

    P = [0] * M
    for i, di in enumerate(D_full):
        if di:
            for j in range(M - i):
                P[i + j] += di * a[j]
    P = poly_trim(P)
    D = list(D_full)
    final = dict(max_cyc)
    for m in sorted(final):
        while final[m] > 0:
            qp, rem = poly_divmod_monic(P, phis[m])
            if rem != [0]:
                break
            P = qp
            D, drem = poly_divmod_monic(D, phis[m])
            assert drem == [0]
            final[m] -= 1
        if final[m] == 0:
            del final[m]
    if D[0] < 0:
        D, P = [-c for c in D], [-c for c in P]
    return P, D, final, phis


def orbit_A_short(pi, orbit_w):
    """Contribution of one orbit (times its weight) to A(z), as short univariate terms."""
    _, flats, mu = enumerate_positive_flats(pi)
    G = defaultdict(int)
    for fm, (_, _, irows) in flats.items():
        w = orbit_w * mu[fm]
        if w == 0:
            continue
        free_u, free_v, blocks = split_connected_blocks(irows, Q - 1)
        cur = {((free_u, free_v), canon_den([(1, 0)] * free_u + [(0, 1)] * free_v)): 1}
        for blk in blocks:
            if blk not in _cache:
                nu, nv, srows = blk
                trows = tuple(sorted(tuple(-v for v in r[nu:]) + tuple(-v for v in r[:nu]) for r in srows))
                tblk = (nv, nu, trows)
                _cache[blk] = swap_biv(_cache[tblk]) if tblk in _cache else block_bivariate_gf(*blk)
            cur = multiply_short_gfs(cur, _cache[blk])
        for k, c in cur.items():
            G[k] += w * c
    G = {k: v for k, v in G.items() if v != 0}

    S_le1, S_eq1, D_le1 = omega_ge0_and_eq0_in_t(G)
    S_le2, _, D_le2 = omega_ge0_and_eq0_in_t(swap_biv(G))
    A = defaultdict(int)
    for src, sign in ((S_le1, 1), (S_le2, 1), (S_eq1, -1)):
        for (ze, den), c in src.items():
            d3 = tuple(sorted(den + (1, 1, 1)))
            A[(ze + 1, d3)] += sign * c
            A[(ze + 2, d3)] += sign * c
    for src in (D_le1, D_le2):
        for (ze, den), c in src.items():
            A[(ze + 1, tuple(sorted(den + (1, 1))))] += c
    return {k: v for k, v in A.items() if v != 0}, len(flats)


def work(args):
    idx, pi, w = args
    path = os.path.join(OUT, f"orbit_{idx:04d}.pkl")
    if os.path.exists(path):
        return idx, 0, 0.0, True
    t0 = time.time()
    A, nflats = orbit_A_short(pi, w)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump({"idx": idx, "pi": tuple(pi), "w": w, "flats": nflats, "A": A}, f)
    os.replace(tmp, path)
    return idx, nflats, time.time() - t0, False


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    reps = d4_orbit_reps(Q)
    print(f"q={Q}: {len(reps)} orbits", flush=True)

    if mode == "time":
        for s in sys.argv[2:]:
            i = int(s)
            t0 = time.time()
            A, nflats = orbit_A_short(*reps[i])
            print(f"  orbit {i}: {nflats} flats, {len(A)} terms, {time.time() - t0:.1f}s", flush=True)
        return

    if mode == "run":
        workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
        os.makedirs(OUT, exist_ok=True)
        # Heavy orbits sit late in the list; start them first so the tail is short.
        jobs = [(i, pi, w) for i, (pi, w) in enumerate(reps)]
        order = os.environ.get("ORDER", "reverse")
        if order == "reverse":
            jobs = jobs[::-1]  # a second process with ORDER=forward works from the other end
        elif order == "from":
            # a third process can start mid-list: START upward, then back down below START
            s = int(os.environ["START"])
            jobs = jobs[s:] + jobs[:s][::-1]
        t0, done = time.time(), 0
        with Pool(workers) as pool:
            for idx, nflats, dt, skipped in pool.imap_unordered(work, jobs):
                done += 1
                if not skipped:
                    print(f"  [{done}/{len(reps)}] orbit {idx}: {nflats} flats, {dt:.1f}s "
                          f"(elapsed {time.time() - t0:.0f}s)", flush=True)
        print("all orbit shards written", flush=True)
        return

    if mode == "merge":
        A = defaultdict(int)
        nflats = 0
        missing = [i for i in range(len(reps)) if not os.path.exists(os.path.join(OUT, f"orbit_{i:04d}.pkl"))]
        if missing:
            print(f"missing {len(missing)} orbit shards, e.g. {missing[:10]}")
            sys.exit(1)
        for i in range(len(reps)):
            with open(os.path.join(OUT, f"orbit_{i:04d}.pkl"), "rb") as f:
                d = pickle.load(f)
            assert d["idx"] == i and d["pi"] == tuple(reps[i][0]) and d["w"] == reps[i][1]
            nflats += d["flats"]
            for k, c in d["A"].items():
                A[k] += c
        A = {k: v for k, v in A.items() if v != 0}
        print(f"merged: {nflats} flats, {len(A)} univariate terms", flush=True)

        if os.environ.get("SLOW_COMBINE"):
            P, D, cyc, phis = combine_short_univariate(A)
        else:
            P, D, cyc, phis = fast_combine(A)
        print(f"REDUCED deg(D) = {len(D) - 1}, deg(P) = {len(P) - 1}")
        print(f"cyclotomic exponents: {dict(sorted(cyc.items()))}")
        coeffs = taylor_coeffs(P, D, 3360 if Q == 7 else 40)
        bf = [fast_count_queens(Q, n) for n in range(10)]
        print(f"brute force n=0..9 match: {coeffs[:10] == bf}")
        ref_path = os.path.join(HERE, "..", "results", "a_q7_M3360.txt") if Q == 7 else ""  # [publication: path]
        if ref_path and os.path.exists(ref_path):
            ref = [int(x) for x in open(ref_path).read().split()]
            same = coeffs == ref[:len(coeffs)]
            print(f"C++ engine a(0..{len(ref) - 1}) identical: {same}")
        wit = {m: find_modular_coprimality_witness(P, m, phis[m]) for m in sorted(cyc)}
        print(f"witnesses: {wit}")
        with open(os.path.join(OUT, f"result_q{Q}.txt"), "w") as f:
            f.write(f"deg D = {len(D) - 1}\nexponents = {dict(sorted(cyc.items()))}\nP = {P}\nD = {D}\n")
        return


if __name__ == "__main__":
    main()
