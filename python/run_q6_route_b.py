"""Run Route B exact generating function solver on q = 6 (expected deg(D) = 81)
and verify against a fast row-by-row exact queen counter on n = 0..9.
"""
from collections import defaultdict
import time

from phase2_route_b_prototype import d4_orbit_reps, enumerate_positive_flats
from phase2_route_b_exact_gf import (
    split_connected_blocks,
    block_bivariate_gf,
    multiply_short_gfs,
    canon_den,
    omega_ge0_and_eq0_in_t,
    combine_short_univariate,
    taylor_coeffs,
    find_modular_coprimality_witness,
)


def fast_count_queens(q, n):
    """Exact row-by-row backtracking counter for unlabelled q nonattacking queens on n x n."""
    if n < q:
        return 0
    cnt = 0

    def rec(row_start, placed, col_mask, d1_mask, d2_mask):
        nonlocal cnt
        if placed == q:
            cnt += 1
            return
        rem = q - placed
        for r in range(row_start, n - rem + 1):
            for c in range(n):
                cb = 1 << c
                if col_mask & cb:
                    continue
                d1b = 1 << (r - c + n)
                if d1_mask & d1b:
                    continue
                d2b = 1 << (r + c)
                if d2_mask & d2b:
                    continue
                rec(r + 1, placed + 1, col_mask | cb, d1_mask | d1b, d2_mask | d2b)

    rec(0, 0, 0, 0, 0)
    return cnt


def swap_biv(gf):
    out = {}
    for ((ax, ay), den), c in gf.items():
        tden = canon_den([(py, px) for (px, py) in den])
        out[((ay, ax), tden)] = out.get(((ay, ax), tden), 0) + c
    return out


def solve_q6():
    q = 6
    t0 = time.time()
    reps = d4_orbit_reps(q)
    print(f"q={q}: {len(reps)} D_4 orbits", flush=True)

    block_cache = {}
    G_total = defaultdict(int)
    n_flats_total = 0

    for idx, (pi, orbit_w) in enumerate(reps):
        _, flats, mu = enumerate_positive_flats(pi)
        n_flats_total += len(flats)
        for fm, (_, _, irows) in flats.items():
            w = orbit_w * mu[fm]
            if w == 0:
                continue
            free_u, free_v, blocks = split_connected_blocks(irows, q - 1)
            cur = {((free_u, free_v), canon_den([(1, 0)] * free_u + [(0, 1)] * free_v)): 1}
            for blk in blocks:
                if blk not in block_cache:
                    # Also check transposed block (swap u <-> v)
                    nu, nv, srows = blk
                    trows = tuple(sorted(tuple(-v for v in r[nu:]) + tuple(-v for v in r[:nu]) for r in srows))
                    tblk = (nv, nu, trows)
                    if tblk in block_cache:
                        block_cache[blk] = swap_biv(block_cache[tblk])
                    else:
                        block_cache[blk] = block_bivariate_gf(*blk)
                cur = multiply_short_gfs(cur, block_cache[blk])
            for k, c in cur.items():
                G_total[k] += w * c
        if (idx + 1) % 20 == 0 or idx + 1 == len(reps):
            print(f"  orbit {idx+1}/{len(reps)} ({time.time()-t0:.1f}s): flats={n_flats_total}, cache={len(block_cache)}, biv_terms={len(G_total)}", flush=True)

    G_total = {k: v for k, v in G_total.items() if v != 0}
    t_biv = time.time() - t0
    print(f"Bivariate G_total done in {t_biv:.2f}s ({len(G_total)} terms). Running Omega...", flush=True)

    G_trans = swap_biv(G_total)
    S_le1, S_eq1, D_le1 = omega_ge0_and_eq0_in_t(G_total)
    S_le2, _, D_le2 = omega_ge0_and_eq0_in_t(G_trans)

    A_short = defaultdict(int)
    for (ze, den), c in S_le1.items():
        d3 = tuple(sorted(den + (1, 1, 1)))
        A_short[(ze + 1, d3)] += c
        A_short[(ze + 2, d3)] += c
    for (ze, den), c in S_le2.items():
        d3 = tuple(sorted(den + (1, 1, 1)))
        A_short[(ze + 1, d3)] += c
        A_short[(ze + 2, d3)] += c
    for (ze, den), c in S_eq1.items():
        d3 = tuple(sorted(den + (1, 1, 1)))
        A_short[(ze + 1, d3)] -= c
        A_short[(ze + 2, d3)] -= c
    for (ze, den), c in D_le1.items():
        d2 = tuple(sorted(den + (1, 1)))
        A_short[(ze + 1, d2)] += c
    for (ze, den), c in D_le2.items():
        d2 = tuple(sorted(den + (1, 1)))
        A_short[(ze + 1, d2)] += c

    A_short = {k: v for k, v in A_short.items() if v != 0}
    t_uni = time.time() - t0
    print(f"Omega done at {t_uni:.2f}s ({len(A_short)} univariate terms). Reducing...", flush=True)

    P, D, cyc_exps, phis = combine_short_univariate(A_short)
    t_red = time.time() - t0

    n_check = 10
    coeffs = taylor_coeffs(P, D, n_check)
    bf = [fast_count_queens(q, n) for n in range(n_check)]
    match = (coeffs == bf)
    witnesses = {m: find_modular_coprimality_witness(P, m, phis[m]) for m in sorted(cyc_exps)}

    print(f"\n=== q = 6 COMPLETE ({t_red:.2f}s) ===", flush=True)
    print(f"  REDUCED deg(D) = {len(D) - 1}, deg(P) = {len(P) - 1}", flush=True)
    print(f"  cyclotomic exponents {{m: e_m}}: {dict(sorted(cyc_exps.items()))}", flush=True)
    print(f"  Taylor vs exact backtracking (n=0..{n_check-1}): match={match}", flush=True)
    print(f"    coeffs={coeffs}", flush=True)
    print(f"  modular coprimality witnesses: {witnesses}", flush=True)


if __name__ == "__main__":
    solve_q6()
