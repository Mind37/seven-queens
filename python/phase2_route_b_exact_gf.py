"""Phase 2 (Route B) exact generating function engine for A252593:
Computes the EXACT rational generating function A_q(z) = P_q(z) / D_q(z) for
q = 2, 3, 4, 5 using:
  1. D_4 permutation orbits + positive-orthant feasible diagonal flats + Mobius mu.
  2. Connected-block factorization of the bivariate bounding-box GF G_F(x, y).
  3. Exact MacMahon/Elliott short-rational constant-term elimination (zero floats,
     zero roots of unity, zero external libraries).
  4. Exact linear operator G(x, y) -> A_q(z) via Omega_{t >= 0} on G(1/t, z*t).
  5. Exact rational reduction, cyclotomic factorization of D_q(z), Taylor verification,
     and modular coprimality witnesses (p_m, r_m) certifying gcd(P_q, D_q) = 1.
"""
from collections import defaultdict
from fractions import Fraction
from math import gcd
import time

from phase2_route_b_prototype import (
    d4_orbit_reps,
    enumerate_positive_flats,
    brute_force_queens,
    rref_exact,
)


# ---------------------------------------------------------------------------
# Part 1: Exact MacMahon / Elliott short-rational constant-term engine
# ---------------------------------------------------------------------------
# A multivariate short rational term with auxiliary variables lambda_0..lambda_{r-1}
# and main variables (x, y) is represented as:
#   coeff * x^ax * y^ay * prod_i lam_i^{al_i} / prod_k (1 - x^{px_k} y^{py_k} prod_i lam_i^{pl_{k,i}})
# We store exponent vectors as tuples of ints: (x_exp, y_exp, l_0, ..., l_{r-1}).
# A term is a pair: (num_exp_tuple, den_factors_tuple_of_exp_tuples) -> int/Fraction coeff.


def add_vec(a, b):
    return tuple(x + y for x, y in zip(a, b))


def canon_den(factors):
    return tuple(sorted(factors))


def extract_ct_var(terms_dict, var_idx):
    """Extract constant term (exponent == 0) in `var_idx` of the exponent tuples.
    Drops coordinate `var_idx` from all output tuples.
    Uses exact Elliott / MacMahon pair-reduction with dictionary merging to avoid duplicate blowup.
    """
    def drop(vec):
        return vec[:var_idx] + vec[var_idx + 1:]

    pos_only = defaultdict(int)
    neg_only = defaultdict(int)

    # Frontier dict merging identical (num, den) terms at every wave
    cur = {k: v for k, v in terms_dict.items() if v != 0}
    while cur:
        nxt = defaultdict(int)
        for (num, den), c in cur.items():
            if c == 0:
                continue
            pos_idx = -1
            neg_idx = -1
            for idx, f in enumerate(den):
                e = f[var_idx]
                if e > 0 and (pos_idx < 0 or e > den[pos_idx][var_idx]):
                    pos_idx = idx
                elif e < 0 and (neg_idx < 0 or -e > -den[neg_idx][var_idx]):
                    neg_idx = idx
            if pos_idx >= 0 and neg_idx >= 0:
                fp = den[pos_idx]
                fn = den[neg_idx]
                f_sum = add_vec(fp, fn)
                rest = [den[i] for i in range(len(den)) if i != pos_idx and i != neg_idx]
                nxt[(num, canon_den(rest + [f_sum, fp]))] += c
                nxt[(add_vec(num, fn), canon_den(rest + [f_sum, fn]))] += c
            elif neg_idx < 0:
                pos_only[(num, den)] += c
            else:
                neg_only[(num, den)] += c
        cur = {k: v for k, v in nxt.items() if v != 0}

    out = defaultdict(int)

    # Process pos_only (all den[var_idx] >= 0) with merging
    cur = {k: v for k, v in pos_only.items() if v != 0}
    while cur:
        nxt = defaultdict(int)
        for (num, den), c in cur.items():
            if c == 0:
                continue
            p = num[var_idx]
            if p > 0:
                continue
            if p == 0:
                new_den = canon_den([drop(f) for f in den if f[var_idx] == 0])
                out[(drop(num), new_den)] += c
                continue
            f_idx = next((idx for idx, f in enumerate(den) if f[var_idx] > 0), -1)
            if f_idx < 0:
                continue
            f = den[f_idx]
            rest = den[:f_idx] + den[f_idx + 1:]
            nxt[(num, rest)] += c
            nxt[(add_vec(num, f), den)] += c
        cur = {k: v for k, v in nxt.items() if v != 0}

    # Process neg_only (all den[var_idx] <= 0) with merging
    cur = {k: v for k, v in neg_only.items() if v != 0}
    while cur:
        nxt = defaultdict(int)
        for (num, den), c in cur.items():
            if c == 0:
                continue
            p = num[var_idx]
            if p < 0:
                continue
            if p == 0:
                new_den = canon_den([drop(f) for f in den if f[var_idx] == 0])
                out[(drop(num), new_den)] += c
                continue
            f_idx = next((idx for idx, f in enumerate(den) if f[var_idx] < 0), -1)
            if f_idx < 0:
                continue
            f = den[f_idx]
            rest = den[:f_idx] + den[f_idx + 1:]
            nxt[(num, rest)] += c
            nxt[(add_vec(num, f), den)] += c
        cur = {k: v for k, v in nxt.items() if v != 0}

    return {k: v for k, v in out.items() if v != 0}


def block_bivariate_gf(n_u, n_v, sub_rows):
    """Compute exact bivariate short-rational GF G_C(x, y) for a connected block:
      sum_{u >= 1, v >= 1, A [u; v] = 0} x^{sum u} y^{sum v}.
    Returns dict {((ax, ay), tuple_of_(px, py)): coeff}.
    """
    r = len(sub_rows)
    nv = n_u + n_v
    factors = []
    num = [0] * (2 + r)
    for j in range(nv):
        f = [0] * (2 + r)
        if j < n_u:
            f[0] = 1
        else:
            f[1] = 1
        for i in range(r):
            f[2 + i] = sub_rows[i][j]
        ft = tuple(f)
        factors.append(ft)
        for idx in range(2 + r):
            num[idx] += f[idx]

    terms = {(tuple(num), canon_den(factors)): 1}
    # Eliminate the r lambda variables in greedy minimum-branching order!
    rem_vars = r
    for _ in range(r):
        # Score each remaining lambda variable (indices 2 .. 2+rem_vars-1)
        best_v = 2
        best_score = None
        for v in range(2, 2 + rem_vars):
            score = 0
            for (nm, den), c in terms.items():
                np_ = sum(1 for f in den if f[v] > 0)
                nn_ = sum(1 for f in den if f[v] < 0)
                max_e = max((abs(f[v]) for f in den), default=0)
                score += (np_ * nn_) * (1 + max_e) + abs(nm[v])
            if best_score is None or score < best_score:
                best_score = score
                best_v = v
        terms = extract_ct_var(terms, best_v)
        rem_vars -= 1
    return terms


def multiply_short_gfs(gf1, gf2):
    out = defaultdict(int)
    for (n1, d1), c1 in gf1.items():
        for (n2, d2), c2 in gf2.items():
            out[(add_vec(n1, n2), canon_den(d1 + d2))] += c1 * c2
    return {k: v for k, v in out.items() if v != 0}


def primitive_int_rref(int_rows, nv):
    """Compute exact Q-RREF of int_rows and scale each row to primitive integers.
    Preserves the exact Z-solution set {w in Z^nv : A w = 0} while maximally sparsifying
    equations and exposing hidden disconnected components!
    """
    if not int_rows:
        return []
    ex = rref_exact(int_rows, nv)
    out = []
    for row in ex:
        L = 1
        for v in row:
            L = L * v.denominator // gcd(L, v.denominator)
        irow = [int(v * L) for v in row]
        g = 0
        for v in irow:
            g = gcd(g, abs(v))
        if g > 1:
            irow = [v // g for v in irow]
        out.append(tuple(irow))
    return out


def split_connected_blocks(int_rows, m):
    """Sparsify A [u; v] = 0 via primitive integer RREF, then split into connected blocks."""
    if not int_rows:
        return m, m, []
    nv = 2 * m
    int_rows = primitive_int_rref(int_rows, nv)
    parent = list(range(nv))
    used = [False] * nv

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for r in int_rows:
        nz = [j for j, v in enumerate(r) if v != 0]
        for j in nz:
            used[j] = True
        for j in nz[1:]:
            ra, rb = find(nz[0]), find(j)
            if ra != rb:
                parent[rb] = ra

    free_u = sum(1 for j in range(m) if not used[j])
    free_v = sum(1 for j in range(m, nv) if not used[j])

    comps = defaultdict(list)
    for j in range(nv):
        if used[j]:
            comps[find(j)].append(j)

    blocks = []
    for vars_list in comps.values():
        u_vars = [v for v in vars_list if v < m]
        v_vars = [v for v in vars_list if v >= m]
        sub_rows = []
        for r in int_rows:
            if any(r[j] != 0 for j in vars_list):
                sr = tuple(r[j] for j in u_vars) + tuple(r[j] for j in v_vars)
                sub_rows.append(sr)
        # Canonicalize row order for cache hits
        sub_rows.sort()
        blocks.append((len(u_vars), len(v_vars), tuple(sub_rows)))
    return free_u, free_v, blocks


# ---------------------------------------------------------------------------
# Part 2: Exact linear operator G(x, y) -> A_q(z)
# ---------------------------------------------------------------------------
# Given G(x, y) = sum c_{a,b} x^a y^b (NOT necessarily symmetric before summing orbits,
# wait: since we sum over D_4 orbits, each D_4 orbit IS symmetric in x <-> y, so G(x, y) = G(y, x)!).
# Wait: for safety, handle BOTH a <= b and a > b (or verify symmetry G(x, y) == G(y, x)):
#   A_q(z) = sum_{a, b} c_{a,b} [ z(1+z)/(1-z)^3 * z^{max(a,b)} + z/(1-z)^2 * |b - a| * z^{max(a,b)} ].
# With G(x, y) = G(y, x):
#   S_le(z) = sum_{a <= b} c_{a,b} z^b           = [t >= 0] G(1/t, z*t) |_{t=1}
#   S_eq(z) = sum_{a == b} c_{a,b} z^b           = [t == 0] G(1/t, z*t)
#   D_le(z) = sum_{a <= b} c_{a,b} (b - a) z^b   = (t d/dt)([t >= 0] G(1/t, z*t)) |_{t=1}
# Then:
#   sum_{a,b} c_{a,b} z^{max(a,b)}         = 2 * S_le(z) - S_eq(z)
#   sum_{a,b} c_{a,b} |b - a| z^{max(a,b)} = 2 * D_le(z)
#   A_q(z) = z(1+z)/(1-z)^3 * (2 * S_le(z) - S_eq(z)) + z/(1-z)^2 * 2 * D_le(z).


def omega_ge0_and_eq0_in_t(biv_gf):
    """Given bivariate short-rational GF dict {((ax, ay), den_pairs): coeff},
    substitute x = 1/t, y = z*t (so (px, py) -> (z_exp=py, t_exp=py-px)),
    perform exact pair-reduction in t with dict merging, and return THREE univariate GFs:
      (S_le, S_eq, D_le)
    each as dict {(z_exp, sorted_tuple_of_positive_z_exps): coeff}.
    """
    pos_only = defaultdict(int)
    neg_only = defaultdict(int)

    cur = defaultdict(int)
    for ((ax, ay), den), c in biv_gf.items():
        if c == 0:
            continue
        num = (ay, ay - ax)
        tden = canon_den([(py, py - px) for (px, py) in den])
        cur[(num, tden)] += c

    while cur:
        nxt = defaultdict(int)
        for (num, den), c in cur.items():
            if c == 0:
                continue
            pos_idx = -1
            neg_idx = -1
            for idx, f in enumerate(den):
                e = f[1]
                if e > 0 and (pos_idx < 0 or e > den[pos_idx][1]):
                    pos_idx = idx
                elif e < 0 and (neg_idx < 0 or -e > -den[neg_idx][1]):
                    neg_idx = idx
            if pos_idx >= 0 and neg_idx >= 0:
                fp = den[pos_idx]
                fn = den[neg_idx]
                f_sum = (fp[0] + fn[0], fp[1] + fn[1])
                rest = [den[i] for i in range(len(den)) if i != pos_idx and i != neg_idx]
                nxt[(num, canon_den(rest + [f_sum, fp]))] += c
                nxt[((num[0] + fn[0], num[1] + fn[1]), canon_den(rest + [f_sum, fn]))] += c
            elif neg_idx < 0:
                pos_only[(num, den)] += c
            else:
                neg_only[(num, den)] += c
        cur = {k: v for k, v in nxt.items() if v != 0}

    S_le = defaultdict(int)
    S_eq = defaultdict(int)
    D_le = defaultdict(int)

    def emit_nonneg_pos_term(num, den, c):
        z_exp, p = num
        zden = tuple(sorted(f[0] for f in den))
        S_le[(z_exp, zden)] += c
        if p == 0:
            zden0 = tuple(sorted(f[0] for f in den if f[1] == 0))
            S_eq[(z_exp, zden0)] += c
        if p != 0:
            D_le[(z_exp, zden)] += c * p
        for f in den:
            if f[1] != 0:
                zden_extra = tuple(sorted(zden + (f[0],)))
                D_le[(z_exp + f[0], zden_extra)] += c * f[1]

    cur = {k: v for k, v in pos_only.items() if v != 0}
    while cur:
        nxt = defaultdict(int)
        for (num, den), c in cur.items():
            if c == 0:
                continue
            p = num[1]
            if p >= 0:
                emit_nonneg_pos_term(num, den, c)
                continue
            f_idx = next((idx for idx, f in enumerate(den) if f[1] > 0), -1)
            if f_idx < 0:
                continue
            f = den[f_idx]
            rest = den[:f_idx] + den[f_idx + 1:]
            nxt[(num, rest)] += c
            nxt[((num[0] + f[0], num[1] + f[1]), den)] += c
        cur = {k: v for k, v in nxt.items() if v != 0}

    cur = {k: v for k, v in neg_only.items() if v != 0}
    while cur:
        nxt = defaultdict(int)
        for (num, den), c in cur.items():
            if c == 0:
                continue
            p = num[1]
            if p < 0:
                continue
            if p == 0:
                zden0 = tuple(sorted(f[0] for f in den if f[1] == 0))
                S_le[(num[0], zden0)] += c
                S_eq[(num[0], zden0)] += c
                continue
            f_idx = next((idx for idx, f in enumerate(den) if f[1] < 0), -1)
            if f_idx < 0:
                zden0 = tuple(sorted(f[0] for f in den))
                S_le[(num[0], zden0)] += c
                D_le[(num[0], zden0)] += c * p
                continue
            f = den[f_idx]
            rest = den[:f_idx] + den[f_idx + 1:]
            nxt[(num, rest)] += c
            nxt[((num[0] + f[0], num[1] + f[1]), den)] += c
        cur = {k: v for k, v in nxt.items() if v != 0}

    return (
        {k: v for k, v in S_le.items() if v != 0},
        {k: v for k, v in S_eq.items() if v != 0},
        {k: v for k, v in D_le.items() if v != 0},
    )


# ---------------------------------------------------------------------------
# Part 3: Exact univariate polynomial arithmetic over Z and cyclotomic analysis
# ---------------------------------------------------------------------------

def poly_trim(p):
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def poly_add(a, b):
    n = max(len(a), len(b))
    out = [0] * n
    for i in range(len(a)):
        out[i] += a[i]
    for i in range(len(b)):
        out[i] += b[i]
    return poly_trim(out)


def poly_sub(a, b):
    n = max(len(a), len(b))
    out = [0] * n
    for i in range(len(a)):
        out[i] += a[i]
    for i in range(len(b)):
        out[i] -= b[i]
    return poly_trim(out)


def poly_mul(a, b):
    if (len(a) == 1 and a[0] == 0) or (len(b) == 1 and b[0] == 0):
        return [0]
    out = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    out[i + j] += ai * bj
    return poly_trim(out)


def poly_divmod_monic(a, b):
    """Exact polynomial division a = q * b + r over Z when b is monic (or b[-1] in {1, -1})."""
    a = list(a)
    poly_trim(a)
    b = poly_trim(list(b))
    db = len(b) - 1
    lb = b[-1]
    assert lb in (1, -1)
    if len(a) - 1 < db:
        return [0], a
    q = [0] * (len(a) - db)
    for i in range(len(a) - 1, db - 1, -1):
        c = a[i]
        if c:
            qi = c * lb
            q[i - db] = qi
            for j in range(db + 1):
                a[i - db + j] -= qi * b[j]
    return poly_trim(q), poly_trim(a)


def cyclotomic_poly(m):
    """Compute exact m-th cyclotomic polynomial Phi_m(z) in Z[z] (low-to-high)."""
    # z^m - 1 = prod_{d | m} Phi_d(z)
    cache = {}
    divs = [d for d in range(1, m + 1) if m % d == 0]
    for d in divs:
        p = [-1] + [0] * (d - 1) + [1]  # z^d - 1
        for k in divs:
            if k < d and d % k == 0:
                p, rem = poly_divmod_monic(p, cache[k])
                assert rem == [0]
        cache[d] = p
    return cache[m]


def combine_short_univariate(short_dict):
    """Combine a univariate short-rational GF dict {(z_exp, tuple_of_d): coeff}
    into exact reduced (P, D, cyc_exps, phis) where A(z) = P(z) / D(z) and D(0) = 1.

    Uses exact degree-bounded Taylor expansion mod z^M:
      P_full(z) = (D_full(z) * A(z)) mod z^M
    where M = deg(D_full) + max(z_exp - sum(d)) + 1 guarantees P_full(z) is 100% exact,
    followed by exact cyclotomic division to cancel all spurious Phi_m factors.
    """
    max_cyc = defaultdict(int)
    max_d = 1
    max_excess = 0  # max(z_exp - sum(den))
    by_den = defaultdict(list)

    for (z_exp, den), c in short_dict.items():
        if c == 0:
            continue
        by_den[den].append((z_exp, c))
        ex = z_exp - sum(den)
        if ex > max_excess:
            max_excess = ex

    for den in by_den:
        term_cyc = defaultdict(int)
        for d in den:
            if d > max_d:
                max_d = d
            for m in range(1, d + 1):
                if d % m == 0:
                    term_cyc[m] += 1
        for m, e in term_cyc.items():
            if e > max_cyc[m]:
                max_cyc[m] = e

    # Precompute Phi_m(z) and build D_full(z) = prod_m Phi_m(z)^{max_cyc[m]} with D_full(0) = 1
    phis = {m: cyclotomic_poly(m) for m in range(1, max_d + 1)}
    D_full = [1]
    for m, e in sorted(max_cyc.items()):
        for _ in range(e):
            D_full = poly_mul(D_full, phis[m])
    if D_full[0] < 0:
        D_full = [-c for c in D_full]

    deg_D_full = len(D_full) - 1
    M = max(1, deg_D_full + max_excess + 1)
    print(f"  [combine] unique_dens={len(by_den)}, max_d={max_d}, deg(D_full)={deg_D_full}, M={M}", flush=True)

    # Expand A(z) mod z^M exactly by grouping identical denominator tuples
    total_taylor = [0] * M
    for den, num_terms in by_den.items():
        buf = [0] * M
        for z_exp, c in num_terms:
            if z_exp < M:
                buf[z_exp] += c
        for d in den:
            for i in range(d, M):
                buf[i] += buf[i - d]
        for i in range(M):
            total_taylor[i] += buf[i]

    # Exact numerator P(z) = (D_full(z) * total_taylor(z)) mod z^M
    P = [0] * M
    for i, di in enumerate(D_full):
        if di:
            lim = M - i
            for j in range(lim):
                P[i + j] += di * total_taylor[j]
    P = poly_trim(P)

    # Cancel all common Phi_m factors from BOTH P and D (keeps D[0] == +1 invariant!)
    D = list(D_full)
    final_cyc = dict(max_cyc)
    for m in sorted(final_cyc):
        phi = phis[m]
        while final_cyc[m] > 0:
            q_poly, rem = poly_divmod_monic(P, phi)
            if rem == [0]:
                P = q_poly
                D, drem = poly_divmod_monic(D, phi)
                assert drem == [0]
                final_cyc[m] -= 1
            else:
                break
        if final_cyc[m] == 0:
            del final_cyc[m]

    if D[0] < 0:
        D = [-c for c in D]
        P = [-c for c in P]

    return P, D, final_cyc, phis


def taylor_coeffs(P, D, count):
    """Expand P(z) / D(z) to `count` integer coefficients (assuming D[0] == 1)."""
    assert D[0] == 1
    a = [0] * count
    for n in range(count):
        s = P[n] if n < len(P) else 0
        for k in range(1, min(len(D), n + 1)):
            s -= D[k] * a[n - k]
        a[n] = s
    return a


def find_modular_coprimality_witness(P, m, phi):
    """Find a small prime p and root r in F_p with Phi_m(r) == 0 (mod p) and P(r) != 0 (mod p).
    Since Phi_m in Z[z] is monic and irreducible, this certifies Phi_m does not divide P in Q[z]!
    """
    def eval_mod(poly, r, p):
        acc = 0
        for c in reversed(poly):
            acc = (acc * r + c) % p
        return acc

    def is_prime(n):
        if n < 2:
            return False
        d = 2
        while d * d <= n:
            if n % d == 0:
                return False
            d += 1
        return True

    # Primes p == 1 (mod m) always split Phi_m completely into linear factors over F_p!
    k = 1
    while True:
        p = k * m + 1
        k += 1
        if not is_prime(p):
            continue
        for r in range(1, p):
            if eval_mod(phi, r, p) == 0:
                val = eval_mod(P, r, p)
                if val != 0:
                    return (p, r, val)


def solve_q(q):
    t0 = time.time()
    reps = d4_orbit_reps(q)
    block_cache = {}
    G_total = defaultdict(int)
    n_flats_total = 0

    for pi, orbit_w in reps:
        _, flats, mu = enumerate_positive_flats(pi)
        n_flats_total += len(flats)
        for fm, (_, _, irows) in flats.items():
            w = orbit_w * mu[fm]
            if w == 0:
                continue
            free_u, free_v, blocks = split_connected_blocks(irows, q - 1)
            # Start with free variables: (x/(1-x))^{free_u} * (y/(1-y))^{free_v}
            cur = {((free_u, free_v), canon_den([(1, 0)] * free_u + [(0, 1)] * free_v)): 1}
            for blk in blocks:
                if blk not in block_cache:
                    block_cache[blk] = block_bivariate_gf(*blk)
                cur = multiply_short_gfs(cur, block_cache[blk])
            for k, c in cur.items():
                G_total[k] += w * c

    G_total = {k: v for k, v in G_total.items() if v != 0}
    t_biv = time.time() - t0

    # Transpose G_total: swap x <-> y so we don't assume G_total(x, y) == G_total(y, x)
    # (individual D_4 orbit reps are NOT transpose-symmetric once q >= 4!)
    G_trans = {}
    for ((ax, ay), den), c in G_total.items():
        tden = canon_den([(py, px) for (px, py) in den])
        G_trans[((ay, ax), tden)] = G_trans.get(((ay, ax), tden), 0) + c

    S_le1, S_eq1, D_le1 = omega_ge0_and_eq0_in_t(G_total)
    S_le2, _, D_le2 = omega_ge0_and_eq0_in_t(G_trans)

    # Assemble A_q(z) = z(1+z)/(1-z)^3 * (S_le1 + S_le2 - S_eq1) + z/(1-z)^2 * (D_le1 + D_le2)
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

    P, D, cyc_exps, phis = combine_short_univariate(A_short)
    t_red = time.time() - t0

    # Verify Taylor coefficients against brute force!
    n_check = 9 if q <= 4 else 8
    coeffs = taylor_coeffs(P, D, n_check)
    bf = [brute_force_queens(q, n) for n in range(n_check)]
    match = (coeffs == bf)

    # Modular coprimality witnesses for every Phi_m in D
    witnesses = {m: find_modular_coprimality_witness(P, m, phis[m]) for m in sorted(cyc_exps)}

    print(f"=== q = {q} ===", flush=True)
    print(f"  orbits={len(reps)}, total_flats={n_flats_total}, unique_blocks={len(block_cache)}, biv_terms={len(G_total)}, uni_terms={len(A_short)}", flush=True)
    print(f"  timings: biv={t_biv:.2f}s, +omega={t_uni:.2f}s, +reduce={t_red:.2f}s", flush=True)
    print(f"  REDUCED deg(D) = {len(D) - 1}, deg(P) = {len(P) - 1}", flush=True)
    print(f"  cyclotomic exponents {{m: e_m}}: {dict(sorted(cyc_exps.items()))}", flush=True)
    print(f"  Taylor vs brute-force (n=0..{n_check-1}): match={match}", flush=True)
    print(f"    coeffs={coeffs}", flush=True)
    print(f"  modular coprimality witnesses (p_m, r_m, P(r_m) mod p_m): {witnesses}", flush=True)


def main():
    for q in (2, 3, 4, 5):
        solve_q(q)


if __name__ == "__main__":
    main()
