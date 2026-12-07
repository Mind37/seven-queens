"""Phase 2 (Route B) prototype for A252593:
Row-sorted positive-gap representation with D_4 permutation orbit reduction.

For each permutation pi in S_q (representing queen i at (r_i, c_{pi(i)}) with
r_0 < ... < r_{q-1} and c_0 < ... < c_{q-1}):
- Gap variables: u_a = r_{a+1} - r_a >= 1 (a=0..q-2), v_b = c_{b+1} - c_b >= 1 (b=0..q-2).
- Total variables: 2(q-1) (14 for q=8; all 4 boundary gaps eliminated analytically!).
- Diagonal hyperplanes: C(q, 2) (only 28 for q=8, not 112!).
- Only flats intersecting the STRICTLY POSITIVE orthant {u, v > 0} contribute!
  (If a flat F has no strictly positive solution, |F cap Z_{>=1}^{2q-2}| = 0, AND
  no subflat G > F can have one either, so entire infeasible subtrees are pruned!)
"""
from fractions import Fraction
from itertools import permutations
import time

MOD = 1_000_000_007


def d4_orbit_reps(q):
    """Return list of (canonical_perm, orbit_weight) for S_q under D_4 board symmetry.
    A permutation pi maps row i (0..q-1) to col pi[i] (0..q-1).
    D_4 acts on {(i, pi[i])} by 8 symmetries of the square [0..q-1]^2.
    """
    seen = set()
    reps = []
    for p in permutations(range(q)):
        if p in seen:
            continue
        pts = [(i, p[i]) for i in range(q)]
        orbit = set()
        for rot in range(4):
            for flip in (False, True):
                tpts = []
                for x, y in pts:
                    tx, ty = x, y
                    if flip:
                        tx = (q - 1) - tx
                    for _ in range(rot):
                        tx, ty = (q - 1) - ty, tx
                    tpts.append((tx, ty))
                tpts.sort()
                orbit.add(tuple(y for _, y in tpts))
        for o in orbit:
            seen.add(o)
        reps.append((min(orbit), len(orbit)))
    return reps


def diag_hyperplanes(pi):
    """Return the C(q, 2) diagonal attack equations in the 2(q-1) positive gap vars
    [u_0..u_{q-2}, v_0..v_{q-2}].
    Each equation is sum_{a=i}^{j-1} u_a - sum_{b=lo}^{hi-1} v_b = 0.
    """
    q = len(pi)
    m = q - 1
    nv = 2 * m
    hyps = []
    for i in range(q):
        for j in range(i + 1, q):
            row = [0] * nv
            for a in range(i, j):
                row[a] = 1
            lo, hi = (pi[i], pi[j]) if pi[i] < pi[j] else (pi[j], pi[i])
            for b in range(lo, hi):
                row[m + b] = -1
            hyps.append((i, j, tuple(row)))
    return hyps


def insert_row_mod(basis, row, nv):
    cur = [v % MOD for v in row]
    for p, brow in basis:
        f = cur[p]
        if f:
            cur = [(a - f * b) % MOD for a, b in zip(cur, brow)]
    new_p = -1
    for j in range(nv):
        if cur[j]:
            new_p = j
            break
    if new_p < 0:
        return None
    inv = pow(cur[new_p], MOD - 2, MOD)
    cur = tuple((v * inv) % MOD for v in cur)
    out = []
    inserted = False
    for p, brow in basis:
        if not inserted and new_p < p:
            out.append((new_p, cur))
            inserted = True
        f = brow[new_p]
        if f:
            brow = tuple((a - f * b) % MOD for a, b in zip(brow, cur))
        out.append((p, brow))
    if not inserted:
        out.append((new_p, cur))
    return tuple(out)


def is_in_span_mod(basis, row):
    cur = [v % MOD for v in row]
    for p, brow in basis:
        f = cur[p]
        if f:
            cur = [(a - f * b) % MOD for a, b in zip(cur, brow)]
    return not any(cur)


def closure_mask_mod(basis, hyps, known_mask=0):
    mask = known_mask
    for idx, (_, _, row) in enumerate(hyps):
        bit = 1 << idx
        if not (mask & bit) and is_in_span_mod(basis, row):
            mask |= bit
    return mask


def is_positive_feasible(int_rows, nv):
    """Exact Phase-I Simplex (Bland's rule) over Q:
    Check if there exists x in R^{nv} with x_k >= 1 for all k and A x = 0.
    Equivalently, with y_k = x_k - 1 >= 0: A y = -A * 1, y >= 0.
    """
    if not int_rows:
        return True
    # Quick sign check on individual rows
    for r in int_rows:
        has_pos = any(v > 0 for v in r)
        has_neg = any(v < 0 for v in r)
        if has_pos != has_neg:
            return False

    m = len(int_rows)
    # Build Phase-I tableau for A y + s = b (b >= 0), minimizing sum(s_i)
    # Columns: 0..nv-1 are y_j, nv..nv+m-1 are artificial s_i, last col is RHS
    ncols = nv + m
    tab = []
    for i, r in enumerate(int_rows):
        b_i = -sum(r)
        sign = -1 if b_i < 0 else 1
        row = [Fraction(sign * v) for v in r] + [Fraction(0)] * m + [Fraction(sign * b_i)]
        row[nv + i] = Fraction(1)
        tab.append(row)

    # Objective row: minimize sum(s_i) => maximize -sum(s_i).
    # Initial basic vars are s_i; eliminate s_i from objective: obj = -sum(rows) (for y and RHS), 0 for s_i
    obj = [Fraction(0)] * (ncols + 1)
    for row in tab:
        for j in range(nv):
            obj[j] -= row[j]
        obj[ncols] -= row[ncols]
    # Note: obj[j] is reduced cost c_bar_j = c_j - c_B^T B^{-1} A_j; since c_y = 0, c_s = 1,
    # c_bar_j = -sum_i A_{ij}. We pivot on any j with obj[j] < 0 (Bland: smallest such j).

    basis = [nv + i for i in range(m)]
    while True:
        # Entering variable: smallest j < ncols with obj[j] < 0
        enter = -1
        for j in range(ncols):
            if obj[j] < 0:
                enter = j
                break
        if enter < 0:
            break
        # Leaving variable: minimum ratio tab[i][ncols] / tab[i][enter] for tab[i][enter] > 0
        # Tie-break by smallest basic variable index (Bland's rule)
        leave = -1
        best_ratio = None
        for i in range(m):
            a_ie = tab[i][enter]
            if a_ie > 0:
                ratio = tab[i][ncols] / a_ie
                if leave < 0 or ratio < best_ratio or (ratio == best_ratio and basis[i] < basis[leave]):
                    leave = i
                    best_ratio = ratio
        if leave < 0:
            break  # shouldn't happen since sum(s) >= 0 is bounded below
        # Pivot on (leave, enter)
        piv = tab[leave][enter]
        piv_row = [v / piv for v in tab[leave]]
        tab[leave] = piv_row
        for i in range(m):
            if i != leave:
                f = tab[i][enter]
                if f != 0:
                    tab[i] = [a - f * b for a, b in zip(tab[i], piv_row)]
        f = obj[enter]
        if f != 0:
            obj = [a - f * b for a, b in zip(obj, piv_row)]
        basis[leave] = enter

    # Optimal objective value is -obj[ncols]; feasible iff == 0
    return obj[ncols] == 0


def rref_exact(rows, nv):
    m = [[Fraction(v) for v in r] for r in rows]
    r = 0
    nrows = len(m)
    for col in range(nv):
        piv = next((i for i in range(r, nrows) if m[i][col] != 0), None)
        if piv is None:
            continue
        m[r], m[piv] = m[piv], m[r]
        inv = Fraction(1, 1) / m[r][col]
        row_r = [v * inv for v in m[r]]
        m[r] = row_r
        for i in range(nrows):
            if i != r and m[i][col] != 0:
                f = m[i][col]
                m[i] = [a - f * b for a, b in zip(m[i], row_r)]
        r += 1
        if r == nrows:
            break
    return tuple(tuple(m[i]) for i in range(r))


def enumerate_positive_flats(pi):
    """Enumerate all positive-orthant feasible flats of the C(q,2) diagonal hyperplanes
    and compute their Mobius function mu(0, F).
    """
    q = len(pi)
    nv = 2 * (q - 1)
    hyps = diag_hyperplanes(pi)
    nh = len(hyps)
    full_mask = (1 << nh) - 1

    # mask -> (rank, mod_basis, int_rows_subset)
    flats = {0: (0, (), ())}
    by_rank = {0: [0]}

    # Track masks already known infeasible so we don't re-run LP on duplicates
    infeasible = set()

    for rk in range(nv - 1):
        curr = by_rank.get(rk, [])
        if not curr:
            break
        for mask in curr:
            _, basis, irows = flats[mask]
            remaining = full_mask ^ mask
            while remaining:
                lsb = remaining & -remaining
                idx = lsb.bit_length() - 1
                new_basis = insert_row_mod(basis, hyps[idx][2], nv)
                new_mask = closure_mask_mod(new_basis, hyps, mask | lsb)
                remaining &= ~new_mask
                if new_mask in flats or new_mask in infeasible:
                    continue
                new_irows = irows + (hyps[idx][2],)
                if is_positive_feasible(new_irows, nv):
                    new_rk = rk + 1
                    flats[new_mask] = (new_rk, new_basis, new_irows)
                    by_rank.setdefault(new_rk, []).append(new_mask)
                else:
                    infeasible.add(new_mask)

    # Mobius function on the positive-feasible subposet (a meet-semilattice / lower order ideal!)
    # Because feasibility is downward-closed (if F is feasible and G < F, then F subset G so G is feasible!),
    # the Mobius function on the feasible lower ideal is IDENTICAL to the full lattice Mobius function!
    mu = {0: 1}
    sorted_masks = []
    for rk in sorted(by_rank):
        sorted_masks.extend(by_rank[rk])

    for f_mask in sorted_masks:
        if f_mask == 0:
            continue
        f_rk = flats[f_mask][0]
        s = 0
        for g_rk in range(f_rk):
            for g_mask in by_rank[g_rk]:
                if (g_mask & f_mask) == g_mask:
                    s += mu[g_mask]
        mu[f_mask] = -s

    return hyps, flats, mu


def count_gap_flat(int_rows, q, n):
    """Compute sum_{u,v >= 1, A[u;v]=0} (n - S_r)_+ * (n - S_c)_+ for small n (verification)."""
    m = q - 1
    nv = 2 * m
    if n <= m:
        return 0
    ex = rref_exact(int_rows, nv)
    pivs = [next(idx for idx, v in enumerate(r) if v != 0) for r in ex]
    piv_set = set(pivs)
    free = [v for v in range(nv) if v not in piv_set]
    d = len(free)
    piv_exprs = []
    for r, p in zip(ex, pivs):
        terms = [(fi, -r[fv]) for fi, fv in enumerate(free) if r[fv] != 0]
        piv_exprs.append((p, terms))

    # Each u_a <= n - m (since all other m-1 u's are >= 1 and sum u <= n-1)
    max_g = n - m
    total = 0
    vals = [0] * d

    def rec(idx, cur_sr, cur_sc):
        nonlocal total
        if cur_sr >= n or cur_sc >= n:
            return
        if idx == d:
            coords = [0] * nv
            for fi, fv in enumerate(free):
                coords[fv] = vals[fi]
            for p, terms in piv_exprs:
                s = Fraction(0)
                for fi, coeff in terms:
                    s += coeff * vals[fi]
                if s.denominator != 1 or s < 1:
                    return
                coords[p] = int(s)
            sr = sum(coords[:m])
            sc = sum(coords[m:])
            if sr < n and sc < n:
                total += (n - sr) * (n - sc)
            return
        fv = free[idx]
        is_r = fv < m
        rem_bound = (n - 1 - cur_sr) if is_r else (n - 1 - cur_sc)
        hi = min(max_g, rem_bound)
        for v in range(1, hi + 1):
            vals[idx] = v
            if is_r:
                rec(idx + 1, cur_sr + v, cur_sc)
            else:
                rec(idx + 1, cur_sr, cur_sc + v)

    rec(0, 0, 0)
    return total


def brute_force_queens(q, n):
    cells = [(x, y) for x in range(n) for y in range(n)]
    cnt = 0

    def ok(p1, p2):
        return (
            p1[0] != p2[0]
            and p1[1] != p2[1]
            and p1[0] - p1[1] != p2[0] - p2[1]
            and p1[0] + p1[1] != p2[0] + p2[1]
        )

    def rec(start, chosen):
        nonlocal cnt
        if len(chosen) == q:
            cnt += 1
            return
        rem = q - len(chosen)
        for i in range(start, len(cells) - rem + 1):
            c = cells[i]
            if all(ok(c, prev) for prev in chosen):
                chosen.append(c)
                rec(i + 1, chosen)
                chosen.pop()

    rec(0, [])
    return cnt


def main():
    for q in range(2, 6):
        t0 = time.time()
        reps = d4_orbit_reps(q)
        total_flats = 0
        max_flats_orbit = 0
        min_flats_orbit = 10**9
        orbit_data = []
        for pi, weight in reps:
            hyps, flats, mu = enumerate_positive_flats(pi)
            nf = len(flats)
            total_flats += nf
            max_flats_orbit = max(max_flats_orbit, nf)
            min_flats_orbit = min(min_flats_orbit, nf)
            orbit_data.append((pi, weight, flats, mu))
        dt = time.time() - t0
        print(f"=== q = {q} ({dt:.2f}s) ===", flush=True)
        print(f"  D_4 permutation orbits: {len(reps)} (total perms: {sum(w for _, w in reps)})", flush=True)
        print(f"  feasible positive flats across orbits: total={total_flats}, min={min_flats_orbit}, max={max_flats_orbit}, avg={total_flats/len(reps):.1f}", flush=True)

        # Verify against brute force on small n
        test_ns = list(range(1, 8)) if q <= 4 else list(range(1, 8))
        vals_b = []
        vals_bf = []
        for n in test_ns:
            s = 0
            for pi, weight, flats, mu in orbit_data:
                for fm, (_, _, irows) in flats.items():
                    w_mu = mu[fm]
                    if w_mu != 0:
                        s += weight * w_mu * count_gap_flat(irows, q, n)
            vals_b.append(s)
            vals_bf.append(brute_force_queens(q, n))
        print(f"  verification n=1..7: match={vals_b == vals_bf}  routeB={vals_b}  bf={vals_bf}", flush=True)


if __name__ == "__main__":
    main()
