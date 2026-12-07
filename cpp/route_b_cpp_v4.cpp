// Route B C++ Engine v4 for A252593: v3's symbolic pipeline (flats, blocks by cones or MacMahon/Elliott, Omega in
// lambda), restructured into two stages so that every denominator is expanded once:
//   Stage A  per orbit: exact i128 univariate terms of A(z), grouped by denominator, spilled to partitioned files.
//   Stage B  exact merge per denominator across all orbits; D_full bound from nonzero integer sums only; M chosen
//            from the bound with a CRT range check; one expansion per denominator modulo the CRT primes; then
//            CRT, the Lemma 2 tail check, reduction and witnesses exactly as in v3.
//
// Compile:
//   g++ -O3 -std=c++17 -pthread -I/opt/homebrew/include -L/opt/homebrew/lib \
//       route_b_cpp_v4.cpp -o route_b_cpp_v4 -lgmpxx -lgmp
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <shared_mutex>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <fstream>
#include <sstream>
#include <vector>
#include <dirent.h>
#include <sys/stat.h>
#include <climits>

#include <gmpxx.h>
#include <sys/resource.h>

static double rss_gb() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
#if defined(__APPLE__)
    return ru.ru_maxrss / (1024.0 * 1024.0 * 1024.0); // bytes on macOS
#else
    return ru.ru_maxrss / (1024.0 * 1024.0); // KiB on Linux
#endif
}

using i64 = int64_t;
using u64 = uint64_t;
using u32 = uint32_t;
using u16 = uint16_t;
using i128 = __int128_t;
using u128 = __uint128_t;

static constexpr u64 RREF_MOD = 1000000007ULL;

static constexpr int NUM_PRIMES = 5;
static constexpr u64 CRT_PRIMES[NUM_PRIMES] = {
    2305843009213693951ULL,
    2305843009213693921ULL,
    2305843009213693907ULL,
    2305843009213693723ULL,
    2305843009213693693ULL
};

static inline u64 mod_pow(u64 a, u64 e, u64 m) {
    u64 r = 1;
    a %= m;
    while (e) {
        if (e & 1) r = (u128)r * a % m;
        a = (u128)a * a % m;
        e >>= 1;
    }
    return r;
}

static inline u64 add_mod(u64 a, u64 b, u64 m) {
    u64 s = a + b;
    return s >= m ? s - m : s;
}

static inline u64 i128_to_mod(i128 x, u64 m) {
    if (x >= 0) return (u64)(x % (i128)m);
    u64 r = (u64)((-x) % (i128)m);
    return r == 0 ? 0 : m - r;
}

static inline i128 abs128(i128 x) { return x < 0 ? -x : x; }

// ---- Overflow audit (v3): any i128 coefficient overflow, int16 exponent wrap, or a dropped
// negative-exponent term invalidates the result; finalize_and_report refuses RIGOROUS MODE then. ----
static std::atomic<u64> g_ovf128{0}, g_ovf16{0}, g_negexp{0};
static inline void ckadd(i128& dst, i128 v) {
    if (__builtin_add_overflow(dst, v, &dst)) g_ovf128.fetch_add(1, std::memory_order_relaxed);
}
static inline i128 ckmul(i128 a, i128 b) {
    i128 r;
    if (__builtin_mul_overflow(a, b, &r)) g_ovf128.fetch_add(1, std::memory_order_relaxed);
    return r;
}
static inline int16_t ck16(i128 v) {
    if (v < INT16_MIN || v > INT16_MAX) g_ovf16.fetch_add(1, std::memory_order_relaxed);
    return (int16_t)v;
}

static i128 gcd128(i128 a, i128 b) {
    a = abs128(a);
    b = abs128(b);
    while (b != 0) {
        i128 t = a % b;
        a = b;
        b = t;
    }
    return a;
}

struct Frac {
    i128 num, den;
    Frac(i128 n = 0, i128 d = 1) {
        if (d < 0) { n = -n; d = -d; }
        if (n == 0) { num = 0; den = 1; }
        else {
            i128 g = gcd128(n, d);
            num = n / g;
            den = d / g;
        }
    }
    bool is_zero() const { return num == 0; }
    Frac operator+(const Frac& o) const {
        i128 g = gcd128(den, o.den);
        return Frac(num * (o.den / g) + o.num * (den / g), (den / g) * o.den);
    }
    Frac operator-(const Frac& o) const {
        i128 g = gcd128(den, o.den);
        return Frac(num * (o.den / g) - o.num * (den / g), (den / g) * o.den);
    }
    Frac operator*(const Frac& o) const {
        i128 g1 = gcd128(num, o.den);
        i128 g2 = gcd128(o.num, den);
        return Frac((num / g1) * (o.num / g2), (den / g2) * (o.den / g1));
    }
    Frac operator/(const Frac& o) const {
        return (*this) * Frac(o.den, o.num);
    }
    bool operator<(const Frac& o) const { return num * o.den < o.num * den; }
    bool operator==(const Frac& o) const { return num == o.num && den == o.den; }
};

// ---------------------------------------------------------------------------
// D_4 permutation orbits
// ---------------------------------------------------------------------------

struct Orbit {
    std::vector<int> pi;
    int weight;
};

std::vector<Orbit> d4_orbit_reps(int q) {
    std::vector<int> p(q);
    std::iota(p.begin(), p.end(), 0);
    std::set<std::vector<int>> seen;
    std::vector<Orbit> reps;
    do {
        if (seen.count(p)) continue;
        std::set<std::vector<int>> orb;
        for (int rot = 0; rot < 4; ++rot) {
            for (int flip = 0; flip < 2; ++flip) {
                std::vector<std::pair<int, int>> pts(q);
                for (int i = 0; i < q; ++i) {
                    int x = i, y = p[i];
                    if (flip) x = (q - 1) - x;
                    for (int r = 0; r < rot; ++r) {
                        int nx = (q - 1) - y;
                        int ny = x;
                        x = nx; y = ny;
                    }
                    pts[i] = {x, y};
                }
                std::sort(pts.begin(), pts.end());
                std::vector<int> qperm(q);
                for (int i = 0; i < q; ++i) qperm[i] = pts[i].second;
                orb.insert(qperm);
            }
        }
        for (const auto& o : orb) seen.insert(o);
        reps.push_back({*orb.begin(), (int)orb.size()});
    } while (std::next_permutation(p.begin(), p.end()));
    return reps;
}

// ---------------------------------------------------------------------------
// Mod-P RREF & Positive-Orthant Simplex
// ---------------------------------------------------------------------------

static constexpr int MAX_NV = 14;

struct ModBasis {
    int rk = 0;
    std::array<int, MAX_NV> piv{};
    std::array<std::array<u32, MAX_NV>, MAX_NV> rows{};
};

bool insert_row_mod(const ModBasis& base, const int8_t* row, int nv, ModBasis& out) {
    u64 cur[MAX_NV];
    for (int j = 0; j < nv; ++j) {
        int v = row[j];
        cur[j] = v >= 0 ? (u64)v : (RREF_MOD - (u64)(-v));
    }
    for (int i = 0; i < base.rk; ++i) {
        int p = base.piv[i];
        u64 f = cur[p];
        if (f) {
            const auto& brow = base.rows[i];
            for (int j = p; j < nv; ++j) {
                if (brow[j]) cur[j] = (cur[j] + RREF_MOD - (f * brow[j]) % RREF_MOD) % RREF_MOD;
            }
        }
    }
    int new_p = -1;
    for (int j = 0; j < nv; ++j) {
        if (cur[j]) { new_p = j; break; }
    }
    if (new_p < 0) return false;
    u64 inv = mod_pow(cur[new_p], RREF_MOD - 2, RREF_MOD);
    std::array<u32, MAX_NV> nrow{};
    for (int j = new_p; j < nv; ++j) {
        nrow[j] = (u32)((cur[j] * inv) % RREF_MOD);
    }

    out.rk = base.rk + 1;
    int dst = 0;
    bool inserted = false;
    for (int i = 0; i < base.rk; ++i) {
        if (!inserted && new_p < base.piv[i]) {
            out.piv[dst] = new_p;
            out.rows[dst] = nrow;
            ++dst;
            inserted = true;
        }
        out.piv[dst] = base.piv[i];
        out.rows[dst] = base.rows[i];
        u64 f = out.rows[dst][new_p];
        if (f) {
            for (int j = new_p; j < nv; ++j) {
                if (nrow[j]) {
                    out.rows[dst][j] = (u32)((out.rows[dst][j] + RREF_MOD - (f * nrow[j]) % RREF_MOD) % RREF_MOD);
                }
            }
        }
        ++dst;
    }
    if (!inserted) {
        out.piv[dst] = new_p;
        out.rows[dst] = nrow;
    }
    return true;
}

bool is_in_span_mod(const ModBasis& base, const int8_t* row, int nv) {
    u64 cur[MAX_NV];
    for (int j = 0; j < nv; ++j) {
        int v = row[j];
        cur[j] = v >= 0 ? (u64)v : (RREF_MOD - (u64)(-v));
    }
    for (int i = 0; i < base.rk; ++i) {
        int p = base.piv[i];
        u64 f = cur[p];
        if (f) {
            const auto& brow = base.rows[i];
            for (int j = p; j < nv; ++j) {
                if (brow[j]) cur[j] = (cur[j] + RREF_MOD - (f * brow[j]) % RREF_MOD) % RREF_MOD;
            }
        }
    }
    for (int j = 0; j < nv; ++j) if (cur[j]) return false;
    return true;
}

bool is_positive_feasible_exact(const std::vector<std::array<int8_t, MAX_NV>>& rows, int nv) {
    int m = (int)rows.size();
    if (m == 0) return true;
    int ncols = nv + m;
    std::vector<std::vector<Frac>> tab(m, std::vector<Frac>(ncols + 1, Frac(0)));
    for (int i = 0; i < m; ++i) {
        int sum_r = 0;
        for (int j = 0; j < nv; ++j) sum_r += rows[i][j];
        int b_i = -sum_r;
        int sign = (b_i < 0) ? -1 : 1;
        for (int j = 0; j < nv; ++j) tab[i][j] = Frac(sign * rows[i][j]);
        tab[i][nv + i] = Frac(1);
        tab[i][ncols] = Frac(sign * b_i);
    }
    std::vector<Frac> obj(ncols + 1, Frac(0));
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < nv; ++j) obj[j] = obj[j] - tab[i][j];
        obj[ncols] = obj[ncols] - tab[i][ncols];
    }
    std::vector<int> basis(m);
    for (int i = 0; i < m; ++i) basis[i] = nv + i;

    while (true) {
        int enter = -1;
        for (int j = 0; j < ncols; ++j) {
            if (obj[j].num < 0) { enter = j; break; }
        }
        if (enter < 0) break;
        int leave = -1;
        Frac best_ratio(0);
        for (int i = 0; i < m; ++i) {
            if (tab[i][enter].num > 0) {
                Frac ratio = tab[i][ncols] / tab[i][enter];
                if (leave < 0 || ratio < best_ratio || (ratio == best_ratio && basis[i] < basis[leave])) {
                    leave = i;
                    best_ratio = ratio;
                }
            }
        }
        if (leave < 0) break;
        Frac piv = tab[leave][enter];
        for (int j = 0; j <= ncols; ++j) tab[leave][j] = tab[leave][j] / piv;
        for (int i = 0; i < m; ++i) {
            if (i != leave && !tab[i][enter].is_zero()) {
                Frac f = tab[i][enter];
                for (int j = 0; j <= ncols; ++j) tab[i][j] = tab[i][j] - f * tab[leave][j];
            }
        }
        if (!obj[enter].is_zero()) {
            Frac f = obj[enter];
            for (int j = 0; j <= ncols; ++j) obj[j] = obj[j] - f * tab[leave][j];
        }
        basis[leave] = enter;
    }
    return obj[ncols].is_zero();
}

static std::atomic<u64> g_exact_simplex_fallbacks{0};

// Feasibility decides which flats exist, and dropping a feasible flat would lose terms, so it is decided in exact
// rational arithmetic. The floating-point simplex below is kept only for reference (is_positive_feasible_float).
bool is_positive_feasible(const std::vector<std::array<int8_t, MAX_NV>>& rows, int nv) {
    return is_positive_feasible_exact(rows, nv);
}

bool is_positive_feasible_float(const std::vector<std::array<int8_t, MAX_NV>>& rows, int nv) {
    int m = (int)rows.size();
    if (m == 0) return true;
    int ncols = nv + m;
    double tab[MAX_NV][2 * MAX_NV + 1];
    double obj[2 * MAX_NV + 1];
    int basis[MAX_NV];

    std::memset(obj, 0, sizeof(double) * (ncols + 1));
    for (int i = 0; i < m; ++i) {
        int sum_r = 0;
        for (int j = 0; j < nv; ++j) sum_r += rows[i][j];
        int b_i = -sum_r;
        double sign = (b_i < 0) ? -1.0 : 1.0;
        for (int j = 0; j < nv; ++j) {
            double val = sign * rows[i][j];
            tab[i][j] = val;
            obj[j] -= val;
        }
        for (int j = nv; j < ncols; ++j) tab[i][j] = 0.0;
        tab[i][nv + i] = 1.0;
        double rhs = sign * b_i;
        tab[i][ncols] = rhs;
        obj[ncols] -= rhs;
        basis[i] = nv + i;
    }

    int iter = 0;
    const int MAX_ITER = 200;
    while (iter++ < MAX_ITER) {
        int enter = -1;
        double best_c = -1e-11;
        for (int j = 0; j < ncols; ++j) {
            if (obj[j] < best_c) { best_c = obj[j]; enter = j; }
        }
        if (enter < 0) break;
        int leave = -1;
        double best_ratio = 1e300;
        for (int i = 0; i < m; ++i) {
            double a = tab[i][enter];
            if (a > 1e-11) {
                double r = tab[i][ncols] / a;
                if (r < best_ratio - 1e-12 || (std::fabs(r - best_ratio) <= 1e-12 && (leave < 0 || basis[i] < basis[leave]))) {
                    best_ratio = r;
                    leave = i;
                }
            }
        }
        if (leave < 0) break;
        double piv = tab[leave][enter];
        double inv_piv = 1.0 / piv;
        for (int j = 0; j <= ncols; ++j) tab[leave][j] *= inv_piv;
        for (int i = 0; i < m; ++i) {
            if (i != leave) {
                double f = tab[i][enter];
                if (std::fabs(f) > 1e-15) {
                    for (int j = 0; j <= ncols; ++j) tab[i][j] -= f * tab[leave][j];
                }
            }
        }
        double fo = obj[enter];
        if (std::fabs(fo) > 1e-15) {
            for (int j = 0; j <= ncols; ++j) obj[j] -= fo * tab[leave][j];
        }
        basis[leave] = enter;
    }

    double opt = -obj[ncols];
    if (iter >= MAX_ITER || (opt > 1e-9 && opt < 1e-4) || opt < -1e-7) {
        g_exact_simplex_fallbacks.fetch_add(1, std::memory_order_relaxed);
        return is_positive_feasible_exact(rows, nv);
    }
    return opt <= 1e-9;
}

// ---------------------------------------------------------------------------
// Primitive Integer RREF & Connected Block Splitting
// ---------------------------------------------------------------------------

struct BlockKey {
    int nu, nv;
    std::vector<std::vector<int>> rows;
    bool operator==(const BlockKey& o) const {
        return nu == o.nu && nv == o.nv && rows == o.rows;
    }
};

struct BlockKeyHash {
    size_t operator()(const BlockKey& k) const {
        size_t h = ((size_t)k.nu * 1315423911ULL) ^ ((size_t)k.nv * 2654435761ULL);
        for (const auto& r : k.rows) {
            for (int v : r) {
                h ^= std::hash<int>{}(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            }
            h ^= 0x517cc1b727220a95ULL;
        }
        return h;
    }
};

// Sparsify a set of integer rows by greedy pairwise L1 reduction (preserving row space over Q
// and avoiding artificial +-2 fill-in that RREF creates!).
std::vector<std::vector<int>> l1_sparsify_rows(std::vector<std::vector<int>> rows, int nv) {
    int r = (int)rows.size();
    auto l1_norm = [&](const std::vector<int>& v) {
        int s = 0;
        for (int x : v) s += std::abs(x);
        return s;
    };
    auto max_abs = [&](const std::vector<int>& v) {
        int m = 0;
        for (int x : v) if (std::abs(x) > m) m = std::abs(x);
        return m;
    };
    auto normalize_row = [&](std::vector<int>& v) {
        int g = 0;
        for (int x : v) g = std::gcd(g, std::abs(x));
        if (g > 1) for (int& x : v) x /= g;
        for (int x : v) {
            if (x != 0) {
                if (x < 0) for (int& y : v) y = -y;
                break;
            }
        }
    };
    for (auto& row : rows) normalize_row(row);

    bool improved = true;
    int passes = 0;
    while (improved && passes++ < 20) {
        improved = false;
        for (int i = 0; i < r; ++i) {
            int li = l1_norm(rows[i]);
            int mi = max_abs(rows[i]);
            for (int j = 0; j < r; ++j) {
                if (i == j) continue;
                for (int sign : {-1, 1}) {
                    std::vector<int> cand(nv);
                    int lc = 0, mc = 0;
                    for (int k = 0; k < nv; ++k) {
                        int val = rows[i][k] + sign * rows[j][k];
                        cand[k] = val;
                        int av = std::abs(val);
                        lc += av;
                        if (av > mc) mc = av;
                    }
                    if (lc == 0) continue;
                    // Strictly reduce max_abs, or strictly reduce L1 without increasing max_abs
                    if (mc < mi || (mc <= mi && lc < li)) {
                        normalize_row(cand);
                        rows[i] = std::move(cand);
                        li = l1_norm(rows[i]);
                        mi = max_abs(rows[i]);
                        improved = true;
                    }
                }
            }
        }
    }
    return rows;
}

std::vector<std::vector<int>> primitive_int_rref(const std::vector<std::array<int8_t, MAX_NV>>& int_rows, int nv) {
    int nrows = (int)int_rows.size();
    if (nrows == 0) return {};
    // Start from the raw {-1, 0, +1} rows and L1-sparsify them!
    // (Since raw_rows are already linearly independent from BFS rank-by-rank construction,
    // L1-sparsification preserves exact rank and exposes disconnected components without +-2 blowup.)
    std::vector<std::vector<int>> raw(nrows, std::vector<int>(nv));
    for (int i = 0; i < nrows; ++i)
        for (int j = 0; j < nv; ++j)
            raw[i][j] = int_rows[i][j];
    return l1_sparsify_rows(std::move(raw), nv);
}

void split_connected_blocks(
    const std::vector<std::array<int8_t, MAX_NV>>& raw_rows,
    int m,
    int& free_u,
    int& free_v,
    std::vector<BlockKey>& blocks)
{
    blocks.clear();
    if (raw_rows.empty()) {
        free_u = m;
        free_v = m;
        return;
    }
    int nv = 2 * m;
    auto rrows = primitive_int_rref(raw_rows, nv);
    int parent[MAX_NV];
    bool used[MAX_NV] = {};
    for (int i = 0; i < nv; ++i) parent[i] = i;

    auto find = [&](int a) {
        while (parent[a] != a) {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        return a;
    };

    for (const auto& r : rrows) {
        int first = -1;
        for (int j = 0; j < nv; ++j) {
            if (r[j] != 0) {
                used[j] = true;
                if (first < 0) first = j;
                else {
                    int ra = find(first), rb = find(j);
                    if (ra != rb) parent[rb] = ra;
                }
            }
        }
    }

    free_u = 0;
    for (int j = 0; j < m; ++j) if (!used[j]) ++free_u;
    free_v = 0;
    for (int j = m; j < nv; ++j) if (!used[j]) ++free_v;

    std::vector<int> comps[MAX_NV];
    for (int j = 0; j < nv; ++j) if (used[j]) comps[find(j)].push_back(j);

    for (int rep = 0; rep < nv; ++rep) {
        if (comps[rep].empty()) continue;
        std::vector<int> uv, vv;
        for (int v : comps[rep]) {
            if (v < m) uv.push_back(v);
            else vv.push_back(v);
        }
        BlockKey bk;
        bk.nu = (int)uv.size();
        bk.nv = (int)vv.size();
        for (const auto& r : rrows) {
            bool any = false;
            for (int v : comps[rep]) if (r[v] != 0) { any = true; break; }
            if (!any) continue;
            std::vector<int> sr;
            sr.reserve(bk.nu + bk.nv);
            for (int v : uv) sr.push_back(r[v]);
            for (int v : vv) sr.push_back(r[v]);
            bk.rows.push_back(std::move(sr));
        }
        std::sort(bk.rows.begin(), bk.rows.end());
        blocks.push_back(std::move(bk));
    }
}

// ---------------------------------------------------------------------------
// Bivariate Short-Rational GF Representation
// ---------------------------------------------------------------------------

struct Pair16 {
    int16_t x, y;
    bool operator==(const Pair16& o) const { return x == o.x && y == o.y; }
    bool operator<(const Pair16& o) const { return x != o.x ? x < o.x : y < o.y; }
};

struct BivKey {
    Pair16 num;
    std::vector<Pair16> den;
    bool operator==(const BivKey& o) const { return num == o.num && den == o.den; }
};

struct BivKeyHash {
    size_t operator()(const BivKey& k) const {
        size_t h = ((u64)(u16)k.num.x << 16) ^ (u16)k.num.y;
        h *= 1099511628211ULL;
        h ^= k.den.size();
        for (const auto& p : k.den) {
            h ^= ((u64)(u16)p.x << 16) | (u16)p.y;
            h *= 1099511628211ULL;
        }
        return h;
    }
};

using BivGF = std::unordered_map<BivKey, i128, BivKeyHash>;
using BivVec = std::vector<std::pair<BivKey, i128>>;

BivVec to_biv_vec(const BivGF& gf) {
    BivVec out;
    out.reserve(gf.size());
    for (const auto& kv : gf) {
        if (kv.second != 0) out.emplace_back(kv.first, kv.second);
    }
    return out;
}

BivVec swap_biv_vec(const BivVec& v) {
    BivVec out;
    out.reserve(v.size());
    for (const auto& kv : v) {
        BivKey nk;
        nk.num = {kv.first.num.y, kv.first.num.x};
        nk.den.reserve(kv.first.den.size());
        for (const auto& p : kv.first.den) nk.den.push_back({p.y, p.x});
        std::sort(nk.den.begin(), nk.den.end());
        out.emplace_back(std::move(nk), kv.second);
    }
    return out;
}

BivGF swap_biv(const BivGF& gf) {
    BivGF out;
    out.reserve(gf.size());
    for (const auto& kv : gf) {
        if (kv.second == 0) continue;
        BivKey nk;
        nk.num = {kv.first.num.y, kv.first.num.x};
        nk.den.reserve(kv.first.den.size());
        for (const auto& p : kv.first.den) nk.den.push_back({p.y, p.x});
        std::sort(nk.den.begin(), nk.den.end());
        ckadd(out[std::move(nk)], kv.second);
    }
    return out;
}

BivGF multiply_biv(const BivGF& a, const BivVec& b) {
    BivGF out;
    out.reserve(a.size() * b.size());
    for (const auto& ka : a) {
        for (const auto& kb : b) {
            BivKey nk;
            nk.num = {ck16(ka.first.num.x + kb.first.num.x),
                      ck16(ka.first.num.y + kb.first.num.y)};
            nk.den.reserve(ka.first.den.size() + kb.first.den.size());
            nk.den.insert(nk.den.end(), ka.first.den.begin(), ka.first.den.end());
            nk.den.insert(nk.den.end(), kb.first.den.begin(), kb.first.den.end());
            std::sort(nk.den.begin(), nk.den.end());
            ckadd(out[std::move(nk)], ckmul(ka.second, kb.second));
        }
    }
    for (auto it = out.begin(); it != out.end(); ) {
        if (it->second == 0) it = out.erase(it);
        else ++it;
    }
    return out;
}

// ---------------------------------------------------------------------------
// NEW IN V2: Exact Primal-Cone Solver for d = N - r in {1, 2, 3}
// ---------------------------------------------------------------------------

// Compute exact Z-basis B (N x d) of ker_Z(A) via column Hermite Normal Form: A U = [H | 0].
// Returns true on success (never fails unless __int128 overflows, which won't happen for N <= 14).
bool integer_kernel_basis(const BlockKey& blk, std::vector<std::vector<i128>>& B) {
    int r = (int)blk.rows.size();
    int N = blk.nu + blk.nv;
    int d = N - r;
    std::vector<std::vector<i128>> M(r, std::vector<i128>(N));
    std::vector<std::vector<i128>> U(N, std::vector<i128>(N, 0));
    for (int i = 0; i < r; ++i)
        for (int j = 0; j < N; ++j)
            M[i][j] = blk.rows[i][j];
    for (int i = 0; i < N; ++i) U[i][i] = 1;

    for (int row = 0; row < r; ++row) {
        while (true) {
            int piv_col = -1;
            i128 best_abs = 0;
            int nz_count = 0;
            for (int j = row; j < N; ++j) {
                if (M[row][j] != 0) {
                    ++nz_count;
                    i128 a = abs128(M[row][j]);
                    if (piv_col < 0 || a < best_abs) {
                        best_abs = a;
                        piv_col = j;
                    }
                }
            }
            if (piv_col < 0) return false; // rank deficient
            if (piv_col != row) {
                for (int i = 0; i < r; ++i) std::swap(M[i][row], M[i][piv_col]);
                for (int i = 0; i < N; ++i) std::swap(U[i][row], U[i][piv_col]);
            }
            if (M[row][row] < 0) {
                for (int i = 0; i < r; ++i) M[i][row] = -M[i][row];
                for (int i = 0; i < N; ++i) U[i][row] = -U[i][row];
            }
            if (nz_count == 1) break;
            i128 piv = M[row][row];
            for (int j = row + 1; j < N; ++j) {
                if (M[row][j] != 0) {
                    i128 q = M[row][j] / piv;
                    if (q != 0) {
                        for (int i = 0; i < r; ++i) M[i][j] -= q * M[i][row];
                        for (int i = 0; i < N; ++i) U[i][j] -= q * U[i][row];
                    }
                }
            }
        }
    }

    B.assign(N, std::vector<i128>(d));
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < d; ++k)
            B[i][k] = U[i][r + k];
    return true;
}

// Compute 2D or 3D lower-triangular HNF of a d x d integer matrix R (columns = rays R_0..R_{d-1}).
// Actually we want row-HNF or col-HNF of R^T so that {t in Z^d mod R*Z^d} is enumerated cleanly:
// If R * V = H is LOWER triangular (col ops on R preserve the lattice R * Z^d!),
// then H[0][0] * ... * H[d-1][d-1] = |det(R)|, and every coset in Z^d / (R Z^d) has a UNIQUE
// representative (x_0, ..., x_{d-1}) with 0 <= x_i < H[i][i]!!
void col_hnf_lower(std::vector<std::vector<i128>> H, int d, std::vector<i128>& diag) {
    for (int row = 0; row < d; ++row) {
        while (true) {
            int piv = -1;
            i128 best = 0;
            int nz = 0;
            for (int j = row; j < d; ++j) {
                if (H[row][j] != 0) {
                    ++nz;
                    i128 a = abs128(H[row][j]);
                    if (piv < 0 || a < best) { best = a; piv = j; }
                }
            }
            if (piv != row) {
                for (int i = 0; i < d; ++i) std::swap(H[i][row], H[i][piv]);
            }
            if (H[row][row] < 0) {
                for (int i = 0; i < d; ++i) H[i][row] = -H[i][row];
            }
            if (nz == 1) break;
            i128 p = H[row][row];
            for (int j = row + 1; j < d; ++j) {
                if (H[row][j] != 0) {
                    i128 q = H[row][j] / p;
                    if (q != 0) {
                        for (int i = 0; i < d; ++i) H[i][j] -= q * H[i][row];
                    }
                }
            }
        }
    }
    diag.resize(d);
    for (int i = 0; i < d; ++i) diag[i] = H[i][i];
}

// Positive modulo in [0, m-1] or [1, m]
static inline i128 mod_0_to_m_minus_1(i128 a, i128 m) {
    i128 r = a % m;
    return r < 0 ? r + m : r;
}

static inline i128 mod_1_to_m(i128 a, i128 m) {
    i128 r = a % m;
    if (r <= 0) r += m;
    return r;
}

// Exact determinant of a d x d integer matrix (d <= 8) via Bareiss fraction-free elim.
i128 det_exact(const std::vector<std::vector<i128>>& M_in, int d) {
    if (d == 1) return M_in[0][0];
    if (d == 2) return M_in[0][0] * M_in[1][1] - M_in[0][1] * M_in[1][0];
    std::vector<std::vector<i128>> A = M_in;
    i128 sign = 1;
    i128 prev = 1;
    for (int k = 0; k < d - 1; ++k) {
        int piv = -1;
        for (int i = k; i < d; ++i) if (A[i][k] != 0) { piv = i; break; }
        if (piv < 0) return 0;
        if (piv != k) {
            std::swap(A[k], A[piv]);
            sign = -sign;
        }
        i128 pk = A[k][k];
        for (int i = k + 1; i < d; ++i) {
            for (int j = k + 1; j < d; ++j) {
                A[i][j] = (A[i][j] * pk - A[i][k] * A[k][j]) / prev;
            }
            A[i][k] = 0;
        }
        prev = pk;
    }
    return sign * A[d - 1][d - 1];
}

// 1D nullspace of (d-1) x d matrix via maximal minors.
std::vector<i128> null_1d(const std::vector<std::vector<i128>>& rows, int d) {
    std::vector<i128> v(d);
    for (int c = 0; c < d; ++c) {
        std::vector<std::vector<i128>> minor(d - 1, std::vector<i128>(d - 1));
        for (int i = 0; i < d - 1; ++i) {
            int cj = 0;
            for (int j = 0; j < d; ++j) {
                if (j == c) continue;
                minor[i][cj++] = rows[i][j];
            }
        }
        v[c] = ((c & 1) ? -1 : 1) * det_exact(minor, d - 1);
    }
    return v;
}

void content_divide(std::vector<i128>& v) {
    i128 g = 0;
    for (i128 x : v) g = gcd128(g, x);
    if (g > 1) for (i128& x : v) x /= g;
}

// Extreme rays of the pointed cone {t : B t >= 0} via (d-1)-row kernels.
std::vector<std::vector<i128>> extreme_rays_of_cone(
    const std::vector<std::vector<i128>>& B, int N, int d)
{
    std::vector<std::vector<i128>> rays;
    if (d == 1) {
        std::vector<i128> v = {1};
        bool ok = true;
        for (int i = 0; i < N; ++i) if (B[i][0] < 0) { ok = false; break; }
        if (!ok) {
            v[0] = -1;
            ok = true;
            for (int i = 0; i < N; ++i) if (B[i][0] * v[0] < 0) { ok = false; break; }
        }
        if (ok) rays.push_back(v);
        return rays;
    }

    std::vector<int> idx(d - 1);
    for (int i = 0; i < d - 1; ++i) idx[i] = i;

    auto process = [&]() {
        std::vector<std::vector<i128>> sub(d - 1, std::vector<i128>(d));
        for (int a = 0; a < d - 1; ++a) sub[a] = B[idx[a]];
        auto v = null_1d(sub, d);
        bool zero = true;
        for (i128 x : v) if (x != 0) { zero = false; break; }
        if (zero) return;
        content_divide(v);
        for (int sign : {1, -1}) {
            std::vector<i128> cand(d);
            for (int j = 0; j < d; ++j) cand[j] = sign * v[j];
            bool ok = true;
            for (int i = 0; i < N; ++i) {
                i128 dot = 0;
                for (int j = 0; j < d; ++j) dot += B[i][j] * cand[j];
                if (dot < 0) { ok = false; break; }
            }
            if (!ok) continue;
            content_divide(cand);
            // Generated from d-1 independent equalities => 1D face => extreme if in cone
            if (std::find(rays.begin(), rays.end(), cand) == rays.end()) {
                rays.push_back(std::move(cand));
            }
        }
    };

    while (true) {
        process();
        int k = d - 2;
        while (k >= 0 && idx[k] == N - (d - 1) + k) --k;
        if (k < 0) break;
        ++idx[k];
        for (int j = k + 1; j < d - 1; ++j) idx[j] = idx[j - 1] + 1;
    }
    return rays;
}

// inv(R)*det; adj[i][j] = C_ji so (adj * x)_i = row i of (inv*det)*x.
std::vector<std::vector<i128>> adjugate(const std::vector<std::vector<i128>>& R, int d) {
    std::vector<std::vector<i128>> adj(d, std::vector<i128>(d));
    if (d == 1) {
        adj[0][0] = 1;
        return adj;
    }
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            // C_ji = (-1)^{j+i} * minor deleting row j, col i
            std::vector<std::vector<i128>> minor(d - 1, std::vector<i128>(d - 1));
            for (int r = 0, rr = 0; r < d; ++r) {
                if (r == j) continue;
                for (int c = 0, cc = 0; c < d; ++c) {
                    if (c == i) continue;
                    minor[rr][cc++] = R[r][c];
                }
                ++rr;
            }
            adj[i][j] = (((i + j) & 1) ? -1 : 1) * det_exact(minor, d - 1);
        }
    }
    return adj;
}

// Emit half-open simplicial cone GF. open_mask[i]==true => α_i in (0,1]; else [0,1).
bool emit_simplicial_open(
    std::vector<std::vector<i128>> rays_d,
    std::vector<bool> open_mask,
    const std::vector<i128>& u_wt,
    const std::vector<i128>& v_wt,
    int d,
    BivGF& out)
{
    std::vector<std::vector<i128>> R(d, std::vector<i128>(d));
    for (int j = 0; j < d; ++j)
        for (int i = 0; i < d; ++i)
            R[i][j] = rays_d[j][i];
    i128 det = det_exact(R, d);
    if (det == 0) return false;
    if (det < 0) {
        std::swap(rays_d[0], rays_d[1]);
        std::swap(open_mask[0], open_mask[1]);
        for (int i = 0; i < d; ++i) std::swap(R[i][0], R[i][1]);
        det = -det;
    }

    auto wt_of = [&](const std::vector<i128>& t) -> Pair16 {
        i128 ux = 0, vy = 0;
        for (int k = 0; k < d; ++k) {
            ux += u_wt[k] * t[k];
            vy += v_wt[k] * t[k];
        }
        return {ck16(ux), ck16(vy)};
    };

    std::vector<Pair16> den(d);
    for (int j = 0; j < d; ++j) den[j] = wt_of(rays_d[j]);
    std::sort(den.begin(), den.end());

    auto adj = adjugate(R, d);

    std::vector<std::vector<i128>> Rcopy = R;
    std::vector<i128> diag;
    col_hnf_lower(Rcopy, d, diag);
    i128 prod = 1;
    for (int i = 0; i < d; ++i) {
        if (diag[i] <= 0) return false;
        prod *= diag[i];
    }
    if (prod != det) return false;

    // Residue reps of Z^d / im(R): for lower-triangular HNF, 0 <= x_i < diag[i].
    std::vector<i128> x(d, 0);
    std::function<void(int)> rec = [&](int pos) {
        if (pos == d) {
            std::vector<i128> alpha(d);
            for (int i = 0; i < d; ++i) {
                i128 a = 0;
                for (int j = 0; j < d; ++j) a += adj[i][j] * x[j];
                if (open_mask[i]) alpha[i] = mod_1_to_m(a, det);
                else alpha[i] = mod_0_to_m_minus_1(a, det);
            }
            std::vector<i128> t(d, 0);
            for (int j = 0; j < d; ++j)
                for (int i = 0; i < d; ++i)
                    t[i] += rays_d[j][i] * alpha[j];
            for (int i = 0; i < d; ++i) {
                if (t[i] % det != 0) return;
                t[i] /= det;
            }
            ckadd(out[{wt_of(t), den}], 1);
            return;
        }
        for (i128 v = 0; v < diag[pos]; ++v) {
            x[pos] = v;
            rec(pos + 1);
        }
    };
    rec(0);
    return true;
}

// Star triangulation from apex 0: a d-subset containing 0 is kept iff no other extreme
// ray lies in its cone (nonnegative barycentric coords) and det != 0. Among those, keep
// only a coherent regular subset via heights on the section c·x = 1 (c = ones).
// [Publication note: not called. Cones of dimension > 3 are handled by constant terms instead.]
std::vector<std::vector<int>> star_regular_triangulation(
    const std::vector<std::vector<i128>>& rays, int d)
{
    int m = (int)rays.size();
    std::vector<std::vector<int>> simplices;
    if (m < d) return simplices;

    // Section weights: σ_i = sum of coordinates of ray i (must be > 0)
    std::vector<i128> sigma(m, 0);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < d; ++j) sigma[i] += rays[i][j];
        if (sigma[i] <= 0) {
            // Fallback: use L2-ish positive form — sum of squares proxy via abs sum
            sigma[i] = 0;
            for (int j = 0; j < d; ++j) sigma[i] += abs128(rays[i][j]);
            if (sigma[i] == 0) return {};
        }
    }
    // Heights on section points: h_i = i^2
    std::vector<i128> height(m);
    for (int i = 0; i < m; ++i) height[i] = (i128)i * i + 1;

    if (m == d) {
        std::vector<int> s(d);
        std::iota(s.begin(), s.end(), 0);
        std::vector<std::vector<i128>> R(d, std::vector<i128>(d));
        for (int j = 0; j < d; ++j)
            for (int i = 0; i < d; ++i) R[i][j] = rays[j][i];
        i128 det = det_exact(R, d);
        if (det == 0) return {};
        if (det < 0) std::swap(s[0], s[1]);
        simplices.push_back(s);
        return simplices;
    }

    // Enumerate d-subsets; keep lower-hull facets of section points p_i = r_i/σ_i
    // Lifted test: solve R λ = r_k; section affine coords are μ_j = λ_j σ_j / σ_k (sum μ = 1).
    // Lower hull: sum μ_j h_j  ?  h_k. Equivalent exact: sum λ_j σ_j h_j  ?  h_k σ_k * (sum λ? no)
    // Since p_k = sum μ_j p_j with μ_j = λ_j σ_j / σ_k and Rλ=r_k ⇒ sum λ_j r_j = r_k.
    // Taking c· both sides: sum λ_j σ_j = σ_k, so sum μ = 1. Good.
    // Compare sum μ_j h_j = sum λ_j σ_j h_j / σ_k with h_k.
    std::vector<int> comb(d);
    std::iota(comb.begin(), comb.end(), 0);
    auto check = [&]() {
        std::vector<std::vector<i128>> R(d, std::vector<i128>(d));
        for (int j = 0; j < d; ++j)
            for (int i = 0; i < d; ++i) R[i][j] = rays[comb[j]][i];
        i128 det = det_exact(R, d);
        if (det == 0) return;
        auto adj = adjugate(R, d);
        bool lower = true;
        for (int k = 0; k < m; ++k) {
            bool in = false;
            for (int j = 0; j < d; ++j) if (comb[j] == k) { in = true; break; }
            if (in) continue;
            std::vector<i128> num(d, 0); // num = adj * r_k; λ = num/det
            for (int i = 0; i < d; ++i)
                for (int j = 0; j < d; ++j)
                    num[i] += adj[i][j] * rays[k][j];
            // Also require empty: if all λ>=0, point is in cone — still OK for hull test
            i128 lhs = 0; // (sum λ_j σ_j h_j) * sign via det: sum num_j σ_{comb j} h_{comb j}
            for (int j = 0; j < d; ++j)
                lhs += num[j] * sigma[comb[j]] * height[comb[j]];
            i128 rhs = height[k] * sigma[k] * det;
            if (det > 0) {
                if (lhs < rhs) { lower = false; break; }
            } else {
                if (lhs > rhs) { lower = false; break; }
            }
        }
        if (!lower) return;
        std::vector<int> s = comb;
        if (det < 0) std::swap(s[0], s[1]);
        simplices.push_back(s);
    };
    while (true) {
        check();
        int t = d - 1;
        while (t >= 0 && comb[t] == m - d + t) --t;
        if (t < 0) break;
        ++comb[t];
        for (int j = t + 1; j < d; ++j) comb[j] = comb[j - 1] + 1;
    }
    return simplices;
}

// d=3 cyclic fan half-open (proven against q<=4 and matching prior engine).
bool emit_d3_fan(
    std::vector<std::vector<i128>> rays,
    const std::vector<i128>& u_wt,
    const std::vector<i128>& v_wt,
    BivGF& out)
{
    int m = (int)rays.size();
    if (m < 3) return false;
    const int d = 3;

    double vx = 0, vy = 0, vz = 0;
    for (const auto& R : rays) {
        double rx = (double)R[0], ry = (double)R[1], rz = (double)R[2];
        double norm = std::sqrt(rx * rx + ry * ry + rz * rz);
        if (norm < 1e-15) return false;
        vx += rx / norm; vy += ry / norm; vz += rz / norm;
    }
    double vn = std::sqrt(vx * vx + vy * vy + vz * vz);
    if (vn < 1e-15) return false;
    vx /= vn; vy /= vn; vz /= vn;
    double ax = (std::fabs(vx) < 0.8) ? 1.0 : 0.0;
    double ay = (std::fabs(vx) < 0.8) ? 0.0 : 1.0;
    double az = 0.0;
    double e1x = ay * vz - az * vy, e1y = az * vx - ax * vz, e1z = ax * vy - ay * vx;
    double e1n = std::sqrt(e1x * e1x + e1y * e1y + e1z * e1z);
    e1x /= e1n; e1y /= e1n; e1z /= e1n;
    double e2x = vy * e1z - vz * e1y, e2y = vz * e1x - vx * e1z, e2z = vx * e1y - vy * e1x;

    std::vector<std::pair<double, int>> ang(m);
    for (int i = 0; i < m; ++i) {
        double rx = (double)rays[i][0], ry = (double)rays[i][1], rz = (double)rays[i][2];
        double p1 = rx * e1x + ry * e1y + rz * e1z;
        double p2 = rx * e2x + ry * e2y + rz * e2z;
        ang[i] = {std::atan2(p2, p1), i};
    }
    std::sort(ang.begin(), ang.end());
    std::vector<std::vector<i128>> ord(m);
    for (int i = 0; i < m; ++i) ord[i] = rays[ang[i].second];

    auto det3 = [](const std::vector<i128>& a, const std::vector<i128>& b, const std::vector<i128>& c) -> i128 {
        return a[0] * (b[1] * c[2] - b[2] * c[1])
             - a[1] * (b[0] * c[2] - b[2] * c[0])
             + a[2] * (b[0] * c[1] - b[1] * c[0]);
    };
    if (det3(ord[0], ord[1], ord[2]) < 0) std::reverse(ord.begin() + 1, ord.end());
    for (int k = 1; k <= m - 2; ++k)
        if (det3(ord[0], ord[k], ord[k + 1]) <= 0) return false;

    for (int k = 1; k <= m - 2; ++k) {
        std::vector<std::vector<i128>> srays = {ord[0], ord[k], ord[k + 1]};
        std::vector<bool> open_mask = {true, true, (k == 1)};
        if (!emit_simplicial_open(srays, open_mask, u_wt, v_wt, d, out)) return false;
    }
    return true;
}

// Primal-cone bivariate GF for blocks of dimension d <= 3. Returns false (constant terms are used) otherwise.
bool primal_cone_biv_gf(const BlockKey& blk, BivGF& out) {
    int r = (int)blk.rows.size();
    int N = blk.nu + blk.nv;
    int d = N - r;
    if (d < 1 || d > 8) return false;

    std::vector<std::vector<i128>> B;
    if (!integer_kernel_basis(blk, B)) return false;

    std::vector<i128> u_wt(d, 0), v_wt(d, 0);
    for (int k = 0; k < d; ++k) {
        for (int j = 0; j < blk.nu; ++j) u_wt[k] += B[j][k];
        for (int j = blk.nu; j < N; ++j) v_wt[k] += B[j][k];
    }

    // d=3: use cross-product extreme rays (exact match to prior validated engine)
    if (d == 3) {
        std::vector<std::vector<i128>> rays;
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                i128 cx = B[i][1] * B[j][2] - B[i][2] * B[j][1];
                i128 cy = B[i][2] * B[j][0] - B[i][0] * B[j][2];
                i128 cz = B[i][0] * B[j][1] - B[i][1] * B[j][0];
                if (cx == 0 && cy == 0 && cz == 0) continue;
                i128 g = gcd128(gcd128(cx, cy), cz);
                cx /= g; cy /= g; cz /= g;
                for (int sign : {1, -1}) {
                    std::vector<i128> cand = {sign * cx, sign * cy, sign * cz};
                    bool ok = true;
                    for (int k = 0; k < N; ++k) {
                        if (B[k][0] * cand[0] + B[k][1] * cand[1] + B[k][2] * cand[2] < 0) {
                            ok = false; break;
                        }
                    }
                    if (!ok) continue;
                    if (std::find(rays.begin(), rays.end(), cand) == rays.end())
                        rays.push_back(std::move(cand));
                }
            }
        }
        if ((int)rays.size() < 3) return false;
        if ((int)rays.size() == 3) {
            std::vector<bool> open_mask(3, true);
            return emit_simplicial_open(rays, open_mask, u_wt, v_wt, 3, out);
        }
        return emit_d3_fan(rays, u_wt, v_wt, out);
    }

    // d = 1 or 2 (pointed cone => always simplicial)
    if (d > 2) return false;
    auto rays = extreme_rays_of_cone(B, N, d);
    if ((int)rays.size() != d) return false;
    std::vector<bool> open_mask(d, true);
    return emit_simplicial_open(rays, open_mask, u_wt, v_wt, d, out);
}

// ---------------------------------------------------------------------------
// MacMahon / Elliott Constant-Term Engine (fallback when primal cone fails)
// ---------------------------------------------------------------------------

struct ExpVec {
    uint8_t len = 0;
    std::array<int16_t, 16> v{};
    bool operator==(const ExpVec& o) const {
        return len == o.len && std::memcmp(v.data(), o.v.data(), len * sizeof(int16_t)) == 0;
    }
    bool operator<(const ExpVec& o) const {
        for (int i = 0; i < len; ++i) {
            if (v[i] != o.v[i]) return v[i] < o.v[i];
        }
        return false;
    }
};

static inline ExpVec add_exp(const ExpVec& a, const ExpVec& b) {
    ExpVec r;
    r.len = a.len;
    for (int i = 0; i < a.len; ++i) r.v[i] = ck16((i128)a.v[i] + b.v[i]);
    return r;
}

static inline ExpVec drop_exp(const ExpVec& a, int idx) {
    ExpVec r;
    r.len = a.len - 1;
    int d = 0;
    for (int i = 0; i < a.len; ++i) if (i != idx) r.v[d++] = a.v[i];
    return r;
}

struct ShortTermKey {
    ExpVec num;
    std::vector<ExpVec> den;
    bool operator==(const ShortTermKey& o) const { return num == o.num && den == o.den; }
};

struct ShortTermKeyHash {
    size_t operator()(const ShortTermKey& k) const {
        size_t h = 14695981039346656037ULL;
        auto mix = [&](u64 x) { h ^= x; h *= 1099511628211ULL; };
        for (int i = 0; i < k.num.len; ++i) mix((u16)k.num.v[i]);
        mix(k.den.size() + 0x9e3779b9ULL);
        for (const auto& f : k.den) {
            u64 fh = 0;
            for (int i = 0; i < f.len; ++i) fh = fh * 1315423911ULL + (u16)f.v[i];
            mix(fh);
        }
        return h;
    }
};

using TermMap = std::unordered_map<ShortTermKey, i128, ShortTermKeyHash>;

TermMap extract_ct_var(const TermMap& input, int var_idx) {
    TermMap pos_only, neg_only, cur;
    cur.reserve(input.size() * 2 + 4);
    for (const auto& kv : input) if (kv.second != 0) cur.emplace(kv.first, kv.second);

    while (!cur.empty()) {
        TermMap nxt;
        nxt.reserve(cur.size() * 2 + 4);
        for (const auto& kv : cur) {
            if (kv.second == 0) continue;
            const auto& num = kv.first.num;
            const auto& den = kv.first.den;
            i128 c = kv.second;
            int pos_idx = -1, neg_idx = -1;
            int16_t max_p = 0, max_n = 0;
            for (int i = 0; i < (int)den.size(); ++i) {
                int16_t e = den[i].v[var_idx];
                if (e > max_p) { max_p = e; pos_idx = i; }
                else if (e < 0 && -e > max_n) { max_n = -e; neg_idx = i; }
            }
            if (pos_idx >= 0 && neg_idx >= 0) {
                const ExpVec& fp = den[pos_idx];
                const ExpVec& fn = den[neg_idx];
                ExpVec f_sum = add_exp(fp, fn);
                std::vector<ExpVec> d1, d2;
                d1.reserve(den.size()); d2.reserve(den.size());
                for (int i = 0; i < (int)den.size(); ++i) {
                    if (i != pos_idx && i != neg_idx) { d1.push_back(den[i]); d2.push_back(den[i]); }
                }
                d1.push_back(f_sum); d1.push_back(fp);
                std::sort(d1.begin(), d1.end());
                ckadd(nxt[{num, std::move(d1)}], c);

                d2.push_back(f_sum); d2.push_back(fn);
                std::sort(d2.begin(), d2.end());
                ckadd(nxt[{add_exp(num, fn), std::move(d2)}], c);
            } else if (neg_idx < 0) {
                ckadd(pos_only[kv.first], c);
            } else {
                ckadd(neg_only[kv.first], c);
            }
        }
        cur.swap(nxt);
        if (cur.size() > 5000000) {
            std::cerr << "[ABORT] MacMahon pair-reduction frontier exceeded 5M!\n" << std::flush;
            std::_Exit(2);
        }
    }

    TermMap out;
    cur.clear();
    for (auto& kv : pos_only) if (kv.second != 0) cur.emplace(kv.first, kv.second);
    while (!cur.empty()) {
        TermMap nxt;
        for (const auto& kv : cur) {
            if (kv.second == 0) continue;
            const auto& num = kv.first.num;
            const auto& den = kv.first.den;
            i128 c = kv.second;
            int16_t p = num.v[var_idx];
            if (p > 0) continue;
            if (p == 0) {
                std::vector<ExpVec> nd;
                for (const auto& f : den) if (f.v[var_idx] == 0) nd.push_back(drop_exp(f, var_idx));
                std::sort(nd.begin(), nd.end());
                ckadd(out[{drop_exp(num, var_idx), std::move(nd)}], c);
                continue;
            }
            int f_idx = -1;
            for (int i = 0; i < (int)den.size(); ++i) if (den[i].v[var_idx] > 0) { f_idx = i; break; }
            if (f_idx < 0) continue;
            std::vector<ExpVec> rest;
            rest.reserve(den.size() - 1);
            for (int i = 0; i < (int)den.size(); ++i) if (i != f_idx) rest.push_back(den[i]);
            ckadd(nxt[{num, std::move(rest)}], c);
            ckadd(nxt[{add_exp(num, den[f_idx]), den}], c);
        }
        cur.swap(nxt);
    }

    cur.clear();
    for (auto& kv : neg_only) if (kv.second != 0) cur.emplace(kv.first, kv.second);
    while (!cur.empty()) {
        TermMap nxt;
        for (const auto& kv : cur) {
            if (kv.second == 0) continue;
            const auto& num = kv.first.num;
            const auto& den = kv.first.den;
            i128 c = kv.second;
            int16_t p = num.v[var_idx];
            if (p < 0) continue;
            if (p == 0) {
                std::vector<ExpVec> nd;
                for (const auto& f : den) if (f.v[var_idx] == 0) nd.push_back(drop_exp(f, var_idx));
                std::sort(nd.begin(), nd.end());
                ckadd(out[{drop_exp(num, var_idx), std::move(nd)}], c);
                continue;
            }
            int f_idx = -1;
            for (int i = 0; i < (int)den.size(); ++i) if (den[i].v[var_idx] < 0) { f_idx = i; break; }
            if (f_idx < 0) continue;
            std::vector<ExpVec> rest;
            rest.reserve(den.size() - 1);
            for (int i = 0; i < (int)den.size(); ++i) if (i != f_idx) rest.push_back(den[i]);
            ckadd(nxt[{num, std::move(rest)}], c);
            ckadd(nxt[{add_exp(num, den[f_idx]), den}], c);
        }
        cur.swap(nxt);
    }

    TermMap clean;
    for (auto& kv : out) if (kv.second != 0) clean.emplace(std::move(kv.first), kv.second);
    return clean;
}

static std::atomic<u64> g_primal_hits{0};
static std::atomic<u64> g_macmahon_hits{0};
static std::atomic<u64> g_piv_elims{0};

BivGF block_bivariate_gf(const BlockKey& blk) {
    // Step 0: exact primal cone when d = (nu+nv)-r <= 3.
    BivGF primal_out;
    if (primal_cone_biv_gf(blk, primal_out)) {
        g_primal_hits.fetch_add(1, std::memory_order_relaxed);
        return primal_out;
    }

    // Step 1: Free positive-pivot substitution!
    int N = blk.nu + blk.nv;
    std::vector<int> wx(N, 0), wy(N, 0);
    for (int j = 0; j < blk.nu; ++j) wx[j] = 1;
    for (int j = blk.nu; j < N; ++j) wy[j] = 1;
    std::vector<std::vector<int>> rows = blk.rows;

    while (!rows.empty()) {
        int r = (int)rows.size();
        int best_i = -1, best_p = -1, best_cost = 1000000;
        for (int i = 0; i < r; ++i) {
            int pos_cnt = 0, neg_cnt = 0, pos_idx = -1, neg_idx = -1;
            for (int j = 0; j < N; ++j) {
                if (rows[i][j] > 0) { ++pos_cnt; pos_idx = j; }
                else if (rows[i][j] < 0) { ++neg_cnt; neg_idx = j; }
            }
            int p = -1;
            if (pos_cnt == 1 && rows[i][pos_idx] == 1 && neg_cnt >= 1) p = pos_idx;
            else if (neg_cnt == 1 && rows[i][neg_idx] == -1 && pos_cnt >= 1) p = neg_idx;
            if (p < 0) continue;

            int other_occ = 0;
            bool creates_big = false;
            int sgn = rows[i][p];
            for (int k = 0; k < r; ++k) {
                if (k == i || rows[k][p] == 0) continue;
                ++other_occ;
                int a = rows[k][p];
                for (int j = 0; j < N; ++j) {
                    if (j == p) continue;
                    int c = -sgn * rows[i][j];
                    int nv_val = rows[k][j] + a * c;
                    if (std::abs(nv_val) > 1) { creates_big = true; break; }
                }
                if (creates_big) break;
            }
            if (creates_big) continue;
            int cost = other_occ * 100 + (pos_cnt + neg_cnt);
            if (cost < best_cost) {
                best_cost = cost;
                best_i = i;
                best_p = p;
            }
        }
        if (best_i < 0) break;

        g_piv_elims.fetch_add(1, std::memory_order_relaxed);
        int sgn = rows[best_i][best_p];
        std::vector<int> coeffs(N, 0);
        for (int j = 0; j < N; ++j) {
            if (j != best_p) coeffs[j] = -sgn * rows[best_i][j];
        }
        for (int j = 0; j < N; ++j) {
            if (coeffs[j] > 0) {
                wx[j] += coeffs[j] * wx[best_p];
                wy[j] += coeffs[j] * wy[best_p];
            }
        }
        std::vector<std::vector<int>> new_rows;
        new_rows.reserve(r - 1);
        for (int k = 0; k < r; ++k) {
            if (k == best_i) continue;
            int a = rows[k][best_p];
            std::vector<int> nr;
            nr.reserve(N - 1);
            for (int j = 0; j < N; ++j) {
                if (j == best_p) continue;
                nr.push_back(rows[k][j] + a * coeffs[j]);
            }
            new_rows.push_back(std::move(nr));
        }
        wx.erase(wx.begin() + best_p);
        wy.erase(wy.begin() + best_p);
        --N;
        rows = l1_sparsify_rows(std::move(new_rows), N);
    }

    if (rows.empty()) {
        g_primal_hits.fetch_add(1, std::memory_order_relaxed);
        BivGF out;
        BivKey bk;
        int16_t sx = 0, sy = 0;
        bk.den.reserve(N);
        for (int j = 0; j < N; ++j) {
            sx = ck16((i128)sx + ck16(wx[j]));
            sy = ck16((i128)sy + ck16(wy[j]));
            bk.den.push_back({ck16(wx[j]), ck16(wy[j])});
        }
        std::sort(bk.den.begin(), bk.den.end());
        bk.num = {sx, sy};
        out[std::move(bk)] = 1;
        return out;
    }

    g_macmahon_hits.fetch_add(1, std::memory_order_relaxed);
    int r = (int)rows.size();
    ExpVec num;
    num.len = (uint8_t)(2 + r);
    std::vector<ExpVec> factors;
    factors.reserve(N);

    for (int j = 0; j < N; ++j) {
        ExpVec f;
        f.len = (uint8_t)(2 + r);
        f.v[0] = ck16(wx[j]);
        f.v[1] = ck16(wy[j]);
        for (int i = 0; i < r; ++i) f.v[2 + i] = ck16(rows[i][j]);
        for (int idx = 0; idx < 2 + r; ++idx) num.v[idx] = ck16((i128)num.v[idx] + f.v[idx]);
        factors.push_back(f);
    }
    std::sort(factors.begin(), factors.end());

    TermMap terms;
    terms[{num, std::move(factors)}] = 1;

    auto t_blk0 = std::chrono::steady_clock::now();
    int rem_vars = r;
    for (int step = 0; step < r; ++step) {
        int best_v = 2;
        i64 best_score = (1LL << 62);
        for (int v = 2; v < 2 + rem_vars; ++v) {
            i64 score = 0;
            for (const auto& kv : terms) {
                int np = 0, nn = 0, max_e = 0;
                for (const auto& f : kv.first.den) {
                    int16_t e = f.v[v];
                    if (e > 0) { ++np; if (e > max_e) max_e = e; }
                    else if (e < 0) { ++nn; if (-e > max_e) max_e = -e; }
                }
                score += (i64)(np * nn) * (1 + max_e) + std::abs((int)kv.first.num.v[v]);
            }
            if (score < best_score) { best_score = score; best_v = v; }
        }
        terms = extract_ct_var(terms, best_v);
        --rem_vars;
        if (terms.size() > 50000) {
            static std::mutex log_mtx;
            std::lock_guard<std::mutex> lk(log_mtx);
            std::cerr << "[BIG BLOCK] nu=" << blk.nu << " nv=" << blk.nv << " r=" << r
                      << " d=" << (N - r) << " step=" << step << "/" << r
                      << " terms=" << terms.size() << "\n";
            for (const auto& rr : rows) {
                std::cerr << "  [";
                for (size_t j = 0; j < rr.size(); ++j) std::cerr << (j ? "," : "") << rr[j];
                std::cerr << "]\n";
            }
            std::cerr << std::flush;
            if (terms.size() > 5000000) {
                std::cerr << "[ABORT] terms exceeded 5M to prevent OOM!\n" << std::flush;
                std::_Exit(2);
            }
            if (rss_gb() > 24.0) {
                std::cerr << "[ABORT] RSS exceeded 24GB!\n" << std::flush;
                std::_Exit(3);
            }
        }
    }
    double blk_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_blk0).count();
    if (blk_dt > 1.0) {
        static std::mutex log_mtx;
        std::lock_guard<std::mutex> lk(log_mtx);
        std::cerr << "[SLOW BLOCK] " << blk_dt << "s nu=" << blk.nu << " nv=" << blk.nv
                  << " r=" << r << " d=" << (N - r) << " out_terms=" << terms.size() << "\n" << std::flush;
    }

    BivGF out;
    out.reserve(terms.size());
    for (const auto& kv : terms) {
        if (kv.second == 0) continue;
        BivKey bk;
        bk.num = {kv.first.num.v[0], kv.first.num.v[1]};
        bk.den.reserve(kv.first.den.size());
        for (const auto& f : kv.first.den) bk.den.push_back({f.v[0], f.v[1]});
        std::sort(bk.den.begin(), bk.den.end());
        ckadd(out[std::move(bk)], kv.second);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Omega_{t >= 0} / CT_t -> Univariate Short-Rational -> Streaming CRT Taylor
// ---------------------------------------------------------------------------

struct UniDenHash {
    size_t operator()(const std::vector<int16_t>& d) const {
        size_t h = 14695981039346656037ULL ^ d.size();
        for (int16_t v : d) { h ^= (u16)v; h *= 1099511628211ULL; }
        return h;
    }
};

using UniDenMap = std::unordered_map<std::vector<int16_t>, std::vector<std::pair<int16_t, i128>>, UniDenHash>;

struct OmegaOut {
    UniDenMap S_le;
    UniDenMap S_eq;
    UniDenMap D_le;
};

void omega_ge0_and_eq0_in_t(const BivGF& biv_gf, OmegaOut& out, bool need_eq) {
    BivGF pos_only, neg_only, cur;
    cur.reserve(biv_gf.size() * 2 + 4);
    for (const auto& kv : biv_gf) {
        if (kv.second == 0) continue;
        BivKey tk;
        tk.num = {kv.first.num.y, ck16(kv.first.num.y - kv.first.num.x)};
        tk.den.reserve(kv.first.den.size());
        for (const auto& p : kv.first.den) tk.den.push_back({p.y, ck16(p.y - p.x)});
        std::sort(tk.den.begin(), tk.den.end());
        ckadd(cur[std::move(tk)], kv.second);
    }

    while (!cur.empty()) {
        BivGF nxt;
        nxt.reserve(cur.size() * 2 + 4);
        for (const auto& kv : cur) {
            if (kv.second == 0) continue;
            const auto& num = kv.first.num;
            const auto& den = kv.first.den;
            i128 c = kv.second;
            int pos_idx = -1, neg_idx = -1;
            int16_t max_p = 0, max_n = 0;
            for (int i = 0; i < (int)den.size(); ++i) {
                int16_t e = den[i].y;
                if (e > max_p) { max_p = e; pos_idx = i; }
                else if (e < 0 && -e > max_n) { max_n = -e; neg_idx = i; }
            }
            if (pos_idx >= 0 && neg_idx >= 0) {
                Pair16 fp = den[pos_idx];
                Pair16 fn = den[neg_idx];
                Pair16 f_sum = {ck16(fp.x + fn.x), ck16(fp.y + fn.y)};
                std::vector<Pair16> d1, d2;
                d1.reserve(den.size()); d2.reserve(den.size());
                for (int i = 0; i < (int)den.size(); ++i) {
                    if (i != pos_idx && i != neg_idx) { d1.push_back(den[i]); d2.push_back(den[i]); }
                }
                d1.push_back(f_sum); d1.push_back(fp);
                std::sort(d1.begin(), d1.end());
                ckadd(nxt[{num, std::move(d1)}], c);

                d2.push_back(f_sum); d2.push_back(fn);
                std::sort(d2.begin(), d2.end());
                Pair16 num2 = {ck16(num.x + fn.x), ck16(num.y + fn.y)};
                ckadd(nxt[{num2, std::move(d2)}], c);
            } else if (neg_idx < 0) {
                ckadd(pos_only[kv.first], c);
            } else {
                ckadd(neg_only[kv.first], c);
            }
        }
        cur.swap(nxt);
        if (cur.size() > 5000000) {
            std::cerr << "[ABORT] Omega pair-reduction frontier exceeded 5M!\n" << std::flush;
            std::_Exit(2);
        }
    }

    auto emit_pos = [&](Pair16 num, const std::vector<Pair16>& den, i128 c) {
        std::vector<int16_t> zden;
        zden.reserve(den.size());
        for (const auto& f : den) zden.push_back(f.x);
        std::sort(zden.begin(), zden.end());
        out.S_le[zden].push_back({num.x, c});
        if (need_eq && num.y == 0) {
            std::vector<int16_t> zden0;
            for (const auto& f : den) if (f.y == 0) zden0.push_back(f.x);
            std::sort(zden0.begin(), zden0.end());
            out.S_eq[std::move(zden0)].push_back({num.x, c});
        }
        if (num.y != 0) out.D_le[zden].push_back({num.x, ckmul(c, (i128)num.y)});
        for (const auto& f : den) {
            if (f.y != 0) {
                std::vector<int16_t> zden_ex = zden;
                zden_ex.push_back(f.x);
                std::sort(zden_ex.begin(), zden_ex.end());
                out.D_le[std::move(zden_ex)].push_back({ck16(num.x + f.x), ckmul(c, (i128)f.y)});
            }
        }
    };

    cur.clear();
    for (auto& kv : pos_only) if (kv.second != 0) cur.emplace(kv.first, kv.second);
    while (!cur.empty()) {
        BivGF nxt;
        for (const auto& kv : cur) {
            if (kv.second == 0) continue;
            Pair16 num = kv.first.num;
            const auto& den = kv.first.den;
            i128 c = kv.second;
            if (num.y >= 0) { emit_pos(num, den, c); continue; }
            int f_idx = -1;
            for (int i = 0; i < (int)den.size(); ++i) if (den[i].y > 0) { f_idx = i; break; }
            if (f_idx < 0) continue;
            std::vector<Pair16> rest;
            rest.reserve(den.size() - 1);
            for (int i = 0; i < (int)den.size(); ++i) if (i != f_idx) rest.push_back(den[i]);
            ckadd(nxt[{num, std::move(rest)}], c);
            Pair16 num2 = {ck16(num.x + den[f_idx].x), ck16(num.y + den[f_idx].y)};
            ckadd(nxt[{num2, den}], c);
        }
        cur.swap(nxt);
    }

    cur.clear();
    for (auto& kv : neg_only) if (kv.second != 0) cur.emplace(kv.first, kv.second);
    while (!cur.empty()) {
        BivGF nxt;
        for (const auto& kv : cur) {
            if (kv.second == 0) continue;
            Pair16 num = kv.first.num;
            const auto& den = kv.first.den;
            i128 c = kv.second;
            if (num.y < 0) continue;
            if (num.y == 0) {
                std::vector<int16_t> zden0;
                for (const auto& f : den) if (f.y == 0) zden0.push_back(f.x);
                std::sort(zden0.begin(), zden0.end());
                out.S_le[zden0].push_back({num.x, c});
                if (need_eq) out.S_eq[std::move(zden0)].push_back({num.x, c});
                continue;
            }
            int f_idx = -1;
            for (int i = 0; i < (int)den.size(); ++i) if (den[i].y < 0) { f_idx = i; break; }
            if (f_idx < 0) {
                std::vector<int16_t> zden0;
                for (const auto& f : den) zden0.push_back(f.x);
                std::sort(zden0.begin(), zden0.end());
                out.S_le[zden0].push_back({num.x, c});
                out.D_le[std::move(zden0)].push_back({num.x, ckmul(c, (i128)num.y)});
                continue;
            }
            std::vector<Pair16> rest;
            rest.reserve(den.size() - 1);
            for (int i = 0; i < (int)den.size(); ++i) if (i != f_idx) rest.push_back(den[i]);
            ckadd(nxt[{num, std::move(rest)}], c);
            Pair16 num2 = {ck16(num.x + den[f_idx].x), ck16(num.y + den[f_idx].y)};
            ckadd(nxt[{num2, den}], c);
        }
        cur.swap(nxt);
    }
}

// ---------------------------------------------------------------------------
// Global shared block cache (shared_ptr -> zero copy on cache hit!)
// ---------------------------------------------------------------------------

struct SharedBlockCache {
    // Memory-safe: only keep SMALL reusable results. Large MacMahon GFs are
    // computed on demand and discarded (they were the OOM source at q=7).
    static constexpr size_t MAX_ENTRIES = 20000;
    static constexpr size_t MAX_TOTAL_TERMS = 400000;
    static constexpr size_t CACHEABLE_TERMS = 64;
    std::shared_mutex mtx;
    std::unordered_map<BlockKey, std::shared_ptr<const BivVec>, BlockKeyHash> map;
    size_t total_terms = 0;
    std::atomic<u64> cache_hits{0};
    std::atomic<u64> cache_misses{0};
    std::atomic<u64> uncached_large{0};

    static bool is_cache_worthy(const BlockKey& key, size_t nterms) {
        // BlockKey stores the full equation matrix; only keep tiny/reusable results.
        // Prefer primal-style blocks (few equations / low ambient dim).
        int N = key.nu + key.nv;
        int r = (int)key.rows.size();
        int d = N - r;
        if (nterms > CACHEABLE_TERMS) return false;
        if (d <= 3) return true;          // primal cone results
        if (r <= 2 && N <= 6) return true; // tiny MacMahon
        return false;
    }

    bool try_cache(const BlockKey& key, const std::shared_ptr<const BivVec>& res) {
        if (!is_cache_worthy(key, res->size())) {
            uncached_large.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        std::unique_lock<std::shared_mutex> ulk(mtx);
        if (map.size() >= MAX_ENTRIES || total_terms + res->size() > MAX_TOTAL_TERMS) return false;
        auto [it, inserted] = map.emplace(key, res);
        if (inserted) total_terms += res->size();
        return true;
    }

    std::shared_ptr<const BivVec> get_or_compute(const BlockKey& blk) {
        {
            std::shared_lock<std::shared_mutex> slk(mtx);
            auto it = map.find(blk);
            if (it != map.end()) {
                cache_hits.fetch_add(1, std::memory_order_relaxed);
                return it->second;
            }
        }
        BlockKey tblk;
        tblk.nu = blk.nv;
        tblk.nv = blk.nu;
        tblk.rows.reserve(blk.rows.size());
        for (const auto& r : blk.rows) {
            std::vector<int> tr;
            tr.reserve(blk.nu + blk.nv);
            for (int j = blk.nu; j < blk.nu + blk.nv; ++j) tr.push_back(-r[j]);
            for (int j = 0; j < blk.nu; ++j) tr.push_back(-r[j]);
            tblk.rows.push_back(std::move(tr));
        }
        std::sort(tblk.rows.begin(), tblk.rows.end());
        {
            std::shared_lock<std::shared_mutex> slk(mtx);
            auto tit = map.find(tblk);
            if (tit != map.end()) {
                cache_hits.fetch_add(1, std::memory_order_relaxed);
                auto res = std::make_shared<const BivVec>(swap_biv_vec(*tit->second));
                slk.unlock();
                try_cache(blk, res);
                return res;
            }
        }
        cache_misses.fetch_add(1, std::memory_order_relaxed);
        auto res = std::make_shared<const BivVec>(to_biv_vec(block_bivariate_gf(blk)));
        try_cache(blk, res);
        return res;
    }
};

// ---------------------------------------------------------------------------
// v4 Stage A: exact univariate terms of A(z), grouped by denominator, spilled to partitioned files.
// Nothing is reduced modulo primes here: the D_full bound must be computed from exact integer sums
// (a coefficient divisible by every CRT prime is not zero), so Stage A keeps i128 coefficients
// (every addition overflow-checked) and Stage B merges them exactly before computing the bound.
// ---------------------------------------------------------------------------

static constexpr int NPART = 64;
static constexpr size_t SPILL_TERMS = 3000000;

using TermAcc = std::unordered_map<std::vector<int16_t>, std::unordered_map<int16_t, i128>, UniDenHash>;

static u64 den_hash(const std::vector<int16_t>& d) {
    u64 h = 1469598103934665603ULL ^ (u64)d.size();
    for (int16_t v : d) { h ^= (u16)v; h *= 1099511628211ULL; }
    return h;
}

struct WorkerResult {
    u64 total_flats = 0;
    double t_enum = 0, t_blocks = 0, t_omega = 0, t_stream = 0, t_spill = 0;
    TermAcc acc;
    size_t acc_terms = 0;
    int tid = 0;
    int nspills = 0;
    u64 spilled_records = 0, spilled_terms = 0;
    std::string outdir;
};

void process_orbit(
    const Orbit& orb,
    int q,
    SharedBlockCache& cache,
    BivGF& G_thread,
    WorkerResult& wres)
{
    auto clk = []() { return std::chrono::steady_clock::now(); };
    auto dur = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };

    auto t0 = clk();
    int m = q - 1;
    int nv = 2 * m;
    int nh = q * (q - 1) / 2;

    std::vector<std::array<int8_t, MAX_NV>> hyps(nh);
    {
        int idx = 0;
        for (int i = 0; i < q; ++i) {
            for (int j = i + 1; j < q; ++j) {
                hyps[idx].fill(0);
                for (int a = i; a < j; ++a) hyps[idx][a] = 1;
                int lo = std::min(orb.pi[i], orb.pi[j]);
                int hi = std::max(orb.pi[i], orb.pi[j]);
                for (int b = lo; b < hi; ++b) hyps[idx][m + b] = -1;
                ++idx;
            }
        }
    }

    u32 full_mask = (1U << nh) - 1U;
    struct FlatInfo {
        int rk;
        ModBasis basis;
        std::vector<std::array<int8_t, MAX_NV>> irows;
    };

    std::unordered_map<u32, FlatInfo> flats;
    flats.reserve(256);
    std::vector<std::vector<u32>> by_rank(nv);
    std::unordered_set<u32> infeasible;
    infeasible.reserve(256);

    flats[0] = FlatInfo{0, ModBasis{}, {}};
    by_rank[0].push_back(0);

    for (int rk = 0; rk < nv - 1; ++rk) {
        if (by_rank[rk].empty()) break;
        for (u32 mask : by_rank[rk]) {
            const auto& f = flats[mask];
            ModBasis base = f.basis;
            auto irows = f.irows;
            u32 remaining = full_mask ^ mask;
            while (remaining) {
                int idx = __builtin_ctz(remaining);
                u32 bit = 1U << idx;
                ModBasis nb;
                bool ok = insert_row_mod(base, hyps[idx].data(), nv, nb);
                if (!ok) { remaining ^= bit; continue; }
                u32 new_mask = mask | bit;
                for (int h = 0; h < nh; ++h) {
                    u32 hb = 1U << h;
                    if (!(new_mask & hb) && is_in_span_mod(nb, hyps[h].data(), nv)) new_mask |= hb;
                }
                remaining &= ~new_mask;
                if (flats.count(new_mask) || infeasible.count(new_mask)) continue;
                auto new_irows = irows;
                new_irows.push_back(hyps[idx]);
                if (is_positive_feasible(new_irows, nv)) {
                    flats[new_mask] = FlatInfo{rk + 1, nb, std::move(new_irows)};
                    by_rank[rk + 1].push_back(new_mask);
                } else {
                    infeasible.insert(new_mask);
                }
            }
        }
    }

    wres.total_flats += flats.size();

    std::unordered_map<u32, i64> mu;
    mu.reserve(flats.size() * 2);
    mu[0] = 1;
    std::vector<std::vector<std::pair<u32, i64>>> rank_mu(nv);
    rank_mu[0].push_back({0, 1});

    for (int rk = 1; rk < nv; ++rk) {
        if (by_rank[rk].empty()) continue;
        rank_mu[rk].reserve(by_rank[rk].size());
        for (u32 fm : by_rank[rk]) {
            i64 s = 0;
            for (int grk = 0; grk < rk; ++grk) {
                for (const auto& gm_mu : rank_mu[grk]) {
                    if ((gm_mu.first & fm) == gm_mu.first) s += gm_mu.second;
                }
            }
            mu[fm] = -s;
            rank_mu[rk].push_back({fm, -s});
        }
    }
    auto t1 = clk();
    wres.t_enum += dur(t0, t1);

    std::vector<BlockKey> blocks;
    for (const auto& kv : flats) {
        i64 w = (i64)orb.weight * mu[kv.first];
        if (w == 0) continue;
        int fu = 0, fv = 0;
        split_connected_blocks(kv.second.irows, m, fu, fv, blocks);

        BivGF cur;
        BivKey base_k;
        base_k.num = {(int16_t)fu, (int16_t)fv};
        base_k.den.reserve(fu + fv);
        for (int i = 0; i < fu; ++i) base_k.den.push_back({1, 0});
        for (int i = 0; i < fv; ++i) base_k.den.push_back({0, 1});
        std::sort(base_k.den.begin(), base_k.den.end());
        cur[std::move(base_k)] = 1;

        for (const auto& blk : blocks) {
            auto bgf = cache.get_or_compute(blk);
            cur = multiply_biv(cur, *bgf);
            if (cur.size() > 2000000) {
                std::cerr << "[ABORT] flat GF product exceeded 2M terms!\n" << std::flush;
                std::_Exit(4);
            }
        }
        for (const auto& tk : cur) ckadd(G_thread[tk.first], ckmul((i128)w, tk.second));
    }
    auto t2 = clk();
    wres.t_blocks += dur(t1, t2);
}

static void write_raw(std::ofstream& f, const void* p, size_t n) { f.write((const char*)p, (std::streamsize)n); }

// Write the thread's accumulated terms to one spill file: a table of NPART (offset, length) pairs, then each
// partition's records. Record: u8 len, int16 den[len], u32 n, then n x (int16 z, i128 c). Zero sums are dropped
// (they are exactly zero as integers).
static void spill_acc(WorkerResult& w) {
    if (w.acc.empty()) return;
    auto ts = std::chrono::steady_clock::now();
    std::vector<std::vector<const TermAcc::value_type*>> parts(NPART);
    for (const auto& kv : w.acc) parts[den_hash(kv.first) % NPART].push_back(&kv);
    std::string fn = w.outdir + "/spill_t" + std::to_string(w.tid) + "_" + std::to_string(w.nspills) + ".bin";
    {
        std::ofstream f(fn + ".tmp", std::ios::binary);
        write_raw(f, "Q8SPILL1", 8);
        int32_t np = NPART;
        write_raw(f, &np, 4);
        std::streampos table_pos = f.tellp();
        std::vector<u64> table(2 * NPART, 0);
        write_raw(f, table.data(), table.size() * 8);
        for (int k = 0; k < NPART; ++k) {
            std::streampos off = f.tellp();
            for (const auto* kv : parts[k]) {
                u32 n = 0;
                for (const auto& zc : kv->second) if (zc.second != 0) ++n;
                if (n == 0) continue;
                uint8_t len = (uint8_t)kv->first.size();
                write_raw(f, &len, 1);
                write_raw(f, kv->first.data(), len * 2);
                write_raw(f, &n, 4);
                for (const auto& zc : kv->second) {
                    if (zc.second == 0) continue;
                    write_raw(f, &zc.first, 2);
                    write_raw(f, &zc.second, 16);
                }
                w.spilled_records++;
                w.spilled_terms += n;
            }
            table[2 * k] = (u64)off;
            table[2 * k + 1] = (u64)(f.tellp() - off);
        }
        f.seekp(table_pos);
        write_raw(f, table.data(), table.size() * 8);
        if (!f) { std::cerr << "ERROR writing " << fn << "\n"; std::_Exit(5); }
    }
    std::rename((fn + ".tmp").c_str(), fn.c_str());
    w.nspills++;
    w.acc.clear();
    w.acc.rehash(0);
    w.acc_terms = 0;
    w.t_spill += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
}

void stream_omega_chunk_to_terms(BivGF& chunk, WorkerResult& wres) {
    // Omega is linear, so large GFs can be processed in independent chunks.
    auto tc0 = std::chrono::steady_clock::now();
    OmegaOut om1, om2;
    omega_ge0_and_eq0_in_t(chunk, om1, true);
    BivGF G_trans = swap_biv(chunk);
    chunk.clear();
    omega_ge0_and_eq0_in_t(G_trans, om2, false);
    G_trans.clear();
    auto tc1 = std::chrono::steady_clock::now();
    wres.t_omega += std::chrono::duration<double>(tc1 - tc0).count();

    // A(z) = z(1+z)/(1-z)^3 (S_le(G) + S_le(G^T) - S_eq(G)) + z/(1-z)^2 (D_le(G) + D_le(G^T)).
    auto add_terms = [&](const UniDenMap& src, int mult, int z_shift, bool add_z_plus_1, int extra_ones) {
        for (const auto& kv : src) {
            std::vector<int16_t> den = kv.first;
            for (int k = 0; k < extra_ones; ++k) den.push_back(1);
            std::sort(den.begin(), den.end());
            auto& slot = wres.acc[den];
            auto put = [&](int z, i128 c) {
                int16_t zz = ck16(z);
                auto it = slot.find(zz);
                if (it == slot.end()) { slot.emplace(zz, c); wres.acc_terms++; }
                else ckadd(it->second, c);
            };
            for (const auto& zc : kv.second) {
                i128 c = ckmul(zc.second, (i128)mult);
                if (c == 0) continue;
                put((int)zc.first + z_shift, c);
                if (add_z_plus_1) put((int)zc.first + z_shift + 1, c);
            }
        }
    };
    add_terms(om1.S_le, +1, 1, true, 3);
    add_terms(om2.S_le, +1, 1, true, 3);
    add_terms(om1.S_eq, -1, 1, true, 3);
    add_terms(om1.D_le, +1, 1, false, 2);
    add_terms(om2.D_le, +1, 1, false, 2);
    wres.t_stream += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc1).count();
    if (wres.acc_terms >= SPILL_TERMS) spill_acc(wres);
}

void finalize_thread_biv(BivGF& G_thread, WorkerResult& wres) {
    if (G_thread.empty()) return;
    constexpr size_t CHUNK = 2000;
    BivGF chunk;
    chunk.reserve(CHUNK * 2);
    size_t n = 0;
    for (auto it = G_thread.begin(); it != G_thread.end(); ) {
        if (it->second != 0) {
            ckadd(chunk[it->first], it->second);
            ++n;
        }
        it = G_thread.erase(it);
        if (n >= CHUNK) {
            stream_omega_chunk_to_terms(chunk, wres);
            chunk.clear();
            n = 0;
        }
    }
    G_thread.clear();
    G_thread.rehash(0);
    if (!chunk.empty()) stream_omega_chunk_to_terms(chunk, wres);
}

// ---------------------------------------------------------------------------
// GMP polynomial arithmetic, cyclotomics, CRT, witnesses
// ---------------------------------------------------------------------------

using Poly = std::vector<mpz_class>;

void poly_trim(Poly& p) {
    while (p.size() > 1 && p.back() == 0) p.pop_back();
    if (p.empty()) p.push_back(0);
}

Poly poly_mul(const Poly& a, const Poly& b) {
    if ((a.size() == 1 && a[0] == 0) || (b.size() == 1 && b[0] == 0)) return {0};
    Poly out(a.size() + b.size() - 1, 0);
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != 0) {
            for (size_t j = 0; j < b.size(); ++j) {
                if (b[j] != 0) out[i + j] += a[i] * b[j];
            }
        }
    }
    poly_trim(out);
    return out;
}

std::pair<Poly, Poly> poly_divmod_monic(Poly a, Poly b) {
    poly_trim(a); poly_trim(b);
    size_t db = b.size() - 1;
    mpz_class lb = b.back();
    if (a.size() - 1 < db) return {{0}, a};
    Poly q(a.size() - db, 0);
    for (int i = (int)a.size() - 1; i >= (int)db; --i) {
        if (a[i] != 0) {
            mpz_class qi = a[i] * lb;
            q[i - db] = qi;
            for (size_t j = 0; j <= db; ++j) a[i - db + j] -= qi * b[j];
        }
    }
    poly_trim(q); poly_trim(a);
    return {q, a};
}

Poly cyclotomic_poly(int m) {
    std::map<int, Poly> cache;
    std::vector<int> divs;
    for (int d = 1; d <= m; ++d) if (m % d == 0) divs.push_back(d);
    for (int d : divs) {
        Poly p(d + 1, 0);
        p[0] = -1; p[d] = 1;
        for (int k : divs) {
            if (k < d && d % k == 0) p = poly_divmod_monic(p, cache[k]).first;
        }
        cache[d] = std::move(p);
    }
    return cache[m];
}

std::map<int, int> candidate_cyc_exps(int q) {
    std::vector<int> F(std::max(3, q + 1), 1);
    F[2] = 1;
    if (q >= 3) F[3] = 2;
    for (int k = 4; k <= q; ++k) F[k] = F[k - 1] + F[k - 2];
    std::map<int, int> exps;
    exps[1] = 2 * q + 1;
    for (int k = 3; k <= q; ++k) {
        int e = 2 * (q - k + 1);
        for (int m = F[k - 1] + 1; m <= F[k]; ++m) exps[m] = e;
    }
    return exps;
}

std::vector<mpz_class> crt_reconstruct(const std::array<std::vector<u64>, NUM_PRIMES>& mods, int M) {
    mpz_class P_all = 1;
    mpz_class mp[NUM_PRIMES];
    for (int i = 0; i < NUM_PRIMES; ++i) {
        mp[i] = mpz_class(std::to_string(CRT_PRIMES[i]));
        P_all *= mp[i];
    }
    mpz_class half_P = P_all / 2;
    mpz_class M_i[NUM_PRIMES], inv_i[NUM_PRIMES];
    for (int i = 0; i < NUM_PRIMES; ++i) {
        M_i[i] = P_all / mp[i];
        mpz_class rem = M_i[i] % mp[i];
        u64 r64 = std::stoull(rem.get_str());
        inv_i[i] = mpz_class(std::to_string(mod_pow(r64, CRT_PRIMES[i] - 2, CRT_PRIMES[i])));
    }
    std::vector<mpz_class> out(M);
    for (int n = 0; n < M; ++n) {
        mpz_class acc = 0;
        for (int i = 0; i < NUM_PRIMES; ++i) {
            mpz_class ri(std::to_string(mods[i][n]));
            acc += ((ri * inv_i[i]) % mp[i]) * M_i[i];
        }
        acc %= P_all;
        if (acc > half_P) acc -= P_all;
        out[n] = std::move(acc);
    }
    return out;
}

u64 fast_count_queens(int q, int n) {
    if (n < q) return 0;
    u64 cnt = 0;
    auto rec = [&](auto&& self, int row_start, int placed, u32 cm, u32 d1, u32 d2) -> void {
        if (placed == q) { ++cnt; return; }
        int rem = q - placed;
        for (int r = row_start; r <= n - rem; ++r) {
            for (int c = 0; c < n; ++c) {
                u32 cb = 1U << c;
                if (cm & cb) continue;
                u32 d1b = 1U << (r - c + n);
                if (d1 & d1b) continue;
                u32 d2b = 1U << (r + c);
                if (d2 & d2b) continue;
                self(self, r + 1, placed + 1, cm | cb, d1 | d1b, d2 | d2b);
            }
        }
    };
    rec(rec, 0, 0, 0, 0, 0);
    return cnt;
}

bool is_prime_u64(u64 n) {
    if (n < 2) return false;
    for (u64 d = 2; d * d <= n; ++d) if (n % d == 0) return false;
    return true;
}

u64 eval_poly_mod(const Poly& p, u64 r, u64 mod) {
    u64 acc = 0;
    for (int i = (int)p.size() - 1; i >= 0; --i) {
        mpz_class c_mod = p[i] % (unsigned long)mod;
        if (c_mod < 0) c_mod += (unsigned long)mod;
        acc = (u128)acc * r % mod;
        acc = add_mod(acc, c_mod.get_ui(), mod);
    }
    return acc;
}

std::tuple<u64, u64, u64> find_modular_witness(const Poly& P, int m, const Poly& phi) {
    for (u64 k = 1; ; ++k) {
        u64 p = k * m + 1;
        if (!is_prime_u64(p)) continue;
        for (u64 r = 1; r < p; ++r) {
            if (eval_poly_mod(phi, r, p) == 0) {
                u64 val = eval_poly_mod(P, r, p);
                if (val != 0) return {p, r, val};
            }
        }
    }
}


static int finalize_and_report(int q, int M, const std::array<std::vector<u64>, NUM_PRIMES>& total_mods,
                               const std::map<int, int>& max_cyc, int max_d, int max_excess,
                               std::chrono::steady_clock::time_point t0) {
    auto a_coeffs = crt_reconstruct(total_mods, M);
    {
        std::string fn = "a_q" + std::to_string(q) + "_M" + std::to_string(M) + ".txt";
        std::ofstream f(fn);
        for (int n = 0; n < M; ++n) f << a_coeffs[n] << "\n";
        f.close();
        std::cout << "  wrote coefficients a_" << q << "(0.." << (M - 1) << ") to " << fn << "\n";
    }

    int deg_D_full = 0;
    std::map<int, Poly> phis;
    for (int m = 1; m <= max_d; ++m) phis[m] = cyclotomic_poly(m);
    for (const auto& mc : max_cyc) deg_D_full += mc.second * ((int)phis[mc.first].size() - 1);

    std::cout << "  max_d=" << max_d << ", deg(D_full)=" << deg_D_full << ", max_excess=" << max_excess << "\n";

    int n_bf = (q <= 5) ? 8 : (q == 6 ? 10 : (q == 7 ? 10 : 11));
    n_bf = std::min(n_bf, M);
    bool bf_ok = true;
    std::cout << "  a_" << q << "(0.." << (n_bf - 1) << ") = [";
    for (int n = 0; n < n_bf; ++n) {
        if (n) std::cout << ", ";
        std::cout << a_coeffs[n];
        if (q <= 7 && n < (q == 7 ? 10 : n_bf)) {
            u64 bf = fast_count_queens(q, n);
            if (a_coeffs[n] != mpz_class(std::to_string(bf))) {
                bf_ok = false;
                std::cerr << "\nMISMATCH at n=" << n << ": got " << a_coeffs[n] << " expected " << bf << "\n";
            }
        }
    }
    std::cout << "]  (backtracking match=" << (bf_ok ? "TRUE" : "FALSE") << ")\n";

    u64 a128 = g_ovf128.load(), a16 = g_ovf16.load(), aneg = g_negexp.load();
    bool audit_clean = (a128 == 0 && a16 == 0 && aneg == 0);
    std::cout << "  AUDIT: i128 overflows=" << a128 << ", int16 exponent wraps=" << a16
              << ", negative-exponent terms=" << aneg << (audit_clean ? "  (clean)" : "  (NOT CLEAN)") << "\n";
    bool rigorous = audit_clean && (M >= deg_D_full + max_excess + 1);
    if (!audit_clean)
        std::cout << "  [AUDIT FAILED] arithmetic checks failed: results below are NOT trustworthy\n";
    std::map<int, int> use_cyc;
    if (rigorous) {
        std::cout << "  [RIGOROUS MODE] M=" << M << " >= deg(D_full)+max_excess+1="
                  << (deg_D_full + max_excess + 1) << "!\n";
        use_cyc = max_cyc;
    } else {
        std::cout << "  [CANDIDATE MODE] " << (audit_clean ? "M=" + std::to_string(M) + " < deg(D_full)+max_excess+1=" + std::to_string(deg_D_full + max_excess + 1) : std::string("audit not clean"))
                  << "; testing against conjectured D_" << q << "(z)...\n";
        use_cyc = candidate_cyc_exps(q);
        for (const auto& mc : use_cyc) {
            if (!phis.count(mc.first)) phis[mc.first] = cyclotomic_poly(mc.first);
        }
    }

    Poly D = {1};
    for (const auto& mc : use_cyc) {
        for (int e = 0; e < mc.second; ++e) D = poly_mul(D, phis[mc.first]);
    }
    if (D[0] < 0) for (auto& c : D) c = -c;

    Poly P(M, 0);
    for (size_t i = 0; i < D.size() && (int)i < M; ++i) {
        if (D[i] != 0) {
            int lim = M - (int)i;
            for (int j = 0; j < lim; ++j) P[i + j] += D[i] * a_coeffs[j];
        }
    }
    poly_trim(P);
    int deg_D_init = (int)D.size() - 1;
    int deg_P_init = (int)P.size() - 1;
    std::cout << "  Before reduction: deg(D)=" << deg_D_init << ", deg(P)=" << deg_P_init
              << " (tail zeros verified: " << (M - 1 - deg_P_init) << " terms!)\n";

    if (deg_P_init >= M - 5 && !rigorous) {
        std::cout << "  WARNING: D_cand did NOT annihilate A_" << q << "(z)!!\n";
        return 0;
    }

    std::map<int, int> final_cyc = use_cyc;
    for (auto it = final_cyc.begin(); it != final_cyc.end(); ) {
        int m = it->first;
        const Poly& phi = phis[m];
        while (it->second > 0) {
            auto qr = poly_divmod_monic(P, phi);
            if (qr.second.size() == 1 && qr.second[0] == 0) {
                P = std::move(qr.first);
                D = poly_divmod_monic(D, phi).first;
                it->second--;
            } else {
                break;
            }
        }
        if (it->second == 0) it = final_cyc.erase(it);
        else ++it;
    }
    if (D[0] < 0) {
        for (auto& c : D) c = -c;
        for (auto& c : P) c = -c;
    }

    auto t_end = std::chrono::steady_clock::now();
    double dt_tot = std::chrono::duration<double>(t_end - t0).count();

    std::cout << "\n=== q = " << q << " FINAL RESULT (" << dt_tot << "s) ===\n";
    std::cout << "  REDUCED deg(D) = " << (D.size() - 1) << ", deg(P) = " << (P.size() - 1) << "\n";
    std::cout << "  cyclotomic exponents: {";
    bool first = true;
    for (const auto& mc : final_cyc) {
        if (!first) std::cout << ", ";
        std::cout << mc.first << ": " << mc.second;
        first = false;
    }
    std::cout << "}\n";

    std::cout << "  modular coprimality witnesses (m: (p_m, r_m, P(r_m) mod p_m)):\n    {";
    first = true;
    for (const auto& mc : final_cyc) {
        auto [pm, rm, val] = find_modular_witness(P, mc.first, phis[mc.first]);
        if (!first) std::cout << ", ";
        std::cout << mc.first << ": (" << pm << ", " << rm << ", " << val << ")";
        first = false;
    }
    std::cout << "}\n";
    return 0;
}

// ---------------------------------------------------------------------------
// v4 Stage B: merge every denominator exactly, bound D_full from nonzero integer sums, choose M, expand once.
// ---------------------------------------------------------------------------

static std::vector<std::string> list_spills(const std::string& dir) {
    std::vector<std::string> out;
    DIR* d = opendir(dir.c_str());
    if (!d) return out;
    while (dirent* e = readdir(d)) {
        std::string n = e->d_name;
        if (n.rfind("spill_", 0) == 0 && n.size() > 4 && n.substr(n.size() - 4) == ".bin") out.push_back(dir + "/" + n);
    }
    closedir(d);
    std::sort(out.begin(), out.end());
    return out;
}

static bool read_segment(const std::string& fn, int k, std::vector<char>& buf) {
    std::ifstream f(fn, std::ios::binary);
    char magic[8];
    int32_t np = 0;
    f.read(magic, 8);
    f.read((char*)&np, 4);
    if (!f || std::memcmp(magic, "Q8SPILL1", 8) != 0 || np != NPART) { std::cerr << fn << ": bad spill header\n"; return false; }
    std::vector<u64> table(2 * NPART);
    f.read((char*)table.data(), table.size() * 8);
    buf.resize(table[2 * k + 1]);
    f.seekg((std::streamoff)table[2 * k]);
    f.read(buf.data(), (std::streamsize)buf.size());
    if (!f) { std::cerr << fn << ": truncated segment " << k << "\n"; return false; }
    return true;
}

// Calls fn(den, terms) for each record in a buffer of records.
template <class F>
static void for_records(const std::vector<char>& buf, F fn) {
    size_t p = 0;
    std::vector<int16_t> den;
    std::vector<std::pair<int16_t, i128>> terms;
    while (p < buf.size()) {
        uint8_t len = (uint8_t)buf[p]; p += 1;
        den.resize(len);
        std::memcpy(den.data(), buf.data() + p, len * 2); p += len * 2;
        u32 n; std::memcpy(&n, buf.data() + p, 4); p += 4;
        terms.resize(n);
        for (u32 i = 0; i < n; ++i) {
            std::memcpy(&terms[i].first, buf.data() + p, 2); p += 2;
            std::memcpy(&terms[i].second, buf.data() + p, 16); p += 16;
        }
        fn(den, terms);
    }
}

struct Bounds {
    std::map<int, int> max_cyc;
    int max_d = 1;
    int max_excess = INT32_MIN;
    u64 dens = 0, terms = 0;
    void absorb(const Bounds& o) {
        for (const auto& mc : o.max_cyc) max_cyc[mc.first] = std::max(max_cyc[mc.first], mc.second);
        max_d = std::max(max_d, o.max_d);
        max_excess = std::max(max_excess, o.max_excess);
        dens += o.dens; terms += o.terms;
    }
};

// Pass 1 for one partition: exact merge across all spills, drop exact zeros, record bound data, write merged file.
static bool merge_partition(int k, const std::vector<std::string>& spills, const std::string& outB, Bounds& b) {
    using Merged = std::unordered_map<std::vector<int16_t>, std::map<int16_t, i128>, UniDenHash>;
    Merged merged;
    std::vector<char> buf;
    for (const auto& fn : spills) {
        if (!read_segment(fn, k, buf)) return false;
        for_records(buf, [&](const std::vector<int16_t>& den, const std::vector<std::pair<int16_t, i128>>& terms) {
            auto& slot = merged[den];
            for (const auto& zc : terms) ckadd(slot[zc.first], zc.second);
        });
    }
    std::ofstream f(outB + "/merged_" + std::to_string(k) + ".bin", std::ios::binary);
    for (const auto& kv : merged) {
        const auto& den = kv.first;
        u32 n = 0;
        int sum_d = 0;
        for (int16_t d : den) sum_d += d;
        int max_z = INT32_MIN;
        for (const auto& zc : kv.second) {
            if (zc.second == 0) continue;
            ++n;
            if (zc.first < 0) g_negexp.fetch_add(1, std::memory_order_relaxed);
            max_z = std::max(max_z, (int)zc.first);
        }
        if (n == 0) continue;  // every coefficient of this denominator summed to exactly zero
        b.dens++;
        b.terms += n;
        b.max_excess = std::max(b.max_excess, max_z - sum_d);
        std::map<int, int> term_cyc;
        for (int16_t d : den) {
            b.max_d = std::max(b.max_d, (int)d);
            for (int m = 1; m <= d; ++m) if (d % m == 0) term_cyc[m]++;
        }
        for (const auto& mc : term_cyc) b.max_cyc[mc.first] = std::max(b.max_cyc[mc.first], mc.second);
        uint8_t len = (uint8_t)den.size();
        write_raw(f, &len, 1);
        write_raw(f, den.data(), len * 2);
        write_raw(f, &n, 4);
        for (const auto& zc : kv.second) {
            if (zc.second == 0) continue;
            write_raw(f, &zc.first, 2);
            write_raw(f, &zc.second, 16);
        }
    }
    if (!f) { std::cerr << "ERROR writing merged partition " << k << "\n"; return false; }
    return true;
}

// Pass 2 for one partition: expand each denominator once to M terms, modulo every CRT prime.
static void expand_partition(int k, const std::string& outB, int M, std::array<std::vector<u64>, NUM_PRIMES>& acc) {
    std::ifstream f(outB + "/merged_" + std::to_string(k) + ".bin", std::ios::binary);
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<u64> tmp(M);
    for_records(buf, [&](const std::vector<int16_t>& den, const std::vector<std::pair<int16_t, i128>>& terms) {
        for (int pi = 0; pi < NUM_PRIMES; ++pi) {
            const u64 P = CRT_PRIMES[pi];
            std::fill(tmp.begin(), tmp.end(), 0ULL);
            bool any = false;
            for (const auto& zc : terms) {
                if (zc.first >= 0 && zc.first < M) {
                    tmp[zc.first] = add_mod(tmp[zc.first], i128_to_mod(zc.second, P), P);
                    any = true;
                }
            }
            if (!any) continue;
            for (int16_t d : den)
                for (int i = d; i < M; ++i) tmp[i] = add_mod(tmp[i], tmp[i - d], P);
            auto& a = acc[pi];
            for (int i = 0; i < M; ++i) a[i] = add_mod(a[i], tmp[i], P);
        }
    });
}

struct StageAManifest {
    int q = 0, n_orbits = 0, orbit_start = 0, orbit_end = 0, npart = 0;
    u64 total_flats = 0, ovf128 = 0, ovf16 = 0;
};

static bool read_manifest(const std::string& dir, StageAManifest& m) {
    std::ifstream f(dir + "/manifest.txt");
    std::string tag;
    f >> tag >> m.q >> m.n_orbits >> m.orbit_start >> m.orbit_end >> m.total_flats >> m.ovf128 >> m.ovf16 >> m.npart;
    if (!f || tag != "V4A") { std::cerr << dir << ": missing or bad manifest.txt\n"; return false; }
    return true;
}

static int run_stage_a(int q, int nthreads, const std::string& outdir, int orbit_start, int orbit_end_arg) {
    auto t0 = std::chrono::steady_clock::now();
    mkdir(outdir.c_str(), 0755);
    auto reps = d4_orbit_reps(q);
    int n_orbits = (int)reps.size();
    int orbit_end = (orbit_end_arg < 0 || orbit_end_arg > n_orbits) ? n_orbits : orbit_end_arg;
    int total_run = orbit_end - orbit_start;
    std::cout << "=== Route B v4 Stage A: q=" << q << ", orbits=" << orbit_start << ".." << orbit_end << "/" << n_orbits
              << ", threads=" << nthreads << ", out=" << outdir << " ===\n" << std::flush;

    SharedBlockCache shared_cache;
    shared_cache.map.reserve(65536);
    std::atomic<int> next_orbit{orbit_start};
    std::atomic<int> done_orbits{0};
    std::vector<WorkerResult> wresults(nthreads);
    std::vector<std::thread> threads;
    std::mutex log_mtx;
    std::ofstream orbit_log(outdir + "/orbits.tsv");
    orbit_log << "orbit\tflats\tseconds\trss_gb\n";

    for (int t = 0; t < nthreads; ++t) {
        wresults[t].tid = t;
        wresults[t].outdir = outdir;
        threads.emplace_back([&, t]() {
            BivGF G_thread;
            G_thread.reserve(32768);
            while (true) {
                int idx = next_orbit.fetch_add(1);
                if (idx >= orbit_end) break;
                auto to0 = std::chrono::steady_clock::now();
                u64 flats0 = wresults[t].total_flats;
                process_orbit(reps[idx], q, shared_cache, G_thread, wresults[t]);
                finalize_thread_biv(G_thread, wresults[t]);
                double osec = std::chrono::duration<double>(std::chrono::steady_clock::now() - to0).count();
                int done = done_orbits.fetch_add(1) + 1;
                std::lock_guard<std::mutex> lk(log_mtx);
                orbit_log << idx << "\t" << (wresults[t].total_flats - flats0) << "\t" << osec << "\t" << rss_gb() << "\n";
                int step = std::max(1, total_run / 20);
                if (done % step == 0 || done == total_run) {
                    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::cout << "  progress: " << done << "/" << total_run << " orbits (" << dt << "s, rss=" << rss_gb()
                              << "GB, cache=" << shared_cache.map.size() << ")\n" << std::flush;
                }
            }
            spill_acc(wresults[t]);
        });
    }
    for (auto& th : threads) th.join();
    orbit_log.close();

    u64 total_flats = 0, records = 0, terms = 0;
    int spills = 0;
    double s_enum = 0, s_blocks = 0, s_omega = 0, s_stream = 0, s_spill = 0;
    for (const auto& w : wresults) {
        total_flats += w.total_flats; records += w.spilled_records; terms += w.spilled_terms; spills += w.nspills;
        s_enum += w.t_enum; s_blocks += w.t_blocks; s_omega += w.t_omega; s_stream += w.t_stream; s_spill += w.t_spill;
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Stage A done in " << dt << "s (CPU: enum=" << s_enum << "s, blocks=" << s_blocks << "s, omega=" << s_omega
              << "s, grouping=" << s_stream << "s, spill=" << s_spill << "s)\n";
    std::cout << "  total_flats=" << total_flats << ", spills=" << spills << ", records=" << records << ", terms=" << terms
              << ", peak rss=" << rss_gb() << "GB\n";
    std::cout << "  AUDIT (Stage A): i128 overflows=" << g_ovf128.load() << ", int16 exponent wraps=" << g_ovf16.load() << "\n";
    std::ofstream mf(outdir + "/manifest.txt");
    mf << "V4A " << q << " " << n_orbits << " " << orbit_start << " " << orbit_end << " " << total_flats << " "
       << g_ovf128.load() << " " << g_ovf16.load() << " " << NPART << "\n";
    mf << "seconds " << dt << " enum " << s_enum << " blocks " << s_blocks << " omega " << s_omega << " grouping " << s_stream
       << " spill " << s_spill << "\n";
    return 0;
}

static int run_stage_b(const std::string& outB, int min_M, int nthreads, const std::vector<std::string>& dirs) {
    auto t0 = std::chrono::steady_clock::now();
    mkdir(outB.c_str(), 0755);
    std::vector<StageAManifest> mans;
    std::vector<std::string> spills;
    for (const auto& d : dirs) {
        StageAManifest m;
        if (!read_manifest(d, m)) return 1;
        if (m.npart != NPART) { std::cerr << d << ": partition count differs\n"; return 1; }
        mans.push_back(m);
        g_ovf128 += m.ovf128;
        g_ovf16 += m.ovf16;
        auto s = list_spills(d);
        spills.insert(spills.end(), s.begin(), s.end());
    }
    // Orbit coverage: the Stage A ranges must tile 0..n_orbits exactly once.
    int q = mans[0].q, n_orbits = mans[0].n_orbits;
    std::vector<std::pair<int, int>> ranges;
    u64 total_flats = 0;
    for (const auto& m : mans) {
        if (m.q != q || m.n_orbits != n_orbits) { std::cerr << "Stage A runs disagree on q or orbit count\n"; return 1; }
        ranges.push_back({m.orbit_start, m.orbit_end});
        total_flats += m.total_flats;
    }
    std::sort(ranges.begin(), ranges.end());
    int covered = 0;
    for (const auto& r : ranges) {
        if (r.first != covered) { std::cerr << "Orbit ranges do not tile: gap or overlap at " << covered << "\n"; return 1; }
        covered = r.second;
    }
    if (covered != n_orbits) { std::cerr << "Orbit ranges stop at " << covered << " of " << n_orbits << "\n"; return 1; }
    std::cout << "=== Route B v4 Stage B: q=" << q << ", " << dirs.size() << " Stage A run(s), " << spills.size()
              << " spill files, total_flats=" << total_flats << " ===\n" << std::flush;

    // Pass 1: exact merge and bounds.
    Bounds global;
    std::mutex bmtx;
    std::atomic<int> next_k{0};
    std::atomic<bool> failed{false};
    {
        std::vector<std::thread> th;
        for (int t = 0; t < nthreads; ++t) th.emplace_back([&]() {
            Bounds local;
            for (int k; (k = next_k.fetch_add(1)) < NPART; ) if (!merge_partition(k, spills, outB, local)) failed = true;
            std::lock_guard<std::mutex> lk(bmtx);
            global.absorb(local);
        });
        for (auto& x : th) x.join();
    }
    if (failed) return 1;
    auto t1 = std::chrono::steady_clock::now();
    int deg_D_full = 0;
    for (const auto& mc : global.max_cyc) deg_D_full += mc.second * ((int)cyclotomic_poly(mc.first).size() - 1);
    int B = deg_D_full + global.max_excess;
    int M = std::max(B + 1 + 64, min_M);
    std::cout << "  merged: " << global.dens << " denominators, " << global.terms << " nonzero terms ("
              << std::chrono::duration<double>(t1 - t0).count() << "s)\n";
    std::cout << "  bound: max_d=" << global.max_d << ", deg(D_full)=" << deg_D_full << ", max_excess=" << global.max_excess
              << ", B=" << B << ", M=" << M << "\n";

    // CRT range: |a(n)| <= C(n^2, q) for n < M; the moduli's product must exceed twice that.
    mpz_class bound, prod = 1;
    mpz_bin_uiui(bound.get_mpz_t(), (unsigned long)M * (unsigned long)M, (unsigned long)q);
    for (int pi = 0; pi < NUM_PRIMES; ++pi) prod *= mpz_class(std::to_string(CRT_PRIMES[pi]));
    if (2 * bound >= prod) { std::cerr << "CRT range too small for M=" << M << ": add primes\n"; return 1; }
    std::cout << "  CRT check: 2*C(M^2," << q << ") has " << mpz_sizeinbase(mpz_class(2 * bound).get_mpz_t(), 2)
              << " bits < product of primes (" << mpz_sizeinbase(prod.get_mpz_t(), 2) << " bits)\n" << std::flush;

    // Pass 2: expand each denominator once.
    std::array<std::vector<u64>, NUM_PRIMES> total_mods;
    for (int pi = 0; pi < NUM_PRIMES; ++pi) total_mods[pi].assign(M, 0ULL);
    next_k = 0;
    {
        std::vector<std::thread> th;
        for (int t = 0; t < nthreads; ++t) th.emplace_back([&]() {
            std::array<std::vector<u64>, NUM_PRIMES> acc;
            for (int pi = 0; pi < NUM_PRIMES; ++pi) acc[pi].assign(M, 0ULL);
            for (int k; (k = next_k.fetch_add(1)) < NPART; ) expand_partition(k, outB, M, acc);
            std::lock_guard<std::mutex> lk(bmtx);
            for (int pi = 0; pi < NUM_PRIMES; ++pi)
                for (int i = 0; i < M; ++i) total_mods[pi][i] = add_mod(total_mods[pi][i], acc[pi][i], CRT_PRIMES[pi]);
        });
        for (auto& x : th) x.join();
    }
    auto t2 = std::chrono::steady_clock::now();
    std::cout << "  expansion: " << std::chrono::duration<double>(t2 - t1).count() << "s on " << nthreads
              << " threads, peak rss=" << rss_gb() << "GB\n" << std::flush;
    return finalize_and_report(q, M, total_mods, global.max_cyc, global.max_d, global.max_excess, t0);
}

int main(int argc, char** argv) {
    std::string mode = argc >= 2 ? argv[1] : "";
    if (mode == "stageA" && argc >= 5) {
        int q = std::atoi(argv[2]);
        int nthreads = std::max(1, std::atoi(argv[3]));
        int os = argc >= 6 ? std::atoi(argv[5]) : 0;
        int oe = argc >= 7 ? std::atoi(argv[6]) : -1;
        return run_stage_a(q, nthreads, argv[4], os, oe);
    }
    if (mode == "stageB" && argc >= 6) {
        std::vector<std::string> dirs(argv + 5, argv + argc);
        return run_stage_b(argv[2], std::atoi(argv[3]), std::max(1, std::atoi(argv[4])), dirs);
    }
    std::cerr << "Usage:\n  " << argv[0] << " stageA q threads outdir [orbit_start orbit_end]\n  " << argv[0]
              << " stageB outdir min_M threads stageA_dir [stageA_dir ...]\n";
    return 1;
}
