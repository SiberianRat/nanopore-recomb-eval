#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using std::vector;
constexpr double inf = std::numeric_limits<double>::infinity();

size_t area(int a, int b) {
    if (b && size_t(a) > std::numeric_limits<size_t>::max() / size_t(b))
        throw std::length_error("trace dimensions");
    return size_t(a) * b;
}

struct Key {
    int slot;
    int64_t num, den;
};
bool before(const Key& a, const Key& b) {
    return a.slot != b.slot ? a.slot < b.slot : a.num * b.den < b.num * a.den;
}
bool dna(char c) {
    return c == 'A' || c == 'C' || c == 'G' || c == 'T' || c == 'N';
}
double gap(int n, double opening, double extension) {
    return n ? opening + (n - 1) * extension : 0.;
}

// Constant-time interval minima. Each word records the suffix-minimum candidates
// of a partial block. A sparse table over logarithmic-size blocks builds in O(n).
struct Minima {
    int n, width, blocks, levels;
    const vector<double>& val;
    vector<uint32_t> masks;
    vector<vector<int>> table;

    explicit Minima(const vector<double>& values)
        : n(int(values.size() - 1)), width(std::max(8, 32 - __builtin_clz(unsigned(n)))),
          blocks(1 + (n - 1) / width), levels(32 - __builtin_clz(unsigned(blocks))),
          val(values), masks(n), table(levels, vector<int>(blocks)) {}

    int best(int a, int b) const { return val[b] < val[a] ? b : a; }
    void build() {
        for (int b = 0; b < blocks; ++b) {
            int base = b * width, len = std::min(width, n - base);
            uint32_t mask = 0;
            for (int k = 0; k < len; ++k) {
                while (mask) {
                    int last = 31 - __builtin_clz(mask);
                    if (val[base + last] <= val[base + k]) break;
                    mask ^= uint32_t(1) << last;
                }
                mask |= uint32_t(1) << k;
                masks[base + k] = mask;
            }
            table[0][b] = base + __builtin_ctz(mask);
        }
        for (int l = 1; l < levels; ++l) {
            int half = 1 << (l - 1);
            for (int b = 0; b <= blocks - 2 * half; ++b)
                table[l][b] = best(table[l-1][b], table[l-1][b + half]);
        }
    }
    int local(int lo, int hi) const {
        uint32_t mask = masks[hi] & (~uint32_t(0) << (lo % width));
        return (hi / width) * width + __builtin_ctz(mask);
    }
    // Inclusive bounds within the normalized coordinate grid.
    int range(int lo, int hi) const {
        int a = lo / width, b = hi / width;
        if (a == b) return local(lo, hi);
        int v = best(local(lo, (a + 1) * width - 1), local(b * width, hi));
        int count = b - a - 1;
        if (count) {
            int l = 31 - __builtin_clz(unsigned(count));
            v = best(v, best(table[l][a + 1], table[l][b - (1 << l)]));
        }
        return v;
    }
};

// Output buffers hold at most q five-int events and q+1 deletion lengths.
} // namespace

extern "C" int bp_lattice_solve_ex(
    const char* seq, const char* qual, int q, const char* ref, int bases,
    const int* widths, int nd, int ns, double penalty, int* first,
    double* cost, int* events, int* loss,
    double open_gap, double extend_gap, double open_loss, double extend_loss,
    double mismatch_min, double mismatch_max) noexcept {
    try {
        constexpr int limit = std::numeric_limits<int>::max();
        if (!seq || !qual || !ref || !widths || !first || !cost || !events || !loss ||
            q <= 0 || nd <= 0 || ns <= 0 || bases <= 0 || int64_t(nd) * ns > bases ||
            q >= limit || int64_t(bases) + nd >= limit ||
            !std::isfinite(penalty) || penalty <= 0. ||
            !std::isfinite(open_gap) || open_gap <= 0. ||
            !std::isfinite(extend_gap) || extend_gap <= 0. ||
            !std::isfinite(open_loss) || open_loss <= 0. ||
            !std::isfinite(extend_loss) || extend_loss <= 0. ||
            !std::isfinite(mismatch_min) || mismatch_min <= 0. ||
            !std::isfinite(mismatch_max) || mismatch_max < mismatch_min) return -1;
        const int cells = bases + nd;
        vector<double> mismatch(q);
        for (int i = 0; i < q; ++i) {
            int phred = static_cast<unsigned char>(qual[i]) - 33;
            if (!dna(seq[i]) || phred < 0 || phred > 93) return -1;
            double e = std::pow(10., -.1 * phred);
            mismatch[i] = phred ? std::clamp(std::log(3. * (1. - e) / e), mismatch_min, mismatch_max) : mismatch_min;
        }
        for (int i = 0; i < bases; ++i) if (!dna(ref[i])) return -1;

        vector<int> start(nd + 1), owner(cells);
        vector<Key> keys(cells);
        vector<double> prefix_loss(cells);
        int c = 0;
        for (int d = 0; d < nd; ++d) {
            start[d] = c;
            for (int s = 0; s < ns; ++s) {
                int len = widths[size_t(d) * ns + s];
                if (len <= 0 || len > cells - c - (nd - d)) return -1;
                for (int k = 0; k < len; ++k, ++c) {
                    keys[c] = {s, k, len};
                    owner[c] = d;
                }
            }
            keys[c] = {ns, 0, 1};
            owner[c++] = d;
            for (int z = start[d]; z < c; ++z) {
                int j = z - start[d];
                prefix_loss[z] = std::min(gap(j, open_gap, extend_gap),
                                          gap(j, open_loss, extend_loss));
            }
        }
        if (c != cells) return -1;
        start[nd] = cells;

        // Coincident cuts form a bucket with at most one entry from each donor.
        vector<int> order(cells), rank(cells), bucket(cells), offset;
        vector<Key> grid;
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return before(keys[a], keys[b]);
        });
        for (int r = 0; r < cells; ++r) {
            int z = order[r];
            if (grid.empty() || before(grid.back(), keys[z])) {
                grid.push_back(keys[z]);
                offset.push_back(r);
            }
            rank[z] = r;
            bucket[z] = int(grid.size()) - 1;
        }
        offset.push_back(cells);
        int nb = int(grid.size()), wide = 0;
        bool need_ranges = false;
        vector<int> lower(cells), upper(cells), overflow(cells, -1);
        for (int d = 0; d < nd; ++d) {
            int lo = 0;
            for (int z = start[d]; z < start[d+1] - 1; ++z) {
                Key mid = keys[z];
                mid.num = 2 * mid.num + 1;
                mid.den *= 2;
                int hi = int(std::upper_bound(grid.begin(), grid.end(), mid, before) - grid.begin());
                lower[z] = lo;
                upper[z] = hi; // (previous midpoint, midpoint], ties go to lower native cut
                if (offset[hi] - offset[lo] > 26) overflow[z] = wide++;
                need_ranges |= hi - lo > 1;
                lo = hi;
            }
        }

        // Three gap-extension bits and five bits for the winning H predecessor.
        vector<uint8_t> trace(area(q, cells));
        vector<int> extra(area(q, wide));
        vector<double> h(cells + 1, inf), next(cells + 1, inf), ins(cells, inf);
        vector<int> winner(nb, cells), runner(nb, cells);
        vector<double> values(nb + 1, inf);
        Minima rmq(values);
        for (int i = 1; i <= q; ++i) {
            if (nd > 1 && i > 1) {
                for (int b = 0; b < nb; ++b) {
                    int a = cells, t = cells;
                    for (int r = offset[b]; r < offset[b+1]; ++r) {
                        int z = order[r];
                        if (h[z] < h[a]) { t = a; a = z; }
                        else if (h[z] < h[t]) t = z;
                    }
                    winner[b] = a;
                    runner[b] = t;
                    values[b] = h[a];
                }
                if (need_ranges) rmq.build();
            }
            size_t row = size_t(i - 1) * cells;
            double lead = gap(i - 1, open_gap, extend_gap);
            for (int d = 0; d < nd; ++d) {
                double del = inf, lng = inf;
                for (int z = start[d] + 1; z < start[d+1]; ++z) {
                    int p = z - 1, kind = 0, flags = 0;
                    double m = h[p], fresh = lead + prefix_loss[p];
                    if (fresh < m) { m = fresh; kind = 1; }
                    int src = cells;
                    if (nd > 1 && i > 1) {
                        int b = bucket[p], lo = lower[p], hi = upper[p];
                        src = winner[b] == p ? runner[b] : winner[b];
                        if (lo < b) {
                            int a = winner[rmq.range(lo, b - 1)];
                            if (h[a] < h[src]) src = a;
                        }
                        if (b + 1 < hi) {
                            int a = winner[rmq.range(b + 1, hi - 1)];
                            if (h[a] < h[src]) src = a;
                        }
                        if (h[src] + penalty < m) {
                            m = h[src] + penalty;
                            int r = rank[src] - offset[lo];
                            kind = r < 26 ? 5 + r : 31;
                        }
                    }
                    char a = seq[i-1], b = ref[p-d];
                    if (a != b && a != 'N' && b != 'N') m += mismatch[i-1];
                    auto advance = [&](double prev, double& state, double opening,
                                       double extension, int bit, int label) {
                        double ext = state + extension, op = prev + opening;
                        if (ext < op) flags |= bit;
                        state = std::min(ext, op);
                        if (state < m) { m = state; kind = label; }
                    };
                    advance(h[z], ins[z], open_gap, extend_gap, 1, 2);
                    advance(next[p], del, open_gap, extend_gap, 2, 3);
                    advance(next[p], lng, open_loss, extend_loss, 4, 4);
                    next[z] = m;
                    trace[row + z] = uint8_t((kind << 3) | flags);
                    if (kind == 31) extra[size_t(i-1) * wide + overflow[p]] = src;
                }
            }
            h.swap(next);
        }

        int dlast = 0, zlast = 0;
        bool empty = true;
        double ans = inf;
        for (int d = 0; d < nd; ++d) {
            int z = start[d+1] - 1;
            if (h[z] < ans) { ans = h[z]; dlast = d; zlast = z; empty = false; }
            double v = gap(q, open_gap, extend_gap) + prefix_loss[z];
            if (v < ans) { ans = v; dlast = d; zlast = z; empty = true; }
        }
        *cost = ans;
        std::fill_n(loss, size_t(q) + 1, 0);
        int i = q, z = zlast, d = dlast, state = 0, n = 0;
        if (empty) loss[q] = z - start[d];
        while (!empty) {
            uint8_t code = trace[size_t(i-1) * cells + z];
            int k = state ? state : code >> 3;
            if (k >= 2 && k <= 4) {
                state = (code & (1 << (k - 2))) ? k : 0;
                if (k == 2) --i;
                else { ++loss[i]; --z; }
                continue;
            }
            --i;
            --z;
            if (k == 1) { loss[i] += z - start[d]; break; }
            if (k >= 5) {
                int src = k == 31 ? extra[size_t(i) * wide + overflow[z]]
                                  : order[offset[lower[z]] + (k - 5)];
                int sd = owner[src];
                int* ev = events + size_t(5) * n++;
                ev[0] = i; ev[1] = sd; ev[2] = d;
                ev[3] = src - start[sd]; ev[4] = z - start[d];
                d = sd; z = src;
            }
        }
        *first = d;
        return n;
    } catch (const std::bad_alloc&) { return -2; }
      catch (const std::length_error&) { return -2; }
      catch (...) { return -3; }
}

extern "C" int bp_lattice_solve(
    const char* seq, const char* qual, int q, const char* ref, int bases,
    const int* widths, int nd, int ns, double penalty, int* first,
    double* cost, int* events, int* loss) noexcept {
    return bp_lattice_solve_ex(
        seq, qual, q, ref, bases, widths, nd, ns, penalty, first, cost, events, loss,
        4.5, 1.35, 11.0, 0.045, 2.0, 6.0);
}

namespace {
int base_index(char c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'T': case 't': return 3;
        default: return -1;
    }
}

// Only four matching neighbours matter. No sequence-length scratch arrays.
int hp_bin(const char* s, int n, int i) {
    if (i < 0 || base_index(s[i]) < 0) return 0;
    int b = 0;
    for (int k = i - 1; k >= 0 && b < 4 && s[k] == s[i]; --k) ++b;
    for (int k = i + 1; k < n && b < 4 && s[k] == s[i]; ++k) ++b;
    return b;
}

struct HmmModel {
    const double *match, *sub, *io, *ie, *del, *de, *matrix, *ins;
};

struct State {
    double m = 0, i = 0, d = 0, total = 0;
};

// Both exports use exactly the same row normalization and endpoint weights.
template<class Emit>
int forward_hmm(const char* seq, const char* qual, int n, const char* ref, int len,
                int drift, HmmModel p, Emit emit) noexcept {
    if (!seq || !qual || !ref || n < 0 || len < 0 || drift < 1 ||
        n == std::numeric_limits<int>::max() || len == std::numeric_limits<int>::max() ||
        !p.match || !p.sub || !p.io || !p.ie || !p.del || !p.de || !p.matrix || !p.ins)
        return -1;
    for (int i = 0; i < n; ++i)
        if (qual[i] < 33 || qual[i] > 126) return -1;
    try {
        const int width = int(std::min<int64_t>(len + 1, 2LL * drift + 1));
        vector<State> prev(width), cur(width);
        int lo = 0, hi = std::min(drift, len);
        prev[0].m = prev[0].total = 1.;
        for (int j = 1; j <= hi; ++j) {
            int h = hp_bin(ref, len, j - 1);
            prev[j].total = prev[j].d = j == 1 ? p.del[h] : prev[j-1].d * p.de[h];
        }
        double scale = 0.;
        emit(0, lo, hi, scale, prev, 0);
        int pqh = 0;
        for (int i = 1; i <= n; ++i) {
            const int qb = base_index(seq[i-1]), qh = hp_bin(seq, n, i-1);
            const int idx = qh * 94 + (qual[i-1] - 33);
            const double ins_e = qb < 0 ? .25 : p.ins[qb];
            const int left = std::max(0, i - drift);
            const int right = int(std::min<int64_t>(len, int64_t(i) + drift));
            double peak = 0.;
            int prh = hp_bin(ref, len, std::min(left, len) - 2);
            for (int j = left; j <= right; ++j) {
                int k = j - left;
                State& v = cur[k];
                v = {};
                int rh = hp_bin(ref, len, j-1);
                if (j >= lo && j <= hi) {
                    const State& a = prev[j-lo];
                    v.i = (a.m * (1. - p.del[rh]) * p.io[idx] + a.i * p.ie[pqh]) * ins_e;
                }
                if (j > lo && j-1 <= hi) {
                    const State& a = prev[j-1-lo];
                    int rb = base_index(ref[j-1]);
                    double e = qb >= 0 && rb >= 0
                        ? (qb == rb ? p.match[idx] : p.sub[idx] * p.matrix[rb*4 + qb])
                        : (seq[i-1] == ref[j-1] ? p.match[idx] : p.sub[idx] / 3.);
                    v.m = (a.m * (1. - p.del[rh]) + a.i * (1. - p.ie[pqh])
                           + a.d * (1. - p.de[prh])) * e;
                }
                if (k) v.d = cur[k-1].m * p.del[rh] + cur[k-1].d * p.de[rh];
                v.total = v.m + v.i + v.d;
                peak = std::max(peak, v.total);
                prh = rh;
            }
            if (peak > 0.) {
                double inv = 1. / peak;
                for (int j = left; j <= right; ++j) {
                    State& v = cur[j-left];
                    v.m *= inv;
                    v.i *= inv;
                    v.d *= inv;
                    v.total *= inv;
                }
                scale += std::log(peak);
            }
            emit(i, left, right, scale, cur, idx);
            prev.swap(cur);
            lo = left;
            hi = right;
            pqh = qh;
        }
        return 0;
    } catch (const std::bad_alloc&) {
        return -2;
    } catch (...) {
        return -3;
    }
}

// Compensated summation as in Python 3.12+ sum(float).
struct Sum {
    double s = 0., correction = 0.;
    void add(double x) {
        double t = s + x;
        correction += std::abs(s) >= std::abs(x) ? (s - t) + x : (x - t) + s;
        s = t;
    }
    double value() const { return s + correction; }
};

struct ArmRow {
    int lo;
    double scale;
    vector<double> weights;
};

struct NativePair {
    int lv, rv;
    bool boundary = false, internal = false;
    double mass = -inf;  // Accumulate in log space, then normalize before sorting.

    // All equivalent shifts (including shifts outside the alignment band).
    NativePair(int l, int r, const char* lp, int nl, const uint8_t* lb,
               const char* rp, int nr, const uint8_t* rb) : lv(l), rv(r) {
        while (l && r && lp[l-1] == rp[r-1]) { --l; --r; }
        for (;;) {
            if (lb[l] && rb[r]) boundary = true;
            else internal = true;
            if ((boundary && internal) || l == nl || r == nr || lp[l] != rp[r]) break;
            ++l;
            ++r;
        }
    }

    void add(double lm) {
        if (mass == -inf) mass = lm;
        else {
            double hi = std::max(lm, mass);
            mass = hi + std::log1p(std::exp(std::min(lm, mass) - hi));
        }
    }
};
}  // namespace

extern "C" int bp_hmm_arm_affine(
    const char* seq, const char* qual, int n, const char* parent, int lp_len, int drift,
    const double* p_match, const double* p_sub, const double* p_ins_open, const double* p_ins_ext,
    const double* p_del_open, const double* p_del_ext, const double* sub_matrix, const double* ins_base_probs,
    double* out_scales, int* out_lo, int* out_hi, double* out_weights, int stride) noexcept {
    if (!out_scales || !out_lo || !out_hi || !out_weights || stride < 2LL * drift + 1)
        return -1;
    return forward_hmm(seq, qual, n, parent, lp_len, drift,
        {p_match, p_sub, p_ins_open, p_ins_ext, p_del_open, p_del_ext, sub_matrix, ins_base_probs},
        [&](int i, int lo, int hi, double scale, const vector<State>& row, int) {
            out_scales[i] = scale;
            out_lo[i] = lo;
            out_hi[i] = hi;
            for (int j = lo; j <= hi; ++j)
                out_weights[size_t(i) * stride + (j-lo)] = row[j-lo].total;
        });
}

extern "C" int bp_hmm_single_parent_score(
    const char* seq, const char* qual, int n, const char* parent, int lp_len, int drift,
    const double* p_match, const double* p_sub, const double* p_ins_open, const double* p_ins_ext,
    const double* p_del_open, const double* p_del_ext, const double* sub_matrix, const double* ins_base_probs,
    const double* expected_nll, const double* var_nll, double* out_ll, double* out_gof_z) noexcept {
    if (n <= 0 || !expected_nll || !var_nll || !out_ll || !out_gof_z) return -1;
    Sum mu, var;
    return forward_hmm(seq, qual, n, parent, lp_len, drift,
        {p_match, p_sub, p_ins_open, p_ins_ext, p_del_open, p_del_ext, sub_matrix, ins_base_probs},
        [&](int i, int lo, int hi, double scale, const vector<State>& row, int idx) {
            if (i == 0) return;
            mu.add(expected_nll[idx]);
            var.add(var_nll[idx]);
            if (i != n) return;
            double w = lo <= lp_len && hi == lp_len ? row[lp_len-lo].total : 0.;
            if (w <= 0.)
                for (int j = std::max(lo, lp_len - std::min(drift, 12)); j <= hi; ++j)
                    w = std::max(w, row[j-lo].total);
            *out_ll = w > 0. ? scale + std::log(w) : -1e9;
            *out_gof_z = w > 0. ? (-*out_ll - mu.value()) / std::sqrt(std::max(1e-9, var.value())) : 1e6;
        });
}

extern "C" int bp_hmm_cut_window_affine(
    const char* seq, const char* qual, int n, int drift,
    const char* lp, int nl, int origin, const double* la, const int* ld, const uint8_t* lb, int ls,
    const char* rp, int nr, int limit, const double* ra, const int* rd, const uint8_t* rb, int rs,
    int lo, int hi, int kind, double ret_t, double skip_t, double factor, double hpd_mass,
    const double* match, const double* sub, const double* io, const double* ie,
    const double* del, const double* de, const double* matrix, const double* ins,
    const double* expected, const double* variance,
    double* log_mass, uint8_t* valid, int* best_l, int* best_r, uint8_t* coherent,
    uint8_t* boundary, double* pure_frac, double* mu, double* var,
    int* hpd_bnd, int* hpd_int) noexcept {
    if (!seq || !qual || !lp || !rp || !la || !ld || !lb || !ra || !rd || !rb ||
        !expected || !variance || !log_mass || !valid || !best_l || !best_r || !coherent ||
        !boundary || !pure_frac || !mu || !var || !hpd_bnd || !hpd_int ||
        drift < 1 || lo < 0 || lo > hi || hi > n || kind < -1 || kind > 1 ||
        n > std::numeric_limits<int>::max() - drift || origin < 0 || origin > nl ||
        limit < 0 || limit > nr || ls != std::min(nl-origin, n+drift) ||
        rs != std::min(limit, n+drift) || std::max(ls, rs) == std::numeric_limits<int>::max())
        return -1;
    try {
        HmmModel model{match, sub, io, ie, del, de, matrix, ins};
        Sum m, v;
        vector<ArmRow> left(hi-lo+1), right(hi-lo+1);
        auto arm = [&](const char* s, const char* q, const char* ref, int len, bool reverse) {
            return forward_hmm(s, q, n, ref, len, drift, model,
                [&](int i, int start, int end, double scale, const vector<State>& row, int idx) {
                    if (!reverse && i) {
                        m.add(expected[idx]);
                        v.add(variance[idx]);
                    }
                    int p = reverse ? n-i : i;
                    if (p < lo || p > hi) return;
                    ArmRow& a = (reverse ? right : left)[p-lo];
                    a.lo = start;
                    a.scale = scale;
                    if (!n) end = 0;  // Empty Python arm has just the source cell.
                    if (end >= start) a.weights.reserve(end-start+1);
                    for (int j = start; j <= end; ++j) a.weights.push_back(row[j-start].total);
                });
        };
        int status = arm(seq, qual, lp+origin, ls, false);
        if (status) return status;
        auto reversed = [](const char* data, int size) {
            std::string x(data, size);
            std::reverse(x.begin(), x.end());
            return x;
        };
        status = arm(reversed(seq,n).data(), reversed(qual,n).data(),
                     reversed(rp+limit-rs,rs).data(), rs, true);
        if (status) return status;
        *mu = m.value();
        *var = v.value();
        *hpd_bnd = *hpd_int = 0;

        // For fixed jl, all reachable jr fit in an interval of width 4*drift+1
        // (jl+jr is within 2*drift of n). Direct indexing preserves encounter order.
        const int width = int(std::min<int64_t>(rs+1, 4LL*drift+1));
        vector<size_t> index(area(ls+1, width), 0);
        vector<NativePair> pairs;
        for (int k = 0; k <= hi-lo; ++k) {
            valid[k] = coherent[k] = boundary[k] = 0;
            log_mass[k] = -inf;
            pure_frac[k] = 0.;
            best_l[k] = best_r[k] = -1;
            const auto& l = left[k];
            const auto& r = right[k];
            double mass = 0., pure = 0., best = -1.;
            const double scale = l.scale + r.scale;
            for (size_t i = 0; i < l.weights.size(); ++i) {
                const int jl = l.lo + int(i);
                const double lw = l.weights[i];
                if (lw <= 0.) continue;
                for (size_t j = 0; j < r.weights.size(); ++j) {
                    const int jr = r.lo + int(j);
                    const double delta = (ra[jr] - la[jl]) * factor;
                    const int actual = delta <= ret_t ? -1 : delta >= skip_t ? 1 : 0;
                    if (actual != kind) continue;
                    const double joint = lw * r.weights[j];
                    if (joint <= 0.) continue;
                    mass += joint;
                    const int lv = origin + jl, rv = limit - jr;
                    size_t& slot = index[size_t(jl)*width + jr%width];
                    if (!slot) {
                        pairs.emplace_back(lv, rv, lp, nl, lb, rp, nr, rb);
                        slot = pairs.size();
                    }
                    auto& pair = pairs[slot-1];
                    pair.add(scale + std::log(joint));
                    if (pair.boundary && !pair.internal) pure += joint;
                    if (joint > best) {
                        best = joint;
                        best_l[k] = lv;
                        best_r[k] = rv;
                        coherent[k] = ld[jl] != std::numeric_limits<int>::min() && ld[jl] == rd[jr];
                        boundary[k] = lb[lv] && rb[rv];
                    }
                }
            }
            if (mass > 0.) {
                valid[k] = 1;
                log_mass[k] = scale + std::log(mass);
                pure_frac[k] = pure / mass;
            }
        }
        if (pairs.empty()) return 0;
        double peak = -inf;
        for (const auto& p : pairs) peak = std::max(peak, p.mass);
        Sum total;
        for (const auto& p : pairs) total.add(std::exp(p.mass - peak));
        const double log_z = peak + std::log(total.value());
        for (auto& p : pairs) p.mass = std::exp(p.mass - log_z);
        std::sort(pairs.begin(), pairs.end(), [](const NativePair& a, const NativePair& b) {
            if (a.mass != b.mass) return a.mass > b.mass;
            return a.lv != b.lv ? a.lv < b.lv : a.rv < b.rv;
        });
        double cumulative = 0., cutoff = -1.;
        for (const auto& p : pairs) {
            if (cutoff >= 0. && p.mass < cutoff - 1e-12) break;
            *hpd_bnd |= p.boundary;
            *hpd_int |= p.internal;
            cumulative += p.mass;
            if (cumulative >= hpd_mass && cutoff < 0.) cutoff = p.mass;
        }
        return 0;
    } catch (const std::bad_alloc&) { return -2; }
    catch (...) { return -3; }
}

extern "C" int bp_poa_align_dag(
    int nodes, int cols, const uint8_t* bases, const int* positions, const int* col_ids,
    const int* col_offsets, const int* col_nodes, const int* pred_offsets, const int* preds,
    const int* ends, int n_ends, const uint8_t* seq, int n, int band, int gap, int match,
    int mismatch, int* mapping) noexcept {
    constexpr int unreachable = -1000000000, insertion = std::numeric_limits<int>::min();
    if (nodes < 1 || cols < 0 || cols >= nodes || n < 0 || n_ends < 1 || band < 0 ||
        !bases || !positions || !col_ids || !col_offsets || !col_nodes || !pred_offsets ||
        !preds || !ends || !seq || !mapping || col_offsets[0] || col_offsets[cols] != nodes-1 ||
        pred_offsets[0] || pred_offsets[1] || gap < 0 || match < 0 || mismatch < 0 ||
        (int64_t(nodes)+n) * std::max({gap,match,mismatch,1}) >= -unreachable)
        return -1;
    try {
        struct Row {
            int lo = 0;
            vector<int> scores, trace;
            int end() const { return lo + int(scores.size()); }
        };
        vector<Row> rows(nodes);
        for (int j = 0; j <= std::min(n,band); ++j) rows[0].scores.push_back(-gap*j);
        for (int c = 0; c < cols; ++c) {
            if (col_offsets[c] >= col_offsets[c+1] || col_offsets[c+1] >= nodes) return -1;
            for (int i = col_offsets[c]; i < col_offsets[c+1]; ++i) {
                int v = col_nodes[i];
                if (v <= 0 || v >= nodes || col_ids[v] != c || positions[v] < 0 ||
                    !rows[v].scores.empty() || pred_offsets[v] < 0 ||
                    pred_offsets[v] >= pred_offsets[v+1] || pred_offsets[v+1] > pred_offsets[nodes])
                    return -1;
                Row& row = rows[v];
                int lo = row.lo = std::max(0, positions[v]-band);
                int hi = int(std::min<int64_t>(n, int64_t(positions[v])+band));
                if (hi < lo) return -1;
                row.scores.assign(hi-lo+1, unreachable);
                row.trace.assign(hi-lo+1, insertion);
                // Preserve Python's predecessor order, testing diagonal before deletion
                // for each predecessor. Equal scores never replace the earlier path.
                for (int a = pred_offsets[v]; a < pred_offsets[v+1]; ++a) {
                    int u = preds[a];
                    if (u < 0 || u >= nodes || u == v || rows[u].scores.empty()) return -1;
                    const Row& prev = rows[u];
                    for (int j = std::max(lo,prev.lo); j <= std::min(hi,prev.end()); ++j) {
                        int k = j-lo;
                        if (j > prev.lo) {
                            int diag = prev.scores[j-prev.lo-1] + (bases[v] == seq[j-1] ? match : -mismatch);
                            if (diag > row.scores[k]) {
                                row.scores[k] = diag;
                                row.trace[k] = u;
                            }
                        }
                        if (j < prev.end()) {
                            int score = prev.scores[j-prev.lo] - gap;
                            if (score > row.scores[k]) {
                                row.scores[k] = score;
                                row.trace[k] = ~u;
                            }
                        }
                    }
                }
                for (int k = 1; k <= hi-lo; ++k) {
                    int score = row.scores[k-1] - gap;
                    if (score > row.scores[k]) {
                        row.scores[k] = score;
                        row.trace[k] = insertion;
                    }
                }
            }
        }
        int v = -1, best = unreachable;
        for (int e = 0; e < n_ends; ++e) {
            int u = ends[e];
            if (u < 0 || u >= nodes) return -1;
            const auto& row = rows[u];
            if (row.lo <= n && n < row.end() && row.scores[n-row.lo] > best) {
                best = row.scores[n-row.lo];
                v = u;
            }
        }
        if (v < 0) return -1;
        std::fill_n(mapping, n, -1);
        int j = n;
        while (v) {
            const auto& row = rows[v];
            if (j < row.lo || j >= row.end()) return -1;
            int u = row.trace[j-row.lo];
            if (u == insertion) --j;
            else if (u < 0) v = ~u;
            else {
                if (!j) return -1;
                mapping[--j] = col_ids[v];
                v = u;
            }
        }
        return 0;
    } catch (const std::bad_alloc&) { return -2; }
    catch (...) { return -3; }
}
