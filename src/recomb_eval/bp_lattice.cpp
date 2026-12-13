#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using std::vector;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double open_gap = 4.5, extend_gap = 1.35;
constexpr double open_loss = 11., extend_loss = .045;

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

extern "C" int bp_lattice_solve(
    const char* seq, const char* qual, int q, const char* ref, int bases,
    const int* widths, int nd, int ns, double penalty, int* first,
    double* cost, int* events, int* loss) noexcept {
    try {
        constexpr int limit = std::numeric_limits<int>::max();
        if (!seq || !qual || !ref || !widths || !first || !cost || !events || !loss ||
            q <= 0 || nd <= 0 || ns <= 0 || bases <= 0 || int64_t(nd) * ns > bases ||
            q >= limit || int64_t(bases) + nd >= limit ||
            !std::isfinite(penalty) || penalty <= 0.) return -1;
        const int cells = bases + nd;
        vector<double> mismatch(q);
        for (int i = 0; i < q; ++i) {
            int phred = static_cast<unsigned char>(qual[i]) - 33;
            if (!dna(seq[i]) || phred < 0 || phred > 93) return -1;
            double e = std::pow(10., -.1 * phred);
            mismatch[i] = phred ? std::clamp(std::log(3. * (1. - e) / e), 2., 6.) : 2.;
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
