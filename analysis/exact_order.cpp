// Build: g++ -std=c++17 -O2 analysis/exact_order.cpp -lz -o exact_order
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include <zlib.h>

namespace {
constexpr int slots = 15;
constexpr unsigned full_mask = (1u << slots) - 1;
using Error = std::runtime_error;

int base(char c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'T': case 't': return 3;
        default: return -1;
    }
}

struct Fragment {
    std::size_t length, parent;
    int slot;
};

struct Node {
    std::array<int, 4> next{-1, -1, -1, -1};
    int failure = 0;
    int suffix = -1;  // Nearest terminal on the proper failure chain.
    int fragment = -1;
};

enum Class { canonical, ordered_mixed, reordered, repeated_missing,
             multiple_spans, no_exact_span, class_count };

class Catalog {
    std::vector<Node> nodes{1};
    std::vector<Fragment> fragments;

public:
    void insert(std::string_view seq, std::size_t parent, int slot) {
        if (seq.empty()) throw Error("empty fragment");
        int state = 0;
        for (char c : seq) {
            int b = base(c);
            if (b < 0) throw Error("noncanonical catalog base");
            if (nodes[state].fragment >= 0) throw Error("catalog is not prefix-free");
            int child = nodes[state].next[b];
            if (child < 0) {
                if (nodes.size() >= static_cast<std::size_t>(std::numeric_limits<int>::max()))
                    throw Error("catalog exceeds trie index capacity");
                child = static_cast<int>(nodes.size());
                nodes.emplace_back();
                nodes[state].next[b] = child;
            }
            state = child;
        }
        Node& leaf = nodes[state];
        if (leaf.fragment >= 0) throw Error("duplicate catalog fragment");
        for (int edge : leaf.next)
            if (edge >= 0) throw Error("catalog is not prefix-free");
        leaf.fragment = static_cast<int>(fragments.size());
        fragments.push_back({seq.size(), parent, slot});
    }

    void build() {
        std::queue<int> pending;
        for (int& child : nodes[0].next) {
            if (child < 0) child = 0;
            else pending.push(child);
        }
        while (!pending.empty()) {
            Node& node = nodes[pending.front()];
            pending.pop();
            const Node& fallback = nodes[node.failure];
            for (int b = 0; b < 4; ++b) {
                int& child = node.next[b];
                if (child < 0) {
                    child = fallback.next[b];
                } else {
                    Node& target = nodes[child];
                    target.failure = fallback.next[b];
                    const Node& fail = nodes[target.failure];
                    target.suffix = fail.fragment >= 0 ? target.failure : fail.suffix;
                    pending.push(child);
                }
            }
        }
    }

    void scan(std::string_view read, bool reverse, std::vector<int>& starts,
              Class& result) const {
        starts.assign(read.size(), -1);
        int state = 0;
        for (std::size_t i = 0; i < read.size(); ++i) {
            int b = base(reverse ? read[read.size() - 1 - i] : read[i]);
            if (b < 0) {
                state = 0;
                continue;
            }
            state = nodes[state].next[reverse ? 3 - b : b];
            // Several fragments can end here even when only one can start here.
            int out = nodes[state].fragment >= 0 ? state : nodes[state].suffix;
            for (; out >= 0; out = nodes[out].suffix) {
                int id = nodes[out].fragment;
                starts[i + 1 - fragments[id].length] = id;
            }
        }
        for (std::size_t start = 0; start < starts.size(); ++start) {
            if (starts[start] < 0) continue;
            const auto parent = fragments[starts[start]].parent;
            bool ordered = true, same_parent = true;
            unsigned mask = 0;
            std::size_t pos = start;
            int count = 0;
            while (count < slots && pos < starts.size() && starts[pos] >= 0) {
                const Fragment& f = fragments[starts[pos]];
                ++count;
                ordered &= f.slot == count;
                same_parent &= f.parent == parent;
                mask |= 1u << (f.slot - 1);
                pos += f.length;
            }
            if (count != slots) continue;
            if (result != no_exact_span) {
                result = multiple_spans;
                return;
            }
            if (ordered) result = same_parent ? canonical : ordered_mixed;
            else result = mask == full_mask ? reordered : repeated_missing;
        }
    }
};

void strip_cr(std::string& s) {
    if (!s.empty() && s.back() == '\r') s.pop_back();
}

Catalog load_catalog(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw Error("cannot open manifest");
    in.exceptions(std::ios::badbit);
    std::string line;
    if (!std::getline(in, line)) throw Error("missing manifest header");
    strip_cr(line);
    if (line.compare(0, 3, "\xEF\xBB\xBF") == 0) line.erase(0, 3);
    if (line != "construct_id\tfragment_index\tfragment_seq")
        throw Error("expected manifest columns construct_id, fragment_index, fragment_seq");
    struct Parent { std::size_t id; unsigned mask; };
    std::unordered_map<std::string, Parent> parents;
    Catalog catalog;
    std::size_t row = 1;
    while (std::getline(in, line)) {
        ++row;
        strip_cr(line);
        try {
            const auto a = line.find('\t');
            const auto b = a == line.npos ? line.npos : line.find('\t', a + 1);
            if (a == 0 || b == line.npos || line.find('\t', b + 1) != line.npos)
                throw Error("expected three TSV fields and a nonempty construct ID");
            int slot = 0;
            auto parsed = std::from_chars(line.data() + a + 1, line.data() + b, slot);
            if (parsed.ec != std::errc{} || parsed.ptr != line.data() + b ||
                slot < 1 || slot > slots)
                throw Error("fragment index must be 1 through 15");
            Parent& p = parents.try_emplace(line.substr(0, a), Parent{parents.size(), 0}).first->second;
            const unsigned bit = 1u << (slot - 1);
            if (p.mask & bit) throw Error("duplicate slot for construct");
            catalog.insert(std::string_view(line).substr(b + 1), p.id, slot);
            p.mask |= bit;
        } catch (const Error& e) {
            throw Error("manifest row " + std::to_string(row) + ": " + e.what());
        }
    }
    if (!in.eof()) throw Error("manifest read failed");
    if (parents.empty()) throw Error("empty catalog");
    for (const auto& entry : parents)
        if (entry.second.mask != full_mask) throw Error("construct lacks one or more of 15 slots");
    catalog.build();
    return catalog;
}

// inflate in gzip-only mode. Validate each member's trailer and require every
// trailing byte to belong to another complete member (including empty members).
class GzipLines {
    std::ifstream file;
    z_stream stream{};
    std::array<unsigned char, 32768> input{}, output{};
    std::size_t pos = 0, end = 0;
    bool member_done = false;

    bool refill() {
        pos = end = 0;
        while (end == 0) {
            if (stream.avail_in == 0 && !file.eof()) {
                file.read(reinterpret_cast<char*>(input.data()), input.size());
                if (file.bad() || (file.fail() && !file.eof())) throw Error("gzip file read failed");
                stream.next_in = input.data();
                stream.avail_in = static_cast<uInt>(file.gcount());
            }
            if (member_done) {
                if (!stream.avail_in) return false;
                if (inflateReset(&stream) != Z_OK) throw Error("gzip decoder reset failed");
                member_done = false;
            }
            stream.next_out = output.data();
            stream.avail_out = static_cast<uInt>(output.size());
            int status = inflate(&stream, Z_NO_FLUSH);
            if (status == Z_STREAM_END) member_done = true;
            else if (status == Z_BUF_ERROR && !stream.avail_in && file.eof())
                throw Error("truncated or empty gzip stream");
            else if (status != Z_OK) throw Error("invalid gzip member or checksum");
            end = output.size() - stream.avail_out;
        }
        return true;
    }

public:
    explicit GzipLines(const char* path) : file(path, std::ios::binary) {
        if (!file) throw Error("cannot open FASTQ input");
        if (inflateInit2(&stream, MAX_WBITS + 16) != Z_OK) throw Error("gzip decoder init failed");
    }
    GzipLines(const GzipLines&) = delete;
    ~GzipLines() { inflateEnd(&stream); }

    bool line(std::string& s) {
        s.clear();
        while (pos < end || refill()) {
            const auto first = output.begin() + pos;
            const auto last = output.begin() + end;
            const auto nl = std::find(first, last, '\n');
            s.append(reinterpret_cast<const char*>(&*first), static_cast<std::size_t>(nl - first));
            pos += static_cast<std::size_t>(nl - first);
            if (nl != last) {
                ++pos;
                strip_cr(s);
                return true;
            }
        }
        return !s.empty();
    }
};

bool ascii_line(std::string_view s, unsigned char minimum, bool allow_tab = false) {
    for (unsigned char c : s)
        if ((c < minimum || c > 126) && !(allow_tab && c == '\t')) return false;
    return true;
}

using Counts = std::array<std::uint64_t, class_count>;

void count_file(const Catalog& catalog, const char* path, Counts& counts, std::uint64_t& total) {
    GzipLines input(path);
    std::string field, read;
    std::vector<int> starts;
    while (input.line(field)) {
        if (field.size() < 2 || field.front() != '@' || !ascii_line(field, 32, true))
            throw Error("invalid FASTQ header");
        if (!input.line(read) || !ascii_line(read, 33)) throw Error("missing or invalid FASTQ sequence");
        if (!input.line(field) || field.empty() || field.front() != '+' || !ascii_line(field, 32, true))
            throw Error("missing or invalid FASTQ separator");
        if (!input.line(field) || field.size() != read.size() || !ascii_line(field, 33))
            throw Error("missing, invalid or length-mismatched FASTQ quality");
        Class result = no_exact_span;
        catalog.scan(read, false, starts, result);
        catalog.scan(read, true, starts, result);
        if (total == std::numeric_limits<std::uint64_t>::max()) throw Error("read count overflow");
        ++counts[result];
        ++total;
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: exact_order CORE_MANIFEST.tsv READ1.fastq.gz [READ2.fastq.gz ...]\n";
        return 1;
    }
    try {
        const Catalog catalog = load_catalog(argv[1]);
        Counts counts{};
        std::uint64_t total = 0;
        for (int i = 2; i < argc; ++i) {
            try {
                count_file(catalog, argv[i], counts, total);
            } catch (const Error& e) {
                throw Error("FASTQ input " + std::to_string(i - 1) + ": " + e.what());
            }
        }
        std::cout << "total\tcanonical\tordered_mixed\treordered\trepeated_missing"
                     "\tmultiple_spans\tno_exact_span\n" << total;
        for (auto n : counts) std::cout << '\t' << n;
        std::cout << '\n' << std::flush;
        if (!std::cout) throw Error("TSV output failed");
    } catch (const std::exception& e) {
        std::cerr << "exact_order: " << e.what() << '\n';
        return 1;
    }
}
