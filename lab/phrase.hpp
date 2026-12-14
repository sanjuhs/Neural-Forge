#pragma once
// P8. A static hierarchy of learned phrases with sparse interpolated continuations.
#include "base.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace lab {
namespace phrases {
using std::uint16_t;
using std::uint32_t;
using std::uint64_t;
constexpr unsigned depth = 8;
constexpr unsigned header = 16;
constexpr uint32_t format = 0x31524850;  // "PHR1" in little-endian
struct Options {
    unsigned bytes, fanout, class_bytes = 0;
};
inline Options options(const std::string &name) {
    if (name == "phrase_tiny") return {5120, 32};
    if (name == "phrase_full") return {1146880, 160};
    if (name == "phrase_class") return {1146880, 160, 2048};
    throw std::invalid_argument("Unknown phrase predictor");
}

// An edge carries eleven bits of token ID and five bits of log mass.
// Odd codes use the fixed approximation 23170 ~= 32768/sqrt(2).
inline unsigned mass(uint16_t edge) {
    const unsigned code = edge >> 11;
    return std::max(1u, ((code & 1) ? 23170u : 32768u) >> (code >> 1));
}
struct Row {
    uint32_t key, start;     // (suffix ID << 11) + preceding token, edge offset
    unsigned count, escape;  // residual count and weight of the shorter suffix
};
struct Table {
    std::vector<Row> rows{{0, 0, 0, 256}}; // implicit root prior
    std::vector<uint16_t> edges;
    std::vector<std::uint8_t> classes;

    // The hierarchy forms a mixture of sparse rows and the dense prior.
    // Work from deepest phrase toward the root to compute each row's share.
    void score(unsigned node, const Dist &prior, Dist &out) const {
        double left = 1;
        std::array<double, depth> share{};
        unsigned levels = 0;
        for (unsigned id = node; id; id = rows[id].key >> 11) {
            const Row &r = rows[id];
            unsigned total = r.escape * 128;
            for (unsigned j = 0; j < r.count; ++j) total += mass(edges[r.start+j]);
            share[levels++] = left / total;
            left *= double(r.escape * 128) / total;
        }
        for (unsigned t = 0; t < prior.size(); ++t) out[t] = left * prior[t];
        unsigned i = 0;
        for (unsigned id = node; id; id = rows[id].key >> 11) {
            const Row &r = rows[id];
            for (unsigned j = 0; j < r.count; ++j) {
                const auto edge = edges[r.start+j];
                out[edge & 2047] += share[i] * mass(edge);
            }
            ++i;
        }
    }
    static Table load(const std::string &path, Options spec) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f || f.tellg() != std::streampos(spec.bytes))
            throw std::runtime_error("Missing or wrong-sized phrase model: " + path);
        f.seekg(0);
        auto read = [&](unsigned n) {
            uint64_t x = 0;
            for (unsigned b = 0; b < n; ++b) {
                int ch = f.get();
                if (ch < 0) throw std::runtime_error("Short phrase model");
                x |= uint64_t(ch) << (8*b);
            }
            return x;
        };
        if (read(4) != format || read(4) != depth) throw std::runtime_error("Bad PHR1 header");
        const auto nr = read(4), ne = read(4);
        if (nr > 65535 || header + nr*8 + ne*2 + spec.class_bytes > spec.bytes)
            throw std::runtime_error("Invalid PHR1 sizes");
        Table table;
        for (unsigned i = 0; i < spec.class_bytes; ++i) {
            auto label = std::uint8_t(read(1));
            if ((i == 0) != (label == 0)) throw std::runtime_error("Invalid phrase class map");
            table.classes.push_back(label);
        }
        std::vector<unsigned> heights{0};
        unsigned next = 0;
        for (uint32_t i = 1; i <= nr; ++i) {
            auto bits = read(8);
            Row r{uint32_t(bits & 0x7ffffff), uint32_t((bits >> 27) & 0xfffff),
                  unsigned(bits >> 47) & 255u, unsigned(bits >> 55)};
            unsigned parent = r.key >> 11;
            if (parent >= i || heights[parent] >= depth || (i > 1 && r.key <= table.rows.back().key)
                || r.start != next || !r.count || r.count > spec.fanout || !r.escape || r.escape > 256)
                throw std::runtime_error("Bad PHR1 context");
            table.rows.push_back(r);
            heights.push_back(heights[parent]+1);
            next += r.count;
        }
        if (next != ne) throw std::runtime_error("Bad PHR1 edge count");
        for (const Row &r : table.rows) {
            int last = 0;
            for (unsigned j = 0; j < r.count; ++j) {
                uint16_t e = uint16_t(read(2));
                if ((e & 2047) <= last) throw std::runtime_error("Bad PHR1 token order");
                last = e & 2047;
                table.edges.push_back(e);
            }
        }
        return table;
    }
};
class Model final : public Predictor {
    const Table table;
    const Dist prior;
    std::array<unsigned, depth> history{};
    unsigned size = 0;
public:
    Model(const std::string &name, const Dist &p, const std::string &directory)
        : table(Table::load(directory + "/" + name + ".bin", options(name))), prior(p) {
        double sum = 0;
        for (double v : prior) {
            if (!(v > 0) || !std::isfinite(v)) throw std::invalid_argument("Invalid prior");
            sum += v;
        }
        if (std::abs(sum-1.) > 1.e-9) throw std::invalid_argument("Expected normalized prior");
    }
    void reset() override { size = 0; }
    void observe(int token) override {
        if (token < 0 || token >= 2048) throw std::out_of_range("Phrase token out of bounds");
        if (!token) reset();
        if (size < depth) ++size;
        for (unsigned i = size-1; i; --i) history[i] = history[i-1];
        // Keep the most recent word exact, then bind it to a learned slot
        // after the next token arrives. All earlier slots remain class IDs.
        if (size > 1 && !table.classes.empty()) history[1] = table.classes[history[1]];
        history[0] = unsigned(token);
    }
    void predict(Dist &out) override {
        unsigned node = 0;
        for (unsigned k = 0; k < size; ++k) {
            const uint32_t key = (node << 11) | history[k];
            auto it = std::lower_bound(table.rows.begin()+1, table.rows.end(), key,
                                       [](const Row &r, uint32_t x) { return r.key < x; });
            if (it == table.rows.end() || it->key != key) break;
            node = unsigned(it - table.rows.begin());
        }
        table.score(node, prior, out);
    }
};
} // namespace phrases

inline std::vector<std::string> phrase_names() { return {"phrase_tiny", "phrase_full", "phrase_class"}; }
inline Cost phrase_cost(const std::string &name) {
    auto spec = phrases::options(name);
    return {int(spec.bytes), 256, int(2560 + 1024 + 8*spec.fanout*36 + 2048*10 + 768 + (spec.class_bytes ? 10 : 0)),
            "PHR1 static ROM. Eight suffix searches, two sparse passes, pipelined merge, "
            "parallel cursor compares. Shared prior, token decoder and output excluded. "
            "Double host normalization. Fixed arithmetic and hardware unverified."};
}
inline std::unique_ptr<Predictor> make_phrase(const std::string &name, const Dist &prior,
                                              const std::string &directory) {
    return std::make_unique<phrases::Model>(name, prior, directory);
}
} // namespace lab
