#pragma once
#include "base.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace lab {
namespace statistical {

// One entry per known follower. Bit k is set when this follower occurred
// after context k. No token indices, substring maps or cross-story state.
template<int W, bool Mix>
class Model final : public Predictor {
    static constexpr int K = 7;
    using Scores = std::array<double, K>;
    using Counts = std::array<int, K>;
    static constexpr Scores initial{.35, .27, .16, .08, .05, .04, .05};
    Dist prior;
    std::array<std::uint16_t, W> ring{};
    std::array<std::uint8_t, W> masks{};
    int used = 0, next = 0;
    bool cached = false;
    Counts count{};
    Scores weight = initial;
    Scores gain{}, prior_part{};
    double base = 1.;

    int at(int age) const {
        // age zero denotes the latest observed input token.
        return ring[(next + W - 1 - age) % W];
    }

    unsigned mask(int age) const {
        // The historical follower is at age; its predecessor is at age+1.
        // Overlapping occurrences are allowed. Every accessed ID is known.
        if constexpr (Mix) {
            bool a = age+1 < used && at(age+1)==at(0);
            bool b = age+2 < used && at(age+2)==at(1);
            bool c = age+3 < used && at(age+3)==at(2);
            return 1u | (a<<1) | ((a&&b)<<2) | ((a&&b&&c)<<3) |
                   (b<<4) | (c<<5) | ((a&&c)<<6);
        }
        unsigned bits = 1;
        for (int k=1; k<K && age+k<used; ++k) {
            if (at(age+k) != at(k-1)) break;
            bits |= 1u<<k;
        }
        return bits;
    }

    void prepare() {
        if (cached) return;
        count.fill(0);
        for (int age=0; age<used; ++age) {
            unsigned bits = masks[age] = mask(age);
            for (int k=0; k<K; ++k) count[k] += (bits>>k)&1;
        }
        if constexpr (Mix) {
            // Each expert shrinks toward the prior according to support.
            // With an inactive expert, the predictor is exactly the prior.
            constexpr Scores alpha{90, 2, 1.5, 1, 5, 6, 2};
            base = 0;
            for (int k=0; k<K; ++k) {
                gain[k] = 1./(count[k]+alpha[k]);
                prior_part[k] = alpha[k]*gain[k];
                base += weight[k]*prior_part[k];
            }
        } else {
            // Interpolated PPM without exclusion. Collapse all escape paths
            // before traversing the sparse set of observed followers.
            constexpr Scores alpha{180, 6, 5, 5, 5, 5, 5};
            base = 1.;
            for (int k=K-1; k>=0; --k) {
                const double escape = alpha[k]+count[k]*.625;
                gain[k] = base/(count[k]+escape);
                base = gain[k]*escape;
            }
        }
        cached = true;
    }

    void adapt(int actual) {
        if (!used) return;
        prepare();
        Counts hits{};
        for (int age=0; age<used; ++age) {
            if (at(age)!=actual) continue;
            for (int k=0; k<K; ++k) hits[k] += (masks[age]>>k)&1;
        }
        Scores posterior{};
        double total = 0;
        for (int k=0; k<K; ++k) {
            double p = prior_part[k]*prior[actual]+hits[k]*gain[k];
            total += posterior[k] = weight[k]*p;
        }
        // Half-step Bayesian update with a 1/32 fixed share. A temporarily
        // unlucky expert can recover in a later paragraph.
        for (int k=0; k<K; ++k)
            weight[k] = (15*weight[k]+16*posterior[k]/total+initial[k])/32.;
    }

public:
    explicit Model(const Dist &p) : prior(p) {
        double z = 0;
        for (double &x : prior) {
            if (x<0 || !std::isfinite(x)) throw std::invalid_argument("bad unigram prior");
            x = std::max(x, 1.e-12);
            z += x;
        }
        if (!std::isfinite(z)) throw std::invalid_argument("bad unigram total");
        for (double &x : prior) x /= z;
    }

    void reset() override {
        used = next = 0;
        weight = initial;
        cached = false;
    }

    void observe(int id) override {
        if (id < 0 || id >= int(prior.size())) throw std::out_of_range("token ID");
        if (id == 0) { reset(); return; }
        if constexpr (Mix) adapt(id);
        ring[next] = id;
        next = (next+1) % W;
        used = std::min(W,used+1);
        cached = false;
    }

    void predict(Dist &out) override {
        prepare();
        for (std::size_t i=0; i<prior.size(); ++i) out[i] = prior[i]*base;
        Scores mass = gain;
        if constexpr (Mix)
            for (int k=0; k<K; ++k) mass[k] *= weight[k];
        for (int age=0; age<used; ++age) {
            double delta = 0;
            for (int k=0; k<K; ++k)
                if (masks[age] & (1u<<k)) delta += mass[k];
            out[at(age)] += delta;
        }
    }
};
} // namespace statistical

inline std::vector<std::string> stat_names() {
    return {"mix128","mix384","ppm128","ppm384"};
}

inline std::unique_ptr<Predictor> make_stat(const std::string &name, const Dist &prior) {
    using statistical::Model;
    if (name=="mix128") return std::make_unique<Model<128,true>>(prior);
    if (name=="mix384") return std::make_unique<Model<384,true>>(prior);
    if (name=="ppm128") return std::make_unique<Model<128,false>>(prior);
    if (name=="ppm384") return std::make_unique<Model<384,false>>(prior);
    throw std::invalid_argument("unknown statistical predictor: "+name);
}

inline Cost stat_cost(const std::string &name) {
    const auto names = stat_names();
    if (std::find(names.begin(), names.end(), name)==names.end())
        throw std::invalid_argument("unknown statistical predictor: "+name);
    const int w = name.ends_with("384") ? 384 : 128;
    const bool mix = name.starts_with("mix");
    return Cost{128, 4*w+768, 18432+(mix ? 48 : 32)*w,
        "Ring + masks at 4 B/entry, 768 B workspace. Prior and output buffer shared. "
        "Serial x32 prior reads, pipelined MAC, seven match counters in parallel. "
        "Analytical only, floating-point reference."};
}
} // namespace lab
