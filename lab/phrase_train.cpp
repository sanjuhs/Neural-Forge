// Train bounded, suffix-closed phrase tries from the training split only.
#include "phrase.hpp"
#include <filesystem>
#include <iostream>
#include <numeric>

namespace p8 {
using namespace lab::phrases;
using lab::Dist;

// Group all phrase suffixes by stable radix order. The prefix before any
// current word ends at its own BOS, even if the previous story was short.
struct Sample {
    uint16_t context[depth];
    uint16_t next;
};
std::vector<Sample> collect(const std::string &path, unsigned limit) {
    std::ifstream f(path, std::ios::binary);
    if (!f || f.get() != 0 || f.get() != 0) throw std::runtime_error("Missing training BOS");
    std::vector<Sample> rows;
    rows.reserve(limit);
    Sample s{};
    while (rows.size() < limit) {
        int lo = f.get();
        if (lo < 0) break;
        int hi = f.get();
        if (hi < 0 || hi >= 8) throw std::runtime_error("Invalid training stream");
        s.next = uint16_t(lo + 256*hi);
        if (!s.next) {
            s = Sample{};
            continue;
        }
        rows.push_back(s);
        for (unsigned j = depth-1; j; --j) s.context[j] = s.context[j-1];
        s.context[0] = s.next;
    }
    if (rows.empty()) throw std::runtime_error("Empty training stream");
    return rows;
}

void sort_samples(std::vector<Sample> &rows) {
    std::vector<Sample> temp(rows.size());
    for (int i = depth-1; i >= 0; --i) {
        unsigned offsets[2048]{};
        for (const auto &r : rows) ++offsets[r.context[i]];
        unsigned pos = 0;
        for (unsigned &offset : offsets) {
            const unsigned n = offset;
            offset = pos;
            pos += n;
        }
        for (const auto &r : rows) temp[offsets[r.context[i]]++] = r;
        temp.swap(rows);
    }
}

// Distributional slot induction. Preserve BOS and the 63 most common tokens.
// For every other token, cluster left and right neighbor distributions.
// The labels come entirely from the training prefix.
std::vector<std::uint8_t> fit_classes(std::vector<Sample> &samples, const Dist &prior) {
    constexpr int fixed = 64, groups = 256, top = 128, cols = (top+1)*2;
    using Feature = std::array<double,cols>;
    std::vector<unsigned> ids(prior.size()), index(prior.size(),top);
    std::iota(ids.begin(),ids.end(),0u);
    std::stable_sort(ids.begin()+1,ids.end(),[&](unsigned a, unsigned b){
        return prior[a]>prior[b];
    });
    for (int k = 0; k < top; ++k) index[ids[k]] = k;
    std::vector<Feature> features(prior.size());
    for (const Sample &s : samples) {
        const auto x = s.context[0], y = s.next;
        ++features[y][index[x]];
        ++features[x][top+1+index[y]];
    }
    auto normalize = [](Feature &v) {
        double norm = std::sqrt(std::inner_product(v.begin(),v.end(),v.begin(),0.));
        if (norm > 0) for (double &x : v) x /= norm;
    };
    std::vector<Feature> centers(groups);
    std::vector<std::uint8_t> classes(prior.size());
    std::vector<double> weight(prior.size());
    for (unsigned i = 0; i < ids.size(); ++i) {
        unsigned id = ids[i];
        auto &v = features[id];
        weight[id] = std::sqrt(std::accumulate(v.begin(),v.end(),0.));
        for (double &x : v) x = std::sqrt(x);
        normalize(v);
        if (i < fixed) classes[id] = std::uint8_t(i);
        else if (i < groups) centers[i] = v;
    }
    for (int iter = 0; iter < 8; ++iter) {
        std::vector<Feature> sums(groups);
        for (unsigned i = fixed; i < ids.size(); ++i) {
            const unsigned id = ids[i];
            const Feature &v = features[id];
            double affinity = -1.;
            for (int k = fixed; k < groups; ++k) {
                double d = std::inner_product(v.begin(),v.end(),centers[k].begin(),0.);
                if (d > affinity) {
                    classes[id] = std::uint8_t(k);
                    affinity = d;
                }
            }
            for (int k = 0; k < cols; ++k) sums[classes[id]][k] += weight[id]*v[k];
        }
        for (int k = fixed; k < groups; ++k) {
            normalize(sums[k]);
            if (std::accumulate(sums[k].begin(),sums[k].end(),0.) > 0) centers[k] = sums[k];
        }
    }
    for (auto &s : samples) {
        for (unsigned j = 1; j < depth; ++j) s.context[j] = classes[s.context[j]];
    }
    sort_samples(samples);
    return classes;
}

Dist read_prior(const std::string &path) {
    Dist prior;
    std::ifstream f(path, std::ios::binary);
    double sum = 0;
    for (double &p : prior) {
        int lo = f.get(), hi = f.get();
        p = lo + 256*hi;
        if (hi < 0 || p <= 0) throw std::runtime_error("Missing or invalid prior");
        sum += p;
    }
    for (double &p : prior) p /= sum;
    return prior;
}

struct Span { unsigned first, end; };
struct Offer {
    double savings;
    unsigned token, count;
};
struct Candidate {
    Span span;
    unsigned key;
    std::vector<Offer> offers;
    unsigned take = 0;
};
struct Bid {
    double value;
    unsigned row;
};

// Discounting is for generalization. Estimate the marginal savings of each
// continuation over the shorter suffix using a rough tail probability.
// Refit the tail once the byte budget has selected the retained edges.
void propose(Candidate &r, const std::vector<Sample> &samples, const Dist &parent,
             unsigned fanout) {
    unsigned freq[2048]{};
    std::vector<unsigned> labels;
    for (unsigned j = r.span.first; j < r.span.end; ++j) {
        unsigned v = samples[j].next;
        if (freq[v]++ == 0) labels.push_back(v);
    }
    const double n = r.span.end - r.span.first;
    double covered = 0, discount = n + 2;
    for (unsigned v : labels) if (freq[v] >= 3) {
        covered += parent[v];
        discount -= freq[v] - .75;
    }
    const double alpha = std::clamp(discount / ((n+2)*std::max(.05,1-covered)), .03, 1.);
    for (unsigned v : labels) {
        if (freq[v] < 3) continue;
        const double observed = freq[v] - .75, expected = (n+2)*alpha*parent[v];
        if (observed <= expected) continue;
        double score = observed * std::log(observed/expected) + expected - observed;
        if (score > 1.) r.offers.push_back({score,v,freq[v]});
    }
    std::sort(r.offers.begin(), r.offers.end(), [](const Offer &a, const Offer &b) {
        return a.savings != b.savings ? a.savings > b.savings : a.token < b.token;
    });
    if (r.offers.size() > fanout) r.offers.resize(fanout);
}

void emit(Table &t, Candidate &r, const Dist &parent) {
    r.offers.resize(r.take);
    std::sort(r.offers.begin(), r.offers.end(),
              [](const Offer &a, const Offer &b) { return a.token < b.token; });
    const double denom = r.span.end - r.span.first + 2;
    double alpha = 0;
    // Remove dispensable continuations as the backoff weight increases.
    for (;;) {
        double tail = denom, free = 1;
        for (const Offer &e : r.offers) {
            tail -= e.count - .75;
            free -= parent[e.token];
        }
        alpha = std::clamp(tail/(denom * std::max(1.e-10, free)), 1./256, 1.);
        const auto old = r.offers.size();
        std::erase_if(r.offers, [&](const Offer &e) {
            return (e.count-.75)/denom - alpha*parent[e.token] < 1./65536;
        });
        if (r.offers.empty()) return;
        if (r.offers.size() == old) break;
    }
    const unsigned escape = unsigned(std::round(alpha*256));
    t.rows.push_back({r.key,unsigned(t.edges.size()),unsigned(r.offers.size()),escape});
    for (const Offer &e : r.offers) {
        const double beta = (e.count-.75)/denom - alpha*parent[e.token];
        const unsigned code = unsigned(std::clamp(std::round(-2*std::log2(beta)), 0., 30.));
        t.edges.push_back(uint16_t(e.token | (code << 11)));
    }
}
unsigned used(const Table &t) {
    return header + unsigned(t.classes.size()) + unsigned(t.rows.size()-1)*8 + unsigned(t.edges.size())*2;
}

Table fit(const std::vector<Sample> &samples, const Dist &prior, Options cfg,
          const std::vector<std::uint8_t> &classes) {
    Table t;
    t.classes = classes;
    std::vector<Span> intervals{{0,unsigned(samples.size())}};
    constexpr unsigned small[depth] = {590, 785, 880, 932, 962, 980, 992, 1000};
    constexpr unsigned large[depth] = {370, 765, 915, 965, 984, 993, 998, 1000};
    unsigned start = 0;
    for (unsigned d = 0; d < depth; ++d) {
        std::vector<Candidate> candidates;
        std::vector<Bid> bids;
        const unsigned stop = unsigned(t.rows.size());
        Dist parent;
        for (unsigned i = start; i < stop; ++i) {
            if (i && (t.rows[i].key & 2047) == 0) continue; // Do not extend through BOS.
            if (intervals[i].end - intervals[i].first < 16) continue;
            t.score(i,prior,parent);
            for (unsigned a = intervals[i].first, b; a < intervals[i].end; a = b) {
                const auto v = samples[a].context[d];
                b = a + 1;
                while (b < intervals[i].end && samples[b].context[d] == v) ++b;
                if (b-a < 16) continue;
                Candidate c{{a,b},(i<<11)|v,{}};
                propose(c,samples,parent,cfg.fanout);
                if (c.offers.empty()) continue;
                // Amortize the eight-byte node header over the best k edges.
                unsigned k = 0;
                double total = 0;
                while (k < c.offers.size() && c.offers[k].savings >= total/(4+k)) {
                    total += c.offers[k++].savings;
                }
                for (unsigned j = 0; j < c.offers.size(); ++j)
                    bids.push_back({j < k ? total/(4+k) : c.offers[j].savings,
                                    unsigned(candidates.size())});
                candidates.push_back(std::move(c));
            }
        }
        std::sort(bids.begin(),bids.end(),[](const Bid &a, const Bid &b) {
            return a.value != b.value ? a.value > b.value : a.row < b.row;
        });
        unsigned budget = cfg.bytes * (cfg.fanout == 32 ? small[d] : large[d])/1000;
        unsigned bytes = used(t), nodes = stop-1;
        for (const auto &bid : bids) {
            Candidate &c = candidates[bid.row];
            const unsigned charge = c.take ? 2 : 10;
            if (bytes + charge > budget || (!c.take && nodes == 65535)) continue;
            bytes += charge;
            if (c.take++ == 0) ++nodes;
        }
        unsigned suffix = UINT32_MAX;
        for (auto &c : candidates) if (c.take) {
            if ((c.key>>11) != suffix) {
                suffix = c.key >> 11;
                t.score(suffix,prior,parent);
            }
            emit(t,c,parent);
            if (t.rows.size() > intervals.size()) intervals.push_back(c.span);
        }
        std::cout << "order " << d+1 << " nodes " << t.rows.size()-1
                  << " edges " << t.edges.size() << " bytes " << used(t) << std::endl;
        start = stop;
        if (t.rows.size() == start) break;
    }
    return t;
}
void write(const Table &t, const std::string &path, Options cfg) {
    if (used(t) > cfg.bytes || t.classes.size() != cfg.class_bytes) throw std::runtime_error("Phrase budget exceeded");
    std::ofstream f(path, std::ios::binary);
    auto put = [&](uint64_t value,unsigned n) {
        for (unsigned i = 0; i < n; ++i) f.put(char((value >> (8*i)) & 255));
    };
    put(format,4); put(depth,4); put(t.rows.size()-1,4); put(t.edges.size(),4);
    for (auto id : t.classes) put(id,1);
    for (unsigned i = 1; i < t.rows.size(); ++i) {
        const Row &r = t.rows[i];
        put(uint64_t(r.key) | (uint64_t(r.start) << 27) |
            (uint64_t(r.count) << 47) | (uint64_t(r.escape) << 55), 8);
    }
    for (auto e : t.edges) put(e,2);
    for (unsigned i = used(t); i < cfg.bytes; ++i) f.put(0);
    f.close();
    if (!f) throw std::runtime_error("Write failed: "+path);
    (void) Table::load(path,cfg);
}
} // namespace p8

int main(int argc, char **argv) try {
    if (argc != 4 && argc != 5) throw std::runtime_error(
        "Usage: phrase_train train.bin prior.bin directory [number-of-targets]");
    auto limit = argc == 5 ? std::stoul(argv[4]) : 24000000ul;
    if (limit == 0 || limit > 24000000) throw std::runtime_error("Use 1 to 24000000 targets");
    const auto prior = p8::read_prior(argv[2]);
    auto rows = p8::collect(argv[1], unsigned(limit));
    p8::sort_samples(rows);
    std::filesystem::create_directories(argv[3]);
    std::cout << "targets " << rows.size() << std::endl;
    for (const auto &name : lab::phrase_names()) {
        std::cout << name << std::endl;
        const auto cfg = p8::options(name);
        std::vector<std::uint8_t> classes;
        if (cfg.class_bytes) {
            // Class training consumes the raw contexts after all lexical fits.
            classes = p8::fit_classes(rows, prior);
        }
        p8::write(p8::fit(rows,prior,cfg,classes), std::string(argv[3])+"/"+name+".bin", cfg);
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
