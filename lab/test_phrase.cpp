#include "phrase.hpp"
#include <cassert>
#include <filesystem>
#include <iostream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>

namespace {
namespace fs = std::filesystem;
using namespace lab;

struct Temp {
    const fs::path dir = fs::temp_directory_path() /
        ("p8-test-" + std::to_string(std::random_device{}()));
    Temp() {
        if (!fs::create_directory(dir)) throw std::runtime_error("Could not make test directory");
    }
    ~Temp() { fs::remove_all(dir); }
};

// Fixture independent of the fitter. Previous token 20 predicts 4, while
// phrase [12,20] additionally predicts 7. The class model treats 12 and 13
// alike in older slots. The lexical model distinguishes the two histories.
void fixture(const fs::path &file, const std::string &name, bool bad = false) {
    const auto cfg = phrases::options(name);
    std::ofstream f(file,std::ios::binary);
    auto field = [&](std::uint64_t x,int n) {
        for (int i=0;i<n;++i) f.put(char((x >> (8*i)) & 255));
    };
    field(0x31524850,4); field(8,4); field(3,4); field(3,4);
    for (unsigned i=0;i<cfg.class_bytes;++i)
        field((i == 12 || i == 13) ? 42 : (i == 0 ? 0 : 1),1);
    auto row = [&](unsigned key, unsigned offset) {
        field(key, 3);
        // 3 remaining key bits + 20 offset bits + 8 count + 9 escape.
        field((offset << 3) | (1u << 23) | (256ull << 31),5);
    };
    row(0,0); row(20,1); row(((bad ? 3 : 2) << 11) + (cfg.class_bytes ? 42 : 12),2);
    field(2047,2); field(4,2); field(7,2);
    f.seekp(cfg.bytes-1);
    f.put(0);
    f.close();
    assert(f);
}

Dist check(Predictor &model) {
    Dist a, b;
    model.predict(a);
    model.predict(b);
    assert(a == b);
    assert(std::abs(std::accumulate(a.begin(),a.end(),0.)-1.) < 1.e-12);
    for (double p : a) assert(p>0. && std::isfinite(p));
    return a;
}

void run(const std::string &name, const Dist &prior) {
    Temp tmp;
    auto image = tmp.dir/(name+".bin");
    fixture(image, name);
    auto model = make_phrase(name,prior,tmp.dir.string());
    assert(check(*model) == prior);
    model->observe(0);
    auto first = check(*model);
    assert(first[2047] == .5 + .5*prior[2047]);
    model->observe(12); model->observe(20);
    const Dist pred = check(*model);
    for (int t=0;t<2048;++t)
        assert(pred[t] == .25*prior[t] + .25*(t==4) + .5*(t==7));
    model->observe(13); model->observe(20);
    auto other = check(*model);
    if (name == "phrase_class") assert(other == pred);
    else assert(other[4] == .5 + .5*prior[4]);
    for (int i=1;i<2048;++i) model->observe(i);
    model->observe(12); model->observe(20);
    assert(check(*model) == pred);
    model->observe(0);
    assert(check(*model) == first);
    model->reset();
    assert(check(*model) == prior);
    for (int v : {-1,2048}) {
        bool failed = false;
        try { model->observe(v); }
        catch (const std::out_of_range &) { failed = true; }
        assert(failed && check(*model) == prior);
    }
    auto corrupt = prior;
    corrupt[1] = std::numeric_limits<double>::quiet_NaN();
    bool failed = false;
    try { make_phrase(name,corrupt,tmp.dir.string()); }
    catch (const std::invalid_argument &) { failed = true; }
    assert(failed);
    auto cost = phrase_cost(name);
    assert(std::uintmax_t(cost.rom_bytes) == fs::file_size(image));
    assert(cost.rom_bytes+4096+12489 <= 1179648);
    if (name == "phrase_tiny") {
        assert(cost.rom_bytes+4096 <= 9399);
        assert(cost.cycles <= 42702 && cost.sram_bytes <= 8272);
    }
    fixture(image,name,true);
    failed = false;
    try { make_phrase(name,prior,tmp.dir.string()); }
    catch (const std::runtime_error &) { failed = true; }
    assert(failed);
    fs::resize_file(image,16);
    failed = false;
    try { make_phrase(name,prior,tmp.dir.string()); }
    catch (const std::runtime_error &) { failed = true; }
    assert(failed);
}
}

// Optional integration check. Input starts with the total Unicode code point
// count, followed by BOS-separated development token IDs.
void development(const std::string &dir, const std::string &prior_path) {
    std::ifstream f(prior_path, std::ios::binary);
    lab::Dist prior;
    for (auto &p : prior) {
        int lo = f.get(), hi = f.get();
        if (hi < 0) throw std::runtime_error("Invalid development prior");
        p = lo + 256*hi;
    }
    double sum = std::accumulate(prior.begin(),prior.end(),0.);
    for (double &p : prior) p /= sum;
    auto names = lab::phrase_names();
    std::vector<std::unique_ptr<lab::Predictor>> models;
    for (auto &name : names) models.push_back(lab::make_phrase(name,prior,dir));
    std::vector<double> bits(names.size());
    int cp = 0, stories = 0, targets = 0;
    std::cin >> cp;
    for (int id; std::cin >> id;) {
        if (id == 0) {
            ++stories;
            for (auto &model : models) {
                model->reset();
                model->observe(0);
            }
            continue;
        }
        if (!stories || id < 0 || id >= 2048) throw std::runtime_error("Invalid token");
        ++targets;
        for (unsigned i = 0; i < models.size(); ++i) {
            bits[i] -= std::log2(check(*models[i])[id]);
            models[i]->observe(id);
        }
    }
    if (!std::cin.eof() || cp != 149864 || stories != 192 || targets != 40676)
        throw std::runtime_error("Unexpected development counts");
    for (unsigned i = 0; i < names.size(); ++i)
        std::cout << names[i] << ' ' << std::setprecision(10) << bits[i]/cp << " BPC\n";
}

int main(int argc, char **argv) {
    lab::Dist prior;
    prior.fill(1./2048);
    for (auto &name : lab::phrase_names()) run(name,prior);
    std::cout << "P8 phrase tests passed\n";
    if (argc == 3) development(argv[1],argv[2]);
    else if (argc != 1) throw std::runtime_error("Usage: test_phrase [directory prior.bin]");
}
