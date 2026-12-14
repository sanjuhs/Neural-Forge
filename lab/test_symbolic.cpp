#include "symbolic.hpp"
#include <cassert>
#include <iostream>
#include <numeric>
#include <random>

namespace {
using namespace lab;
Dist predict(Predictor &model, std::initializer_list<int> history) {
    model.reset();
    model.observe(0);
    for (int token:history) model.observe(token);
    Dist out{};
    model.predict(out);
    return out;
}

void valid(const Dist &out) {
    for (double p:out) assert(std::isfinite(p) && p>0);
    assert(std::abs(std::accumulate(out.begin(),out.end(),0.)-1.) < 1e-10);
}
}

int main() {
    using namespace lab;
    Dist prior;
    prior.fill(1./2048);
    std::vector<std::string> pieces={"", " Lily"," Tom"," Sue"," had"," a"," red"," ball",
        "."," She"," gave"," the"," to"," and"," blue"," kite"," J","on","ny","\n",
        "Lily"," girl"," named"," with"," found"," boy"," He"};
    pieces.resize(2048,"-");
    auto role=make_symbolic("roles",prior,pieces);
    auto names=make_symbolic("entity",prior,pieces);
    // Name appearance at a line break should use the bare token.
    assert(predict(*names,{1,4,5,7,8,19})[20] > 0.2);
    // No future continuation may appear before the suffix is observed.
    assert(predict(*names,{16})[17]==prior[17]);
    assert(predict(*names,{16,17,18,8,16})[17] > .75);
    assert(predict(*names,{16,17,18,8,16,17})[18] > .75);
    // Old partner outranks a more recent, unrelated name.
    auto partner=predict(*role,{1,13,2,8,3,8,1,13});
    assert(partner[2]>partner[3]);
    assert(partner[2]>.5);
    auto color=predict(*role,{1,4,5,6,7,8,2,4,5,14,15,8,11,6});
    assert(color[7]>color[15]);
    // Lily transfers her ball to Tom. Tom also encounters a different noun.
    // Test that the transfer of ownership changes retrieval after a new cue.
    auto transfer=predict(*role,{21,22,1,4,5,6,7,8,9,10,11,7,12,2,8,3,4,5,15,8,2,4,5});
    auto control =predict(*role,{21,22,1,4,5,6,7,8,9,10,11,7,12,3,8,3,4,5,15,8,2,4,5});
    assert(transfer[7] > control[7] && transfer[7]>transfer[15]);
    assert(predict(*names,{1,4,5,7,8,11})[7]==prior[7]);

    for (auto &name:symbolic_names()) {
        auto cost=symbolic_cost(name);
        assert(cost.cycles<=42702 && cost.sram_bytes<=8272 && cost.rom_bytes+4096<=9399);
        auto model=make_symbolic(name,prior,pieces);
        Dist cold=predict(*model,{});
        assert(cold==prior);
        if (name.starts_with("hdc")) {
            auto repeat=predict(*model,{56,120,1,200,1253, 56,120,1,200});
            auto edited=predict(*model,{56,120,1,200,1253, 56,1,120,200});
            assert(repeat[1253]>.7);
            assert(repeat[1253]>edited[1253]);
        }
        std::mt19937 rng(1127);
        std::uniform_int_distribution<int> token(1,2047);
        // Exercise multiple ring wraps, suffix growth and repeated predictions.
        model->reset();
        model->observe(0);
        for (int i=0;i<1400;++i) {
            int t=token(rng);
            if (i<700) t=t%26+1;
            model->observe(t);
            Dist out{},again{};
            model->predict(out);
            valid(out);
            model->predict(again);
            assert(out==again);
        }
        model->reset();
        model->observe(0);
        Dist after{};
        model->predict(after);
        assert(cold==after);
        std::cout << "PASS " << name << '\n';
    }
}
