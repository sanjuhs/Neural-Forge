#pragma once
#include <array>
#include <string>
#include <memory>
#include <vector>
namespace lab {
using Dist = std::array<double,2048>;
struct Predictor {
    virtual void reset()=0;
    virtual void observe(int token)=0;
    virtual void predict(Dist& out)=0;
    virtual ~Predictor()=default;
};
struct Cost {
    int rom_bytes, sram_bytes, cycles;
    std::string assumptions;
};
}
