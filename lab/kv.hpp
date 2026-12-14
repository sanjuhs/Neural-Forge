#pragma once
// Compact, independently addressable K and V vectors. Smaller channel indices
// occupy the low bits of each group. Codes are signed two's complement.
#include <cstdint>

namespace nf_kv4 {
struct Codes {
    std::uint8_t bytes[8];

    void pack(const std::int8_t *x) {
        for (int i=0; i<8; ++i)
            bytes[i] = (unsigned(x[2*i]) & 15u) | ((unsigned(x[2*i+1]) & 15u)<<4);
    }

    int operator[](int index) const {
        const unsigned raw = (bytes[index/2] >> (4*(index%2))) & 15u;
        return int(raw ^ 8u) - 8;
    }
};

struct Slot {
    Codes k,v;
    std::uint16_t key_peak, value_peak;
};
static_assert(sizeof(Codes)==8 && sizeof(Slot)==20);
} // namespace nf_kv4

namespace nf_kv6 {
struct Codes {
    std::uint8_t bytes[12];

    void pack(const std::int8_t *x) {
        for (int group=0; group<4; ++group) {
            unsigned bits = 0;
            for (int i=0; i<4; ++i)
                bits |= (unsigned(x[4*group+i]) & 63u) << (6*i);
            for (int b=0; b<3; ++b)
                bytes[3*group+b] = std::uint8_t(bits >> (8*b));
        }
    }

    int operator[](int index) const {
        const auto* p = bytes+3*(index/4);
        const unsigned bits = p[0] | (p[1]<<8) | (p[2]<<16);
        const unsigned raw = (bits >> (6*(index%4))) & 63u;
        return int(raw ^ 32u) - 32;
    }
};

struct Slot {
    Codes k,v;
    std::uint16_t key_peak, value_peak;
};
static_assert(sizeof(Codes)==12 && sizeof(Slot)==28);
} // namespace nf_kv6
